"""Purpose: expose authenticated Gemini workout reports, report audio, and fitness chat."""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict, deque
from functools import lru_cache
from threading import Lock
from time import monotonic

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field, field_validator

from app.api.dependencies import get_current_user, require_csrf_token
from app.api.v1.routes.analyses import AnalysisResponse, get_analysis_service
from app.api.v1.routes.exercises import EXERCISE_BY_KEY
from app.models import User
from app.schemas.ai import AnalysisFacts, EvidenceFact, WorkoutReport
from app.schemas.assistant import AssistantReply, AssistantTurn, FitnessContextFact
from app.services.analysis_service import AnalysisService

router = APIRouter()
log = logging.getLogger(__name__)
_AI_REQUESTS: dict[str, deque[float]] = defaultdict(deque)
_AI_REQUESTS_LOCK = Lock()
_AI_RATE_LIMIT = 20
_AI_RATE_WINDOW_SECONDS = 60


def _enforce_ai_rate_limit(user_id: str) -> None:
    """Limit paid AI/TTS calls per account in this API process."""
    now = monotonic()
    with _AI_REQUESTS_LOCK:
        requests = _AI_REQUESTS[user_id]
        while requests and now - requests[0] >= _AI_RATE_WINDOW_SECONDS:
            requests.popleft()
        if len(requests) >= _AI_RATE_LIMIT:
            retry_after = max(1, int(_AI_RATE_WINDOW_SECONDS - (now - requests[0])))
            raise HTTPException(
                status_code=429,
                detail="AI request limit reached. Try again shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        requests.append(now)


class WorkoutReportResponse(BaseModel):
    """A grounded report and the exact transcript intended for speech playback."""

    analysis_id: str
    report: WorkoutReport
    spoken_text: str


class AssistantRequest(BaseModel):
    """A question and small recent transcript for the authenticated fitness assistant."""

    question: str = Field(min_length=1, max_length=2000)
    history: list[AssistantTurn] = Field(default_factory=list, max_length=8)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value


class WorkoutAudioRequest(BaseModel):
    """The exact report transcript already shown to the user and ready for TTS."""

    spoken_text: str = Field(min_length=1, max_length=4000)


@lru_cache(maxsize=1)
def get_report_service():
    """Create the report service lazily so missing Gemini credentials fail per request."""
    from app.services.report_service import ReportService

    return ReportService()


@lru_cache(maxsize=1)
def get_assistant_service():
    """Create the fitness assistant lazily so missing credentials fail per request."""
    from app.services.assistant_service import FitnessAssistantService

    return FitnessAssistantService()


def _analysis_facts(analysis: AnalysisResponse) -> AnalysisFacts:
    """Build report evidence only from the authenticated user's completed CV result."""
    metadata = EXERCISE_BY_KEY.get(analysis.exercise_key)
    if metadata is None:
        raise HTTPException(status_code=422, detail="Unknown exercise in saved analysis.")

    evidence: list[EvidenceFact] = []
    if analysis.total_reps is not None:
        evidence.append(EvidenceFact(
            id="total_reps", statement=f"عدد التكرارات الذي رصده تحليل الحركة: {analysis.total_reps}"
        ))
    if analysis.overall_score is not None:
        evidence.append(EvidenceFact(
            id="overall_score", statement=f"درجة الأداء المسجلة: {analysis.overall_score:g} من 100"
        ))
    for mistake in analysis.mistakes:
        evidence.append(EvidenceFact(
            id=f"mistake_{mistake.code}"[:80],
            statement=f"رصد تحليل الحركة الملاحظة التالية {mistake.occurrences} مرة: {mistake.message}",
            coaching_cue=mistake.message,
        ))
    for rep in analysis.repetitions:
        for index, comment in enumerate(rep.comments):
            evidence.append(EvidenceFact(
                id=f"rep_{rep.rep}_comment_{index}"[:80],
                statement=f"في التكرار رقم {rep.rep}: {comment}",
                coaching_cue=comment,
            ))
    # CV detail payloads can be large or implementation-specific; keep only bounded evidence.
    evidence = evidence[:100]
    try:
        return AnalysisFacts(
            analysis_id=analysis.analysis_id,
            exercise_key=analysis.exercise_key,
            exercise_name=str(metadata["name"]),
            total_reps=analysis.total_reps,
            overall_score=analysis.overall_score,
            evidence=evidence,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Saved analysis evidence is invalid.") from exc


async def _completed_analysis(
    analysis_id: str,
    user: User,
    service: AnalysisService,
) -> AnalysisResponse:
    analysis = await service.get_for_user(user_id=str(user.id), analysis_id=analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if analysis.status != "completed":
        raise HTTPException(status_code=409, detail="Analysis is not completed yet.")
    return analysis


def _gemini_error(exc: Exception) -> HTTPException:
    """Return a safe client error without leaking provider credentials or internals."""
    if isinstance(exc, RuntimeError) and "GEMINI_API_KEY is not configured" in str(exc):
        return HTTPException(status_code=503, detail="Gemini is not configured on the backend.")
    response = getattr(exc, "response", None)
    provider_status = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or getattr(response, "status_code", None)
    )
    log.error("Gemini request failed (type=%s, provider_status=%s).",
              type(exc).__name__, provider_status)
    status_text = str(provider_status).lower()
    if "403" in status_text or "permission_denied" in status_text:
        return HTTPException(
            status_code=502,
            detail="Gemini denied this request. Check API key access for the configured Gemini model.",
        )
    if "429" in status_text or "resource_exhausted" in status_text:
        return HTTPException(
            status_code=503,
            detail="Gemini's request quota is temporarily exhausted. Try again later.",
        )
    if "404" in status_text or "not_found" in status_text:
        return HTTPException(
            status_code=503,
            detail="The configured Gemini model is unavailable for this API key. Check the backend model setting.",
        )
    return HTTPException(status_code=502, detail="Gemini could not complete this request.")


def _assistant_context(history: list[AnalysisResponse]) -> list[FitnessContextFact]:
    """Build bounded assistant facts from completed analyses already scoped to one user."""
    context: list[FitnessContextFact] = []

    def add_fact(identifier: str, statement: str) -> None:
        context.append(FitnessContextFact(
            id=identifier[:80] or "analysis",
            statement=statement[:500] or "معلومة عن التمرين.",
        ))

    for analysis in history:
        if analysis.status != "completed":
            continue
        if analysis.total_reps is not None:
            add_fact(
                f"{analysis.analysis_id}_reps",
                f"تحليل {analysis.exercise_key}: عدد التكرارات {analysis.total_reps}.",
            )
        if analysis.overall_score is not None:
            add_fact(
                f"{analysis.analysis_id}_score",
                f"تحليل {analysis.exercise_key}: الدرجة {analysis.overall_score:g} من 100.",
            )
        for index, mistake in enumerate(analysis.mistakes):
            prefix = f"تحليل {analysis.exercise_key}: "
            suffix = f" (تكررت {mistake.occurrences} مرة)."
            message = mistake.message.strip() or "ملاحظة على الأداء"
            statement = (prefix + message[:max(1, 500 - len(prefix) - len(suffix))] + suffix)[:500]
            add_fact(f"{analysis.analysis_id}_mistake_{index}", statement)
    return context


@router.post(
    "/reports/{analysis_id}", response_model=WorkoutReportResponse,
    dependencies=[Depends(require_csrf_token)],
)
async def create_workout_report(
    analysis_id: str,
    user: User = Depends(get_current_user),
    analysis_service: AnalysisService = Depends(get_analysis_service),
) -> WorkoutReportResponse:
    """Generate a structured Egyptian Arabic report from one owned, completed analysis."""
    analysis = await _completed_analysis(analysis_id, user, analysis_service)
    _enforce_ai_rate_limit(str(user.id))
    facts = _analysis_facts(analysis)
    try:
        report_service = await asyncio.to_thread(get_report_service)
        report = await asyncio.to_thread(report_service.generate, facts)
    except Exception as exc:
        raise _gemini_error(exc) from exc
    return WorkoutReportResponse(
        analysis_id=analysis.analysis_id,
        report=report,
        spoken_text=report_service.spoken_text(report),
    )


@router.post(
    "/reports/{analysis_id}/audio", response_class=Response,
    dependencies=[Depends(require_csrf_token)],
)
async def create_workout_report_audio(
    analysis_id: str,
    request: WorkoutAudioRequest,
    user: User = Depends(get_current_user),
    analysis_service: AnalysisService = Depends(get_analysis_service),
) -> Response:
    """Generate and return a WAV explanation, based only on the owned saved analysis."""
    await _completed_analysis(analysis_id, user, analysis_service)
    _enforce_ai_rate_limit(str(user.id))
    try:
        from app.integrations.gemini_tts import GeminiTTSClient

        audio = await asyncio.to_thread(
            GeminiTTSClient().synthesize_wav, request.spoken_text
        )
    except Exception as exc:
        raise _gemini_error(exc) from exc
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"Content-Disposition": 'inline; filename="fitvision-report.wav"'},
    )


@router.post(
    "/assistant", response_model=AssistantReply,
    dependencies=[Depends(require_csrf_token)],
)
async def ask_fitness_assistant(
    request: AssistantRequest,
    user: User = Depends(get_current_user),
    analysis_service: AnalysisService = Depends(get_analysis_service),
) -> AssistantReply:
    """Answer a question using general guidance and a small, user-scoped analysis history."""
    _enforce_ai_rate_limit(str(user.id))
    history = await analysis_service.list_for_user(
        user_id=str(user.id), limit=10, offset=0, exercise_key=None
    )
    context = _assistant_context(history)
    try:
        assistant_service = await asyncio.to_thread(get_assistant_service)
        return await asyncio.to_thread(
            assistant_service.answer, request.question, context, request.history
        )
    except Exception as exc:
        raise _gemini_error(exc) from exc
