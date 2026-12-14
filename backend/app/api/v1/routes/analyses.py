"""Purpose: expose user-scoped exercise-analysis upload and report endpoints."""
from __future__ import annotations

import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field

from app.api.dependencies import get_current_user, require_csrf_token
from app.api.v1.routes.exercises import EXERCISE_BY_KEY
from app.cv.contracts import MistakeResult, RepResult
from app.core.config import BACKEND_ROOT, settings
from app.models import User
from app.services.live_uploads import cleanup_expired_uploads, register_upload

router = APIRouter()
CHUNK_SIZE = 1024 * 1024
VIDEO_TYPES: dict[str, frozenset[str]] = {
    ".mp4": frozenset({"video/mp4", "application/octet-stream"}),
    ".mov": frozenset({"video/quicktime", "application/octet-stream"}),
    ".avi": frozenset({"video/x-msvideo", "video/avi", "application/octet-stream"}),
    ".mkv": frozenset({"video/x-matroska", "application/octet-stream"}),
    ".webm": frozenset({"video/webm", "application/octet-stream"}),
    ".mpeg": frozenset({"video/mpeg", "application/octet-stream"}),
    ".mpg": frozenset({"video/mpeg", "application/octet-stream"}),
}


class AnalysisResponse(BaseModel):
    analysis_id: str
    exercise_key: str
    status: Literal["queued", "processing", "completed", "failed"]
    created_at: datetime
    completed_at: datetime | None = None
    error_code: str | None = None
    total_reps: int | None = Field(default=None, ge=0)
    overall_score: float | None = Field(default=None, ge=0, le=100)
    repetitions: list[RepResult] = Field(default_factory=list)
    mistakes: list[MistakeResult] = Field(default_factory=list)
    exercise_details: dict[str, Any] = Field(default_factory=dict)
    report_text: str | None = None


class AnalysisListResponse(BaseModel):
    items: list[AnalysisResponse]
    limit: int
    offset: int


class LiveUploadResponse(BaseModel):
    uploaded: Literal[True] = True
    size_bytes: int
    upload_id: str


class AnalysisService(Protocol):
    """Contract for Wissam's persistent analysis and job service."""

    async def is_analysis_available(self, *, exercise_key: str) -> bool:
        """Check the actual adapter implementation, not a registry enablement flag."""

    async def create_analysis(
        self,
        *,
        user_id: str,
        exercise_key: str,
        video_path: Path,
        options: dict[str, Any],
    ) -> AnalysisResponse:
        """Persist the analysis and enqueue the worker before returning."""

    async def list_for_user(
        self, *, user_id: str, limit: int, offset: int, exercise_key: str | None
    ) -> Sequence[AnalysisResponse]: ...

    async def get_for_user(self, *, user_id: str, analysis_id: str) -> AnalysisResponse | None: ...

    async def delete_for_user(self, *, user_id: str, analysis_id: str) -> bool: ...


@lru_cache(maxsize=1)
def get_analysis_service() -> AnalysisService:
    """Provide the shared PostgreSQL-backed analysis service."""
    # Import lazily because the implementation uses AnalysisResponse from this route module.
    from app.services.analysis_service import AnalysisService as AnalysisServiceImplementation

    return AnalysisServiceImplementation()


def _parse_options(raw_options: str | None) -> dict[str, Any]:
    if raw_options is None or not raw_options.strip():
        return {}
    try:
        value = json.loads(raw_options)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=422, detail="options must be valid JSON.") from exc
    if not isinstance(value, dict):
        raise HTTPException(status_code=422, detail="options must be a JSON object.")
    return value


async def _copy_upload(video: UploadFile) -> Path:
    suffix = Path(video.filename or "").suffix.lower()
    accepted_types = VIDEO_TYPES.get(suffix)
    content_type = (video.content_type or "").split(";", 1)[0].strip().lower()
    if accepted_types is None or content_type not in accepted_types:
        raise HTTPException(status_code=415, detail="Upload a supported video file.")

    max_bytes = max(1, int(settings.max_upload_mb)) * 1024 * 1024
    upload_dir = Path(settings.upload_temp_dir)
    if not upload_dir.is_absolute():
        upload_dir = BACKEND_ROOT / upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{uuid4().hex}{suffix}"
    size = 0
    try:
        with target.open("xb") as destination:
            while chunk := await video.read(CHUNK_SIZE):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(status_code=413, detail="Video exceeds the upload size limit.")
                destination.write(chunk)
        if size == 0:
            raise HTTPException(status_code=422, detail="Video file is empty.")
        return target
    except Exception:
        target.unlink(missing_ok=True)
        raise


@router.post(
    "/live-upload", response_model=LiveUploadResponse, status_code=201,
    dependencies=[Depends(require_csrf_token)],
)
async def confirm_live_upload(
    video: UploadFile = File(...),
    user: User = Depends(get_current_user),
) -> LiveUploadResponse:
    """Keep a user-bound upload temporarily for server-side live video analysis."""
    video_path: Path | None = None
    registered = False
    try:
        cleanup_expired_uploads()
        video_path = await _copy_upload(video)
        size_bytes = video_path.stat().st_size
        upload_id = register_upload(video_path, str(user.id))
        registered = True
        return LiveUploadResponse(size_bytes=size_bytes, upload_id=upload_id)
    finally:
        if video_path is not None and not registered:
            video_path.unlink(missing_ok=True)
        await video.close()


@router.post(
    "", response_model=AnalysisResponse, status_code=202,
    dependencies=[Depends(require_csrf_token)],
)
async def create_analysis(
    video: UploadFile = File(...),
    exercise_key: str = Form(...),
    options: str | None = Form(default=None),
    user: User = Depends(get_current_user),
    service: AnalysisService | None = Depends(get_analysis_service),
) -> AnalysisResponse:
    """Validate one upload and transfer it only after persistent queue acceptance."""
    video_path: Path | None = None
    accepted = False
    try:
        exercise = EXERCISE_BY_KEY.get(exercise_key)
        if exercise is None:
            raise HTTPException(status_code=422, detail="Unknown exercise_key.")
        if service is None:
            raise HTTPException(status_code=503, detail="Analysis service is not configured.")
        if not await service.is_analysis_available(exercise_key=exercise_key):
            raise HTTPException(status_code=409, detail="This exercise's CV adapter is not available yet.")

        parsed_options = _parse_options(options)
        video_path = await _copy_upload(video)
        result = await service.create_analysis(
            user_id=str(user.id),
            exercise_key=exercise_key,
            video_path=video_path,
            options=parsed_options,
        )
        # Successful return is the service's guarantee that persistence and queueing completed.
        accepted = True
        if result.status not in {"queued", "processing"}:
            raise HTTPException(status_code=502, detail="Analysis service did not confirm queue acceptance.")
        return result
    except NotImplementedError as exc:
        raise HTTPException(status_code=409, detail="The selected CV adapter is not implemented.") from exc
    finally:
        if video_path is not None and not accepted:
            video_path.unlink(missing_ok=True)
        await video.close()


@router.get("", response_model=AnalysisListResponse)
async def list_analyses(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    exercise_key: str | None = None,
    user: User = Depends(get_current_user),
    service: AnalysisService | None = Depends(get_analysis_service),
) -> AnalysisListResponse:
    if service is None:
        raise HTTPException(status_code=503, detail="Analysis service is not configured.")
    items = await service.list_for_user(
        user_id=str(user.id), limit=limit, offset=offset, exercise_key=exercise_key
    )
    return AnalysisListResponse(items=list(items), limit=limit, offset=offset)


@router.get("/{analysis_id}", response_model=AnalysisResponse)
async def get_analysis(
    analysis_id: str,
    user: User = Depends(get_current_user),
    service: AnalysisService | None = Depends(get_analysis_service),
) -> AnalysisResponse:
    if service is None:
        raise HTTPException(status_code=503, detail="Analysis service is not configured.")
    analysis = await service.get_for_user(user_id=str(user.id), analysis_id=analysis_id)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return analysis


@router.delete(
    "/{analysis_id}", status_code=204, response_class=Response,
    dependencies=[Depends(require_csrf_token)],
)
async def delete_analysis(
    analysis_id: str,
    user: User = Depends(get_current_user),
    service: AnalysisService | None = Depends(get_analysis_service),
) -> Response:
    if service is None:
        raise HTTPException(status_code=503, detail="Analysis service is not configured.")
    deleted = await service.delete_for_user(user_id=str(user.id), analysis_id=analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return Response(status_code=204)

