"""Purpose: aggregate stored, user-scoped analysis facts into dashboard statistics."""
from __future__ import annotations

import asyncio
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from statistics import mean
from typing import Any, Protocol, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import HTTPException
from pydantic import BaseModel, Field
from app.services.analysis_store import SqliteAnalysisStore


class AnalysisFact(BaseModel):
    analysis_id: str
    exercise_key: str
    created_at: datetime
    total_reps: int | None = Field(default=None, ge=0)
    overall_score: float | None = Field(default=None, ge=0, le=100)
    mistakes: list[dict[str, Any]] = Field(default_factory=list)


class DashboardRepository(Protocol):
    """Contract for Ramez's database layer; return completed records for this user only."""

    async def list_completed_facts(self, *, user_id: str) -> Sequence[AnalysisFact]: ...


class SqliteDashboardRepository:
    """Temporary dashboard adapter for Wissam's local analysis store; Ramez replaces it with PostgreSQL."""

    def __init__(self, store: SqliteAnalysisStore | None = None) -> None:
        self._store = store or SqliteAnalysisStore()

    async def list_completed_facts(self, *, user_id: str) -> Sequence[AnalysisFact]:
        """Load completed CV results for this user and map them to dashboard facts."""
        rows = await asyncio.to_thread(self._store.list_completed_facts, user_id)
        return [
            AnalysisFact(
                analysis_id=row["analysis_id"],
                exercise_key=row["exercise_key"],
                created_at=datetime.fromtimestamp(row["created_at"], timezone.utc),
                total_reps=row["total_reps"],
                overall_score=row["overall_score"],
                mistakes=row["mistakes"],
            )
            for row in rows
        ]


class DayActivity(BaseModel):
    date: date
    workouts: int
    repetitions: int


class ScorePoint(BaseModel):
    analysis_id: str
    date: datetime
    score: float


class ExerciseProgress(BaseModel):
    exercise_key: str
    session_count: int
    scored_session_count: int
    average_score: float | None
    score_history: list[ScorePoint]


class CommonMistake(BaseModel):
    exercise_key: str
    code: str
    message: str
    occurrences: int


class RecentSession(BaseModel):
    analysis_id: str
    exercise_key: str
    created_at: datetime
    total_reps: int | None
    overall_score: float | None


class DashboardResponse(BaseModel):
    total_workouts: int
    total_repetitions: int
    weekly_activity: list[DayActivity]
    exercises: list[ExerciseProgress]
    common_mistakes: list[CommonMistake]
    recent_sessions: list[RecentSession]


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value


async def build_dashboard(
    *, user_id: str, tz_name: str, repository: DashboardRepository
) -> DashboardResponse:
    """Aggregate saved facts; scoring averages remain separated by exercise."""
    try:
        local_tz = ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="tz must be a valid IANA timezone.") from exc

    records = list(await repository.list_completed_facts(user_id=user_id))
    today = datetime.now(local_tz).date()
    first_day = today - timedelta(days=6)
    daily: dict[date, list[AnalysisFact]] = {first_day + timedelta(days=i): [] for i in range(7)}
    per_exercise: dict[str, list[tuple[AnalysisFact, datetime]]] = defaultdict(list)
    mistakes: dict[tuple[str, str], dict[str, Any]] = {}

    for fact in records:
        local_created = _as_utc(fact.created_at).astimezone(local_tz)
        per_exercise[fact.exercise_key].append((fact, local_created))
        if first_day <= local_created.date() <= today:
            daily[local_created.date()].append(fact)
        for mistake in fact.mistakes:
            code = mistake.get("code")
            count = mistake.get("occurrences", 0)
            if not isinstance(code, str) or not code or not isinstance(count, int) or count <= 0:
                continue
            key = (fact.exercise_key, code)
            if key not in mistakes:
                mistakes[key] = {"message": str(mistake.get("message", "")), "occurrences": 0}
            mistakes[key]["occurrences"] += count

    weekly_activity = [
        DayActivity(
            date=day,
            workouts=len(day_records),
            repetitions=sum(fact.total_reps or 0 for fact in day_records),
        )
        for day, day_records in daily.items()
    ]

    exercise_rows: list[ExerciseProgress] = []
    for exercise_key, entries in sorted(per_exercise.items()):
        entries.sort(key=lambda pair: pair[1])
        scores = [fact.overall_score for fact, _ in entries if fact.overall_score is not None]
        history = [
            ScorePoint(analysis_id=fact.analysis_id, date=local_date, score=fact.overall_score)
            for fact, local_date in entries
            if fact.overall_score is not None
        ]
        exercise_rows.append(
            ExerciseProgress(
                exercise_key=exercise_key,
                session_count=len(entries),
                scored_session_count=len(scores),
                average_score=mean(scores) if scores else None,
                score_history=history,
            )
        )

    common_mistakes = [
        CommonMistake(
            exercise_key=exercise_key,
            code=code,
            message=value["message"],
            occurrences=value["occurrences"],
        )
        for (exercise_key, code), value in sorted(
            mistakes.items(), key=lambda item: (-item[1]["occurrences"], item[0][0], item[0][1])
        )[:5]
    ]
    recent_sessions = [
        RecentSession(
            analysis_id=fact.analysis_id,
            exercise_key=fact.exercise_key,
            created_at=_as_utc(fact.created_at).astimezone(local_tz),
            total_reps=fact.total_reps,
            overall_score=fact.overall_score,
        )
        for fact in sorted(records, key=lambda row: _as_utc(row.created_at), reverse=True)[:5]
    ]
    return DashboardResponse(
        total_workouts=len(records),
        total_repetitions=sum(fact.total_reps or 0 for fact in records),
        weekly_activity=weekly_activity,
        exercises=exercise_rows,
        common_mistakes=common_mistakes,
        recent_sessions=recent_sessions,
    )

