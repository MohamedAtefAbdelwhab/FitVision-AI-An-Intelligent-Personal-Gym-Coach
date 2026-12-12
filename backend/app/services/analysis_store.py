"""Purpose: persist analysis results and claim upload jobs from PostgreSQL."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.session import get_session_factory
from app.models import Analysis


def _uuid(value: str) -> UUID | None:
    """Parse public string IDs safely so malformed IDs behave like missing records."""
    try:
        return UUID(value)
    except (AttributeError, TypeError, ValueError):
        return None


def _as_row(analysis: Analysis) -> dict[str, Any]:
    """Map an ORM record to the stable dictionary contract used by API and worker code."""
    return {
        "id": str(analysis.id),
        "user_id": str(analysis.user_id),
        "exercise_key": analysis.exercise_key,
        "source_type": analysis.source_type,
        "status": analysis.status,
        "video_path": analysis.video_path,
        "options": analysis.options or {},
        "result": analysis.result,
        "error_code": analysis.error_code,
        "created_at": analysis.created_at,
        "started_at": analysis.started_at,
        "completed_at": analysis.completed_at,
    }


class PostgresAnalysisStore:
    """Shared PostgreSQL repository used by API, live sessions, and workers.

    Each upload analysis is also one queue item. A row lock with SKIP LOCKED lets
    multiple worker processes claim different queued rows safely.
    """

    def create(self, user_id: str, exercise_key: str, video_path: str,
               options: dict[str, Any]) -> dict[str, Any]:
        analysis = Analysis(
            id=uuid4(),
            user_id=UUID(user_id),
            exercise_key=exercise_key,
            source_type="upload",
            status="queued",
            video_path=video_path,
            options=options,
        )
        with get_session_factory()() as db:
            db.add(analysis)
            db.commit()
            db.refresh(analysis)
            return _as_row(analysis)

    def save_completed(self, user_id: str, exercise_key: str,
                       options: dict[str, Any], result: dict[str, Any]) -> str:
        """Save a live set's final result; live frames and video are never persisted."""
        analysis = Analysis(
            id=uuid4(),
            user_id=UUID(user_id),
            exercise_key=exercise_key,
            source_type="live",
            status="completed",
            options=options,
            result=result,
            created_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
        )
        with get_session_factory()() as db:
            db.add(analysis)
            db.commit()
        return str(analysis.id)

    def get(self, user_id: str, analysis_id: str) -> dict[str, Any] | None:
        owner_id, record_id = _uuid(user_id), _uuid(analysis_id)
        if owner_id is None or record_id is None:
            return None
        with get_session_factory()() as db:
            analysis = db.scalar(select(Analysis).where(
                Analysis.id == record_id,
                Analysis.user_id == owner_id,
            ))
            return _as_row(analysis) if analysis else None

    def list(self, user_id: str, limit: int, offset: int,
             exercise_key: str | None) -> list[dict[str, Any]]:
        owner_id = _uuid(user_id)
        if owner_id is None:
            return []
        statement = select(Analysis).where(Analysis.user_id == owner_id)
        if exercise_key:
            statement = statement.where(Analysis.exercise_key == exercise_key)
        statement = statement.order_by(Analysis.created_at.desc()).limit(limit).offset(offset)
        with get_session_factory()() as db:
            return [_as_row(row) for row in db.scalars(statement).all()]

    def list_completed_facts(self, user_id: str) -> list[dict[str, Any]]:
        """Return the compact completed-result fields consumed by dashboard aggregation."""
        owner_id = _uuid(user_id)
        if owner_id is None:
            return []
        statement = (
            select(Analysis)
            .where(Analysis.user_id == owner_id, Analysis.status == "completed")
            .order_by(Analysis.created_at)
        )
        with get_session_factory()() as db:
            rows = db.scalars(statement).all()
            facts = []
            for row in rows:
                result = row.result or {}
                facts.append({
                    "analysis_id": str(row.id),
                    "exercise_key": row.exercise_key,
                    "created_at": row.created_at,
                    "total_reps": result.get("total_reps"),
                    "overall_score": result.get("overall_score"),
                    "mistakes": result.get("mistakes", []),
                })
            return facts

    def delete(self, user_id: str, analysis_id: str) -> dict[str, Any] | None:
        owner_id, record_id = _uuid(user_id), _uuid(analysis_id)
        if owner_id is None or record_id is None:
            return None
        with get_session_factory()() as db:
            analysis = db.scalar(select(Analysis).where(
                Analysis.id == record_id,
                Analysis.user_id == owner_id,
            ))
            if analysis is None:
                return None
            snapshot = _as_row(analysis)
            db.delete(analysis)
            db.commit()
            return snapshot

    def claim_next(self) -> dict[str, Any] | None:
        """Atomically claim the oldest queued analysis without blocking other workers."""
        with get_session_factory()() as db:
            statement = (
                select(Analysis)
                .where(Analysis.status == "queued")
                .order_by(Analysis.created_at, Analysis.id)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            analysis = db.scalar(statement)
            if analysis is None:
                return None
            analysis.status = "processing"
            analysis.started_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(analysis)
            return _as_row(analysis)

    def complete(self, analysis_id: str, result: dict[str, Any]) -> None:
        record_id = _uuid(analysis_id)
        if record_id is None:
            return
        with get_session_factory()() as db:
            db.execute(
                update(Analysis)
                .where(Analysis.id == record_id, Analysis.status == "processing")
                .values(
                    status="completed",
                    result=result,
                    video_path=None,
                    completed_at=datetime.now(timezone.utc),
                )
            )
            db.commit()

    def fail(self, analysis_id: str, error_code: str) -> None:
        record_id = _uuid(analysis_id)
        if record_id is None:
            return
        with get_session_factory()() as db:
            db.execute(
                update(Analysis)
                .where(Analysis.id == record_id, Analysis.status == "processing")
                .values(
                    status="failed",
                    error_code=error_code,
                    video_path=None,
                    completed_at=datetime.now(timezone.utc),
                )
            )
            db.commit()

    def stale(self, older_than_seconds: float) -> list[dict[str, Any]]:
        """Find processing rows whose worker likely stopped before cleanup."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=older_than_seconds)
        statement = select(Analysis).where(
            Analysis.status == "processing",
            Analysis.started_at < cutoff,
        )
        with get_session_factory()() as db:
            return [_as_row(row) for row in db.scalars(statement).all()]
