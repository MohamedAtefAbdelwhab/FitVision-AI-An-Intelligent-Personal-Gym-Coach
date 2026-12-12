"""Purpose: user-scoped analysis operations used by the analyses API routes."""
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from app.api.v1.routes.analyses import AnalysisResponse
from app.cv.registry import get_adapter
from app.services.analysis_store import PostgresAnalysisStore


def _time(value: datetime | float | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return datetime.fromtimestamp(value, timezone.utc)


def to_response(row: dict[str, Any]) -> AnalysisResponse:
    result = dict(row["result"] or {})
    result.pop("exercise_key", None)
    return AnalysisResponse(
        analysis_id=row["id"], exercise_key=row["exercise_key"], status=row["status"],
        created_at=_time(row["created_at"]), completed_at=_time(row["completed_at"]),
        error_code=row["error_code"], **result)


class AnalysisService:
    def __init__(self, store: PostgresAnalysisStore | None = None) -> None:
        self.store = store or PostgresAnalysisStore()

    async def is_analysis_available(self, *, exercise_key: str) -> bool:
        adapter = get_adapter(exercise_key)
        return adapter is not None and adapter.implemented

    async def create_analysis(self, *, user_id: str, exercise_key: str, video_path: Path,
                              options: dict[str, Any]) -> AnalysisResponse:
        try:
            clean = get_adapter(exercise_key).validate_options(options)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        row = await asyncio.to_thread(self.store.create, user_id, exercise_key,
                                      str(Path(video_path).resolve()), clean)
        return to_response(row)

    async def list_for_user(self, *, user_id: str, limit: int, offset: int,
                            exercise_key: str | None) -> list[AnalysisResponse]:
        rows = await asyncio.to_thread(self.store.list, user_id, limit, offset, exercise_key)
        return [to_response(row) for row in rows]

    async def get_for_user(self, *, user_id: str, analysis_id: str) -> AnalysisResponse | None:
        row = await asyncio.to_thread(self.store.get, user_id, analysis_id)
        return to_response(row) if row else None

    async def delete_for_user(self, *, user_id: str, analysis_id: str) -> bool:
        row = await asyncio.to_thread(self.store.delete, user_id, analysis_id)
        if row and row["video_path"] and row["status"] != "processing":
            Path(row["video_path"]).unlink(missing_ok=True)  # the worker removes active ones
        return row is not None
