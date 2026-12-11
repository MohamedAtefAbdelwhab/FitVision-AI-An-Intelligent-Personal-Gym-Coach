"""Purpose: expose the authenticated user's stored workout dashboard."""
from functools import lru_cache

from fastapi import APIRouter, Depends, Query

from app.api.v1.routes.analyses import CurrentUser, get_current_user
from app.services.dashboard_service import (
    DashboardRepository,
    DashboardResponse,
    SqliteDashboardRepository,
    build_dashboard,
)

router = APIRouter()


@lru_cache(maxsize=1)
def get_dashboard_repository() -> DashboardRepository:
    """Provide the temporary local repository until Ramez wires PostgreSQL models."""
    return SqliteDashboardRepository()


@router.get("", response_model=DashboardResponse)
async def get_dashboard(
    tz: str = Query(default="UTC"),
    user: CurrentUser = Depends(get_current_user),
    repository: DashboardRepository = Depends(get_dashboard_repository),
) -> DashboardResponse:
    """Return statistics from completed analyses owned by the authenticated user."""
    return await build_dashboard(user_id=user.id, tz_name=tz, repository=repository)

