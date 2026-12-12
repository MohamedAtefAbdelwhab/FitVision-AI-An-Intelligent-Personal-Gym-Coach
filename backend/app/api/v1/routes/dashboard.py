"""Purpose: expose the authenticated user's stored workout dashboard."""
from functools import lru_cache

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_current_user
from app.models import User
from app.services.dashboard_service import (
    DashboardRepository,
    DashboardResponse,
    PostgresDashboardRepository,
    build_dashboard,
)

router = APIRouter()


@lru_cache(maxsize=1)
def get_dashboard_repository() -> DashboardRepository:
    """Use the shared PostgreSQL repository for dashboard facts."""
    return PostgresDashboardRepository()


@router.get("", response_model=DashboardResponse)
async def get_dashboard(
    tz: str = Query(default="UTC"),
    user: User = Depends(get_current_user),
    repository: DashboardRepository = Depends(get_dashboard_repository),
) -> DashboardResponse:
    """Return statistics from completed analyses owned by the authenticated user."""
    return await build_dashboard(user_id=str(user.id), tz_name=tz, repository=repository)

