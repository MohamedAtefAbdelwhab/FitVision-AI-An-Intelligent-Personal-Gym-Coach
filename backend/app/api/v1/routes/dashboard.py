"""Purpose: expose the authenticated user's stored workout dashboard."""
from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.v1.routes.analyses import CurrentUser, get_current_user
from app.services.dashboard_service import (
    DashboardRepository,
    DashboardResponse,
    build_dashboard,
)

router = APIRouter()


def get_dashboard_repository() -> DashboardRepository | None:
    """Return no repository until the database owner wires stored analysis facts."""
    return None


@router.get("", response_model=DashboardResponse)
async def get_dashboard(
    tz: str = Query(default="UTC"),
    user: CurrentUser = Depends(get_current_user),
    repository: DashboardRepository | None = Depends(get_dashboard_repository),
) -> DashboardResponse:
    """Return statistics from completed analyses owned by the authenticated user."""
    if repository is None:
        raise HTTPException(status_code=503, detail="Dashboard repository is not configured.")
    return await build_dashboard(user_id=user.id, tz_name=tz, repository=repository)

