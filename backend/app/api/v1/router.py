"""Purpose: collect versioned endpoint routers in one place."""
from fastapi import APIRouter
from app.api.v1.routes.auth import router as auth_router
from app.api.v1.routes.ai import router as ai_router
from app.api.v1.routes.analyses import router as analyses_router
from app.api.v1.routes.dashboard import router as dashboard_router
from app.api.v1.routes.exercises import router as exercises_router
from app.api.v1.routes.live import router as live_router

api_router = APIRouter()
api_router.include_router(ai_router, prefix="", tags=["ai"])
api_router.include_router(analyses_router, prefix="/analyses", tags=["analyses"])
api_router.include_router(dashboard_router, prefix="/dashboard", tags=["dashboard"])
api_router.include_router(auth_router, prefix="/auth", tags=["authentication"])
api_router.include_router(exercises_router, prefix="/exercises", tags=["exercises"])
api_router.include_router(live_router, prefix="/live", tags=["live"])
