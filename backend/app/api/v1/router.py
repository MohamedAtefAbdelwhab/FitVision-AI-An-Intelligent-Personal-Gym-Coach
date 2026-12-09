"""Purpose: collect versioned endpoint routers in one place."""
from fastapi import APIRouter
from app.api.v1.routes.exercises import router as exercises_router

api_router = APIRouter()
api_router.include_router(exercises_router, prefix="/exercises", tags=["exercises"])
