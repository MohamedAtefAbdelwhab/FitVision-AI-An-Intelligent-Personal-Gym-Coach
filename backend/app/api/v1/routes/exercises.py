"""Purpose: expose enabled exercise metadata for the frontend exercise library."""
from fastapi import APIRouter
from app.cv.registry import exercise_catalog

router = APIRouter()

@router.get("")
def list_exercises() -> dict[str, list[dict[str, object]]]:
    """Return public exercise catalog content."""
    return {"items": exercise_catalog()}
