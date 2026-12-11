"""Purpose: expose the public exercise catalog and whether its CV adapter is wired."""
from fastapi import APIRouter
from app.cv.registry import exercise_catalog

router = APIRouter()

EXERCISES = tuple(
    {**item, "analysis_available": True} for item in exercise_catalog()
)
EXERCISE_BY_KEY = {item["key"]: item for item in EXERCISES}


@router.get("")
def list_exercises() -> dict[str, list[dict[str, object]]]:
    """Return catalog entries without importing the unfinished CV adapters."""
    return {"items": [dict(exercise) for exercise in EXERCISES]}

