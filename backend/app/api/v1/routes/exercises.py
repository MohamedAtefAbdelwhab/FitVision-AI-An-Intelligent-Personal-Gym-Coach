"""Purpose: expose the exercise catalog independently from CV adapter imports."""
from fastapi import APIRouter

router = APIRouter()

# Snapshot of the repository's catalog at main/c384030. The current adapters all
# raise NotImplementedError, so catalog membership does not imply analyzability.
EXERCISES: tuple[dict[str, object], ...] = (
    {"key": "abs_side_bend", "name": "Abs Side Bend", "analysis_available": False},
    {"key": "biceps_curl", "name": "Biceps Curl", "analysis_available": False},
    {"key": "lateral_raise", "name": "Dumbbell Lateral Raise", "analysis_available": False},
    {"key": "shoulder_press", "name": "Dumbbell Shoulder Press", "analysis_available": False},
    {"key": "bent_over_row", "name": "Bent-Over Dumbbell Row", "analysis_available": False},
    {"key": "tricep", "name": "Tricep", "analysis_available": False},
    {"key": "push_up", "name": "Push-up", "analysis_available": False},
)

EXERCISE_BY_KEY = {item["key"]: item for item in EXERCISES}


@router.get("")
def list_exercises() -> dict[str, list[dict[str, object]]]:
    """Return catalog entries without importing the unfinished CV adapters."""
    items = []
    for exercise in EXERCISES:
        item = dict(exercise)
        item["description"] = f"{exercise['name']} form analysis."
        items.append(item)
    return {"items": items}

