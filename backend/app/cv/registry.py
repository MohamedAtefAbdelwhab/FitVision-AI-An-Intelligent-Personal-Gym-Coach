"""Purpose: map stable exercise keys to metadata and each independent CV adapter."""
from app.cv.exercises.abs_side_bend.adapter import AbsSideBendAdapter
from app.cv.exercises.bent_over_row.adapter import BentOverRowAdapter
from app.cv.exercises.biceps_curl.adapter import BicepsCurlAdapter
from app.cv.exercises.lateral_raise.adapter import LateralRaiseAdapter
from app.cv.exercises.push_up.adapter import PushUpAdapter
from app.cv.exercises.shoulder_press.adapter import ShoulderPressAdapter
from app.cv.exercises.tricep.adapter import TricepAdapter

EXERCISES = {
    "abs_side_bend": ("Abs Side Bend", AbsSideBendAdapter, True),
    "biceps_curl": ("Biceps Curl", BicepsCurlAdapter, True),
    "lateral_raise": ("Dumbbell Lateral Raise", LateralRaiseAdapter, True),
    "shoulder_press": ("Dumbbell Shoulder Press", ShoulderPressAdapter, True),
    "bent_over_row": ("Bent-Over Dumbbell Row", BentOverRowAdapter, True),
    "tricep": ("Tricep", TricepAdapter, True),
    "push_up": ("Push-up", PushUpAdapter, True),
}


def get_adapter(key: str):
    """Return a ready adapter, or None for unknown or not yet integrated exercises."""
    entry = EXERCISES.get(key)
    if entry is None or not entry[2]:
        return None
    return entry[1]()


def exercise_catalog() -> list[dict[str, object]]:
    """Return public metadata and adapter capabilities without exposing adapter classes."""
    return [
        {
            "key": key,
            "name": name,
            "description": f"{name} form analysis.",
            "analysis_available": enabled,
            "option_choices": {
                option: list(choices)
                for option, choices in adapter.option_choices.items()
            },
        }
        for key, (name, adapter, enabled) in EXERCISES.items()
    ]
