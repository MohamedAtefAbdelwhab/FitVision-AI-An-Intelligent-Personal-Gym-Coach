"""Purpose: adapt shoulder_press/coach.py as a headless file-based operation; keep its scoring rules."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class ShoulderPressAdapter:
    exercise_key = "shoulder_press"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Import coach.py and map its native report after reviewed integration.")
