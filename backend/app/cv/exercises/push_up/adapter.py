"""Purpose: reserve the Push-up adapter until its implementation is uploaded; scoring remains exercise-specific."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class PushUpAdapter:
    exercise_key = "push_up"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Push-up implementation has not been added yet.")
