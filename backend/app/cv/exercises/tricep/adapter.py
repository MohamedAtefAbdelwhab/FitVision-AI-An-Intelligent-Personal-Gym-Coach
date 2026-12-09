"""Purpose: reserved adapter for Tricep; keep disabled until its implementation arrives."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class TricepAdapter:
    exercise_key = "tricep"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Tricep implementation has not been added yet.")
