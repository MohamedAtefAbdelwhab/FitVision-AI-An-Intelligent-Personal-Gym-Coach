"""Purpose: call bent_over_row.py with the uploaded file and preserve its native scoring output."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class BentOverRowAdapter:
    exercise_key = "bent_over_row"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Remove local path/prompt behavior in a narrow integration seam, then map the native report.")
