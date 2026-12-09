"""Purpose: adapt the original Biceps Curl script without changing its scoring system."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class BicepsCurlAdapter:
    exercise_key = "biceps_curl"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Copy and wrap the reviewed legacy script before enabling analysis.")
