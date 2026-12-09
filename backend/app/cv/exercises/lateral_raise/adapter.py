"""Purpose: adapt the original Lateral Raise script while preserving its own evaluation logic."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class LateralRaiseAdapter:
    exercise_key = "lateral_raise"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Copy and wrap the reviewed legacy script before enabling analysis.")
