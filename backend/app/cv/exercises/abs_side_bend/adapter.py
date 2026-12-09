"""Purpose: adapt the original Abs Side Bend script to the backend CV contract; scoring stays exercise-specific."""
from pathlib import Path
from typing import Any
from app.cv.contracts import ExerciseResult

class AbsSideBendAdapter:
    exercise_key = "abs_side_bend"
    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        raise NotImplementedError("Copy and wrap the reviewed legacy script before enabling this adapter.")
