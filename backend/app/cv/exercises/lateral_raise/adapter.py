"""Purpose: run the original Lateral Raise coach headless; scoring stays in legacy.py."""
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter

NO_ISSUE = "No major issue was detected by the available pose rules."


class LateralRaiseAdapter(BaseAdapter):
    exercise_key = "lateral_raise"
    option_choices = {
        "view": ("front", "diagonal", "side"),
        "style": ("two-arm", "single-arm"),
        "arm": ("auto", "left", "right"),
    }

    def rep_mistakes(self, rep):
        return super().rep_mistakes({"comments": [c for c in rep["comments"] if c != NO_ISSUE]})

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        from app.cv.exercises.lateral_raise import legacy
        from app.cv.runner import headless

        captured: dict[str, Any] = {}
        original = legacy.print_session_summary

        def capture(reps, incomplete):
            captured.update(reps=reps, details={"incomplete_attempts": incomplete})
            return original(reps, incomplete)

        legacy.print_session_summary = capture
        with headless({"Input source": "video", "Video file path": str(video_path),
                       "Camera view": options["view"], "Raise style": options["style"],
                       "Arm to score": options["arm"]}):
            legacy.main()
        return captured
