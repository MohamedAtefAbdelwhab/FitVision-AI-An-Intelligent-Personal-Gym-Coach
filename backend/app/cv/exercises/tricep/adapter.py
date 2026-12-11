"""Purpose: run the original Tricep coach headless; scoring stays in legacy.py."""
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter


class TricepAdapter(BaseAdapter):
    exercise_key = "tricep"
    # defaults match the values written at the top of legacy.py
    option_choices = {"view": ("side", "diagonal", "front"), "arm": ("right", "left", "auto")}

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        from app.cv.exercises.tricep import legacy
        from app.cv import runner

        # legacy.py reads its setup from module constants instead of asking.
        legacy.SOURCE_KIND = "webcam" if runner.live else "video"
        legacy.VIDEO_PATH = str(video_path)
        legacy.CAMERA_VIEW = options["view"]
        legacy.WORKING_SIDE = options["arm"]

        captured: dict[str, Any] = {}
        original = legacy.make_summary_page

        def capture(page, reps, average, below):
            captured.update(reps=reps, details={"reps_below_threshold": below})
            return original(page, reps, average, below)

        legacy.make_summary_page = capture
        with runner.headless({}):
            legacy.run()
        return captured
