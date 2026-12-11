"""Purpose: run the original Biceps Curl coach headless; scoring stays in legacy.py."""
import runpy
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter


class BicepsCurlAdapter(BaseAdapter):
    exercise_key = "biceps_curl"
    option_choices = {
        "view": ("side", "diagonal", "front"),
        "style": ("two-arm", "single-arm"),
        "arm": ("auto", "left", "right"),
    }

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        from app.cv.runner import headless

        # legacy.py does all its work at module level, so it is executed, not imported.
        with headless({"Input source": "video", "Video file path": str(video_path),
                       "Camera view": options["view"], "Curl style": options["style"],
                       "Arm to score": options["arm"]}):
            script = runpy.run_path(str(Path(__file__).with_name("legacy.py")), run_name="__main__")
        return {"reps": script["rep_results"],
                "details": {"rejected_attempts": script["rejected_reps"]}}
