"""Purpose: run the original Bent-Over Row coach headless; scoring stays in legacy.py."""
import os
import runpy
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter
from app.cv.notebook import stub_notebook_libraries

class BentOverRowAdapter(BaseAdapter):
    exercise_key = "bent_over_row"
    option_choices = {
        "view": ("diagonal", "side", "front"),
        "style": ("two-arm", "single-arm"),
        "arm": ("auto", "left", "right"),
    }

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        from app.cv.runner import headless

        folder = Path(__file__).resolve().parent
        os.chdir(folder)  # legacy.py keeps its model file in the working directory
        stub_notebook_libraries()
        with headless({"Input source": "video", "Video file path": str(video_path),
                       "Camera view": options["view"], "Row style": options["style"],
                       "Arm to score": options["arm"]}):
            script = runpy.run_path(str(folder / "legacy.py"), run_name="__main__")
        return {"reps": script["rep_results"],
                "details": {"restart_drop_deg": script["RESTART_DROP"]}}
