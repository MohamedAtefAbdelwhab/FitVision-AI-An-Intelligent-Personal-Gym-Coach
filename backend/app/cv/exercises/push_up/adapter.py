"""Purpose: run the original Push-up coach headless; scoring stays in legacy.py."""
import os
import runpy
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter
from app.cv.notebook import stub_notebook_libraries


class PushUpAdapter(BaseAdapter):
    exercise_key = "push_up"
    option_choices = {"arm": ("auto", "left", "right")}  # the script supports side view only

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        from app.cv.runner import headless, video_answers

        folder = Path(__file__).resolve().parent
        os.chdir(folder)  # legcy.py keeps its model file in the working directory
        stub_notebook_libraries()
        answers = video_answers(video_path, options, {"Arm to score": "arm"})
        with headless(answers):
            script = runpy.run_path(str(folder / "legacy.py"), run_name="__main__")
        return {"reps": script["rep_results"], "details": {}}

