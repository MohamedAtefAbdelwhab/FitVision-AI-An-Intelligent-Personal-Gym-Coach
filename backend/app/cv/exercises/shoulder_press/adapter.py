"""Purpose: call shoulder_press/coach.py headless; scoring stays in coach.py and pose.py."""
import sys
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter


class ShoulderPressAdapter(BaseAdapter):
    exercise_key = "shoulder_press"
    option_choices = {"view": ("front", "diagonal", "side"), "arm": ("auto", "left", "right")}

    def validate_options(self, options):
        clean = super().validate_options(options)
        if clean["view"] == "side" and clean["arm"] == "auto":
            raise ValueError("The side view needs arm 'left' or 'right'.")
        return clean

    def rep_mistakes(self, rep):
        return [(c["name"], c["cue"]) for c in rep["checks"] if not c["passed"]]

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        sys.path.insert(0, str(Path(__file__).resolve().parent))  # coach.py does "from pose import"
        from coach import FormCoach

        from app.cv import runner

        coach = FormCoach(view=options["view"], arm=options["arm"], show_window=runner.live)
        if runner.live:
            with runner.headless({}):
                report = coach.run("0")
        else:
            report = coach.run(str(video_path))
        for rep in report["reps"]:
            rep["comments"] = [c["cue"] for c in rep["checks"] if not c["passed"]]
        keys = ("arm", "verdict", "set_drift", "below_threshold", "note")
        return {"reps": report["reps"], "details": {k: report[k] for k in keys}}
