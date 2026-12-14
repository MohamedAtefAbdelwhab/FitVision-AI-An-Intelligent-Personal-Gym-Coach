"""Purpose: adapt the shoulder-press legacy coach to the shared CV contract."""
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
        from app.cv.exercises.shoulder_press.legacy import FormCoach

        from app.cv import runner

        # ``live`` selects webcam timing/input; ``show`` independently enables
        # streaming of annotated webcam or uploaded-video frames.
        coach = FormCoach(view=options["view"], arm=options["arm"], show_window=runner.show is not None)
        _, source_value = runner.input_source(video_path, live_mode=runner.live)
        with runner.headless({}):
            if runner.live:
                report = coach.run(source_value, live=True)
            else:
                report = coach.run(source_value)
        for rep in report["reps"]:
            rep["comments"] = [c["cue"] for c in rep["checks"] if not c["passed"]]
        keys = ("arm", "verdict", "set_drift", "below_threshold", "note")
        return {"reps": report["reps"], "details": {k: report[k] for k in keys}}

