"""Purpose: run the one-side Abs Side Bend coach headless; scoring stays in legacy.py."""
from pathlib import Path
from typing import Any

from app.cv.base import BaseAdapter


class AbsSideBendAdapter(BaseAdapter):
    exercise_key = "abs_side_bend"

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        from app.cv.exercises.abs_side_bend import legacy
        from app.cv.runner import headless

        captured: dict[str, Any] = {}
        original = legacy.make_summary_page

        # main() keeps its results local; the summary screen is where they are handed out.
        def capture(page, reps, average, below, reason=None):
            captured.update(reps=reps, details={"no_reps_reason": reason, "reps_below_threshold": below})
            return original(page, reps, average, below, reason)

        legacy.make_summary_page = capture
        answers = {
            "Input source": "video",
            "Video file path": str(video_path),
            "Working side": options.get("working_side", "auto"),  # left, right or auto
        }
        with headless(answers):
            legacy.main()
        return captured
