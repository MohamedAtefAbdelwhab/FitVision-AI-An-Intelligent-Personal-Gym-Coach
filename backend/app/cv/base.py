"""Purpose: shared adapter behaviour. Legacy scripts run in a child process (see runner.py)."""
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from app.cv.contracts import AnalysisError, ExerciseResult, MistakeResult, RepResult

BACKEND_DIR = Path(__file__).resolve().parents[2]
TIMEOUT_SECONDS = 600


def json_safe(value: Any) -> Any:
    """Convert NumPy values to plain Python and NaN/inf to None (JSON columns reject them)."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def mistake_code(message: str) -> str:
    """Stable code for a cue; measured numbers are removed so equal mistakes group together."""
    return re.sub(r"[^a-z]+", "_", message.lower()).strip("_")[:80]


class BaseAdapter:
    exercise_key: str
    implemented = True
    # option name -> allowed values; the first value is the default
    option_choices: dict[str, tuple[str, ...]] = {}

    def validate_options(self, options: dict[str, Any] | None) -> dict[str, str]:
        options = options or {}
        unknown = set(options) - set(self.option_choices)
        if unknown:
            raise ValueError(f"Unknown options: {', '.join(sorted(unknown))}")
        clean = {}
        for name, choices in self.option_choices.items():
            value = options.get(name, choices[0])
            if value not in choices:
                raise ValueError(f"{name} must be one of: {', '.join(choices)}")
            clean[name] = value
        return clean

    def analyze(self, video_path: Path, options: dict[str, Any] | None = None) -> ExerciseResult:
        clean = self.validate_options(options)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "result.json"
            command = [sys.executable, "-m", "app.cv.runner", self.exercise_key,
                       str(Path(video_path).resolve()), json.dumps(clean), str(out)]
            try:
                done = subprocess.run(command, cwd=BACKEND_DIR, timeout=TIMEOUT_SECONDS,
                                      stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, text=True, errors="replace")
            except subprocess.TimeoutExpired as exc:
                raise AnalysisError("analysis_timeout") from exc
            if not out.exists():
                raise AnalysisError("analysis_failed", done.stderr[-2000:])
            payload = json.loads(out.read_text(encoding="utf-8"))
        if "error_code" in payload:
            raise AnalysisError(payload["error_code"], payload.get("message", ""))
        return self.to_result(payload, clean)

    def run_native(self, video_path: Path, options: dict[str, str]) -> dict[str, Any]:
        """Runs inside the child process. Return {"reps": [...], "details": {...}}."""
        raise NotImplementedError

    def rep_mistakes(self, rep: dict[str, Any]) -> list[tuple[str, str]]:
        return [(mistake_code(text), text) for text in rep.get("comments", [])]

    def to_result(self, native: dict[str, Any], options: dict[str, str]) -> ExerciseResult:
        reps, counts, messages = [], Counter(), {}
        for raw in native["reps"]:
            for code, message in self.rep_mistakes(raw):
                counts[code] += 1
                messages.setdefault(code, message)
            reps.append(RepResult(
                rep=raw["rep"], score=raw.get("score"), comments=raw.get("comments", []),
                rule_scores=raw.get("rule_scores", {}),
                details={k: v for k, v in raw.items()
                         if k not in {"rep", "score", "comments", "rule_scores"}},
            ))
        scores = [r.score for r in reps if r.score is not None]
        return ExerciseResult(
            exercise_key=self.exercise_key,
            total_reps=len(reps),
            # every legacy script uses the plain mean of rep scores as its video score
            # clamp: float rounding can give 100.00000000000001
            overall_score=min(100.0, sum(scores) / len(scores)) if scores else None,
            repetitions=reps,
            mistakes=[MistakeResult(code=c, message=messages[c], occurrences=n)
                      for c, n in counts.most_common()],
            exercise_details={**native.get("details", {}), "options": options},
        )
