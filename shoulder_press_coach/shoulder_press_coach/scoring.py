import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from . import config
from .geometry import median, spread
from .rules import default_rules


@dataclass
class RepMetrics:
    bottom_elbow: float
    top_elbow: float
    elbow_range: float
    elbow_below_shoulder: float
    elbow_spread: float
    arm_from_torso: float
    wrist_above_shoulder_top: float
    wrist_over_elbow_top: float
    wrist_drift_range: float
    path_bow: float
    back_arch_change: float
    head_forward_change: float
    bounce_ratio: float
    duration: float
    peak_elbow_speed: float
    trunk_lean: float
    trunk_sway: float
    left_range: float
    right_range: float
    left_right_gap: float
    bottom_angles: List[float] = field(default_factory=list)
    confidence: float = float("nan")
    frame_count: int = 0


@dataclass
class RepResult:
    rep: int
    score: float
    checks: List[dict]
    rule_scores: dict
    metrics: dict
    capped: bool = False
    review_flags: List[str] = field(default_factory=list)

    @property
    def verdict(self):
        return "good" if self.score >= config.ALERT_THRESHOLD else "needs work"

    @property
    def failed(self) -> List[str]:
        return [check["sentence"] for check in self.checks if not check["passed"]]

    @property
    def passed(self) -> List[str]:
        return [check["sentence"] for check in self.checks if check["passed"]]

    @property
    def comments(self) -> List[str]:
        return self.failed[:3]


def build_metrics(samples, earlier_bottoms: Sequence[float] = ()) -> Optional[RepMetrics]:
    usable = [s for s in samples if np.isfinite(s.elbow_angle) and s.confidence >= config.MIN_CONFIDENCE]
    if len(usable) < 6:
        return None

    angles = np.array([s.elbow_angle for s in usable], dtype=float)
    times = np.array([s.time_s for s in usable], dtype=float)
    bottom = float(np.percentile(angles, 5))
    top = float(np.percentile(angles, 95))

    near_bottom = [s for s in usable if s.elbow_angle <= bottom + 8.0]
    near_top = [s for s in usable if s.elbow_angle >= top - 8.0]

    peak_speed = float("nan")
    if len(angles) > 2:
        steps = times[2:] - times[:-2]
        moves = np.abs(angles[2:] - angles[:-2])
        valid = steps > 1e-6
        if np.any(valid):
            peak_speed = float(np.max(moves[valid] / steps[valid]))

    path_bow = float("nan")
    if len(usable) >= 6:
        points = np.array([[s.wrist_drift, s.wrist_above_shoulder] for s in usable])
        low_index = int(np.argmin(angles))
        high_index = int(np.argmax(angles))
        if low_index != high_index:
            start = points[low_index]
            chord = points[high_index] - start
            length = float(np.linalg.norm(chord))
            if length > 1e-6:
                normal = np.array([-chord[1], chord[0]]) / length
                window = points[min(low_index, high_index):max(low_index, high_index) + 1]
                path_bow = float(np.max(np.abs((window - start) @ normal)))

    bounce_ratio = float("nan")
    if len(angles) > 2:
        steps = np.diff(times)
        speeds = np.abs(np.diff(angles)) / np.maximum(steps, 1e-6)
        bottom_time = times[int(np.argmin(angles))]
        near_turn = np.abs(times[:-1] - bottom_time) <= 0.25
        if np.any(near_turn) and np.max(speeds) > 1e-6:
            bounce_ratio = float(np.max(speeds[near_turn]) / np.max(speeds))

    def arm_range(side):
        values = [
            getattr(s, f"{side}_elbow")
            for s in usable
            if np.isfinite(getattr(s, f"{side}_elbow"))
            and getattr(s, f"{side}_arm_conf") >= config.ARM_CONFIDENCE_FOR_SYMMETRY
        ]
        if len(values) < 5:
            return float("nan")
        return float(np.percentile(values, 95) - np.percentile(values, 5))

    left_range = arm_range("left")
    right_range = arm_range("right")
    gap = float("nan")
    if np.isfinite(left_range) and np.isfinite(right_range):
        gap = abs(left_range - right_range) / max(left_range, right_range, 1.0)

    return RepMetrics(
        bottom_elbow=bottom,
        top_elbow=top,
        elbow_range=top - bottom,
        elbow_below_shoulder=median([s.elbow_below_shoulder for s in near_bottom]),
        elbow_spread=median([s.elbow_spread for s in near_bottom]),
        arm_from_torso=median([s.arm_from_torso for s in near_bottom]),
        wrist_above_shoulder_top=median([s.wrist_above_shoulder for s in near_top]),
        wrist_over_elbow_top=median([s.wrist_over_elbow for s in near_top]),
        wrist_drift_range=spread([s.wrist_drift for s in usable]),
        path_bow=path_bow,
        back_arch_change=median([s.back_arch for s in near_top]) - median([s.back_arch for s in near_bottom]),
        head_forward_change=median([s.head_forward for s in near_top]) - median([s.head_forward for s in near_bottom]),
        bounce_ratio=bounce_ratio,
        duration=float(times[-1] - times[0]),
        peak_elbow_speed=peak_speed,
        trunk_lean=float(np.mean([s.trunk_lean for s in usable if np.isfinite(s.trunk_lean)])),
        trunk_sway=spread([s.trunk_lean for s in usable]),
        left_range=left_range,
        right_range=right_range,
        left_right_gap=gap,
        bottom_angles=list(earlier_bottoms) + [bottom],
        confidence=float(np.mean([s.confidence for s in usable])),
        frame_count=len(usable),
    )


class RepScorer:
    """Runs every rule the current view can measure and blends them into one score."""

    def __init__(self, rules=None, alert_threshold: float = config.ALERT_THRESHOLD):
        self.rules = rules if rules is not None else default_rules()
        self.alert_threshold = alert_threshold

    def score(self, samples, view: str, earlier_bottoms: Sequence[float] = ()) -> Optional[RepResult]:
        metrics = build_metrics(samples, earlier_bottoms)
        if metrics is None:
            return None

        applied = []
        for rule in self.rules:
            if rule.applies(metrics, view):
                applied.append((rule, rule.as_score(metrics)))
        if not applied:
            return None

        total_weight = sum(rule.weight for rule, _ in applied)
        blended = math.exp(
            sum(rule.weight * math.log(max(score, config.MIN_RULE_SCORE)) for rule, score in applied)
            / total_weight
        )
        value = 100.0 * blended

        shallow = metrics.elbow_range < config.SHALLOW_RANGE_DEG
        if shallow:
            value = min(value, config.SHALLOW_SCORE_CAP)

        checks = []
        for rule, score in applied:
            passed = score >= config.PASS_MARK
            sentence = rule.pass_text(metrics) if passed else rule.fail_text(metrics)
            checks.append(
                {
                    "name": rule.name,
                    "phase": rule.phase,
                    "passed": passed,
                    "sentence": sentence,
                    "cue": rule.cue,
                    "score": round(100.0 * score, 1),
                    "weight": rule.weight,
                }
            )
        checks.sort(key=lambda check: (check["passed"], -check["weight"] * (100.0 - check["score"])))

        return RepResult(
            rep=0,
            score=float(value),
            checks=checks,
            rule_scores={rule.name: round(100.0 * score, 1) for rule, score in applied},
            metrics=summarise(metrics),
            capped=bool(shallow),
            review_flags=(
                [
                    f"Observed elbow travel was {metrics.elbow_range:.0f} degrees, below the 55-degree video-review prompt; check the rep boundaries and depth. This is not a form fault."
                ]
                if metrics.elbow_range < config.SHORT_RANGE_REVIEW_DEG
                else []
            ),
        )


@dataclass
class SetDrift:
    """How the set changed from the first reps to the last, not a per rep rule."""

    rep_count: int
    duration_change: float = float("nan")
    range_change: float = float("nan")
    score_change: float = float("nan")
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        def rounded(value, digits=3):
            return round(value, digits) if np.isfinite(value) else None

        return {
            "rep_count": self.rep_count,
            "duration_change": rounded(self.duration_change),
            "range_change": rounded(self.range_change),
            "score_change": rounded(self.score_change, 1),
            "notes": self.notes,
        }


def analyse_set(reps: Sequence[RepResult]) -> SetDrift:
    drift = SetDrift(rep_count=len(reps))
    if len(reps) < 4:
        drift.notes = ["Not enough reps to look at drift across the set."]
        return drift

    third = max(1, len(reps) // 3)
    first, last = reps[:third], reps[-third:]

    def mean(values):
        clean = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(clean)) if clean else float("nan")

    def change(start, end):
        if not (np.isfinite(start) and np.isfinite(end)) or abs(start) < 1e-6:
            return float("nan")
        return (end - start) / start

    drift.duration_change = change(
        mean([r.metrics["duration_s"] for r in first]), mean([r.metrics["duration_s"] for r in last])
    )
    drift.range_change = change(
        mean([r.metrics["elbow_range_deg"] for r in first]), mean([r.metrics["elbow_range_deg"] for r in last])
    )
    drift.score_change = mean([r.score for r in last]) - mean([r.score for r in first])

    notes = []
    if np.isfinite(drift.duration_change) and drift.duration_change > 0.15:
        notes.append(f"Reps got {abs(drift.duration_change) * 100:.0f}% slower from the start of the set to the end.")
    if np.isfinite(drift.duration_change) and drift.duration_change < -0.15:
        notes.append(f"Reps got {abs(drift.duration_change) * 100:.0f}% faster from the start of the set to the end.")
    if np.isfinite(drift.range_change) and drift.range_change < -0.15:
        notes.append(f"Range shrank by {abs(drift.range_change) * 100:.0f}% by the end of the set.")
    if np.isfinite(drift.score_change) and drift.score_change < -8.0:
        notes.append(f"Score fell {abs(drift.score_change):.0f} points from the first reps to the last.")
    if not notes:
        notes.append("The set held steady from start to end.")
    drift.notes = notes
    return drift


def summarise(metrics: RepMetrics) -> dict:
    def rounded(value, digits=1):
        return round(value, digits) if np.isfinite(value) else None

    return {
        "bottom_elbow_deg": rounded(metrics.bottom_elbow),
        "top_elbow_deg": rounded(metrics.top_elbow),
        "elbow_range_deg": rounded(metrics.elbow_range),
        "elbow_below_shoulder": rounded(metrics.elbow_below_shoulder, 3),
        "elbow_spread": rounded(metrics.elbow_spread, 3),
        "arm_from_torso_deg": rounded(metrics.arm_from_torso),
        "wrist_above_shoulder_top": rounded(metrics.wrist_above_shoulder_top, 3),
        "wrist_over_elbow_top": rounded(metrics.wrist_over_elbow_top, 3),
        "wrist_drift_range": rounded(metrics.wrist_drift_range, 3),
        "wrist_path_bow": rounded(metrics.path_bow, 3),
        "back_arch_change": rounded(metrics.back_arch_change, 3),
        "head_forward_change": rounded(metrics.head_forward_change, 3),
        "bounce_ratio": rounded(metrics.bounce_ratio, 2),
        "duration_s": rounded(metrics.duration, 2),
        "peak_elbow_speed_deg_s": rounded(metrics.peak_elbow_speed, 0),
        "trunk_lean_deg": rounded(metrics.trunk_lean),
        "trunk_sway_deg": rounded(metrics.trunk_sway),
        "left_range_deg": rounded(metrics.left_range),
        "right_range_deg": rounded(metrics.right_range),
        "left_right_gap": rounded(metrics.left_right_gap, 3),
        "confidence": rounded(metrics.confidence, 2),
    }
