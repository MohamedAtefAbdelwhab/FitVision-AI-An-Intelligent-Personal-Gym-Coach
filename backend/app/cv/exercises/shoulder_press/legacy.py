"""Pose model, the measurements for one frame, and the maths helpers the checks use."""

import os
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_FILENAME = "pose_landmarker_lite.task"
SMOOTH_WINDOW = 5
MIN_CONFIDENCE = 0.30


def angle_at(a, b, c):
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    scale = np.linalg.norm(u) * np.linalg.norm(v)
    if scale < 1e-8:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / scale, -1.0, 1.0))))


def clamp01(value):
    return float(min(max(value, 0.0), 1.0))


def ramp(value, low, high):
    """0 at low, 1 at high, straight line between. Works when high is smaller than low."""
    if value is None or not np.isfinite(value):
        return float("nan")
    if high == low:
        return 1.0 if value >= high else 0.0
    return clamp01((value - low) / (high - low))


def clean(values):
    arr = np.asarray(list(values), dtype=float)
    return arr[np.isfinite(arr)]


def percentile(values, q, default=float("nan")):
    arr = clean(values)
    if arr.size == 0:
        return default
    return float(np.percentile(arr, q))


def median(values, default=float("nan")):
    arr = clean(values)
    if arr.size == 0:
        return default
    return float(np.median(arr))


def spread(values):
    arr = clean(values)
    if arr.size == 0:
        return float("nan")
    return float(arr.max() - arr.min())


def std(values):
    arr = clean(values)
    if arr.size < 2:
        return float("nan")
    return float(arr.std())


SIDE_POINTS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24},
}

SMOOTHED_FIELDS = (
    "elbow_angle",
    "arm_from_torso",
    "wrist_above_shoulder",
    "elbow_below_shoulder",
    "elbow_spread",
    "wrist_over_elbow",
    "wrist_drift",
    "back_arch",
    "head_forward",
    "trunk_lean",
    "left_elbow",
    "right_elbow",
)


@dataclass
class FrameFeatures:
    frame: int
    time_s: float
    side: str
    elbow_angle: float
    arm_from_torso: float
    wrist_above_shoulder: float
    elbow_below_shoulder: float
    elbow_spread: float
    wrist_over_elbow: float
    wrist_drift: float
    back_arch: float
    head_forward: float
    trunk_lean: float
    left_elbow: float
    right_elbow: float
    left_arm_conf: float
    right_arm_conf: float
    confidence: float


def default_model_path() -> Path:
    return Path.home() / ".cache" / "shoulder_press_coach" / MODEL_FILENAME


def is_valid_task_file(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def ensure_model(path: Optional[str] = None) -> Path:
    """Return a working pose model file, downloading it once if needed."""
    model_path = Path(path) if path else default_model_path()
    if is_valid_task_file(model_path):
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    partial = model_path.with_suffix(".download")
    print(f"Downloading the MediaPipe pose model to {model_path}")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        if not is_valid_task_file(partial):
            raise RuntimeError(
                "The pose model download is incomplete. Check the internet connection and run again."
            )
        partial.replace(model_path)
    finally:
        if partial.exists():
            partial.unlink()
    return model_path


def visibility(landmarks, index):
    return float(np.clip(getattr(landmarks[index], "visibility", 1.0), 0.0, 1.0))


def arm_confidence(landmarks, side):
    ids = SIDE_POINTS[side]
    return min(visibility(landmarks, ids["shoulder"]), visibility(landmarks, ids["elbow"]), visibility(landmarks, ids["wrist"]))


def side_confidence(landmarks, side):
    ids = SIDE_POINTS[side]
    return float(np.mean([visibility(landmarks, ids[key]) for key in ("shoulder", "elbow", "wrist", "hip")]))


def _image_point(landmarks, index, width, height):
    point = landmarks[index]
    return np.array([point.x * width, point.y * height], dtype=float)


def extract_features(landmarks, world, side, frame_index, time_s, width, height) -> FrameFeatures:
    """Angles come from the 3D world landmarks when MediaPipe provides them, positions from the image."""
    if world is not None:
        def point(index):
            p = world[index]
            return np.array([p.x, p.y, p.z], dtype=float)
    else:
        def point(index):
            return _image_point(landmarks, index, width, height)

    ids = SIDE_POINTS[side]
    shoulder = point(ids["shoulder"])
    elbow = point(ids["elbow"])
    wrist = point(ids["wrist"])
    hip = point(ids["hip"])

    shoulder_mid = (point(11) + point(12)) / 2.0
    hip_mid = (point(23) + point(24)) / 2.0
    torso = shoulder_mid - hip_mid
    torso_length = float(np.linalg.norm(torso))
    if torso_length > 1e-8:
        up = torso / torso_length
    elif torso.shape[0] == 3:
        up = np.array([0.0, -1.0, 0.0])
    else:
        up = np.array([0.0, -1.0])

    upper_arm = elbow - shoulder
    arm_from_torso = float(
        np.degrees(
            np.arccos(np.clip(np.dot(upper_arm, up) / max(np.linalg.norm(upper_arm), 1e-8), -1.0, 1.0))
        )
    )

    image_shoulder = _image_point(landmarks, ids["shoulder"], width, height)
    image_elbow = _image_point(landmarks, ids["elbow"], width, height)
    image_wrist = _image_point(landmarks, ids["wrist"], width, height)
    image_nose = _image_point(landmarks, 0, width, height)
    image_shoulder_mid = (
        _image_point(landmarks, 11, width, height) + _image_point(landmarks, 12, width, height)
    ) / 2.0
    image_hip_mid = (
        _image_point(landmarks, 23, width, height) + _image_point(landmarks, 24, width, height)
    ) / 2.0
    torso_px = float(np.linalg.norm(image_shoulder_mid - image_hip_mid))
    if torso_px < 1e-5:
        torso_px = float(max(height, width)) * 0.25
    shoulder_width = float(
        np.linalg.norm(_image_point(landmarks, 11, width, height) - _image_point(landmarks, 12, width, height))
    )

    # Which way the body faces in the image. Only the side and diagonal views use it.
    facing = 1.0 if image_nose[0] >= image_shoulder_mid[0] else -1.0

    wrist_above_shoulder = float((image_shoulder[1] - image_wrist[1]) / torso_px)
    elbow_below_shoulder = float((image_elbow[1] - image_shoulder[1]) / torso_px)
    elbow_spread = float(abs(image_elbow[0] - image_shoulder_mid[0]) / max(shoulder_width, 1e-5))
    wrist_over_elbow = float(abs(image_wrist[0] - image_elbow[0]) / torso_px)
    wrist_drift = float((image_wrist[0] - image_shoulder_mid[0]) / torso_px)
    back_arch = float(-facing * (image_shoulder_mid[0] - image_hip_mid[0]) / torso_px)
    head_forward = float(facing * (image_nose[0] - image_shoulder_mid[0]) / torso_px)

    trunk = image_shoulder_mid - image_hip_mid
    trunk_lean = float(np.degrees(np.arctan2(abs(trunk[0]), abs(trunk[1]) if abs(trunk[1]) > 1e-5 else 1e-5)))

    confidence = min(
        visibility(landmarks, ids["shoulder"]),
        visibility(landmarks, ids["elbow"]),
        visibility(landmarks, ids["wrist"]),
        visibility(landmarks, ids["hip"]),
    )

    return FrameFeatures(
        frame=int(frame_index),
        time_s=float(time_s),
        side=side,
        elbow_angle=angle_at(shoulder, elbow, wrist),
        arm_from_torso=arm_from_torso,
        wrist_above_shoulder=wrist_above_shoulder,
        elbow_below_shoulder=elbow_below_shoulder,
        elbow_spread=elbow_spread,
        wrist_over_elbow=wrist_over_elbow,
        wrist_drift=wrist_drift,
        back_arch=back_arch,
        head_forward=head_forward,
        trunk_lean=trunk_lean,
        left_elbow=angle_at(point(11), point(13), point(15)),
        right_elbow=angle_at(point(12), point(14), point(16)),
        left_arm_conf=arm_confidence(landmarks, "left"),
        right_arm_conf=arm_confidence(landmarks, "right"),
        confidence=float(confidence),
    )


class PoseTracker:
    """Opens the pose model once, reads one frame at a time, and smooths the measurements.

    The smoothing is a rolling median so single jittery frames do not open or close a rep.
    """

    def __init__(self, model_path: Optional[str] = None, window: int = SMOOTH_WINDOW):
        self.model_path = ensure_model(model_path)
        self._landmarker = None
        self.history = {name: deque(maxlen=window) for name in SMOOTHED_FIELDS}

    def __enter__(self):
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        return self

    def __exit__(self, *exc_info):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def detect(self, frame, timestamp_ms: int):
        """Landmarks of the first person in the frame, in the image and in the world, or None."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None, None
        world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
        return result.pose_landmarks[0], world

    def read(self, landmarks, world, side, frame_index, time_s, width, height) -> Optional[FrameFeatures]:
        features = extract_features(landmarks, world, side, frame_index, time_s, width, height)
        if not (np.isfinite(features.elbow_angle) and features.confidence >= MIN_CONFIDENCE):
            return features

        changes = {}
        for name, bucket in self.history.items():
            value = getattr(features, name)
            if value is not None and np.isfinite(value):
                bucket.append(value)
            if bucket:
                changes[name] = float(np.median(bucket))
        return replace(features, **changes)

    def reset_smoothing(self):
        """Clear measurements from the previous arm before tracking a newly selected arm."""
        for bucket in self.history.values():
            bucket.clear()

"""The run loop, the checks and the drawing for the shoulder press coach."""

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np


VIEWS = ("front", "side", "diagonal")
ARMS = ("left", "right", "auto")

PASS_MARK = 0.6
ALERT_THRESHOLD = 60.0
MAX_FRAME_WIDTH = 960
AUTO_ARM_FRAMES = 30

# A rep needs this much elbow travel before it counts.
MIN_REP_RANGE_DEG = 35.0
MIN_REP_SECONDS = 0.40
RETURN_TOLERANCE_DEG = 12.0
RESTART_DROP_DEG = 12.0
MAX_PREP_SECONDS = 1.5

# A short pump is capped so it cannot look like a good rep.
SHALLOW_RANGE_DEG = 40.0
SHALLOW_SCORE_CAP = 55.0

# A check that scores zero still leaves a little room, so one fault does not zero the rep.
MIN_RULE_SCORE = 0.02

HONESTY_LINE = "Rule based pose score. No ground truth, no accuracy figure."
WINDOW_NAME = "Shoulder Press Form Coach"


# Cutting the elbow angle into reps.


def analyse_set(reps):
    """How the set changed from the first reps to the last."""
    if len(reps) < 4:
        return {"rep_count": len(reps), "notes": ["Not enough reps to look at drift across the set."]}

    third = max(1, len(reps) // 3)
    first, last = reps[:third], reps[-third:]

    def mean(values):
        clean = [v for v in values if v is not None and np.isfinite(v)]
        return float(np.mean(clean)) if clean else float("nan")

    def change(start, end):
        if not (np.isfinite(start) and np.isfinite(end)) or abs(start) < 1e-6:
            return float("nan")
        return (end - start) / start

    duration_change = change(mean([r["metrics"]["duration_s"] for r in first]),
                             mean([r["metrics"]["duration_s"] for r in last]))
    range_change = change(mean([r["metrics"]["elbow_range_deg"] for r in first]),
                          mean([r["metrics"]["elbow_range_deg"] for r in last]))
    score_change = mean([r["score"] for r in last]) - mean([r["score"] for r in first])

    notes = []
    if np.isfinite(duration_change) and duration_change > 0.15:
        notes.append(f"Reps got {abs(duration_change) * 100:.0f}% slower from the start of the set to the end.")
    if np.isfinite(duration_change) and duration_change < -0.15:
        notes.append(f"Reps got {abs(duration_change) * 100:.0f}% faster from the start of the set to the end.")
    if np.isfinite(range_change) and range_change < -0.15:
        notes.append(f"Range shrank by {abs(range_change) * 100:.0f}% by the end of the set.")
    if np.isfinite(score_change) and score_change < -8.0:
        notes.append(f"Score fell {abs(score_change):.0f} points from the first reps to the last.")
    if not notes:
        notes.append("The set held steady from start to end.")
    return {"rep_count": len(reps), "notes": notes}


def verdict(report):
    """One plain sentence for the set: which check failed most often, and the cue for it."""
    reps = report["reps"]
    if not reps:
        return "No complete reps were scored."
    counts = {}
    for rep in reps:
        for check in rep["checks"]:
            if not check["passed"]:
                counts[check["name"]] = counts.get(check["name"], 0) + 1
    if not counts:
        return f"All {len(reps)} reps passed every check."
    name, hits = max(counts.items(), key=lambda item: (item[1], item[0]))
    cue = next(check["cue"] for rep in reps for check in rep["checks"] if check["name"] == name)
    return f"{hits} of {len(reps)} reps failed the same check. {cue}"


def average_score(report):
    if not report["reps"]:
        return None
    return float(np.mean([rep["score"] for rep in report["reps"]]))


def below_threshold(report, alert_threshold):
    return sum(1 for rep in report["reps"] if rep["score"] < alert_threshold)


def summary_panel(reps, average, below, page, alert_threshold=ALERT_THRESHOLD, per_page=4, drift_note=None,
                  verdict=None):
    panel = np.zeros((780, 1000, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (1000, 180), (18, 18, 18), -1)
    centred_text(panel, "SHOULDER PRESS | VIDEO REVIEW", 36, 0.72, WHITE, 2)
    if average is None:
        centred_text(panel, "No complete reps were scored.", 106, 0.6, AMBER, 2)
    else:
        line_y = 78
        for line in _wrap(verdict or "", 62):
            centred_text(panel, line, line_y, 0.42, WHITE, 1)
            line_y += 20
        centred_text(panel, f"{len(reps)} reps, {below} with a failed check, score summary {average:.0f}/100",
                     line_y + 8, 0.42, (205, 205, 205), 1)
        line_y += 32
        if drift_note:
            for line in _wrap(drift_note, 78):
                centred_text(panel, line, line_y, 0.38, (200, 200, 200), 1)
                line_y += 18

    y = 205
    for rep in reps[page * per_page:(page + 1) * per_page]:
        if y > 660:
            break
        colour = GREEN if rep["score"] >= alert_threshold else AMBER
        centred_text(panel, f"REP {rep['rep']}", y, 0.56, WHITE, 2)
        y += 24
        lines = rep["failed"][:2] if rep["failed"] else ["Nothing to fix. Every check passed."]
        for sentence in lines:
            for line in _wrap(sentence, 98):
                left_text(panel, line, 90, y, 0.36, RED if rep["failed"] else GREEN, 1)
                y += 17
        for sentence in rep["passed"][:1]:
            for line in _wrap(sentence, 98):
                left_text(panel, line, 90, y, 0.36, (205, 205, 205), 1)
                y += 17
        centred_text(panel, f"Score {rep['score']:.0f}/100", y + 12, 0.5, colour, 2)
        y += 46

    total_pages = max(1, (len(reps) + per_page - 1) // per_page)
    cv2.putText(panel, HONESTY_LINE, (30, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (195, 195, 195), 1)
    cv2.putText(panel, f"Page {page + 1}/{total_pages}  |  n: next  p: previous  q: close", (30, 752),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 200, 200), 1)
    return panel


def _wrap(text, width):
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


@dataclass
class RepSegmenter:
    """Turns the elbow angle stream into reps.

    The arm rests at the bottom with the elbow bent, presses up to a straighter
    elbow, then comes back down. One rep is bottom to bottom.
    """

    phase: str = "bottom"
    samples: List = field(default_factory=list)
    bottom_angle: Optional[float] = None
    top_angle: Optional[float] = None
    low_since_top: Optional[float] = None
    low_index: Optional[int] = None

    def reset(self):
        self.phase = "bottom"
        self.samples = []
        self.bottom_angle = None
        self.top_angle = None
        self.low_since_top = None
        self.low_index = None

    def step(self, features) -> Optional[list]:
        if not is_usable_rep_frame(features):
            return None
        angle = features.elbow_angle

        self.samples.append(features)

        if self.phase == "bottom":
            cutoff = features.time_s - MAX_PREP_SECONDS
            while len(self.samples) > 1 and self.samples[0].time_s < cutoff:
                self.samples.pop(0)
            self.bottom_angle = min(sample.elbow_angle for sample in self.samples)
            if angle - self.bottom_angle >= MIN_REP_RANGE_DEG:
                self.phase = "top"
                self.top_angle = angle
                self.low_since_top = angle
                self.low_index = len(self.samples) - 1
            return None

        if angle > self.top_angle:
            self.top_angle = angle
            self.low_since_top = angle
            self.low_index = len(self.samples) - 1
        elif angle < self.low_since_top:
            self.low_since_top = angle
            self.low_index = len(self.samples) - 1

        back_at_bottom = angle <= self.bottom_angle + RETURN_TOLERANCE_DEG
        pressed_again = (
            self.top_angle - self.low_since_top >= MIN_REP_RANGE_DEG
            and angle - self.low_since_top >= RESTART_DROP_DEG
        )
        if not (back_at_bottom or pressed_again):
            return None

        if back_at_bottom:
            rep, carry = self.samples, [features]
        else:
            split = self.low_index
            rep, carry = self.samples[: split + 1], self.samples[split:]

        duration = rep[-1].time_s - rep[0].time_s
        angles = [sample.elbow_angle for sample in rep]
        own_travel = max(angles) - min(angles)
        if duration >= MIN_REP_SECONDS and own_travel >= MIN_REP_RANGE_DEG:
            self.reset()
            self.samples = list(carry)
            self.bottom_angle = min(sample.elbow_angle for sample in carry)
            return rep

        # The arm only wobbled near the bottom. Keep the samples and wait for the real press.
        self.phase = "bottom"
        self.top_angle = None
        self.low_since_top = None
        self.low_index = None
        self.samples = list(rep) if back_at_bottom else list(carry)
        self.bottom_angle = min(sample.elbow_angle for sample in self.samples)
        return None


def unfinished_rep(segmenter):
    """The last press in a video if it never came back down to the bottom."""
    if segmenter.phase != "top" or not segmenter.samples:
        return None
    travel = segmenter.top_angle - segmenter.bottom_angle
    duration = segmenter.samples[-1].time_s - segmenter.samples[0].time_s
    if travel >= MIN_REP_RANGE_DEG and duration >= MIN_REP_SECONDS:
        return list(segmenter.samples)
    return None


def is_usable_rep_frame(features) -> bool:
    """Only finite, sufficiently visible elbow measurements may affect rep state."""
    return (
        features is not None
        and features.elbow_angle is not None
        and np.isfinite(features.elbow_angle)
        and features.confidence >= MIN_CONFIDENCE
    )


def frame_timestamp_ms(frame_index, fps, *, live, started_at, now, last_timestamp_ms=-1):
    """Use monotonic wall time for live capture and media time for video files."""
    if live:
        timestamp = int(round(max(0.0, now - started_at) * 1000.0))
    else:
        timestamp = int(frame_index * 1000.0 / fps)
    return max(timestamp, last_timestamp_ms + 1)


# What we measure from a rep, and the checks we run on it.

ALL_VIEWS = ("front", "side", "diagonal")
FRONT_VIEWS = ("front", "diagonal")
SIDE_VIEWS = ("side", "diagonal")


def build_metrics(samples, earlier_bottoms=()):
    usable = [s for s in samples if np.isfinite(s.elbow_angle) and s.confidence >= MIN_CONFIDENCE]
    if len(usable) < 6:
        return None

    angles = np.array([s.elbow_angle for s in usable], dtype=float)
    times = np.array([s.time_s for s in usable], dtype=float)
    bottom = float(np.percentile(angles, 5))
    top = float(np.percentile(angles, 95))

    near_bottom = [s for s in usable if s.elbow_angle <= bottom + 8.0]
    near_top = [s for s in usable if s.elbow_angle >= top - 8.0]

    return {
        "bottom_elbow": bottom,
        "top_elbow": top,
        "elbow_range": top - bottom,
        "elbow_below_shoulder": median([s.elbow_below_shoulder for s in near_bottom]),
        "elbow_spread": median([s.elbow_spread for s in near_bottom]),
        "arm_from_torso": median([s.arm_from_torso for s in near_bottom]),
        "wrist_above_shoulder_top": median([s.wrist_above_shoulder for s in near_top]),
        "wrist_over_elbow_top": median([s.wrist_over_elbow for s in near_top]),
        "wrist_drift_range": spread([s.wrist_drift for s in usable]),
        "back_arch_change": median([s.back_arch for s in near_top]) - median([s.back_arch for s in near_bottom]),
        "head_forward_change": median([s.head_forward for s in near_top]) - median([s.head_forward for s in near_bottom]),
        "duration": float(times[-1] - times[0]),
        "trunk_lean": float(np.mean([s.trunk_lean for s in usable if np.isfinite(s.trunk_lean)])),
        "trunk_sway": spread([s.trunk_lean for s in usable]),
        "bottom_angles": list(earlier_bottoms) + [bottom],
        "confidence": float(np.mean([s.confidence for s in usable])),
    }


def bottom_elbow_angle(metrics):
    score = ramp(metrics["bottom_elbow"], 55.0, 80.0)
    if score >= PASS_MARK:
        return score, f"At the bottom, the elbow stopped at {metrics['bottom_elbow']:.0f} degrees instead of folding under."
    return score, f"At the bottom, the elbow folded to {metrics['bottom_elbow']:.0f} degrees, tighter than it should be."


def elbow_depth(metrics):
    score = ramp(metrics["elbow_below_shoulder"], 0.45, 0.15)
    if score >= PASS_MARK:
        return score, (
            f"At the bottom, the elbow stayed {metrics['elbow_below_shoulder']:.2f} of a torso below the shoulder line, high enough."
        )
    return score, f"At the bottom, the elbow sat {metrics['elbow_below_shoulder']:.2f} of a torso below the shoulder, too low."


def elbow_flare(metrics):
    score = ramp(metrics["elbow_spread"], 1.9, 1.3)
    if score >= PASS_MARK:
        return score, f"At the bottom, the elbow sat {metrics['elbow_spread']:.2f} shoulder widths out from the midline, within range."
    return score, f"At the bottom, the elbow sat {metrics['elbow_spread']:.2f} shoulder widths out from the midline, too wide."


def top_lockout(metrics):
    score = ramp(metrics["top_elbow"], 130.0, 160.0)
    if score >= PASS_MARK:
        return score, f"At the top, the elbow reached {metrics['top_elbow']:.0f} degrees, a straight finish."
    return score, f"At the top, the elbow stopped at {metrics['top_elbow']:.0f} degrees, not straight enough."


def wrist_height(metrics):
    score = ramp(metrics["wrist_above_shoulder_top"], 0.05, 0.35)
    if score >= PASS_MARK:
        return score, f"At the top, the wrist finished {metrics['wrist_above_shoulder_top']:.2f} of a torso above the shoulder."
    return score, (
        f"At the top, the wrist only got {metrics['wrist_above_shoulder_top']:.2f} of a torso above the shoulder, not high enough."
    )


def wrist_stack(metrics):
    score = ramp(metrics["wrist_over_elbow_top"], 0.30, 0.10)
    if score >= PASS_MARK:
        return score, (
            f"At the top, the wrist stacked over the elbow, {metrics['wrist_over_elbow_top']:.2f} of a torso off the line."
        )
    return score, f"At the top, the wrist sat {metrics['wrist_over_elbow_top']:.2f} of a torso off the elbow line, not stacked."


def back_arch(metrics):
    score = ramp(metrics["back_arch_change"], 0.20, 0.04)
    if score >= PASS_MARK:
        return score, f"At the top, the lower back held, {metrics['back_arch_change']:.2f} of a torso of extra extension."
    return score, (
        f"At the top, the lower back arched {metrics['back_arch_change']:.2f} of a torso further back than at the bottom."
    )


def head_forward(metrics):
    score = ramp(metrics["head_forward_change"], 0.20, 0.05)
    if score >= PASS_MARK:
        return score, f"At the top, the head stayed put, {metrics['head_forward_change']:.2f} of a torso of movement."
    return score, f"At the top, the head pushed {metrics['head_forward_change']:.2f} of a torso forward of where it started."


def range_of_motion(metrics):
    score = ramp(metrics["elbow_range"], 30.0, 60.0)
    if score >= PASS_MARK:
        return score, f"Through the rep, the elbow moved {metrics['elbow_range']:.0f} degrees, a full range."
    return score, f"Through the rep, the elbow moved {metrics['elbow_range']:.0f} degrees, short of a full range."


def bar_path(metrics):
    score = ramp(metrics["wrist_drift_range"], 0.75, 0.30)
    if score >= PASS_MARK:
        return score, f"Through the rep, the wrist kept to {metrics['wrist_drift_range']:.2f} of a torso forward or back."
    return score, (
        f"Through the rep, the wrist moved {metrics['wrist_drift_range']:.2f} of a torso forward or back, not straight up."
    )


def tempo(metrics):
    score = ramp(metrics["duration"], 1.0, 2.0)
    if score >= PASS_MARK:
        return score, f"The rep took {metrics['duration']:.1f} seconds, a controlled pace."
    return score, f"The rep took {metrics['duration']:.1f} seconds, quicker than a controlled press."


def trunk_lean(metrics):
    score = ramp(metrics["trunk_lean"], 18.0, 6.0)
    if score >= PASS_MARK:
        return score, f"Through the rep, the torso stayed {metrics['trunk_lean']:.0f} degrees off upright."
    return score, f"Through the rep, the torso leaned {metrics['trunk_lean']:.0f} degrees off upright."


def trunk_stability(metrics):
    score = ramp(metrics["trunk_sway"], 10.0, 3.0)
    if score >= PASS_MARK:
        return score, f"The torso angle held to {metrics['trunk_sway']:.0f} degrees of movement."
    return score, f"The torso angle moved {metrics['trunk_sway']:.0f} degrees during the rep."


CHECKS = [
    {
        "name": "bottom_elbow_angle",
        "weight": 0.13,
        "phase": "bottom",
        "views": ALL_VIEWS,
        "cue": "Do not fold the elbow under at the bottom. A shallow rep gets caught by the range check instead.",
        "run": bottom_elbow_angle,
    },
    {
        "name": "elbow_depth",
        "weight": 0.14,
        "phase": "bottom",
        "views": FRONT_VIEWS,
        "cue": "Keep the elbow at shoulder height at the bottom. It is dropping below the shoulder.",
        "run": elbow_depth,
    },
    {
        "name": "elbow_flare",
        "weight": 0.07,
        "phase": "bottom",
        "views": FRONT_VIEWS,
        "cue": "Keep the elbows closer to your sides instead of letting them wing out.",
        "run": elbow_flare,
    },
    {
        "name": "top_lockout",
        "weight": 0.13,
        "phase": "top",
        "views": ALL_VIEWS,
        "cue": "Finish higher with a straighter arm at the top.",
        "run": top_lockout,
    },
    {
        "name": "wrist_height",
        "weight": 0.1,
        "phase": "top",
        "views": FRONT_VIEWS,
        "cue": "Press the wrist clearly above the shoulder at the top.",
        "run": wrist_height,
    },
    {
        "name": "wrist_stack",
        "weight": 0.08,
        "phase": "top",
        "views": FRONT_VIEWS,
        "cue": "Stack the wrist over the elbow at the top instead of letting it drift.",
        "run": wrist_stack,
    },
    {
        "name": "back_arch",
        "weight": 0.05,
        "phase": "top",
        "views": SIDE_VIEWS,
        "cue": "Do not arch the lower back under the press.",
        "run": back_arch,
    },
    {
        "name": "head_forward",
        "weight": 0.03,
        "phase": "top",
        "views": SIDE_VIEWS,
        "cue": "Keep the head back instead of pushing it forward at the top.",
        "run": head_forward,
    },
    {
        "name": "range_of_motion",
        "weight": 0.1,
        "phase": "turn",
        "views": ALL_VIEWS,
        "cue": "Use the full range: down to a right angle, up to a straight arm.",
        "run": range_of_motion,
    },
    {
        "name": "bar_path",
        "weight": 0.03,
        "phase": "turn",
        "views": ("side",),
        "cue": "Keep the wrist moving straight up instead of drifting forward or back.",
        "run": bar_path,
    },
    {
        "name": "tempo",
        "weight": 0.06,
        "phase": "turn",
        "views": ALL_VIEWS,
        "cue": "Slow the rep down. Aim for about two seconds up and two seconds down.",
        "run": tempo,
    },
    {
        "name": "trunk_lean",
        "weight": 0.05,
        "phase": "turn",
        "views": SIDE_VIEWS,
        "cue": "Stand tall. Keep the torso upright.",
        "run": trunk_lean,
    },
    {
        "name": "trunk_stability",
        "weight": 0.03,
        "phase": "turn",
        "views": ALL_VIEWS,
        "cue": "Keep the trunk still through the whole rep.",
        "run": trunk_stability,
    },
]


def summarise(metrics):
    def rounded(value, digits=1):
        return round(value, digits) if value is not None and np.isfinite(value) else None

    return {
        "bottom_elbow_deg": rounded(metrics["bottom_elbow"]),
        "top_elbow_deg": rounded(metrics["top_elbow"]),
        "elbow_range_deg": rounded(metrics["elbow_range"]),
        "elbow_below_shoulder": rounded(metrics["elbow_below_shoulder"], 3),
        "elbow_spread": rounded(metrics["elbow_spread"], 3),
        "arm_from_torso_deg": rounded(metrics["arm_from_torso"]),
        "wrist_above_shoulder_top": rounded(metrics["wrist_above_shoulder_top"], 3),
        "wrist_over_elbow_top": rounded(metrics["wrist_over_elbow_top"], 3),
        "wrist_drift_range": rounded(metrics["wrist_drift_range"], 3),
        "back_arch_change": rounded(metrics["back_arch_change"], 3),
        "head_forward_change": rounded(metrics["head_forward_change"], 3),
        "duration_s": rounded(metrics["duration"], 2),
        "trunk_lean_deg": rounded(metrics["trunk_lean"]),
        "trunk_sway_deg": rounded(metrics["trunk_sway"]),
        "confidence": rounded(metrics["confidence"], 2),
    }


def check_rep(samples, view, earlier_bottoms=(), *, skip_tempo=False):
    """Run every check this view can measure and blend them into one score."""
    metrics = build_metrics(samples, earlier_bottoms)
    if metrics is None:
        return None

    applied = []
    for check in CHECKS:
        if skip_tempo and check["name"] == "tempo":
            continue
        if view not in check["views"]:
            continue
        score, sentence = check["run"](metrics)
        if not np.isfinite(score):
            continue
        applied.append((check, score, sentence))
    if not applied:
        return None

    total_weight = sum(check["weight"] for check, _, _ in applied)
    blended = math.exp(
        sum(check["weight"] * math.log(max(score, MIN_RULE_SCORE)) for check, score, _ in applied) / total_weight
    )
    value = 100.0 * blended

    capped = metrics["elbow_range"] < SHALLOW_RANGE_DEG
    if capped:
        value = min(value, SHALLOW_SCORE_CAP)

    checks = []
    for check, score, sentence in applied:
        checks.append({
            "name": check["name"],
            "phase": check["phase"],
            "passed": score >= PASS_MARK,
            "sentence": sentence,
            "cue": check["cue"],
            "score": round(100.0 * score, 1),
            "weight": check["weight"],
        })
    checks.sort(key=lambda check: (check["passed"], -check["weight"] * (100.0 - check["score"])))

    return {
        "rep": 0,
        "score": float(value),
        "checks": checks,
        "failed": [check["sentence"] for check in checks if not check["passed"]],
        "passed": [check["sentence"] for check in checks if check["passed"]],
        "rule_scores": {check["name"]: check["score"] for check in checks},
        "metrics": summarise(metrics),
        "capped": bool(capped),
    }


# Drawing on the live frame.

POSE_LINKS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28),
]

GREEN = (60, 200, 60)
AMBER = (0, 170, 255)
RED = (60, 60, 235)
WHITE = (240, 240, 240)


def draw_pose(frame, landmarks):
    height, width = frame.shape[:2]
    for start, end in POSE_LINKS:
        a, b = landmarks[start], landmarks[end]
        if min(getattr(a, "visibility", 1.0), getattr(b, "visibility", 1.0)) >= 0.25:
            cv2.line(
                frame,
                (int(a.x * width), int(a.y * height)),
                (int(b.x * width), int(b.y * height)),
                (40, 220, 40),
                2,
            )
    for point in landmarks:
        if getattr(point, "visibility", 1.0) >= 0.25:
            cv2.circle(frame, (int(point.x * width), int(point.y * height)), 3, (40, 80, 255), -1)


def left_text(frame, text, x, y, scale, colour, thickness=1):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)


def centred_text(frame, text, y, scale, colour, thickness=1):
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x = max(8, (frame.shape[1] - size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)


class Hud:
    def __init__(self, view, alert_threshold=ALERT_THRESHOLD):
        self.view = view
        self.alert_threshold = alert_threshold

    def draw(self, frame, arm, phase, reps, status, comments, live_cue, score):
        height, width = frame.shape[:2]
        colour = GREEN if score is not None and score >= self.alert_threshold else AMBER

        panel_width = min(width - 24, max(370, int(width * 0.48)))
        panel_height = 72
        x = width - panel_width - 12
        y = height - panel_height - 12

        tint = frame.copy()
        cv2.rectangle(tint, (x, y), (x + panel_width, y + panel_height), (18, 18, 18), -1)
        cv2.addWeighted(tint, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (x, y), (x + panel_width, y + panel_height), colour, 1)

        header = f"{self.view.upper()} | {arm or 'auto'} arm | {status}"
        cv2.putText(frame, _fit_text(header, panel_width - 24, 0.46), (x + 12, y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, WHITE, 1)

        if live_cue:
            detail = "FIX: " + live_cue
        elif comments:
            detail = comments[0]
        else:
            detail = ""
        framing = status.startswith("Rep seen")
        if live_cue:
            detail_colour = RED
        elif framing:
            detail_colour = AMBER
        elif comments:
            detail_colour = RED
        else:
            detail_colour = WHITE
        if detail:
            cv2.putText(frame, _fit_text(detail, panel_width - 24, 0.42), (x + 12, y + 49),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, detail_colour, 1)

        if score is not None:
            score_text = f"Score {score:.0f}/100"
            score_size = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
            cv2.putText(frame, score_text, (width - 22 - score_size[0], y + 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)


def _fit_text(text, max_width, scale):
    if cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] <= max_width:
        return text
    cut = text
    while cut and cv2.getTextSize(cut + "...", cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width:
        cut = cut[:-1]
    return cut.rstrip() + "..."


class FormCoach:
    def __init__(
        self,
        view: str = "front",
        arm: str = "auto",
        model_path: Optional[str] = None,
        show_window: bool = True,
        save_video: Optional[str] = None,
        report_path: Optional[str] = None,
        max_frames: Optional[int] = None,
        alert_threshold: float = ALERT_THRESHOLD,
    ):
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        if view == "side" and arm == "auto":
            raise ValueError("the side view needs an explicit arm, pass arm='left' or arm='right'")

        self.alert_threshold = alert_threshold
        self.hud = Hud(view, alert_threshold)
        self.view = view
        self.arm = arm
        self.model_path = model_path
        self.show_window = show_window
        self.save_video = save_video
        self.report_path = report_path
        self.max_frames = max_frames

    def run(self, source: str = "webcam", camera_index: int = 0, *, live: bool = False) -> dict:
        target = camera_index if live else source
        capture = cv2.VideoCapture(target)
        if live:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {source}. Check the path or the camera index.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < 1.0:
            fps = 30.0

        try:
            with PoseTracker(self.model_path) as tracker:
                report = self.process(capture, tracker, fps, source, live=live)
        finally:
            capture.release()
            if self.show_window:
                cv2.destroyAllWindows()

        if self.report_path:
            Path(self.report_path).write_text(json.dumps(report, indent=2))
            print(f"\nReport written to {self.report_path}")
        return report

    def process(self, capture, tracker, fps: float, source: str, *, live: bool = False) -> dict:
        segmenter = RepSegmenter()
        reps = []
        bottoms = []
        arm = None if self.arm == "auto" else self.arm
        arm_locked = self.arm != "auto"
        arm_votes = {"left": [], "right": []}

        status = "Move into the press start position."
        comments = []
        latest_score = None
        live_cue = ""
        live_cue_until = -1
        writer = None
        frame_index = 0
        last_timestamp = -1
        started_at = monotonic()

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if self.max_frames is not None and frame_index >= self.max_frames:
                break

            height, width = frame.shape[:2]
            if width > MAX_FRAME_WIDTH:
                scale = MAX_FRAME_WIDTH / float(width)
                frame = cv2.resize(frame, (MAX_FRAME_WIDTH, int(height * scale)))

            timestamp = frame_timestamp_ms(
                frame_index, fps, live=live, started_at=started_at, now=monotonic(),
                last_timestamp_ms=last_timestamp,
            )
            last_timestamp = timestamp
            landmarks, world = tracker.detect(frame, timestamp)

            if landmarks is None:
                cv2.putText(frame, "No pose found. Keep the whole body in frame.", (12, 34),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, AMBER, 2)
            else:
                draw_pose(frame, landmarks)

                if not arm_locked:
                    for name in ("left", "right"):
                        arm_votes[name].append(side_confidence(landmarks, name))
                    pick = "left" if np.mean(arm_votes["left"]) >= np.mean(arm_votes["right"]) else "right"
                    if pick != arm:
                        arm = pick
                        segmenter = RepSegmenter()
                        tracker.reset_smoothing()
                    if len(arm_votes["left"]) >= AUTO_ARM_FRAMES:
                        arm_locked = True

                features = tracker.read(landmarks, world, arm, frame_index,
                                        timestamp / 1000.0, frame.shape[1], frame.shape[0])
                finished = segmenter.step(features) if is_usable_rep_frame(features) else None

                if finished is not None:
                    result = check_rep(finished, self.view, bottoms)
                    if result is None:
                        status = "Rep seen, but the pose was too unclear to check."
                        comments = ["Keep the shoulder, elbow and wrist visible."]
                        latest_score = None
                    else:
                        result["rep"] = len(reps) + 1
                        reps.append(result)
                        bottoms.append(result["metrics"]["bottom_elbow_deg"])
                        comments = [check["cue"] for check in result["checks"] if not check["passed"]]
                        status = status_line(result)
                        latest_score = result["score"]
                        print_rep(result)

                if live_cue and frame_index > live_cue_until:
                    live_cue = ""
                cue = self.live_cue(features, segmenter)
                if cue:
                    live_cue = cue
                    live_cue_until = frame_index + 20

                self.hud.draw(frame, arm, segmenter.phase, len(reps), status, comments, live_cue,
                              latest_score)

            if self.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(
                        self.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0])
                    )
                writer.write(frame)

            if self.show_window:
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1

        if writer is not None:
            writer.release()

        last = unfinished_rep(segmenter)
        if last is not None:
            result = check_rep(last, self.view, bottoms, skip_tempo=True)
            if result is not None:
                result["rep"] = len(reps) + 1
                reps.append(result)
                bottoms.append(result["metrics"]["bottom_elbow_deg"])
                print_rep(result, note="last rep runs to the end of the video")

        report = {
            "source": source,
            "view": self.view,
            "arm": arm or self.arm,
            "note": HONESTY_LINE,
            "reps": reps,
            "alert_threshold": self.alert_threshold,
        }
        report["verdict"] = verdict(report)
        report["average"] = average_score(report)
        report["below_threshold"] = below_threshold(report, self.alert_threshold)
        report["set_drift"] = analyse_set(reps)
        print_summary(report)

        if self.show_window:
            self.show_summary_pages(report)
        return report

    def show_summary_pages(self, report):
        per_page = 4
        total_pages = max(1, (len(report["reps"]) + per_page - 1) // per_page)
        page = 0
        while True:
            cv2.imshow(
                WINDOW_NAME,
                summary_panel(report["reps"], report["average"], report["below_threshold"], page,
                              self.alert_threshold, per_page,
                              report["set_drift"]["notes"][0] if report["set_drift"] else None,
                              verdict=report["verdict"]),
            )
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                page = (page + 1) % total_pages
            elif key == ord("p"):
                page = (page - 1) % total_pages

    def live_cue(self, features, segmenter) -> str:
        if np.isfinite(features.elbow_below_shoulder) and features.elbow_below_shoulder > 0.22:
            return "Keep the elbow at shoulder height."
        if len(segmenter.samples) >= 6:
            baseline = [s.trunk_lean for s in segmenter.samples[:5] if np.isfinite(s.trunk_lean)]
            if baseline and np.isfinite(features.trunk_lean):
                if abs(features.trunk_lean - float(np.median(baseline))) > 12.0:
                    return "Keep the torso still."
        return ""


def status_line(result):
    if not result["failed"]:
        return f"REP {result['rep']} | ALL CHECKS PASSED"
    count = len(result["failed"])
    return f"REP {result['rep']} | {count} CHECK FAILED" if count == 1 else f"REP {result['rep']} | {count} CHECKS FAILED"


def print_rep(result, note=None):
    print(f"\nRep {result['rep']}")
    if note:
        print("  " + note)
    if result["failed"]:
        print("  What to fix:")
        for sentence in result["failed"]:
            print("   - " + sentence)
    else:
        print("  What to fix: nothing. Every check passed.")
    if result["capped"]:
        print("  Short range, so the score is capped.")
    if result["passed"]:
        print("  What went right:")
        for sentence in result["passed"]:
            print("   - " + sentence)
    print(f"  Score: {result['score']:.0f}/100")


def print_summary(report):
    print("\nVideo summary")
    print(f"  Source: {report['source']}")
    print(f"  View: {report['view']} | arm: {report['arm']}")
    if not report["reps"]:
        print("  No complete reps were scored. Keep the working arm in frame and do a full press.")
    else:
        print(f"  Verdict: {report['verdict']}")
        print(f"  Reps scored: {len(report['reps'])}")
        print(f"  Score summary: {report['average']:.0f}/100, a coarse summary of the checks")
        print(f"  Reps below {report['alert_threshold']:.0f}: {report['below_threshold']}")
        print("  Scores: " + ", ".join(f"{rep['score']:.0f}" for rep in report["reps"]))
    if report["set_drift"] is not None:
        print("  Set drift:")
        for note in report["set_drift"]["notes"]:
            print("   - " + note)
    print("  " + HONESTY_LINE)


"""Run the coach on a webcam or a video file."""

import argparse



def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shoulder_press_coach",
        description="Rule based form coach for the dumbbell shoulder press.",
    )
    parser.add_argument("source", nargs="?", default="webcam",
                        help="'webcam' or a path to a video file (default: webcam)")
    parser.add_argument("--camera", type=int, default=0, help="camera index for the webcam (default: 0)")
    parser.add_argument("--view", choices=VIEWS, default="front",
                        help="camera view: front, side or diagonal (default: front)")
    parser.add_argument("--arm", choices=ARMS, default="auto",
                        help="arm to follow (default: auto, front and diagonal only)")
    parser.add_argument("--report", default=None, help="write the checks to a JSON file")
    parser.add_argument("--save-video", default=None, help="save the annotated video to this path")
    parser.add_argument("--model", default=None, help="path to the pose model file")
    parser.add_argument("--headless", action="store_true", help="no window, print to the terminal only")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    args = parser.parse_args(argv)

    if args.view == "side" and args.arm == "auto":
        parser.error("the side view needs an explicit arm, pass --arm left or --arm right")

    coach = FormCoach(
        view=args.view,
        arm=args.arm,
        model_path=args.model,
        show_window=not args.headless,
        save_video=args.save_video,
        report_path=args.report,
        max_frames=args.max_frames,
    )
    print(f"Setup: {args.source} | {args.view} view | {args.arm} arm")
    if not args.headless:
        print("Press q in the window to stop.")
    coach.run(args.source, args.camera, live=args.source == "webcam")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
