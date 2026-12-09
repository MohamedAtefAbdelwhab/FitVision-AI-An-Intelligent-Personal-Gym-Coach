"""Pose model, the measurements for one frame, and the maths helpers the checks use."""

import os
import urllib.request
import zipfile
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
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
