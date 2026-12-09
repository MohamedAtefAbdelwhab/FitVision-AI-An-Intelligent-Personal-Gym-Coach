from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .config import SMOOTH_WINDOW
from .geometry import angle_at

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


def extract_features(pose, side, frame_index, time_s, width, height) -> FrameFeatures:
    """Angles come from the 3D world landmarks when MediaPipe provides them, positions from the image."""
    if pose.world is not None:
        def point(index):
            p = pose.world[index]
            return np.array([p.x, p.y, p.z], dtype=float)
    else:
        def point(index):
            return _image_point(pose.landmarks, index, width, height)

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

    image_shoulder = _image_point(pose.landmarks, ids["shoulder"], width, height)
    image_elbow = _image_point(pose.landmarks, ids["elbow"], width, height)
    image_wrist = _image_point(pose.landmarks, ids["wrist"], width, height)
    image_nose = _image_point(pose.landmarks, 0, width, height)
    image_shoulder_mid = (
        _image_point(pose.landmarks, 11, width, height) + _image_point(pose.landmarks, 12, width, height)
    ) / 2.0
    image_hip_mid = (
        _image_point(pose.landmarks, 23, width, height) + _image_point(pose.landmarks, 24, width, height)
    ) / 2.0
    torso_px = float(np.linalg.norm(image_shoulder_mid - image_hip_mid))
    if torso_px < 1e-5:
        torso_px = float(max(height, width)) * 0.25
    shoulder_width = float(
        np.linalg.norm(_image_point(pose.landmarks, 11, width, height) - _image_point(pose.landmarks, 12, width, height))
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
        visibility(pose.landmarks, ids["shoulder"]),
        visibility(pose.landmarks, ids["elbow"]),
        visibility(pose.landmarks, ids["wrist"]),
        visibility(pose.landmarks, ids["hip"]),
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
        left_arm_conf=arm_confidence(pose.landmarks, "left"),
        right_arm_conf=arm_confidence(pose.landmarks, "right"),
        confidence=float(confidence),
    )


class FeatureSmoother:
    """Rolling median so single jittery frames do not open or close a rep."""

    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window = window
        self.history = {name: deque(maxlen=window) for name in SMOOTHED_FIELDS}

    def apply(self, features: FrameFeatures) -> FrameFeatures:
        changes = {}
        for name, bucket in self.history.items():
            value = getattr(features, name)
            if value is not None and np.isfinite(value):
                bucket.append(value)
            if bucket:
                changes[name] = float(np.median(bucket))
        return replace(features, **changes)
