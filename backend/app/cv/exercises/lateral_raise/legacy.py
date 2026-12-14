"""Standalone, rule-based MediaPipe Tasks coach for dumbbell lateral raises.

This file follows the structure of ``optimized.ipynb``: configuration, frame
features, smoothing, rep segmentation, per-rep scoring, live OpenCV feedback,
and a video summary. It does not import project-local modules or train a model.

Run from this directory with ``python lateral_raises.py``. The script uses the
local ``pose_landmarker_lite.task`` model and downloads it only if it is absent.
All angle and score thresholds are experimental coaching heuristics.
"""

from collections import deque
from pathlib import Path
import math
import time
import urllib.request
import zipfile

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------------------------------------------------------------------
# Configuration. Values are named here so they are easy to discuss and tune.
# ---------------------------------------------------------------------------

MODEL_PATH = Path(__file__).resolve().with_name("pose_landmarker_lite.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
VISIBILITY_LIMIT = 0.55
SMOOTH_WINDOW = 5
CALIBRATION_FRAMES = 20
CALIBRATION_MAX_SPREAD_DEG = 12.0
CALIBRATION_MAX_RAISE_DEG = 35.0
AUTO_SIDE_FRAMES = 30

# Raise angle is measured from the user's calibrated arms-down position.
TARGET_RAISE_DEG = 70.0
RETURN_TOL_DEG = 15.0
START_MOVEMENT_DEG = 12.0
MIN_REP_ROM_DEG = 25.0
REVERSAL_DEG = 8.0
TARGET_HOLD_SECONDS = 0.12
MIN_REP_DURATION = 0.35
MAX_REP_DURATION = 6.0

# Live-cue limits; scoring uses the tolerance bands below.
MAX_TORSO_SWAY_DEG = 12.0
MAX_SHRUG_RATIO = 0.12
MAX_ELBOW_ANGLE_CHANGE_DEG = 25.0
MAX_SIDE_ASYMMETRY_DEG = 20.0
MAX_ANGULAR_SPEED_DEG_S = 600.0
MAX_WRIST_ABOVE_SHOULDER_RATIO = 0.28
# Arm direction is checked only after it has risen enough for a stable 3D
# forward-vs-side estimate. These are experimental coaching values.
MIN_DIRECTION_CHECK_RAISE_DEG = 25.0
MAX_FORWARD_DEVIATION_DEG = 45.0
# Scoring tolerance bands: full credit up to the first value, zero at the second.
# These keep normal scapular-plane and torso movement from being penalized at 0.
ARM_DIRECTION_FULL_DEG = 25.0
ARM_DIRECTION_ZERO_DEG = 85.0
TORSO_SWAY_FULL_DEG = 6.0
TORSO_SWAY_ZERO_DEG = 18.0
SHRUG_FULL_RATIO = 0.03
SHRUG_ZERO_RATIO = 0.14
ALERT_THRESHOLD = 60.0
COMMENT_BELOW_SCORE = 0.75
PREP_WINDOW_SECONDS = 1.0

# Robustness settings for tracking dropouts, noisy timing and unfinished reps.
SMOOTH_GAP_RESET_SECONDS = 0.5   # forget smoothing history after a tracking gap
SPEED_WINDOW_SECONDS = 0.10      # minimum time span used to estimate arm speed
ABANDON_TIMEOUT_SECONDS = 2.0 * MAX_REP_DURATION  # discard a rep that never ends
MIN_NOSE_FORWARD_M = 0.02        # smaller nose offsets cannot decide front vs back
MIN_DIRECTION_SAMPLES = 3        # elevated frames needed to judge arm direction
# A weighted average lets one serious fault hide behind many perfect rules (a
# front raise still averaged ~88%). The final score is capped by the worst
# critical rule: cap = 100 * (BASE + (1 - BASE) * worst_critical_rule_score).
# Set CRITICAL_CAP_BASE = 1.0 to switch the cap off.
CRITICAL_RULES = ("arm_direction", "torso_stability")
CRITICAL_CAP_BASE = 0.45

POSE_CONNECTIONS = [
    (7, 11), (8, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
]

SIDE_IDS = {
    "left": {"ear": 7, "shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23},
    "right": {"ear": 8, "shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24},
}

BG = (18, 24, 38)
PANEL = (30, 41, 59)
WHITE = (240, 244, 250)
MUTED = (155, 169, 188)
GREEN = (70, 210, 125)
YELLOW = (0, 205, 255)
RED = (75, 80, 245)
CYAN = (255, 205, 65)


# ---------------------------------------------------------------------------
# Model setup and small geometry helpers.
# ---------------------------------------------------------------------------

def valid_task_file(path):
    """Return True only when a MediaPipe task file is a readable ZIP bundle."""
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def ensure_model_file(path=MODEL_PATH):
    """Use the adjacent model, downloading a checked copy only if it is missing."""
    path = Path(path)
    if valid_task_file(path):
        return path

    temporary_path = path.with_suffix(path.suffix + ".download")
    print("Downloading the official Pose Landmarker Lite model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        if not valid_task_file(temporary_path):
            raise RuntimeError("Downloaded pose model is incomplete or invalid.")
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return path


def ask_choice(prompt, choices, default):
    """Prompt until the user chooses an allowed value, or accepts the default."""
    allowed = {choice.lower() for choice in choices}
    while True:
        value = input(f"{prompt} [{'/'.join(choices)}] (default: {default}): ").strip().lower()
        value = value or default
        if value in allowed:
            return value
        print("Choose one of: " + ", ".join(choices))


def point_xy(landmarks, index, width, height):
    """Convert one normalized image landmark into correctly scaled pixel x/y."""
    landmark = landmarks[index]
    return np.array([landmark.x * width, landmark.y * height], dtype=np.float64)


def point_xyz(landmarks, index):
    """Return one MediaPipe world landmark as a 3D vector."""
    landmark = landmarks[index]
    return np.array([landmark.x, landmark.y, landmark.z], dtype=np.float64)


def visibility(landmarks, index):
    """Read a landmark visibility value safely and clamp it to [0, 1]."""
    return float(np.clip(getattr(landmarks[index], "visibility", 1.0), 0.0, 1.0))


def joint_angle(point_a, point_b, point_c):
    """Calculate the interior angle ABC in degrees; return NaN for invalid points."""
    a, b, c = (np.asarray(point, dtype=np.float64) for point in (point_a, point_b, point_c))
    vector_ba, vector_bc = a - b, c - b
    denominator = np.linalg.norm(vector_ba) * np.linalg.norm(vector_bc)
    if denominator < 1e-10:
        return float("nan")
    cosine = np.clip(np.dot(vector_ba, vector_bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def distance_ratio(point_a, point_b, scale):
    """Return a distance normalized by a body-size reference, or NaN if unusable."""
    if not np.isfinite(scale) or scale < 1e-8:
        return float("nan")
    return float(np.linalg.norm(np.asarray(point_a) - np.asarray(point_b)) / scale)


def clip01(value):
    """Clamp a number to the unit interval and return a plain float."""
    return float(np.clip(value, 0.0, 1.0))


def band_score(error, full_at, zero_at):
    """Return 1.0 inside a tolerance band, then fall linearly to 0 at ``zero_at``."""
    if not np.isfinite(error):
        return float("nan")
    if error <= full_at:
        return 1.0
    return clip01((zero_at - error) / max(zero_at - full_at, 1e-8))


def finite(value):
    """Return True for a real, finite number (False for None, NaN, or inf)."""
    try:
        return bool(np.isfinite(value))
    except TypeError:
        return False


def angle_between(vector_a, vector_b):
    """Angle in degrees between two direction vectors; NaN if either is unusable."""
    a = np.asarray(vector_a, dtype=np.float64)
    b = np.asarray(vector_b, dtype=np.float64)
    if a.shape != b.shape:
        return float("nan")
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if not np.isfinite(denominator) or denominator < 1e-10:
        return float("nan")
    cosine = np.clip(np.dot(a, b) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def max_pairwise_angle(vectors, trim_fraction=0.05):
    """Largest angle between any two direction vectors, in degrees.

    This is the direction-aware version of "peak-to-peak": swinging 8 degrees
    left and then 8 degrees right gives 16, whereas the unsigned angle from
    vertical would wrongly read 0. The most extreme few percent of samples are
    dropped first so one bad pose frame cannot dominate. NaN if fewer than two
    usable vectors exist.
    """
    cleaned = []
    for vector in vectors:
        if vector is None:
            continue
        array = np.asarray(vector, dtype=np.float64)
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            continue
        norm = float(np.linalg.norm(array))
        if norm > 1e-8:
            cleaned.append(array / norm)
    if len(cleaned) < 2:
        return float("nan")
    dims = [len(item) for item in cleaned]
    common = max(set(dims), key=dims.count)
    stack = np.array([item for item in cleaned if len(item) == common])
    if len(stack) < 2:
        return float("nan")
    if len(stack) >= 20 and trim_fraction > 0.0:
        centre = np.median(stack, axis=0)
        centre_norm = float(np.linalg.norm(centre))
        if centre_norm > 1e-8:
            offsets = np.degrees(np.arccos(np.clip(stack @ (centre / centre_norm), -1.0, 1.0)))
            keep = offsets <= np.percentile(offsets, 100.0 * (1.0 - trim_fraction))
            if int(keep.sum()) >= 2:
                stack = stack[keep]
    lowest_cosine = float(np.clip((stack @ stack.T).min(), -1.0, 1.0))
    return float(np.degrees(np.arccos(lowest_cosine)))


def trunk_swing_by_mode(samples):
    """Widest torso swing in a rep, comparing only vectors from the same mode."""
    groups = {}
    for sample in samples:
        vector = sample.get("trunk_vec")
        if vector is not None:
            groups.setdefault(sample.get("trunk_mode"), []).append(vector)
    swings = [max_pairwise_angle(vectors) for vectors in groups.values()]
    swings = [value for value in swings if np.isfinite(value)]
    return max(swings) if swings else float("nan")


def peak_angular_speed(samples, active_sides, window_seconds=SPEED_WINDOW_SECONDS):
    """Peak arm-raise speed in deg/s, measured over spans of at least ``window_seconds``.

    Differencing consecutive frames turns tiny angle noise into huge speeds
    whenever two frames arrive almost together (common with webcams), so each
    speed here is taken across a minimum time span instead.
    """
    peak = float("nan")
    for side in active_sides:
        anchor = None
        for sample in samples:
            if anchor is None:
                anchor = sample
                continue
            elapsed = sample["time_s"] - anchor["time_s"]
            if elapsed < window_seconds:
                continue
            speed = abs(sample["arms"][side]["raise_delta_deg"]
                        - anchor["arms"][side]["raise_delta_deg"]) / elapsed
            peak = speed if not np.isfinite(peak) else max(peak, speed)
            anchor = sample
    return peak


# ---------------------------------------------------------------------------
# Pose features. MediaPipe Tasks stays inside this file; no local project
# estimator/module is imported. Image coordinates are pixel-scaled for 2D.
# ---------------------------------------------------------------------------

def arm_frame_features(image_landmarks, width, height, world_landmarks=None):
    """Extract raise, elbow, shoulder-shrug, trunk, and visibility features.

    3D world landmarks are used for angles when available. Otherwise, the
    fallback uses pixel-scaled image points, which makes a front/diagonal view
    especially important. Confidence always comes from image landmarks.
    """
    use_world = world_landmarks is not None and len(world_landmarks) >= 29
    point = (lambda index: point_xyz(world_landmarks, index)) if use_world else (
        lambda index: point_xy(image_landmarks, index, width, height)
    )

    def visible(index):
        return visibility(image_landmarks, index) >= VISIBILITY_LIMIT

    arms = {}
    # Build a body-relative coordinate frame from the shoulder and hip centers.
    # This makes the arm-direction rule follow the user's body instead of the
    # camera image axes. It needs all four torso landmarks and world 3D points.
    body_lateral = body_forward = None
    torso_ids = [11, 12, 23, 24]
    if use_world and all(visible(index) for index in torso_ids):
        left_shoulder, right_shoulder, left_hip, right_hip = (
            point_xyz(world_landmarks, index) for index in torso_ids
        )
        shoulder_center = (left_shoulder + right_shoulder) / 2.0
        hip_center = (left_hip + right_hip) / 2.0
        vertical_axis = shoulder_center - hip_center
        lateral_axis = right_shoulder - left_shoulder
        vertical_norm = float(np.linalg.norm(vertical_axis))
        if vertical_norm > 1e-8:
            vertical_axis /= vertical_norm
            # Remove any torso-tilt component from the shoulder-to-shoulder axis.
            lateral_axis -= np.dot(lateral_axis, vertical_axis) * vertical_axis
            lateral_norm = float(np.linalg.norm(lateral_axis))
            if lateral_norm > 1e-8:
                body_lateral = lateral_axis / lateral_norm
                forward_axis = np.cross(body_lateral, vertical_axis)
                forward_norm = float(np.linalg.norm(forward_axis))
                if forward_norm > 1e-8 and visible(0):
                    forward_axis /= forward_norm
                    # A cross product has either possible sign, so the nose
                    # labels the body's real front. The nose is measured from
                    # the ears when they are visible (a larger, steadier
                    # offset than nose-to-shoulders), and a offset too small to
                    # trust leaves the direction unknown instead of random.
                    ear_points = [point_xyz(world_landmarks, index)
                                  for index in (7, 8) if visible(index)]
                    reference = np.mean(ear_points, axis=0) if ear_points else shoulder_center
                    nose_direction = point_xyz(world_landmarks, 0) - reference
                    nose_direction -= np.dot(nose_direction, vertical_axis) * vertical_axis
                    nose_direction -= np.dot(nose_direction, body_lateral) * body_lateral
                    if np.linalg.norm(nose_direction) >= MIN_NOSE_FORWARD_M:
                        if np.dot(nose_direction, forward_axis) < 0.0:
                            forward_axis *= -1.0
                        body_forward = forward_axis

    for side, ids in SIDE_IDS.items():
        needed = [ids["shoulder"], ids["elbow"], ids["wrist"], ids["hip"]]
        confidence = min(visibility(image_landmarks, index) for index in needed)
        if confidence < VISIBILITY_LIMIT:
            arms[side] = None
            continue

        shoulder, elbow, wrist, hip = (point(ids[name]) for name in ("shoulder", "elbow", "wrist", "hip"))
        torso_length = float(np.linalg.norm(shoulder - hip))
        raise_angle = joint_angle(hip, shoulder, elbow)
        elbow_angle = joint_angle(shoulder, elbow, wrist)
        # Degenerate geometry (overlapping landmarks) yields NaN angles. Treat
        # the arm as untracked rather than letting NaN poison the baseline.
        if not (np.isfinite(raise_angle) and np.isfinite(elbow_angle)):
            arms[side] = None
            continue

        # Azimuth of the upper arm in the body's horizontal plane: 0 degrees
        # is out to the side; signed positive angles point toward the body front.
        arm_plane_angle = float("nan")
        arm_forward_angle = float("nan")
        if body_lateral is not None and body_forward is not None:
            arm_vector = elbow - shoulder
            lateral_component = abs(float(np.dot(arm_vector, body_lateral)))
            forward_component = float(np.dot(arm_vector, body_forward))
            horizontal_magnitude = math.hypot(lateral_component, forward_component)
            if horizontal_magnitude > 1e-6:
                arm_plane_angle = float(np.degrees(
                    np.arctan2(abs(forward_component), lateral_component)
                ))
                arm_forward_angle = float(np.degrees(
                    np.arctan2(forward_component, lateral_component)
                ))

        ear_gap = float("nan")
        if visible(ids["ear"]):
            ear_gap = distance_ratio(point(ids["ear"]), shoulder, torso_length)

        wrist_height = float((shoulder[1] - wrist[1]) / max(torso_length, 1e-8))
        arms[side] = {
            "raise_angle_deg": raise_angle,
            "arm_plane_angle_deg": arm_plane_angle,
            "arm_forward_angle_deg": arm_forward_angle,
            "elbow_angle_deg": elbow_angle,
            "shoulder_ear_gap_ratio": ear_gap,
            "wrist_above_shoulder_ratio": wrist_height,
            "confidence": float(confidence),
        }

    # Torso direction. When all four torso landmarks are visible the shoulder
    # and hip centers are used; otherwise one same-side shoulder-hip pair is
    # used. Mixing a shoulder from one side with a hip from the other would
    # tilt the vector by roughly the shoulder width and fake a large lean.
    # Shoulders are wider than hips, so a one-sided vector is tilted by a fixed
    # amount compared with the midline vector. The mode is recorded so vectors
    # from different modes are never compared with each other.
    trunk_vector = None
    trunk_mode = None
    if all(visible(index) for index in torso_ids):
        trunk_vector = (point(11) + point(12)) / 2.0 - (point(23) + point(24)) / 2.0
        trunk_mode = "both"
    else:
        for name, shoulder_id, hip_id in (("left", 11, 23), ("right", 12, 24)):
            if visible(shoulder_id) and visible(hip_id):
                trunk_vector = point(shoulder_id) - point(hip_id)
                trunk_mode = name
                break
    trunk_lean = float("nan")
    trunk_unit = None
    if trunk_vector is not None:
        torso_length = float(np.linalg.norm(trunk_vector))
        if torso_length > 1e-8:
            trunk_unit = trunk_vector / torso_length
            if use_world:
                vertical_up = np.array([0.0, -1.0, 0.0])
                trunk_lean = float(np.degrees(np.arccos(np.clip(
                    np.dot(trunk_unit, vertical_up), -1.0, 1.0))))
            else:
                trunk_lean = float(np.degrees(np.arctan2(abs(trunk_vector[0]), abs(trunk_vector[1]))))

    shoulder_width_ratio = float("nan")
    if all(visible(index) for index in torso_ids):
        left_shoulder = point_xy(image_landmarks, 11, width, height)
        right_shoulder = point_xy(image_landmarks, 12, width, height)
        shoulder_width_px = np.linalg.norm(left_shoulder - right_shoulder)
        shoulder_to_hip_px = np.linalg.norm(
            (left_shoulder + right_shoulder) / 2.0
            - (point_xy(image_landmarks, 23, width, height)
               + point_xy(image_landmarks, 24, width, height)) / 2.0
        )
        if shoulder_to_hip_px > 1e-8:
            shoulder_width_ratio = float(shoulder_width_px / shoulder_to_hip_px)

    return {
        "arms": arms,
        "trunk_lean_deg": trunk_lean,
        "trunk_vec": trunk_unit,
        "trunk_mode": trunk_mode if trunk_unit is not None else None,
        "shoulder_width_ratio": shoulder_width_ratio,
        "time_s": 0.0,
        "frame": 0,
    }


def make_smoother():
    """Create short rolling histories for each tracked arm and trunk feature."""
    history = {
        side: {
            "raise_angle_deg": deque(maxlen=SMOOTH_WINDOW),
            "arm_plane_angle_deg": deque(maxlen=SMOOTH_WINDOW),
            "arm_forward_angle_deg": deque(maxlen=SMOOTH_WINDOW),
            "elbow_angle_deg": deque(maxlen=SMOOTH_WINDOW),
            "shoulder_ear_gap_ratio": deque(maxlen=SMOOTH_WINDOW),
            "wrist_above_shoulder_ratio": deque(maxlen=SMOOTH_WINDOW),
        }
        for side in SIDE_IDS
    }
    history["trunk_lean_deg"] = deque(maxlen=SMOOTH_WINDOW)
    history["shoulder_width_ratio"] = deque(maxlen=SMOOTH_WINDOW)
    history["trunk_vec"] = deque(maxlen=SMOOTH_WINDOW)
    history["trunk_mode"] = None
    history["last_time_s"] = None
    return history


def clear_smoother(history):
    """Forget every rolling history (used after a tracking gap)."""
    for key, value in history.items():
        if key in SIDE_IDS:
            for values in value.values():
                values.clear()
        elif isinstance(value, deque):
            value.clear()
    history["trunk_mode"] = None


def rolling_median(values, value):
    """Rolling median of valid values. A missing value ages the window out
    instead of repeating stale data indefinitely."""
    if finite(value):
        values.append(float(value))
    elif values:
        values.popleft()
    return float(np.median(values)) if values else float("nan")


def smooth_direction(values, vector):
    """Component-wise rolling median of unit direction vectors, renormalized."""
    if vector is not None and np.all(np.isfinite(vector)):
        vector = np.asarray(vector, dtype=np.float64)
        if values and values[-1].shape != vector.shape:
            values.clear()
        values.append(vector)
    elif values:
        values.popleft()
    if not values:
        return None
    centre = np.median(np.array(values), axis=0)
    norm = float(np.linalg.norm(centre))
    return centre / norm if norm > 1e-8 else None


def smooth_row(row, history):
    """Apply a rolling median to valid values while preserving unavailable data."""
    now = row.get("time_s", 0.0)
    last_time = history.get("last_time_s")
    if last_time is not None and now - last_time > SMOOTH_GAP_RESET_SECONDS:
        clear_smoother(history)
    history["last_time_s"] = now

    for side in SIDE_IDS:
        arm = row["arms"].get(side)
        if arm is None:
            for values in history[side].values():
                if values:
                    values.popleft()
            continue
        for key, values in history[side].items():
            arm[key] = rolling_median(values, arm[key])

    row["trunk_lean_deg"] = rolling_median(history["trunk_lean_deg"], row["trunk_lean_deg"])
    row["shoulder_width_ratio"] = rolling_median(
        history["shoulder_width_ratio"], row["shoulder_width_ratio"]
    )
    mode = row.get("trunk_mode")
    if history.get("trunk_mode") != mode:
        history["trunk_vec"].clear()
        history["trunk_mode"] = mode
    row["trunk_vec"] = smooth_direction(history["trunk_vec"], row.get("trunk_vec"))
    if row["trunk_vec"] is None:
        row["trunk_mode"] = None
    return row


def view_guidance(row, camera_view, active_sides):
    """Return a concrete setup cue when view or selected landmarks are unsuitable."""
    if camera_view == "side":
        return "Use a front or front-diagonal view so both arms move across the image."
    for side in active_sides:
        if row["arms"].get(side) is None:
            return f"Keep the {side} shoulder, elbow, wrist, and hip fully visible."
    ratio = row["shoulder_width_ratio"]
    minimum_ratio = 0.32 if camera_view == "diagonal" else 0.42
    if np.isfinite(ratio) and ratio < minimum_ratio:
        return "Turn more toward the camera; your shoulders look nearly side-on."
    if not np.isfinite(row["trunk_lean_deg"]):
        return "Step back and keep your shoulders and hips in frame."
    return None


# ---------------------------------------------------------------------------
# Calibration and rep state machine.
# ---------------------------------------------------------------------------

def new_calibration(active_sides):
    """Return fresh rolling calibration buffers for arms-down starting posture."""
    return {
        "samples": {side: {"raise": [], "elbow": [], "shrug": []} for side in active_sides},
        "trunk": [],
        "trunk_vecs": [],
    }


def collect_calibration(row, active_sides, state):
    """Collect stable arms-down samples and return a personal baseline when ready."""
    trunk_vecs = state.setdefault("trunk_vecs", [])
    if any(row["arms"].get(side) is None for side in active_sides):
        return None, "Keep the selected arms, shoulders, wrists, and hips visible."
    if any(row["arms"][side]["raise_angle_deg"] > CALIBRATION_MAX_RAISE_DEG
           for side in active_sides):
        for side in active_sides:
            for values in state["samples"][side].values():
                values.clear()
        state["trunk"].clear()
        trunk_vecs.clear()
        return None, "Stand tall and hold your arms relaxed by your sides to calibrate."

    for side in active_sides:
        arm = row["arms"][side]
        state["samples"][side]["raise"].append(arm["raise_angle_deg"])
        state["samples"][side]["elbow"].append(arm["elbow_angle_deg"])
        if np.isfinite(arm["shoulder_ear_gap_ratio"]):
            state["samples"][side]["shrug"].append(arm["shoulder_ear_gap_ratio"])
        for values in state["samples"][side].values():
            del values[:-CALIBRATION_FRAMES]

    if np.isfinite(row["trunk_lean_deg"]):
        state["trunk"].append(row["trunk_lean_deg"])
        del state["trunk"][:-CALIBRATION_FRAMES]
    vector = row.get("trunk_vec")
    if vector is not None:
        mode = row.get("trunk_mode")
        if state.get("trunk_mode") != mode or (trunk_vecs and trunk_vecs[-1].shape != vector.shape):
            trunk_vecs.clear()
            state["trunk_mode"] = mode
        trunk_vecs.append(vector)
        del trunk_vecs[:-CALIBRATION_FRAMES]

    count = min(len(state["samples"][side]["raise"]) for side in active_sides)
    if count < CALIBRATION_FRAMES:
        return None, f"Hold still with arms down: calibration {count}/{CALIBRATION_FRAMES}."

    unstable = any(
        np.ptp(state["samples"][side][key]) > CALIBRATION_MAX_SPREAD_DEG
        for side in active_sides for key in ("raise", "elbow")
    )
    trunk_swing = max_pairwise_angle(trunk_vecs)
    if unstable or (np.isfinite(trunk_swing) and trunk_swing > CALIBRATION_MAX_SPREAD_DEG):
        return None, "Hold your starting pose steady; the measured angles are still changing."

    baseline = {
        side: {
            "raise_angle_deg": float(np.median(state["samples"][side]["raise"])),
            "elbow_angle_deg": float(np.median(state["samples"][side]["elbow"])),
            "shoulder_ear_gap_ratio": (
                float(np.median(state["samples"][side]["shrug"]))
                if state["samples"][side]["shrug"] else float("nan")
            ),
        }
        for side in active_sides
    }
    baseline["trunk_lean_deg"] = (
        float(np.median(state["trunk"])) if state["trunk"] else float("nan")
    )
    baseline["trunk_vec"] = None
    baseline["trunk_mode"] = None
    if trunk_vecs:
        mean_vector = np.mean(np.array(trunk_vecs), axis=0)
        mean_norm = float(np.linalg.norm(mean_vector))
        if mean_norm > 1e-8:
            baseline["trunk_vec"] = mean_vector / mean_norm
            baseline["trunk_mode"] = state.get("trunk_mode")
    return baseline, "Calibration complete. Raise both arms smoothly toward shoulder height."


def new_segmenter(active_sides):
    """Create the state used to segment one raise-and-return repetition."""
    return {
        "phase": "bottom",
        "rep_samples": [],
        "rep_started_at": None,
        "top_signal": 0.0,
        "target_since": {side: None for side in active_sides},
        "target_reached": {side: False for side in active_sides},
        "lowering_started_at": None,
        "active_sides": list(active_sides),
    }


def make_scoring_row(row, active_sides, baseline, row_style):
    """Add baseline-relative raise values and the signal used by the state machine."""
    result = {
        "frame": row["frame"], "time_s": row["time_s"],
        "trunk_lean_deg": row["trunk_lean_deg"],
        "trunk_vec": row.get("trunk_vec"),
        "trunk_mode": row.get("trunk_mode"),
        "confidence": min(row["arms"][side]["confidence"] for side in active_sides),
        "arms": {},
    }
    for side in active_sides:
        current = row["arms"][side]
        base = baseline[side]
        result["arms"][side] = {
            **current,
            "raise_delta_deg": max(0.0, current["raise_angle_deg"] - base["raise_angle_deg"]),
            "elbow_delta_deg": current["elbow_angle_deg"] - base["elbow_angle_deg"],
            "shrug_delta_ratio": (
                base["shoulder_ear_gap_ratio"] - current["shoulder_ear_gap_ratio"]
                if np.isfinite(base["shoulder_ear_gap_ratio"])
                and np.isfinite(current["shoulder_ear_gap_ratio"]) else float("nan")
            ),
        }

    side_raises = [result["arms"][side]["raise_delta_deg"] for side in active_sides]
    # Requiring the lower of the two arms to reach the target prevents a high
    # raise on one side from hiding a shallow raise on the other.
    result["raise_signal_deg"] = min(side_raises) if row_style == "two-arm" else side_raises[0]
    return result


def progress_percent(row, active_sides):
    """Map current arm elevation to a reversible 0-100 integer progress bar."""
    values = [row["arms"][side]["raise_delta_deg"] for side in active_sides]
    progress_values = [
        100.0 * clip01((value - RETURN_TOL_DEG) / max(1.0, TARGET_RAISE_DEG - RETURN_TOL_DEG))
        for value in values
    ]
    return int(round(float(np.mean(progress_values))))


def close_segment(state, samples, reason):
    """Return one attempted repetition and reset the segmenter for the next one."""
    attempt = {
        "samples": samples,
        "target_reached": dict(state["target_reached"]),
        "rep_duration": max(0.0, samples[-1]["time_s"] - state["rep_started_at"]),
        "lowering_seconds": (
            max(0.0, samples[-1]["time_s"] - state["lowering_started_at"])
            if state["lowering_started_at"] is not None else float("nan")
        ),
        "reason": reason,
    }
    active_sides = state["active_sides"]
    state.clear()
    state.update(new_segmenter(active_sides))
    return attempt


def reset_segmenter(state):
    """Discard a tiny threshold blip that never became a meaningful raise attempt."""
    active_sides = state["active_sides"]
    state.clear()
    state.update(new_segmenter(active_sides))


def segment_step(state, row, now):
    """Advance the bottom/raising/lowering state machine; return a closed attempt."""
    signal = row["raise_signal_deg"]
    samples = state["rep_samples"]

    if state["phase"] == "bottom":
        # After an abandoned rep the arm may still be up. Wait for it to come
        # back down instead of starting phantom reps from the parked position.
        if state.get("await_rest"):
            if signal <= RETURN_TOL_DEG:
                state["await_rest"] = False
            return None
        # Keep only a short idle buffer so the rep does not include a long setup.
        samples.append(row)
        cutoff = now - PREP_WINDOW_SECONDS
        while len(samples) > 1 and samples[0]["time_s"] < cutoff:
            samples.pop(0)
        if signal >= START_MOVEMENT_DEG:
            state["phase"] = "raising"
            state["rep_started_at"] = now
            state["top_signal"] = signal
            state["rep_samples"] = samples
        return None

    # Do not let "time held at target" accumulate across a tracking gap: the
    # arm was not observed during it.
    if samples and now - samples[-1]["time_s"] > SMOOTH_GAP_RESET_SECONDS:
        for side in state["active_sides"]:
            if not state["target_reached"][side]:
                state["target_since"][side] = None

    samples.append(row)
    state["top_signal"] = max(state["top_signal"], signal)

    # A rep that never finishes (arm parked mid-air, user walked away) must not
    # grow without bound or swallow the next real rep.
    if now - state["rep_started_at"] > ABANDON_TIMEOUT_SECONDS:
        if state["top_signal"] >= MIN_REP_ROM_DEG:
            attempt = close_segment(state, samples, "timeout")
        else:
            reset_segmenter(state)
            attempt = None
        state["await_rest"] = True
        return attempt

    for side in state["active_sides"]:
        raise_delta = row["arms"][side]["raise_delta_deg"]
        if raise_delta >= TARGET_RAISE_DEG:
            if state["target_since"][side] is None:
                state["target_since"][side] = now
            elif now - state["target_since"][side] >= TARGET_HOLD_SECONDS:
                state["target_reached"][side] = True
        elif not state["target_reached"][side]:
            state["target_since"][side] = None

    all_targets_reached = all(state["target_reached"].values())
    returned_to_bottom = all(
        row["arms"][side]["raise_delta_deg"] <= RETURN_TOL_DEG
        for side in state["active_sides"]
    )
    # START_MOVEMENT_DEG is lower than RETURN_TOL_DEG, so a rep that has only
    # just started is already "at the bottom" by angle alone. Requiring a real
    # reversal from the peak stops the first frames after the start from being
    # mistaken for a finished rep (which used to wipe the rep's early samples).
    reversed_from_top = state["top_signal"] - signal >= REVERSAL_DEG

    if state["phase"] == "raising":
        if all_targets_reached and reversed_from_top:
            state["phase"] = "lowering"
            state["lowering_started_at"] = now
        elif returned_to_bottom and reversed_from_top:
            if state["top_signal"] >= MIN_REP_ROM_DEG:
                reason = "completed" if all_targets_reached else "target_not_reached"
                return close_segment(state, samples, reason)
            reset_segmenter(state)
        elif state["top_signal"] < MIN_REP_ROM_DEG and signal <= START_MOVEMENT_DEG / 2.0:
            # A small twitch that settled back to rest: forget it.
            reset_segmenter(state)

    elif state["phase"] == "lowering" and returned_to_bottom:
        reason = "completed" if all_targets_reached else "target_not_reached"
        return close_segment(state, samples, reason)

    return None


# ---------------------------------------------------------------------------
# Per-rep scoring and coaching cues.
# ---------------------------------------------------------------------------

def score_rep(attempt, camera_view, row_style, active_sides, baseline):
    """Score a completed rep with transparent weighted heuristics and comments."""
    samples = attempt["samples"]
    target_reached = attempt["target_reached"]
    if not samples:
        return None

    peak_by_side = {
        side: max(sample["arms"][side]["raise_delta_deg"] for sample in samples)
        for side in active_sides
    }
    weakest_peak = min(peak_by_side.values())
    all_targets_reached = all(target_reached.get(side, False) for side in active_sides)
    timed_out = attempt.get("reason") == "timeout"

    # Ignore direction near the bottom, where the horizontal arm projection is
    # too small to distinguish a forward raise from a side raise reliably. The
    # signed forward angle is averaged over ALL elevated frames (arm behind the
    # side plane counts as "no forward drift"), so a handful of noisy frames
    # cannot decide the verdict and a clean side raise still earns the rule.
    direction_by_side = {}
    for side in active_sides:
        elevated_directions = [
            sample["arms"][side]["arm_forward_angle_deg"]
            for sample in samples
            if sample["arms"][side]["raise_delta_deg"] >= MIN_DIRECTION_CHECK_RAISE_DEG
            and np.isfinite(sample["arms"][side]["arm_forward_angle_deg"])
        ]
        if len(elevated_directions) >= MIN_DIRECTION_SAMPLES:
            direction_by_side[side] = float(np.median(elevated_directions))
    forward_deviation = (
        max(0.0, max(direction_by_side.values())) if direction_by_side else float("nan")
    )

    def partial_features():
        return {
            "peak_raise_deg": round(weakest_peak, 1),
            "forward_deviation_deg": (
                round(forward_deviation, 1) if np.isfinite(forward_deviation) else None
            ),
            "left_peak_raise_deg": round(peak_by_side.get("left", float("nan")), 1),
            "right_peak_raise_deg": round(peak_by_side.get("right", float("nan")), 1),
            "duration_seconds": round(attempt["rep_duration"], 2),
        }

    if timed_out or not all_targets_reached:
        if timed_out:
            message = ("Not counted: the repetition took too long. Raise and lower "
                       "in one continuous, controlled movement.")
        else:
            missing = max(0.0, TARGET_RAISE_DEG - weakest_peak)
            correction = (
                "Your arm is moving forward; guide it out to your side. "
                if np.isfinite(forward_deviation) and forward_deviation > MAX_FORWARD_DEVIATION_DEG
                else ""
            )
            message = (
                correction + f"Not counted: raise the lower arm about {missing:.0f}° farther, "
                "within a comfortable range, then lower with control."
            )
        return {
            "accepted": False,
            "score": None,
            "comments": [message],
            "rule_scores": {},
            "features": partial_features(),
        }

    scores = []

    def add_rule(name, value, weight, comment):
        if np.isfinite(value):
            scores.append({"name": name, "score": clip01(value),
                           "weight": float(weight), "comment": comment})

    # A rep only reaches this point after both arms held TARGET_RAISE_DEG, so
    # the range score is always 1.0 here. It is still reported, but carries no
    # weight: with a weight it handed every rep a fixed bonus that inflated
    # all final scores regardless of form.
    range_score = clip01(weakest_peak / max(TARGET_RAISE_DEG, 1.0))
    add_rule("raise_range", range_score, 0.0,
             "Raise both arms toward the configured shoulder-height target.")

    direction_score = band_score(
        forward_deviation, ARM_DIRECTION_FULL_DEG, ARM_DIRECTION_ZERO_DEG
    )
    add_rule("arm_direction", direction_score, 0.15,
             "Move your arm out to your side, not forward in front of your body.")

    # Torso sway is the widest swing of the torso direction during the rep.
    # Using direction vectors (not an unsigned angle from vertical) means a
    # lean to the left followed by a lean to the right is counted in full.
    torso_sway = trunk_swing_by_mode(samples)
    if not np.isfinite(torso_sway):
        torso_values = [sample["trunk_lean_deg"] for sample in samples
                        if np.isfinite(sample["trunk_lean_deg"])]
        torso_sway = float(np.ptp(torso_values)) if len(torso_values) >= 2 else float("nan")
    torso_score = band_score(torso_sway, TORSO_SWAY_FULL_DEG, TORSO_SWAY_ZERO_DEG)
    if camera_view in {"front", "diagonal"}:
        add_rule("torso_stability", torso_score, 0.18,
                 "Keep your torso still; avoid leaning or swinging to lift the arms.")

    shrug_values = [sample["arms"][side]["shrug_delta_ratio"]
                    for sample in samples for side in active_sides
                    if np.isfinite(sample["arms"][side]["shrug_delta_ratio"])]
    max_shrug = max([0.0] + shrug_values) if shrug_values else float("nan")
    shrug_score = band_score(max_shrug, SHRUG_FULL_RATIO, SHRUG_ZERO_RATIO)
    add_rule("shoulder_hike", shrug_score, 0.16,
             "Keep your shoulders relaxed; avoid shrugging toward your ears.")

    wrist_above = [sample["arms"][side]["wrist_above_shoulder_ratio"]
                   for sample in samples for side in active_sides
                   if np.isfinite(sample["arms"][side]["wrist_above_shoulder_ratio"])]
    highest_wrist_above = max([0.0] + wrist_above) if wrist_above else float("nan")
    height_score = (
        clip01(1.0 - max(0.0, highest_wrist_above - MAX_WRIST_ABOVE_SHOULDER_RATIO)
               / MAX_WRIST_ABOVE_SHOULDER_RATIO)
        if np.isfinite(highest_wrist_above) else float("nan")
    )
    add_rule("raise_height", height_score, 0.06,
             "Stop around shoulder height; avoid lifting much higher than the target.")

    elbow_deviations = [abs(sample["arms"][side]["elbow_angle_deg"]
                            - baseline[side]["elbow_angle_deg"])
                        for sample in samples for side in active_sides
                        if np.isfinite(sample["arms"][side]["elbow_angle_deg"])]
    elbow_change = max(elbow_deviations) if elbow_deviations else float("nan")
    elbow_score = (clip01(1.0 - max(0.0, elbow_change - MAX_ELBOW_ANGLE_CHANGE_DEG)
                          / MAX_ELBOW_ANGLE_CHANGE_DEG)
                   if np.isfinite(elbow_change) else float("nan"))
    add_rule("elbow_shape", elbow_score, 0.10,
             "Keep a soft, steady elbow bend instead of changing the bend through the rep.")

    asymmetry = float("nan")
    if row_style == "two-arm" and len(active_sides) == 2:
        asymmetry = abs(peak_by_side["left"] - peak_by_side["right"])
        symmetry_score = clip01(1.0 - max(0.0, asymmetry - MAX_SIDE_ASYMMETRY_DEG)
                                / MAX_SIDE_ASYMMETRY_DEG)
        add_rule("side_to_side_range", symmetry_score, 0.14,
                 "Bring both arms through a more similar range and timing.")

    lowering = attempt["lowering_seconds"]
    lowering_score = (
        clip01(lowering / 0.60) if lowering < 0.60
        else clip01(1.0 - max(0.0, lowering - MAX_REP_DURATION) / MAX_REP_DURATION)
    ) if np.isfinite(lowering) else float("nan")
    add_rule("controlled_lowering", lowering_score, 0.10,
             "Lower your arms smoothly instead of dropping them quickly.")

    peak_speed = peak_angular_speed(samples, active_sides)
    smooth_score = (clip01(1.0 - max(0.0, peak_speed - MAX_ANGULAR_SPEED_DEG_S)
                           / MAX_ANGULAR_SPEED_DEG_S)
                    if np.isfinite(peak_speed) else float("nan"))
    add_rule("smoothness", smooth_score, 0.10,
             "Move smoothly; avoid jerking your arms upward.")

    total_weight = sum(rule["weight"] for rule in scores)
    if total_weight <= 0:
        return None
    form_score = 100.0 * sum(rule["score"] * rule["weight"] for rule in scores) / total_weight
    critical_scores = [rule["score"] for rule in scores if rule["name"] in CRITICAL_RULES]
    if critical_scores:
        cap = 100.0 * (CRITICAL_CAP_BASE + (1.0 - CRITICAL_CAP_BASE) * min(critical_scores))
        form_score = min(form_score, cap)

    comments = [rule["comment"] for rule in scores if rule["score"] < COMMENT_BELOW_SCORE]
    if attempt["rep_duration"] < MIN_REP_DURATION:
        comments.insert(0, "Rep was very fast; slow down and keep the movement controlled.")
    if not comments:
        comments = ["No major issue was detected by the available pose rules."]

    return {
        "accepted": True,
        "score": float(form_score),
        "comments": comments,
        "rule_scores": {rule["name"]: round(100.0 * rule["score"], 1) for rule in scores},
        "features": {
            "peak_raise_deg": round(weakest_peak, 1),
            "forward_deviation_deg": (
                round(forward_deviation, 1) if np.isfinite(forward_deviation) else None
            ),
            "left_peak_raise_deg": round(peak_by_side.get("left", float("nan")), 1),
            "right_peak_raise_deg": round(peak_by_side.get("right", float("nan")), 1),
            "torso_sway_deg": round(torso_sway, 1) if np.isfinite(torso_sway) else None,
            "max_shoulder_hike_ratio": round(max_shrug, 3) if np.isfinite(max_shrug) else None,
            "max_wrist_above_shoulder_ratio": round(highest_wrist_above, 3) if np.isfinite(highest_wrist_above) else None,
            "max_elbow_angle_change_deg": round(elbow_change, 1) if np.isfinite(elbow_change) else None,
            "side_raise_difference_deg": round(asymmetry, 1) if np.isfinite(asymmetry) else None,
            "lowering_seconds": round(lowering, 2) if np.isfinite(lowering) else None,
            "peak_raise_speed_deg_s": round(peak_speed, 1) if np.isfinite(peak_speed) else None,
            "duration_seconds": round(attempt["rep_duration"], 2),
        },
    }


def live_feedback(row, active_sides, baseline, phase):
    """Choose one highest-priority live cue from currently measurable features."""
    if phase in {"raising", "lowering"}:
        for side in active_sides:
            arm = row["arms"][side]
            direction = arm["arm_forward_angle_deg"]
            if (arm["raise_delta_deg"] >= MIN_DIRECTION_CHECK_RAISE_DEG
                    and np.isfinite(direction)
                    and direction > MAX_FORWARD_DEVIATION_DEG):
                return "Your arm is moving forward; guide it out to your side."

        # Compare the torso direction with the calibrated posture. A signed
        # direction catches a lean to either side; an unsigned angle from
        # vertical misses a swing across the starting lean.
        trunk_shift = float("nan")
        if (row.get("trunk_vec") is not None and baseline.get("trunk_vec") is not None
                and row.get("trunk_mode") == baseline.get("trunk_mode")):
            trunk_shift = angle_between(row["trunk_vec"], baseline["trunk_vec"])
        elif finite(row["trunk_lean_deg"]) and finite(baseline.get("trunk_lean_deg")):
            trunk_shift = abs(row["trunk_lean_deg"] - baseline["trunk_lean_deg"])
        if np.isfinite(trunk_shift) and trunk_shift > MAX_TORSO_SWAY_DEG:
            return "Keep your torso still; avoid leaning to lift the arms."

        for side in active_sides:
            arm = row["arms"][side]
            if np.isfinite(arm["shrug_delta_ratio"]) and arm["shrug_delta_ratio"] > MAX_SHRUG_RATIO:
                return "Relax your shoulders; avoid shrugging toward your ears."
            if abs(arm["elbow_delta_deg"]) > MAX_ELBOW_ANGLE_CHANGE_DEG:
                return "Keep a soft, steady bend in your elbows."
            if arm["wrist_above_shoulder_ratio"] > MAX_WRIST_ABOVE_SHOULDER_RATIO:
                return "Stop around shoulder height; do not lift much higher than the target."
        if len(active_sides) == 2:
            left_raise = row["arms"]["left"]["raise_delta_deg"]
            right_raise = row["arms"]["right"]["raise_delta_deg"]
            if abs(left_raise - right_raise) > MAX_SIDE_ASYMMETRY_DEG:
                return "Raise both arms through a more similar range."
        if phase == "raising":
            return "Raise smoothly toward the target."
        return "Lower both arms slowly toward your sides."
    return "Stand tall with arms relaxed by your sides, then raise out to the sides."


# ---------------------------------------------------------------------------
# OpenCV display helpers and end-of-session report.
# ---------------------------------------------------------------------------

def draw_pose(frame, landmarks):
    """Draw visible shoulder/arm/torso landmarks for lateral-raise feedback."""
    height, width = frame.shape[:2]
    for start, end in POSE_CONNECTIONS:
        a, b = landmarks[start], landmarks[end]
        if min(visibility(landmarks, start), visibility(landmarks, end)) >= 0.25:
            cv2.line(frame, (int(a.x * width), int(a.y * height)),
                     (int(b.x * width), int(b.y * height)), GREEN, 2, cv2.LINE_AA)
    for index, landmark in enumerate(landmarks):
        if visibility(landmarks, index) >= 0.25:
            cv2.circle(frame, (int(landmark.x * width), int(landmark.y * height)),
                       4, CYAN, cv2.FILLED, cv2.LINE_AA)


def draw_progress(frame, x, y, width, value, color=GREEN):
    """Draw a clamped 0-100 horizontal progress bar."""
    value = int(np.clip(value, 0, 100))
    cv2.rectangle(frame, (x, y), (x + width, y + 14), (60, 72, 91), -1)
    fill_width = int(width * value / 100)
    if fill_width:
        cv2.rectangle(frame, (x, y), (x + fill_width, y + 14), color, -1)


def wrap_text(text, max_chars=78):
    """Wrap a short coaching sentence for the live panel and summary page."""
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) > max_chars and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]


def draw_dashboard(frame, result):
    """Render phase, count, reversible progress, measurements, and correction cue."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 150), BG, -1)
    cv2.addWeighted(overlay, 0.90, frame, 0.10, 0, frame)
    cv2.putText(frame, "FITVISION | LATERAL RAISE COACH", (18, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, WHITE, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Phase: {result['phase']}   Reps: {result['reps']}   Incomplete: {result['incomplete']}",
                (18, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.48, CYAN, 1, cv2.LINE_AA)
    cv2.putText(frame, f"Rep progress: {result['progress']}%", (18, 74),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, WHITE, 1, cv2.LINE_AA)
    draw_progress(frame, 215, 61, min(320, frame.shape[1] - 240), result["progress"])

    angle_text = "   ".join(
        f"{side[0].upper()} raise {value:.0f}"
        + (f" / off-side {result['arm_directions'][side]:.0f} deg"
           if result["arm_directions"].get(side) is not None
           and np.isfinite(result["arm_directions"][side]) else "")
        for side, value in result["raise_angles"].items()
        if value is not None and np.isfinite(value)
    )
    cv2.putText(frame, angle_text or "Raise angles: not available", (18, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.43, WHITE, 1, cv2.LINE_AA)

    status_color = GREEN if result["last_score"] is not None and result["last_score"] >= ALERT_THRESHOLD else YELLOW
    for index, line in enumerate(wrap_text(result["feedback"], 92)[:2]):
        cv2.putText(frame, line, (18, 120 + index * 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, status_color, 1, cv2.LINE_AA)

    if result["last_score"] is not None:
        score_text = f"Last rep: {result['last_score']:.0f}% (rule-based form score)"
        cv2.putText(frame, score_text, (frame.shape[1] - 350, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1, cv2.LINE_AA)
    cv2.putText(frame, "Q: stop", (frame.shape[1] - 90, frame.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, MUTED, 1, cv2.LINE_AA)
    return frame


def draw_centered(frame, text, y, scale, color, thickness=1):
    """Draw text centered horizontally on a summary image."""
    text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x = max(12, (frame.shape[1] - text_size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thickness, cv2.LINE_AA)


def make_summary_page(rep_results, average_score, below_threshold, page_number, page_size=6):
    """Create one navigable end-of-session summary page."""
    panel = np.zeros((760, 1000, 3), dtype=np.uint8)
    panel[:] = BG
    draw_centered(panel, "LATERAL RAISE | SESSION SUMMARY", 44, 0.78, WHITE, 2)
    if average_score is None:
        draw_centered(panel, "No full target-and-return reps were scored.", 95, 0.58, YELLOW, 1)
    else:
        draw_centered(panel, f"AVERAGE RULE-BASED SCORE: {average_score:.1f}%", 92, 0.70,
                      GREEN if average_score >= ALERT_THRESHOLD else YELLOW, 2)
        draw_centered(panel, f"Reps: {len(rep_results)} | Below {ALERT_THRESHOLD:.0f}%: {below_threshold}",
                      128, 0.48, WHITE, 1)

    start = page_number * page_size
    rows = rep_results[start:start + page_size]
    y = 185
    for rep in rows:
        score_color = GREEN if rep["score"] >= ALERT_THRESHOLD else YELLOW
        draw_centered(panel, f"REP {rep['rep']} | {rep['score']:.1f}%", y, 0.58, score_color, 2)
        y += 28
        for comment in rep["comments"][:2]:
            for line in wrap_text(comment, 96)[:2]:
                draw_centered(panel, line[:100], y, 0.39, WHITE, 1)
                y += 20
        y += 10

    total_pages = max(1, math.ceil(len(rep_results) / page_size))
    cv2.putText(panel, f"Page {page_number + 1}/{total_pages} | n: next | p: previous | q: close",
                (24, 735), cv2.FONT_HERSHEY_SIMPLEX, 0.52, MUTED, 1, cv2.LINE_AA)
    return panel


# ---------------------------------------------------------------------------
# CLI and application loop. This is the only entry point that owns the camera.
# ---------------------------------------------------------------------------

def choose_input():
    """Ask for webcam/video and analysis mode using the notebook's prompt style."""
    source_kind = ask_choice("Input source: webcam or video", ["webcam", "video"], "webcam")
    if source_kind == "webcam":
        source_text = input("Camera index (usually 0): ").strip() or "0"
    else:
        source_text = input("Video file path: ").strip().strip('"').strip("'")

    camera_view = ask_choice("Camera view", ["front", "diagonal", "side"], "front")
    raise_style = ask_choice("Raise style", ["two-arm", "single-arm"], "two-arm")
    working_side = ask_choice("Arm to score", ["left", "right", "auto"], "auto")
    return source_kind, source_text, camera_view, raise_style, working_side


def print_session_summary(rep_results, incomplete_count):
    """Print the final score and the most useful per-rep corrections."""
    if not rep_results:
        print("\nNo full lateral-raise reps were scored.")
        print(f"Incomplete attempts: {incomplete_count}")
        return None, 0

    average = float(np.mean([rep["score"] for rep in rep_results]))
    below = sum(rep["score"] < ALERT_THRESHOLD for rep in rep_results)
    print(f"\nSESSION SUMMARY | reps: {len(rep_results)} | average score: {average:.1f}%")
    print(f"Reps below {ALERT_THRESHOLD:.0f}%: {below} | incomplete attempts: {incomplete_count}")
    for rep in rep_results:
        message = " | ".join(rep["comments"][:2]) or "No major rule issue detected."
        print(f"Rep {rep['rep']}: {rep['score']:.1f}% | {message}")
        print("  Rule scores:", rep["rule_scores"])
        print("  Features:", rep["features"])
    return average, below


def main():
    """Configure, run pose inference, coach each rep, and show the session summary."""
    source_kind, source_text, camera_view, raise_style, requested_side = choose_input()
    source = int(source_text) if source_kind == "webcam" and source_text.isdigit() else source_text
    active_sides = ["left", "right"] if raise_style == "two-arm" else (
        [requested_side] if requested_side in {"left", "right"} else []
    )

    print(f"Setup: {source_kind} | {camera_view} view | {raise_style} | {requested_side} arm")
    print(f"Target excursion: {TARGET_RAISE_DEG:.0f} deg from calibrated arms-down baseline")
    print("Scores are rule-based heuristics, not validated form probabilities.")

    try:
        model_path = ensure_model_file()
    except Exception as exc:
        raise SystemExit(f"Could not prepare MediaPipe pose model: {exc}") from exc

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Could not open selected webcam/video source: {source_text}")
    if source_kind == "webcam":
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps < 1.0:
        fps = 30.0

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.40,
        min_pose_presence_confidence=0.40,
        min_tracking_confidence=0.40,
    )

    calibration = new_calibration(["left", "right"])
    baseline = None
    smoother = make_smoother()
    segmenter = None
    side_conf_history = {"left": [], "right": []}
    side_locked = raise_style == "two-arm" or requested_side in {"left", "right"}
    if raise_style == "two-arm":
        active_sides = ["left", "right"]
    elif requested_side in {"left", "right"}:
        active_sides = [requested_side]
    else:
        active_sides = []

    rep_results = []
    incomplete_count = 0
    latest_score = None
    latest_feedback = "Step into view facing the camera; hold your arms relaxed by your sides."
    latest_comments = []
    frame_index = 0
    last_timestamp_ms = -1
    last_media_time = -1.0
    last_valid_feature_time = None
    window_name = "FitVision | Lateral Raise Coach"
    detector = None

    try:
        detector = vision.PoseLandmarker.create_from_options(options)
        print("Coach is running. Press q in the video window to stop.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            height, width = frame.shape[:2]
            if width > 1280:
                scale = 1280.0 / width
                frame = cv2.resize(frame, (1280, int(height * scale)))
                height, width = frame.shape[:2]

            if source_kind == "webcam":
                frame_time = time.monotonic()
            else:
                media_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                candidate = media_ms / 1000.0 if np.isfinite(media_ms) and media_ms > 0 else frame_index / fps
                frame_time = candidate if candidate > last_media_time else frame_index / fps
                last_media_time = frame_time
            timestamp_ms = max(int(frame_time * 1000), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_image, timestamp_ms)
            row = None
            camera_hint = "Pose not detected. Step back and keep your upper body visible."
            tracking_reset = False

            if result.pose_landmarks:
                image_landmarks = result.pose_landmarks[0]
                world_landmarks = (
                    result.pose_world_landmarks[0]
                    if getattr(result, "pose_world_landmarks", None) else None
                )
                draw_pose(frame, image_landmarks)
                row = arm_frame_features(image_landmarks, width, height, world_landmarks)
                row["time_s"] = timestamp_ms / 1000.0
                row["frame"] = frame_index
                row = smooth_row(row, smoother)
                if side_locked and active_sides:
                    current_camera_hint = view_guidance(row, camera_view, active_sides)
                    if current_camera_hint is None:
                        if (segmenter is not None and segmenter["phase"] != "bottom"
                                and last_valid_feature_time is not None
                                and row["time_s"] - last_valid_feature_time > 0.75):
                            reset_segmenter(segmenter)
                            tracking_reset = True
                            latest_feedback = "Tracking was lost during the rep; it was not counted. Start again."
                        last_valid_feature_time = row["time_s"]

                if raise_style == "single-arm" and requested_side == "auto" and not side_locked:
                    for side in SIDE_IDS:
                        arm = row["arms"].get(side)
                        side_conf_history[side].append(arm["confidence"] if arm else 0.0)
                    if len(side_conf_history["left"]) >= AUTO_SIDE_FRAMES:
                        picked = max(SIDE_IDS, key=lambda name: float(np.mean(side_conf_history[name])))
                        active_sides = [picked]
                        side_locked = True
                        calibration = new_calibration(active_sides)
                        latest_feedback = f"Tracking the {picked} arm; hold it relaxed at your side."

                if side_locked and active_sides:
                    camera_hint = view_guidance(row, camera_view, active_sides)
                    if camera_hint is None:
                        if baseline is None:
                            baseline, latest_feedback = collect_calibration(row, active_sides, calibration)
                            if baseline is not None:
                                segmenter = new_segmenter(active_sides)
                                latest_feedback = "Calibration complete; raise smoothly toward shoulder height."
                        else:
                            scoring_row = make_scoring_row(row, active_sides, baseline, raise_style)
                            if segmenter is None:
                                segmenter = new_segmenter(active_sides)
                            attempt = segment_step(segmenter, scoring_row, row["time_s"])
                            if attempt is not None:
                                rep_result = score_rep(attempt, camera_view, raise_style,
                                                       active_sides, baseline)
                                if rep_result and rep_result["accepted"]:
                                    rep_result["rep"] = len(rep_results) + 1
                                    rep_results.append(rep_result)
                                    latest_score = rep_result["score"]
                                    latest_comments = rep_result["comments"]
                                    latest_feedback = (
                                        f"Rep {rep_result['rep']} | score {latest_score:.0f}%"
                                        + (" | needs correction" if latest_score < ALERT_THRESHOLD else " | good")
                                    )
                                    print(f"\n{latest_feedback}")
                                    for comment in latest_comments[:4]:
                                        print(" - " + comment)
                                    print("   Rule scores:", rep_result["rule_scores"])
                                    print("   Features:", rep_result["features"])
                                else:
                                    incomplete_count += 1
                                    latest_feedback = rep_result["comments"][0] if rep_result else "Rep could not be scored."
                                    latest_comments = [latest_feedback]
                                    print("\n" + latest_feedback)
                            else:
                                if not tracking_reset:
                                    latest_feedback = live_feedback(
                                        scoring_row, active_sides, baseline, segmenter["phase"]
                                    )
                    else:
                        latest_feedback = camera_hint
                elif raise_style == "single-arm" and requested_side == "auto":
                    latest_feedback = f"Finding the clearer arm: {len(side_conf_history['left'])}/{AUTO_SIDE_FRAMES} frames."
                elif camera_hint:
                    latest_feedback = camera_hint

            if row is None:
                latest_feedback = camera_hint

            if (row is not None and side_locked and active_sides and baseline is not None
                    and all(row["arms"].get(side) is not None for side in active_sides)):
                scoring_row = make_scoring_row(row, active_sides, baseline, raise_style)
                progress = progress_percent(scoring_row, active_sides)
                phase = segmenter["phase"] if segmenter else "bottom"
                current_angles = {
                    side: scoring_row["arms"][side]["raise_delta_deg"] for side in active_sides
                }
                current_directions = {
                    side: scoring_row["arms"][side]["arm_plane_angle_deg"]
                    for side in active_sides
                }
            else:
                progress, phase, current_angles, current_directions = 0, "calibration", {}, {}

            display_result = {
                "phase": phase,
                "reps": len(rep_results),
                "incomplete": incomplete_count,
                "progress": progress,
                "raise_angles": current_angles,
                "arm_directions": current_directions,
                "last_score": latest_score,
                "feedback": latest_feedback,
            }
            draw_dashboard(frame, display_result)
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_index += 1
    finally:
        capture.release()
        if detector is not None:
            detector.close()
        cv2.destroyAllWindows()

    average, below_threshold = print_session_summary(rep_results, incomplete_count)
    page_size = 6
    total_pages = max(1, math.ceil(len(rep_results) / page_size))
    page_number = 0
    while True:
        cv2.imshow(window_name, make_summary_page(
            rep_results, average, below_threshold, page_number, page_size
        ))
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("n"):
            page_number = (page_number + 1) % total_pages
        elif key == ord("p"):
            page_number = (page_number - 1) % total_pages
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

