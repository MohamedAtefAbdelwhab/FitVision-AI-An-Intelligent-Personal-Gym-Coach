"""
ABS One-Side Bend Form Coach (3D, any camera angle)

Rule-based rep coach using MediaPipe Pose Landmarker 3D world landmarks.
One rep = from upright, bend to the WORKING side, then come back upright.
Choose the working side at start-up: left, right, or auto (the first clear
bend decides). Bending to the other side is never counted as a rep.

Rules: bend depth, full return, controlled tempo, same range every rep,
hips still and level, shoulders in line, no twisting, no forward/back lean.

FILM FROM THE FRONT, with the legs visible. Forward bending, knee bending,
stepping, hips swaying and the weight drifting are measured in the picture.

Press q in the video window to stop and see the summary.
Summary screen keys: n = next page, p = previous page, q = close.
"""

import time
import math
import zipfile
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# CONFIGURATION
# ==========================================

EXERCISE_NAME = "ABS ONE-SIDE BEND"
WINDOW_NAME = "ABS One-Side Bend Coach"
CAMERA_VIEW = "3D"

MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

ALERT_THRESHOLD = 60.0          # reps below this are flagged
LOW_DEPTH_SCORE_CAP = 55.0      # rep score cap when a side is too shallow
MIRROR_WEBCAM = True            # mirror webcam so LEFT/RIGHT match your body

# Landmarks used: shoulders + hips for everything, ankles for hip shift only
TORSO_IDS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_hip": 23, "right_hip": 24,
}
ANKLE_IDS = {"left_ankle": 27, "right_ankle": 28}
VISIBILITY_THRESHOLD = 0.7
ANKLE_VISIBILITY = 0.5          # below this the hip-shift rule is skipped

# Rolling neutral reference (no calibration step): median of the last
# N frames spent upright. Removes natural posture / camera-tilt offsets.
NEUTRAL_WINDOW = 30
NEUTRAL_MIN_FRAMES = 10         # upright frames needed before bends are scored
NEUTRAL_GATE = 8.0              # degrees: "upright enough" before the reference exists

# Movement detection (side lean angle, degrees from upright)
START_BEND_THRESHOLD = 3.0
RETURN_THRESHOLD = 1.5
# Smoothing is defined as a time constant (seconds), so it behaves the same at
# any frame rate. These equal the old per-frame alphas (0.25 / 0.4) at 30 fps.
SIDE_LEAN_TAU = 0.116

# 3D estimates are noisy: smooth every metric, and judge a bend by a high
# percentile of its frames instead of its single worst frame.
METRIC_SMOOTHING_TAU = 0.065
FAULT_PERCENTILE = 85
DEPTH_PERCENTILE = 95           # bend depth = high percentile, not one noisy frame

# Body left->right axis. The hips are only ~26 cm apart and MediaPipe depth (z)
# is its noisiest coordinate, so the raw hip line swings by 10-20 deg from frame
# to frame. The axis is smoothed over time, and a sudden reversal is treated as
# MediaPipe swapping its left/right labels (common in back views).
AXIS_TAU = 0.5                  # seconds
AXIS_FLIP_DOT = -0.2            # raw axis this far from the smoothed one = label swap
AXIS_RESET_GAP = 1.0            # seconds without a valid pose -> start the axis over

# One-side rep detection (degrees toward the working side)
MIN_BEND_DEG = 6.0              # smaller movements are not reps
REVERSAL_DEG = 4.0              # change of direction that means "coming back" / "going again"
MIN_BEND_DURATION = 0.6         # seconds; anything shorter is a wobble
WRONG_SIDE_DEG = 10.0           # lean to the non-working side that triggers a warning
AUTO_LOCK_DEG = 8.0             # "auto": first bend this deep chooses the working side

# Leaning forward instead of bending sideways
FWD_EVENT_START = 25.0          # degrees of forward/back lean ...
FWD_EVENT_END = 12.0
FWD_EVENT_MAX_SIDE = 6.0        # ... while the side lean stays below this
FWD_EVENT_MIN_DURATION = 0.5    # seconds
FORWARD_ATTEMPT_SCORE = 25.0
REF_UPDATE_MAX_FWD = 15.0       # do not learn a forward-leaning posture as "upright"

# Rule ramps: (value that scores 0, value that scores 100).
# Calibrated on the GOOD videos (subjects 001, 006, 007, 008). Clean reps read:
#   depth 15-39 deg | shoulder tilt 6-23 | hip tilt 4-31 | hip shift 0.04-0.38
#   twist 2-38 | forward lean 2-50   (twist and forward lean come from 3D depth,
#   which is unreliable: they only count when very large; real forward leaning
#   is caught by the dedicated forward-lean detector instead)
DEPTH_RAMP = (4.0, 14.0)              # degrees of side lean
SHOULDER_TILT_RAMP = (42.0, 24.0)     # degrees beyond what the torso lean explains
# MediaPipe's 3D pelvis rolls together with the torso, so raw pelvis roll grows
# with bend depth. It is judged as a fraction of the bend depth instead, which
# does not punish deeper bends. Starting values are deliberately lenient:
# re-tune them from the "Calibration ranges" printed for your GOOD videos.
HIP_TILT_RATIO_RAMP = (1.60, 1.10)    # pelvis roll / bend depth
HIP_SHIFT_RAMP = (0.55, 0.35)         # torso lengths, hips relative to the feet
TWIST_RAMP = (60.0, 35.0)             # degrees of shoulders-vs-hips rotation
FORWARD_LEAN_RAMP = (85.0, 55.0)      # degrees of forward/back lean during a side bend
RETURN_RAMP = (0.60, 0.20)            # lean left over at the end / bend depth
TEMPO_RAMP = (0.7, 1.5)               # seconds for the whole rep (down + up)
CONSISTENCY_RAMP = (0.55, 0.20)       # depth difference from your earlier reps

# How hard the WEAKEST rule pulls the whole score down.
# final = weighted_average * (FLOOR + (1 - FLOOR) * weakest_rule_score)
WEAKEST_RULE_FLOOR = 0.35

# Picture-based rules (front view). Each value is a change from your own upright
# pose, so camera distance does not matter. (value scoring 0, value scoring 100)
TORSO_DROP_RAMP = (0.18, 0.08)        # torso looks shorter = bending forward
KNEE_DROP_RAMP = (0.10, 0.04)         # hips get lower = bending the knees
SWAY_RAMP = (0.16, 0.08)              # hips slide sideways, in torso lengths
FEET_RAMP = (0.30, 0.12)              # stance width changes, in torso lengths
ARM_IN_RAMP = (0.60, 0.30)            # weight hand moves in front of the body
ELBOW_RAMP = (50.0, 25.0)             # degrees of elbow bend on the weight arm
FRONT_VIEW_MIN_WIDTH = 0.40           # shoulder width / torso; below = not front view
WRONG_SIDE_SCORE = 25.0
RAW_2D = ("torso2d", "width2d", "leg2d", "hip_x", "stance", "reach_l", "reach_r")
MISTAKE_KEYS = ("torso_drop", "knee_drop", "sway", "feet",
                "arm_in_l", "arm_in_r", "elbow_l", "elbow_r")


def live_limit(ramp):
    """Live 'FIX' cue fires halfway between full score and zero score."""
    return (ramp[0] + ramp[1]) / 2.0


# ==========================================
# SETUP PROMPTS
# ==========================================

def ask_choice(prompt, choices, default):
    allowed = {item.lower() for item in choices}
    while True:
        value = input(
            f"{prompt} [{'/'.join(choices)}] (default: {default}): "
        ).strip().lower()
        value = value or default
        if value in allowed:
            return value
        print("Choose one of: " + ", ".join(choices))


def get_setup():
    source_kind = ask_choice(
        "Input source: webcam or video file", ["webcam", "video"], "webcam"
    )
    if source_kind == "webcam":
        camera_index = int(input("Camera index (usually 0): ").strip() or "0")
        video_path = None
    else:
        video_path = input("Video file path: ").strip().strip('"').strip("'")
        camera_index = None

    side = ask_choice(
        "Working side (your body's side)", ["left", "right", "auto"], "auto"
    )
    print(f"Setup: {source_kind} | {CAMERA_VIEW} view | side: {side}")
    print(f"Per-rep alert threshold: below {ALERT_THRESHOLD:.0f}%")
    return source_kind, camera_index, video_path, side


# ==========================================
# MODEL FILE
# ==========================================

def valid_task_file(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def ensure_model():
    if valid_task_file(MODEL_PATH):
        return

    temp_path = MODEL_PATH.with_suffix(".task.download")
    print("Downloading the official MediaPipe Pose Landmarker Lite model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temp_path)
        if not valid_task_file(temp_path):
            raise RuntimeError("The downloaded task file is incomplete or invalid.")
        temp_path.replace(MODEL_PATH)
    finally:
        if temp_path.exists():
            temp_path.unlink()


# ==========================================
# 3D MEASUREMENT (world landmarks: meters, origin at the hips)
# ==========================================

def clip01(value):
    return float(np.clip(value, 0.0, 1.0))


def ramp(value, zero_at, full_at):
    """0 at `zero_at`, 1 at `full_at`, linear in between (works either way)."""
    return clip01((value - zero_at) / (full_at - zero_at))


def angle_difference(current, baseline):
    return ((current - baseline + 180) % 360) - 180


def world_point(landmarks, index):
    p = landmarks[index]
    return np.array([p.x, p.y, p.z], dtype=float)


def visibility(landmarks, index):
    value = getattr(landmarks[index], "visibility", None)
    if value is None:           # world landmarks may leave visibility unset
        return 1.0
    return float(np.clip(value, 0.0, 1.0))


def ema_alpha(dt, tau):
    """Per-frame smoothing weight for a time constant `tau` (frame-rate independent)."""
    if dt is None or dt <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / max(tau, 1e-6))


def elevation(vector, up):
    """Signed angle of `vector` above the horizontal plane (degrees)."""
    horizontal = vector - float(vector @ up) * up
    return deg(float(vector @ up), float(np.linalg.norm(horizontal)))


def unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else None


def deg(y, x):
    return math.degrees(math.atan2(y, x))


SWAP_LR = {11: 12, 12: 11, 23: 24, 24: 23, 27: 28, 28: 27}


class BodyAxis:
    """Time-smoothed body left->right axis with left/right label-swap detection."""

    def __init__(self):
        self.lateral = None
        self.last_s = None
        self.swapped = False
        self.swaps = 0

    def reset(self):
        self.lateral, self.last_s, self.swapped = None, None, False

    def update(self, raw_lateral, now_s):
        """raw_lateral: unit horizontal hip vector using the CURRENT label mapping.
        Returns the smoothed axis (same orientation as the stored one)."""
        dt = None if self.last_s is None else now_s - self.last_s
        if dt is not None and dt > AXIS_RESET_GAP:
            self.lateral, dt = None, None
        self.last_s = now_s
        if self.lateral is None:
            self.lateral = raw_lateral
            return self.lateral
        a = ema_alpha(dt, AXIS_TAU)
        mixed = unit(a * raw_lateral + (1 - a) * self.lateral)
        if mixed is not None:
            self.lateral = mixed
        return self.lateral


def frame_features(world, image_landmarks, axis, now_s):
    """All angles are measured in a body frame built from the hips and the vertical,
    so yaw (where the camera stands around the person) does not matter; camera
    pitch/roll offsets are removed by the rolling neutral reference.
    `world` = 3D world landmarks (geometry), `image_landmarks` = visibility."""
    up = np.array([0.0, -1.0, 0.0])

    confidence = min(visibility(image_landmarks, i) for i in TORSO_IDS.values())
    if confidence < VISIBILITY_THRESHOLD:
        return {"confidence": confidence}      # too unreliable to touch the body axis
    if axis.last_s is not None and now_s - axis.last_s > AXIS_RESET_GAP:
        axis.reset()                           # person left the view: trust labels again

    def raw_lateral(mapping):
        lh = world_point(world, mapping.get(23, 23))
        rh = world_point(world, mapping.get(24, 24))
        pelvis = rh - lh
        return unit(pelvis - float(pelvis @ up) * up)

    # Keep left/right labels consistent over time: if MediaPipe swaps them, the
    # raw hip axis suddenly points the other way -> swap the labels back.
    mapping = SWAP_LR if axis.swapped else {}
    lat_raw = raw_lateral(mapping)
    if lat_raw is None:
        return None
    if axis.lateral is not None and float(lat_raw @ axis.lateral) < AXIS_FLIP_DOT:
        axis.swapped = not axis.swapped
        axis.swaps += 1
        mapping = SWAP_LR if axis.swapped else {}
        lat_raw = raw_lateral(mapping)
        if lat_raw is None:
            return None

    def wp(index):
        return world_point(world, mapping.get(index, index))

    ls, rs = wp(TORSO_IDS["left_shoulder"]), wp(TORSO_IDS["right_shoulder"])
    lh, rh = wp(TORSO_IDS["left_hip"]), wp(TORSO_IDS["right_hip"])

    shoulder_mid = (ls + rs) / 2
    hip_mid = (lh + rh) / 2
    torso = shoulder_mid - hip_mid
    torso_length = float(np.linalg.norm(torso))
    if torso_length < 1e-6:
        return None

    lateral = axis.update(lat_raw, now_s)              # smoothed, body left -> right
    forward = np.cross(up, lateral)                    # horizontal, toward the person's front

    t_lat, t_fwd, t_up = float(torso @ lateral), float(torso @ forward), float(torso @ up)
    # Out-of-plane angles: one direction of lean no longer inflates the other.
    side_lean = deg(t_lat, math.hypot(t_fwd, t_up))     # + = toward the person's right
    forward_lean = deg(t_fwd, math.hypot(t_lat, t_up))

    pelvis = rh - lh
    hip_roll = elevation(pelvis, up)

    shoulder_vec = rs - ls
    shoulder_roll = elevation(shoulder_vec, up)        # not inflated by twist
    # A rigid torso leaning by X degrees rolls the shoulder line by -X.
    # Only the EXTRA roll (dropping / shrugging one shoulder) is a mistake.
    shoulder_tilt_relative = angle_difference(shoulder_roll + side_lean, 0.0)

    # twist: shoulder line rotated away from the (smoothed) hip line around the vertical
    shoulder_flat = shoulder_vec - float(shoulder_vec @ up) * up
    twist = deg(float(np.cross(lateral, shoulder_flat) @ up), float(lateral @ shoulder_flat))

    # hip position over the feet (only if both ankles are visible)
    hip_offset = None
    la = visibility(image_landmarks, ANKLE_IDS["left_ankle"])
    ra = visibility(image_landmarks, ANKLE_IDS["right_ankle"])
    if min(la, ra) >= ANKLE_VISIBILITY:
        ankle_mid = (wp(ANKLE_IDS["left_ankle"]) + wp(ANKLE_IDS["right_ankle"])) / 2
        hip_offset = float((hip_mid - ankle_mid) @ lateral) / torso_length

    return {
        "side_lean": side_lean,
        "forward_lean": forward_lean,
        "hip_roll": hip_roll,
        "shoulder_tilt_relative": shoulder_tilt_relative,
        "twist": twist,
        "hip_offset": hip_offset,
        "torso_length": torso_length,
        "confidence": confidence,
    }


def picture_features(landmarks, width, height):
    """Raw 2D measurements in pixels. None when that body part is not visible."""
    def point(i):
        if visibility(landmarks, i) < 0.5:
            return None
        return np.array([landmarks[i].x * width, landmarks[i].y * height])

    out = dict.fromkeys(RAW_2D + ("elbow_l", "elbow_r"))
    ls, rs, lh, rh = point(11), point(12), point(23), point(24)
    if any(p is None for p in (ls, rs, lh, rh)):
        return out
    shoulder, hip = (ls + rs) / 2, (lh + rh) / 2
    out["torso2d"] = float(np.linalg.norm(shoulder - hip))
    out["width2d"] = float(abs(ls[0] - rs[0])) / max(out["torso2d"], 1e-6)

    feet = (point(27), point(28))
    ends = feet if all(p is not None for p in feet) else (point(25), point(26))
    if all(p is not None for p in ends):          # ankles, or knees if cut off
        base = (ends[0] + ends[1]) / 2
        out["leg2d"] = float(base[1] - hip[1])
        out["hip_x"] = float(hip[0] - base[0])
        out["stance"] = float(abs(ends[0][0] - ends[1][0]))

    for tag, ids, hip_side in (("l", (11, 13, 15), lh), ("r", (12, 14, 16), rh)):
        a, b, c = (point(i) for i in ids)
        if c is not None:
            out["reach_" + tag] = float((c[0] - hip[0]) * np.sign(hip_side[0] - hip[0]))
        if a is not None and b is not None and c is not None:
            u, v = a - b, c - b
            cos = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-6)
            out["elbow_" + tag] = 180.0 - math.degrees(math.acos(np.clip(cos, -1, 1)))
    return out


def picture_mistakes(row, reference):
    """Change from the upright pose. None = cannot be judged."""
    out = dict.fromkeys(MISTAKE_KEYS)
    torso = reference.median("torso2d")
    width = reference.median("width2d")
    if not torso or width is None or width < FRONT_VIEW_MIN_WIDTH:
        return out

    def usual(key):
        now, base = row.get(key), reference.median(key)
        return (None, None) if now is None or base is None else (now, base)

    now, base = usual("torso2d")
    if now is not None:
        out["torso_drop"] = max(0.0, 1.0 - now / base)
    now, base = usual("leg2d")
    if now is not None and base > 0:
        out["knee_drop"] = max(0.0, 1.0 - now / base)
    now, base = usual("hip_x")
    if now is not None:
        out["sway"] = abs(now - base) / torso
    now, base = usual("stance")
    if now is not None:
        out["feet"] = abs(now - base) / torso
    for tag in ("l", "r"):
        now, base = usual("reach_" + tag)
        if now is not None and base > 0:
            out["arm_in_" + tag] = max(0.0, 1.0 - now / base)
        out["elbow_" + tag] = row.get("elbow_" + tag)
    return out


# ==========================================
# NEUTRAL REFERENCE (rolling, automatic)
# ==========================================

class NeutralReference:
    """Remembers the posture while upright (side lean, forward lean, twist and
    hip position over the feet). Fills itself in the first frames and keeps
    adapting. No waiting, no calibration step."""

    def __init__(self):
        self.values = {k: deque(maxlen=NEUTRAL_WINDOW)
                       for k in ("side_lean", "forward_lean", "twist", "hip_offset",
                                 "hip_roll", "shoulder_tilt_relative") + RAW_2D}

    @property
    def ready(self):
        return len(self.values["side_lean"]) >= NEUTRAL_MIN_FRAMES

    def update(self, row):
        for key, queue in self.values.items():
            if row.get(key) is not None:
                queue.append(row[key])

    def median(self, key):
        queue = self.values[key]
        return float(np.median(queue)) if queue else None


def calculate_metrics(row, reference):
    side_ref = reference.median("side_lean") or 0.0
    forward_ref = reference.median("forward_lean") or 0.0
    twist_ref = reference.median("twist") or 0.0
    hip_ref = reference.median("hip_offset")
    hip_roll_ref = reference.median("hip_roll") or 0.0
    shoulder_ref = reference.median("shoulder_tilt_relative") or 0.0

    hip_shift = None
    if row["hip_offset"] is not None and hip_ref is not None:
        hip_shift = row["hip_offset"] - hip_ref

    return {
        "side_lean": angle_difference(row["side_lean"], side_ref),
        "shoulder_tilt_relative": angle_difference(row["shoulder_tilt_relative"], shoulder_ref),
        "hip_tilt": angle_difference(row["hip_roll"], hip_roll_ref),
        "hip_shift": hip_shift,                       # None when ankles are not visible
        "forward_lean": angle_difference(row["forward_lean"], forward_ref),
        "twist": angle_difference(row["twist"], twist_ref),
        **picture_mistakes(row, reference),
    }


class MetricSmoother:
    """Exponential smoothing for the noisy 3D metrics (side_lean has its own)."""

    def __init__(self, skip=("side_lean",)):
        self.state = {}
        self.skip = set(skip)

    def update(self, metrics, dt):
        alpha = ema_alpha(dt, METRIC_SMOOTHING_TAU)
        out = {}
        for key, value in metrics.items():
            if key in self.skip or value is None:
                out[key] = value
                if value is None:
                    self.state.pop(key, None)
                continue
            previous = self.state.get(key)
            current = value if previous is None else (
                alpha * value + (1 - alpha) * previous
            )
            self.state[key] = current
            out[key] = current
        return out


# ==========================================
# REP SCORING
# ==========================================

# (rule name, stat key, weight, ramp, English cue when missed)
RULES = [
    ("bend_depth", "depth", 0.30, DEPTH_RAMP,
     "Bend further to your working side."),
    ("full_return", "return_ratio", 0.15, RETURN_RAMP,
     "Come all the way back upright before the next rep."),
    ("tempo", "duration", 0.10, TEMPO_RAMP,
     "Slow down; bend and return with control."),
    ("consistency", "depth_change", 0.10, CONSISTENCY_RAMP,
     "Keep the same range on every rep."),
    ("no_forward_bend", "torso_drop", 0.12, TORSO_DROP_RAMP,
     "You are bending forward; bend straight to the side."),
    ("straight_knees", "knee_drop", 0.10, KNEE_DROP_RAMP,
     "Keep your legs straight; do not squat or bend the knees."),
    ("no_hip_sway", "sway", 0.10, SWAY_RAMP,
     "Do not push your hips out; bend from the waist."),
    ("feet_still", "feet", 0.08, FEET_RAMP,
     "Keep your feet still."),
    ("weight_beside_leg", "arm_in", 0.10, ARM_IN_RAMP,
     "Slide the weight down the side of your leg, not in front."),
    ("straight_arm", "elbow", 0.06, ELBOW_RAMP,
     "Keep your weight arm straight."),
    ("hip_shift", "hip_shift", 0.10, HIP_SHIFT_RAMP,
     "Keep your hips still; bend from your waist."),
    ("hip_tilt", "hip_tilt_ratio", 0.05, HIP_TILT_RATIO_RAMP,
     "Keep your hips level; avoid tipping the pelvis."),
    ("shoulder_tilt", "shoulder_tilt", 0.08, SHOULDER_TILT_RAMP,
     "Bend straight sideways; avoid dropping a shoulder."),
    ("torso_twist", "twist", 0.06, TWIST_RAMP,
     "Keep your chest facing forward; avoid twisting."),
    ("forward_lean", "forward_lean", 0.06, FORWARD_LEAN_RAMP,
     "Stay in one plane; do not lean forward or back."),
]


def score_rep(stats):
    """stats: values of one rep. None = not measurable, rule is skipped."""
    rules, comments = [], []
    weakest_name, weakest = None, 1.0
    for name, key, weight, (zero_at, full_at), text in RULES:
        if stats.get(key) is None:
            continue
        value = ramp(stats[key], zero_at, full_at)
        rules.append((name, value, weight))
        if value < weakest:
            weakest_name, weakest = name, value
        if value < 0.55:
            comments.append((value, text))

    weighted = sum(v * w for _, v, w in rules) / sum(w for _, _, w in rules)
    score = 100.0 * weighted * (WEAKEST_RULE_FLOOR + (1 - WEAKEST_RULE_FLOOR) * weakest)
    if stats["depth"] < DEPTH_RAMP[1] * 0.6:
        score = min(score, LOW_DEPTH_SCORE_CAP)

    features = {k: (None if v is None else round(v, 2)) for k, v in stats.items()}
    features["weakest_rule"] = weakest_name
    return {
        "kind": "rep",
        "score": float(score),
        "comments": [t for _, t in sorted(comments)],     # worst mistake first
        "rule_scores": {n: round(100.0 * v, 1) for n, v, _ in rules},
        "features": features,
    }


# ==========================================
# BEND / REP TRACKER
# ==========================================

FAULT_KEYS = ("shoulder_tilt", "hip_tilt", "hip_shift", "forward_lean", "twist")


class OneSideTracker:
    """upright -> bend to the working side -> back upright = one rep.
    A rep also ends if the person starts bending again before getting upright
    (it is then scored as an incomplete return)."""

    def __init__(self, side="auto"):
        self.side = None if side == "auto" else side.upper()
        self.active = False
        self.wrong_since = None
        self.wrong_counted = False
        self.wrong_bends = 0
        self.ignored = 0
        self.summaries = []

    @property
    def phase(self):
        if not self.active:
            return "upright"
        return "returning" if self.returning else "bending " + self.side.lower()

    @property
    def wrong_side_now(self):
        return self.wrong_since is not None

    def _signal(self, lean):
        return -lean if self.side == "LEFT" else lean     # + = working side

    def _start(self, now_s, d):
        self.active, self.returning = True, False
        self.start_s, self.peak, self.trough = now_s, d, d
        self.depths = []
        self.samples = {key: [] for key in FAULT_KEYS + ("torso_drop", "knee_drop", "sway",
                                                     "feet", "arm_in", "elbow")}

    def _accumulate(self, d, metrics):
        self.depths.append(d)
        values = {"shoulder_tilt": metrics["shoulder_tilt_relative"],
                  "hip_tilt": metrics["hip_tilt"], "hip_shift": metrics["hip_shift"],
                  "forward_lean": metrics["forward_lean"], "twist": metrics["twist"]}
        tag = "l" if self.side == "LEFT" else "r"         # the weight arm
        for key in ("torso_drop", "knee_drop", "sway", "feet"):
            values[key] = metrics.get(key)
        values["arm_in"] = metrics.get("arm_in_" + tag)
        values["elbow"] = metrics.get("elbow_" + tag)
        for key, value in values.items():
            if value is not None:
                self.samples[key].append(abs(value))

    def _finish(self, now_s, residual):
        self.active = False
        duration = now_s - self.start_s
        depth = self.peak
        if len(self.depths) >= 5:
            depth = float(np.percentile(self.depths, DEPTH_PERCENTILE))
        if depth < MIN_BEND_DEG or duration < MIN_BEND_DURATION:
            self.ignored += 1
            return []

        out = {"depth": depth, "duration": duration,
               "return_ratio": clip01(max(residual, 0.0) / depth)}
        for key, values in self.samples.items():
            if values:
                out[key] = float(np.percentile(values, FAULT_PERCENTILE))
            else:
                out[key] = 0.0 if key in FAULT_KEYS and key != "hip_shift" else None
        out["hip_tilt_ratio"] = out["hip_tilt"] / max(depth, MIN_BEND_DEG)

        # compare with your own earlier reps (needs at least two)
        earlier = [b["depth"] for b in self.summaries]
        out["depth_change"] = None
        if len(earlier) >= 2:
            usual = float(np.median(earlier))
            out["depth_change"] = abs(depth - usual) / usual

        self.summaries.append(out)
        return [score_rep(out)]

    def step(self, now_s, lean, metrics):
        if self.side is None:                              # auto: wait for a clear bend
            if abs(lean) < AUTO_LOCK_DEG:
                return []
            self.side = "LEFT" if lean < 0 else "RIGHT"
            print(f"Working side detected: {self.side.lower()}")
        d = self._signal(lean)
        failed = []

        # wrong side: warn and count once per excursion, never a rep
        if d < -WRONG_SIDE_DEG:
            if self.wrong_since is None:
                self.wrong_since, self.wrong_counted = now_s, False
            elif not self.wrong_counted and now_s - self.wrong_since >= 0.5:
                self.wrong_bends += 1
                self.wrong_counted = True
                failed.append({
                    "kind": "wrong", "score": WRONG_SIDE_SCORE,
                    "comments": ["Bent to the wrong side."],
                    "rule_scores": {"working_side": 0.0}, "features": {"kind": "wrong"}})
        elif d > -WRONG_SIDE_DEG / 2:
            self.wrong_since = None

        reps = failed
        if not self.active:
            if d > START_BEND_THRESHOLD:
                self._start(now_s, d)
                self._accumulate(d, metrics)
            return reps

        self._accumulate(d, metrics)
        if not self.returning:
            self.peak = max(self.peak, d)
            if d <= RETURN_THRESHOLD:
                reps = self._finish(now_s, d)
            elif self.peak >= MIN_BEND_DEG and d < self.peak - REVERSAL_DEG:
                self.returning, self.trough = True, d
        else:
            self.trough = min(self.trough, d)
            if d <= RETURN_THRESHOLD:
                reps = self._finish(now_s, d)
            elif d > self.trough + REVERSAL_DEG:           # went down again too early
                reps = self._finish(now_s, self.trough)
                self._start(now_s, d)
                self._accumulate(d, metrics)
        return reps

    def flush_all(self, now_s):
        """End of video: score a rep that already reached depth and is coming back."""
        if self.active and self.returning:
            return self._finish(now_s, self.trough)
        self.active = False
        return []


class ForwardLeanDetector:
    """Spots leaning forward/back while the side lean stays small: the opposite of
    a side bend. Each sustained event is scored as one bad attempt."""

    def __init__(self):
        self.t0 = None
        self.peak = 0.0

    @property
    def active(self):
        return self.t0 is not None

    def step(self, now_s, forward_lean, side_lean, bend_active):
        fwd, side = abs(forward_lean), abs(side_lean)

        if self.t0 is None:
            if fwd > FWD_EVENT_START and side < FWD_EVENT_MAX_SIDE and not bend_active:
                self.t0, self.peak = now_s, fwd
            return None

        if fwd >= FWD_EVENT_END and side < FWD_EVENT_MAX_SIDE and not bend_active:
            self.peak = max(self.peak, fwd)
            return None

        # event over (lean released, or a real side bend took over)
        duration, peak = now_s - self.t0, self.peak
        self.t0, self.peak = None, 0.0
        if duration >= FWD_EVENT_MIN_DURATION:
            return forward_attempt(peak, duration)
        return None


def forward_attempt(peak, duration):
    print(f"  Forward lean: {peak:.0f} deg for {duration:.2f}s (no side bend)")
    return {
        "kind": "forward",
        "score": FORWARD_ATTEMPT_SCORE,
        "comments": ["Leaning forward instead of bending sideways."],
        "rule_scores": {"forward_lean": 0.0},
        "features": {"kind": "forward", "forward_lean_deg": round(peak, 1),
                     "duration_s": round(duration, 2)},
    }


KIND_TAG = {"rep": "", "wrong": " (wrong side)", "forward": " (leaning forward)"}


def register_reps(new_reps, rep_results):
    """Number, store and print new reps. Returns (score, comments, status) of the last."""
    latest = None
    for rep in new_reps:
        rep["rep"] = len(rep_results) + 1
        rep_results.append(rep)
        verdict = "NEEDS CORRECTION" if rep["score"] < ALERT_THRESHOLD else "GOOD"
        status = f"REP {rep['rep']} | FORM SCORE: {rep['score']:.0f}% | {verdict}"
        print(f"\n{status}{KIND_TAG.get(rep['kind'], '')}")
        if rep["comments"]:
            for comment in rep["comments"]:
                print(" - " + comment)
        else:
            print(" - No major rule issue detected.")
        print("   Rule scores:", rep["rule_scores"])
        print("   Features:", rep["features"])
        latest = (rep["score"], rep["comments"], status)
    return latest


def diagnose_no_reps(diag, wrong_bends):
    """Plain-English reason when a video produced no rep at all."""
    if diag["pose"] == 0:
        return "No person was detected. Keep your full body in view."
    if diag["valid"] < 0.3 * diag["pose"]:
        return "Shoulders and hips were not clearly visible for most of the video."
    side, fwd = diag["max_side"], diag["max_fwd"]
    if side < MIN_BEND_DEG:
        text = (f"Side bends were too small: the deepest side lean was only {side:.0f} deg "
                f"(a good bend reaches {DEPTH_RAMP[1]:.0f}+ deg).")
        if fwd > FWD_EVENT_START:
            text += f" The torso moved {fwd:.0f} deg forward/back instead."
        return text
    if fwd > 1.5 * side and fwd > FWD_EVENT_START:
        return f"Leaning forward ({fwd:.0f} deg) instead of bending sideways ({side:.0f} deg)."
    return ("No complete rep found. Bend to your working side and return upright "
            f"(bends to the other side seen: {wrong_bends}).")


# ==========================================
# DRAWING
# ==========================================

POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28)
]


def draw_pose(frame, landmarks, mirror=False):
    height, width = frame.shape[:2]

    def px(p):
        x = (1.0 - p.x) if mirror else p.x
        return (int(x * width), int(p.y * height))

    for start, end in POSE_PAIRS:
        a, b = landmarks[start], landmarks[end]
        if min(getattr(a, "visibility", 1.0), getattr(b, "visibility", 1.0)) >= 0.25:
            cv2.line(frame, px(a), px(b), (40, 220, 40), 2)
    for point in landmarks:
        if getattr(point, "visibility", 1.0) >= 0.25:
            cv2.circle(frame, px(point), 3, (40, 80, 255), -1)


def draw_centered(frame, text, y, font_scale, color, thickness=2):
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
    x = max(8, (frame.shape[1] - size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness)


HEADER_HEIGHT = 170
MIN_CANVAS_WIDTH = 720
MAX_VIDEO_W, MAX_VIDEO_H = 960, 640


def fit_frame(frame):
    """Shrink (never stretch) so any video, portrait or landscape, fits the screen."""
    h, w = frame.shape[:2]
    scale = min(MAX_VIDEO_W / w, MAX_VIDEO_H / h, 1.0)
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    return frame


def render(frame, camera_line, phase_line, status, status_color,
           comments, comments_are_live):
    """Header band sits ABOVE the video so it never hides the person."""
    h, w = frame.shape[:2]
    canvas_w = max(w, MIN_CANVAS_WIDTH)
    canvas = np.zeros((HEADER_HEIGHT + h, canvas_w, 3), dtype=np.uint8)
    canvas[:HEADER_HEIGHT] = (12, 12, 12)
    x0 = (canvas_w - w) // 2
    canvas[HEADER_HEIGHT:, x0:x0 + w] = frame

    cv2.putText(canvas, camera_line, (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
    cv2.putText(canvas, phase_line, (12, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
    draw_centered(canvas, status[:58], 96, 0.72, status_color, 2)
    for idx, comment in enumerate(comments[:2]):
        text = ("FIX: " + comment)[:82] if comments_are_live else comment[:82]
        draw_centered(canvas, text, 128 + idx * 23, 0.43, (0, 0, 255),
                      2 if comments_are_live else 1)
    return canvas


def wrap_summary(text, max_chars=92):
    words = text.split()
    lines = []
    current = ""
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


PAGE_SIZE = 6


def make_summary_page(page_number, rep_results, video_average, below_threshold, reason=None):
    panel = np.zeros((780, 1000, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (1000, 145), (18, 18, 18), -1)
    draw_centered(panel, f"{EXERCISE_NAME} | VIDEO REVIEW", 38, 0.76, (255, 255, 255), 2)

    if video_average is None:
        draw_centered(panel, "VIDEO RESULT: NO VALID REPS", 78, 0.82, (0, 0, 255), 2)
        for i, line in enumerate(wrap_summary(reason or "No rep was found.", 95)[:2]):
            draw_centered(panel, line, 108 + i * 22, 0.50, (230, 230, 230), 1)
    else:
        avg_color = (0, 220, 0) if video_average >= ALERT_THRESHOLD else (0, 190, 255)
        draw_centered(panel, f"VIDEO AVERAGE: {video_average:.1f}%", 83, 0.82, avg_color, 2)
        draw_centered(
            panel,
            f"Completed reps: {len(rep_results)} | Below {ALERT_THRESHOLD:.0f}%: {below_threshold}",
            122, 0.50, (230, 230, 230), 1
        )

    start = page_number * PAGE_SIZE
    y = 180
    for row in rep_results[start:start + PAGE_SIZE]:
        color = (0, 220, 0) if row["score"] >= ALERT_THRESHOLD else (0, 190, 255)
        draw_centered(panel, f"REP {row['rep']}{KIND_TAG.get(row['kind'], '')}  |  "
                             f"FORM SCORE: {row['score']:.1f}%", y, 0.62, color, 2)
        y += 27
        comments = row["comments"] or ["No major rule issue detected."]
        for comment in comments[:2]:
            for line in wrap_summary(comment, 100):
                draw_centered(panel, line[:105], y, 0.41, (235, 235, 235), 1)
                y += 20
        y += 8

    total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
    cv2.putText(panel,
                f"Page {page_number + 1}/{total_pages}  |  n: next  p: previous  q: close",
                (28, 755), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1)
    return panel


# ==========================================
# MAIN
# ==========================================

def main():
    source_kind, camera_index, video_path, side = get_setup()
    ensure_model()
    print("MediaPipe:", mp.__version__)
    print("Pose model:", MODEL_PATH)

    capture = cv2.VideoCapture(camera_index if source_kind == "webcam" else video_path)
    if not capture.isOpened():
        raise RuntimeError("Could not open the selected webcam or video file.")

    if source_kind == "webcam":
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    elif hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)  # phone videos: honour rotation

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps < 1.0:
        fps = 30.0

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    try:
        landmarker = vision.PoseLandmarker.create_from_options(options)
    except Exception as exc:
        capture.release()
        cv2.destroyAllWindows()
        raise RuntimeError(
            "Pose Landmarker initialization failed. "
            f"Delete {MODEL_PATH} and run again to re-download the model."
        ) from exc

    # State
    tracker = OneSideTracker(side)
    rep_results = []

    reference = NeutralReference()
    forward_detector = ForwardLeanDetector()
    diag = {"frames": 0, "pose": 0, "valid": 0, "max_side": 0.0, "max_fwd": 0.0}
    metric_smoother = MetricSmoother()
    smoothed_lean = None
    body_axis = BodyAxis()
    prev_valid_s = None

    frame_index = 0
    last_timestamp_ms = -1
    next_frame_time = None      # playback schedule (video files)
    proc_fps = None             # measured processing speed
    t0 = time.time()

    latest_status = "Stand upright, then bend to one side."
    latest_comments = []
    latest_score = None
    instant_comment = ""
    instant_comment_until = -1

    print("Coach is running. Press q to stop.")

    try:
        with landmarker as detector:
            while True:
                loop_start = time.time()

                if source_kind == "video":
                    source_line = f"Camera: {CAMERA_VIEW} | Video {fps:.0f} fps"
                    if proc_fps is not None:
                        source_line += f" | Processing {proc_fps:.0f} fps"
                        if proc_fps < fps:
                            source_line += " (PC cannot keep up)"
                else:
                    source_line = f"Camera: {CAMERA_VIEW} (any angle) | Source: {source_kind}"

                ok, frame = capture.read()
                if not ok:
                    break
                diag["frames"] += 1

                frame = fit_frame(frame)

                # Webcam: real time. Video file: video time (not processing speed).
                if source_kind == "webcam":
                    timestamp_ms = int((time.time() - t0) * 1000.0)
                else:
                    timestamp_ms = int(frame_index * 1000.0 / fps)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                now_s = timestamp_ms / 1000.0

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, timestamp_ms)

                # Detect on the TRUE image (correct left/right labels), then mirror
                # only what the person sees so the webcam feels like a mirror.
                display_mirror = source_kind == "webcam" and MIRROR_WEBCAM
                if display_mirror:
                    frame = cv2.flip(frame, 1)

                if result.pose_landmarks and result.pose_world_landmarks:
                    landmarks = result.pose_landmarks[0]
                    world = result.pose_world_landmarks[0]
                    draw_pose(frame, landmarks, mirror=display_mirror)

                    row = frame_features(world, landmarks, body_axis, now_s)
                    if row is not None:
                        row.update(picture_features(landmarks, frame.shape[1], frame.shape[0]))
                    valid = row is not None and row["confidence"] >= VISIBILITY_THRESHOLD
                    dt = None if prev_valid_s is None else now_s - prev_valid_s
                    if valid:
                        prev_valid_s = now_s
                    diag["pose"] += 1
                    diag["valid"] += int(valid)

                    # ---------- movement / reps ----------
                    metrics = calculate_metrics(row, reference) if valid else None
                    if metrics is not None:
                        metrics = metric_smoother.update(metrics, dt)

                    if metrics is not None:
                        raw = metrics["side_lean"]
                        if smoothed_lean is None:
                            smoothed_lean = raw
                        else:
                            lean_alpha = ema_alpha(dt, SIDE_LEAN_TAU)
                            smoothed_lean = (
                                lean_alpha * raw
                                + (1 - lean_alpha) * smoothed_lean
                            )

                        # upright frames keep the rolling reference fresh
                        gate = START_BEND_THRESHOLD if reference.ready else NEUTRAL_GATE
                        fwd_ok = (not reference.ready) or abs(metrics["forward_lean"]) < REF_UPDATE_MAX_FWD
                        if not tracker.active and abs(smoothed_lean) < gate and fwd_ok:
                            reference.update(row)
                        if reference.ready:
                            diag["max_side"] = max(diag["max_side"], abs(smoothed_lean))
                            diag["max_fwd"] = max(diag["max_fwd"], abs(metrics["forward_lean"]))

                        # no scoring until the upright reference exists
                        new_reps = []
                        if reference.ready:
                            new_reps = tracker.step(now_s, smoothed_lean, metrics)

                        forward_rep = forward_detector.step(
                            now_s, metrics["forward_lean"], smoothed_lean,
                            tracker.active
                        )
                        if forward_rep is not None:
                            new_reps.append(forward_rep)

                        latest = register_reps(new_reps, rep_results)
                        if latest is not None:
                            latest_score, latest_comments, latest_status = latest

                        # ---------- live cue (while a bend is in progress) ----------
                        live_cue = None
                        if forward_detector.active:
                            live_cue = "Bend sideways; do not lean forward."
                        elif tracker.wrong_side_now:
                            live_cue = "Wrong side; stay between upright and your working side."
                        elif tracker.active and (metrics["torso_drop"] or 0) > live_limit(TORSO_DROP_RAMP):
                            live_cue = "Do not bend forward."
                        elif tracker.active and (metrics["knee_drop"] or 0) > live_limit(KNEE_DROP_RAMP):
                            live_cue = "Keep your legs straight."
                        elif tracker.active and (metrics["sway"] or 0) > live_limit(SWAY_RAMP):
                            live_cue = "Do not push your hips out."
                        elif tracker.active:
                            hip_shift = metrics["hip_shift"]
                            if hip_shift is not None and abs(hip_shift) > live_limit(HIP_SHIFT_RAMP):
                                live_cue = "Keep your hips still; bend from your waist."
                            elif (abs(metrics["hip_tilt"]) / max(abs(smoothed_lean), MIN_BEND_DEG)
                                  > live_limit(HIP_TILT_RATIO_RAMP)):
                                live_cue = "Keep your hips level."
                            elif abs(metrics["twist"]) > live_limit(TWIST_RAMP):
                                live_cue = "Keep your chest facing forward; avoid twisting."
                            elif abs(metrics["forward_lean"]) > live_limit(FORWARD_LEAN_RAMP):
                                live_cue = "Stay in one plane; do not lean forward or back."
                            elif abs(metrics["shoulder_tilt_relative"]) > live_limit(SHOULDER_TILT_RAMP):
                                live_cue = "Bend straight sideways; avoid dropping a shoulder."

                        if live_cue:
                            instant_comment = live_cue
                            instant_comment_until = frame_index + 20
                        elif frame_index > instant_comment_until:
                            instant_comment = ""

                    # ---------- header ----------
                    if not valid:
                        phase_text = "pose not visible"
                        shown_status = "Keep shoulders and hips fully visible."
                    elif not reference.ready and not rep_results:
                        phase_text = "getting ready"
                        shown_status = "Stand upright to start."
                    else:
                        phase_text = tracker.phase
                        shown_status = latest_status

                    status_color = (
                        (0, 220, 0)
                        if latest_score is not None and latest_score >= ALERT_THRESHOLD
                        and valid and reference.ready
                        else (0, 190, 255)
                    )
                    visible_comments = [instant_comment] if instant_comment else latest_comments[:2]
                    display = render(
                        frame,
                        source_line,
                        f"Phase: {phase_text} | Reps: {len(rep_results)}",
                        shown_status, status_color,
                        visible_comments, bool(instant_comment),
                    )

                else:
                    display = render(
                        frame,
                        source_line,
                        f"Phase: no pose | Reps: {len(rep_results)}",
                        "Pose not detected.", (0, 190, 255),
                        ["Step back and keep your full body visible."], False,
                    )

                cv2.imshow(WINDOW_NAME, display)

                # How fast is this computer processing frames?
                elapsed = max(1e-3, time.time() - loop_start)
                instant_fps = 1.0 / elapsed
                proc_fps = instant_fps if proc_fps is None else 0.9 * proc_fps + 0.1 * instant_fps

                # Video files: pace playback to the video's own frame rate on a
                # fixed schedule. If processing is slower than the schedule there
                # is nothing to wait for, so the speed setting cannot slow it down.
                delay_ms = 1
                if source_kind == "video":
                    now = time.time()
                    if next_frame_time is None:
                        next_frame_time = now
                    next_frame_time += 1.0 / fps
                    if next_frame_time < now - 0.5:
                        next_frame_time = now          # fell far behind: resync
                    delay_ms = max(1, int((next_frame_time - now) * 1000))
                if cv2.waitKey(delay_ms) & 0xFF == ord("q"):
                    break
                frame_index += 1
    finally:
        capture.release()

    latest = register_reps(tracker.flush_all(last_timestamp_ms / 1000.0), rep_results)

    # ==========================================
    # VIDEO SUMMARY
    # ==========================================

    print(f"\nDiagnostics: frames={diag['frames']} pose={diag['pose']} valid={diag['valid']} | "
          f"max side lean={diag['max_side']:.1f} deg | max forward lean={diag['max_fwd']:.1f} deg | "
          f"working side: {(tracker.side or 'not detected').lower()} | "
          f"wrong-side bends {tracker.wrong_bends} | short movements ignored {tracker.ignored} | "
          f"left/right label swaps fixed {body_axis.swaps}")

    # Ranges seen in this video's accepted bends: use them on GOOD videos to tune the ramps.
    if tracker.summaries:
        print("Calibration ranges (accepted bends):")
        for key in ("torso_drop", "knee_drop", "sway", "feet", "arm_in", "elbow", "depth", "duration", "return_ratio", "shoulder_tilt", "hip_tilt_ratio", "hip_shift", "twist", "forward_lean"):
            values = [b[key] for b in tracker.summaries if b.get(key) is not None]
            if values:
                print(f"  {key:15s} min {min(values):7.2f} | median {float(np.median(values)):7.2f} | max {max(values):7.2f}")

    reason = None
    if rep_results:
        video_average = float(np.mean([r["score"] for r in rep_results]))
        below_threshold = sum(r["score"] < ALERT_THRESHOLD for r in rep_results)
        print(f"\nVIDEO SUMMARY | reps: {len(rep_results)} | average form score: {video_average:.1f}%")
        print(f"Reps below {ALERT_THRESHOLD:.0f}%: {below_threshold}")
        for r in rep_results:
            comments = " | ".join(r["comments"]) if r["comments"] else "No major rule issue detected."
            print(f"Rep {r['rep']}{KIND_TAG.get(r['kind'], '')}: FORM SCORE {r['score']:.1f}% | {comments}")
    else:
        video_average = None
        below_threshold = 0
        reason = diagnose_no_reps(diag, tracker.wrong_bends)
        print("\nVIDEO RESULT: NO VALID REPS")
        print(reason)

    total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_number = 0
    while True:
        cv2.imshow(WINDOW_NAME,
                   make_summary_page(page_number, rep_results, video_average,
                                     below_threshold, reason))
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
