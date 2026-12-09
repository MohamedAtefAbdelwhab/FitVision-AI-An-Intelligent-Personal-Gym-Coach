"""Biceps Curl Form Coach

Rule-based rep coach using MediaPipe Pose Landmarker (no ML training, no datasets).
Run:   python biceps_curl.py
Needs: pip install mediapipe opencv-python numpy
Keys:  q = stop and show summary | n / p = next / previous summary page
"""

# ===== Setup: model download =====
from pathlib import Path
import time
import urllib.request
import zipfile

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

def valid_task_file(path):
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False

if not valid_task_file(MODEL_PATH):
    temp_path = MODEL_PATH.with_suffix(".task.download")
    print("Downloading or refreshing the official MediaPipe Pose Landmarker Lite task model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, temp_path)
        if not valid_task_file(temp_path):
            raise RuntimeError("The downloaded task file is incomplete or invalid.")
        temp_path.replace(MODEL_PATH)
    finally:
        if temp_path.exists():
            temp_path.unlink()

print("MediaPipe:", mp.__version__)
print("Pose model:", MODEL_PATH)


# ===== Choices =====
def ask_choice(prompt, choices, default):
    allowed = {item.lower() for item in choices}
    while True:
        value = input(f"{prompt} [{'/'.join(choices)}] (default: {default}): ").strip().lower()
        value = value or default
        if value in allowed:
            return value
        print("Choose one of: " + ", ".join(choices))

SOURCE_KIND = ask_choice("Input source: webcam or video file", ["webcam", "video"], "webcam")
if SOURCE_KIND == "webcam":
    CAMERA_INDEX = int(input("Camera index (usually 0): ").strip() or "0")
    VIDEO_PATH = None
else:
    VIDEO_PATH = input("Video file path: ").strip().strip('"').strip("'")
    CAMERA_INDEX = None

CAMERA_VIEW = ask_choice("Camera view", ["side", "diagonal", "front"], "diagonal")
CURL_STYLE = ask_choice("Curl style", ["two-arm", "single-arm"], "two-arm")
WORKING_SIDE = ask_choice("Arm to score", ["left", "right", "auto"], "auto")
ALERT_THRESHOLD = 60.0
MIN_REP_DURATION = 0.40
MIN_REP_ROM = 45.0

# ---- STRICT COUNTING RULES (a curl is counted ONLY if all of these pass) ----
# Angles are the elbow angle: ~180 = arm straight, smaller = more curled.
START_MIN_ANGLE = 130.0        # arm must start (bottom) at least this straight
END_MIN_ANGLE = 125.0          # and come back down at least this straight
TOP_MAX_ANGLE = 90.0           # must curl up to this angle or less (quarter/half curls are NOT counted)
MAX_UPPER_ARM_ANGLE = 45.0     # hip-shoulder-elbow angle: bigger = elbow drifted away from the body
MAX_TRUNK_SWAY = 22.0          # degrees of body swing allowed during the rep (side/diagonal views)

print(f"Setup: {SOURCE_KIND} | {CAMERA_VIEW} view | {CURL_STYLE} | {WORKING_SIDE} arm")
print(f"Per-rep alert threshold: below {ALERT_THRESHOLD:.0f}%")


# ===== Rules and helpers =====
from collections import deque

POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28)
]

SIDE_IDS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26},
}

SMOOTH_WINDOW = 5
RETURN_TOL = 12.0
MAX_PREP_SECONDS = 1.5
AUTO_SIDE_FRAMES = 30
ARM_CONF_FOR_SYMMETRY = 0.50
JERK_SPEED_DEG_S = 800.0
SPEED_STRIDE = 2
# The counting gate already demands START_MIN_ANGLE -> TOP_MAX_ANGLE, so the cap uses the
# same span: a rep that is counted is never also capped (elbow_range still scores depth).
LOW_ROM_DEG = START_MIN_ANGLE - TOP_MAX_ANGLE
LOW_ROM_SCORE_CAP = 55.0
RESTART_DROP = 15.0         # elbow re-extension (deg) that means the next curl started before full extension
POSTURE_BASELINE_FRAMES = 30   # first valid frames that define "your upright" (removes camera tilt)
LIVE_ELBOW_RISE = 25.0         # live cue: upper arm moved this far from where the rep started
# single-arm + auto: follow whichever arm is curling (alternating dumbbell curls)
SWITCH_TRIGGER = 20.0          # other arm bent this much from its recent straightest ...
SWITCH_ACTIVE_STILL = 10.0     # ... while the scored arm stayed within this of its straightest

def point_xy(landmarks, index, width=1.0, height=1.0):
    point = landmarks[index]
    return np.array([point.x * width, point.y * height], dtype=float)

def point_xyz(landmarks, index):
    point = landmarks[index]
    return np.array([point.x, point.y, point.z], dtype=float)

def visibility(landmarks, index):
    return float(np.clip(getattr(landmarks[index], "visibility", 1.0), 0.0, 1.0))

def joint_angle(a, b, c):
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if denom < 1e-8:
        return np.nan
    cosine = np.clip(np.dot(u, v) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))

def side_confidence(landmarks, side):
    ids = SIDE_IDS[side]
    keypoints = [ids["shoulder"], ids["elbow"], ids["wrist"], ids["hip"]]
    return float(np.mean([visibility(landmarks, i) for i in keypoints]))

def arm_confidence(landmarks, side):
    ids = SIDE_IDS[side]
    return min(visibility(landmarks, ids["shoulder"]), visibility(landmarks, ids["elbow"]), visibility(landmarks, ids["wrist"]))

def frame_features(landmarks, side, frame_index, elapsed_s, width=1.0, height=1.0, world_landmarks=None):
    """Angles use 3D world landmarks (meters) when available; otherwise pixel-scaled 2D points.
    Visibility/confidence always comes from the image landmarks."""
    if world_landmarks is not None:
        P = lambda i: point_xyz(world_landmarks, i)
        vertical_up = np.array([0.0, -1.0, 0.0])
    else:
        P = lambda i: point_xy(landmarks, i, width, height)
        vertical_up = np.array([0.0, -1.0])

    ids = SIDE_IDS[side]
    shoulder, elbow, wrist = P(ids["shoulder"]), P(ids["elbow"]), P(ids["wrist"])
    hip, knee = P(ids["hip"]), P(ids["knee"])

    left_shoulder, right_shoulder = P(11), P(12)
    left_hip, right_hip = P(23), P(24)
    left_elbow = joint_angle(left_shoulder, P(13), P(15))
    right_elbow = joint_angle(right_shoulder, P(14), P(16))

    shoulder_mid = (left_shoulder + right_shoulder) / 2.0
    hip_mid = (left_hip + right_hip) / 2.0
    torso_vector = shoulder_mid - hip_mid
    torso_norm = float(np.linalg.norm(torso_vector))

    # SIGNED forward/back lean (+ one way, - the other). An unsigned angle folds at
    # vertical, so swinging from +8 to -8 deg would read as only 8 deg of sway.
    upper_arm_frontal = np.nan
    if torso_norm < 1e-8:
        trunk_lean = np.nan
    elif world_landmarks is not None:
        lateral = (right_shoulder - left_shoulder) + (right_hip - left_hip)
        lateral = lateral - float(lateral @ vertical_up) * vertical_up
        lat_norm = float(np.linalg.norm(lateral))
        if lat_norm < 1e-8:
            trunk_lean = np.nan
        else:
            lateral = lateral / lat_norm
            forward = np.cross(vertical_up, lateral)
            t_fwd, t_up, t_lat = (float(torso_vector @ forward), float(torso_vector @ vertical_up),
                                  float(torso_vector @ lateral))
            trunk_lean = float(np.degrees(np.arctan2(t_fwd, np.hypot(t_up, t_lat))))
            # Upper arm seen from the front only (forward/back component removed): elbow flaring
            # out to the side. The forward component lies along camera depth in a front view,
            # which is MediaPipe's noisiest axis.
            def frontal(v):
                return v - float(v @ forward) * forward
            upper_arm_frontal = joint_angle(shoulder + frontal(hip - shoulder), shoulder,
                                            shoulder + frontal(elbow - shoulder))
    else:
        # 2D: sign depends on which way the person faces, but stays consistent within a video.
        trunk_lean = float(np.degrees(np.arctan2(torso_vector[0], -torso_vector[1])))

    # Upper-arm angle: hip -> shoulder -> elbow. ~0-20 deg with elbows pinned; grows when the elbow swings forward.
    upper_arm_angle = joint_angle(hip, shoulder, elbow)
    if not np.isfinite(upper_arm_frontal):
        upper_arm_frontal = upper_arm_angle      # 2D image plane is already the frontal view

    # Image-plane shoulder line tilt, folded to 0..90 so left/right crossing does not wrap to ~180.
    ls_px, rs_px = point_xy(landmarks, 11, width, height), point_xy(landmarks, 12, width, height)
    raw_tilt = np.degrees(np.arctan2(rs_px[1] - ls_px[1], rs_px[0] - ls_px[0]))
    shoulder_tilt = float(abs((raw_tilt + 90.0) % 180.0 - 90.0))

    hip_angle = joint_angle(shoulder, hip, knee)

    confidence = min(
        visibility(landmarks, ids["shoulder"]),
        visibility(landmarks, ids["elbow"]),
        visibility(landmarks, ids["wrist"]),
        visibility(landmarks, ids["hip"]),
    )

    return {
        "frame": int(frame_index), "time_s": float(elapsed_s), "side": side,
        "elbow_angle": joint_angle(shoulder, elbow, wrist),
        "left_elbow_angle": left_elbow, "right_elbow_angle": right_elbow,
        "left_arm_conf": arm_confidence(landmarks, "left"),
        "right_arm_conf": arm_confidence(landmarks, "right"),
        "trunk_lean_deg": trunk_lean, "hip_angle_deg": hip_angle,
        "upper_arm_angle": upper_arm_angle, "upper_arm_frontal": upper_arm_frontal,
        "shoulder_tilt_deg": shoulder_tilt, "confidence": float(confidence),
    }

SMOOTH_KEYS = ["elbow_angle", "left_elbow_angle", "right_elbow_angle",
               "trunk_lean_deg", "hip_angle_deg", "upper_arm_angle", "upper_arm_frontal"]

def make_smoother():
    return {key: deque(maxlen=SMOOTH_WINDOW) for key in SMOOTH_KEYS}

def smooth_row(row, history):
    """Rolling median over the last SMOOTH_WINDOW frames to remove landmark jitter before thresholds."""
    for key in SMOOTH_KEYS:
        value = row[key]
        if np.isfinite(value):
            history[key].append(value)
        if history[key]:
            row[key] = float(np.median(history[key]))
    return row

def clip01(value):
    return float(np.clip(value, 0.0, 1.0))

def range_of_motion(values):
    """Same robust definition for every arm: 95th minus 5th percentile."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.nan
    return float(np.percentile(values, 95) - np.percentile(values, 5))

def elbow_position_values(rows, camera_view):
    """Side/diagonal: full hip-shoulder-elbow angle. Front: side flare only (depth is too noisy)."""
    key = "upper_arm_frontal" if camera_view == "front" else "upper_arm_angle"
    values = np.asarray([row[key] for row in rows], dtype=float)
    return values[np.isfinite(values)]

POSTURE_REF = None   # set from the first POSTURE_BASELINE_FRAMES frames in the main loop

def score_rep(samples, camera_view, curl_style, include_lowering=True):
    good = [row for row in samples if np.isfinite(row["elbow_angle"]) and row["confidence"] >= 0.30]
    if len(good) < 6:
        return None

    angles = np.asarray([row["elbow_angle"] for row in good], dtype=float)
    times = np.asarray([row["time_s"] for row in good], dtype=float)
    bottom_angle = float(np.percentile(angles, 95))
    top_angle = float(np.percentile(angles, 5))
    elbow_rom = float(bottom_angle - top_angle)

    trunk_values = np.asarray([row["trunk_lean_deg"] for row in good], dtype=float)
    trunk_values = trunk_values[np.isfinite(trunk_values)]
    trunk_mean = float(np.mean(trunk_values)) if len(trunk_values) else np.nan
    trunk_sway = float(np.ptp(trunk_values)) if len(trunk_values) else np.nan
    hip_values = np.asarray([row["hip_angle_deg"] for row in good], dtype=float)
    hip_values = hip_values[np.isfinite(hip_values)]
    hip_mean = float(np.mean(hip_values)) if len(hip_values) else np.nan
    shoulder_values = np.asarray([row["shoulder_tilt_deg"] for row in good], dtype=float)
    shoulder_values = shoulder_values[np.isfinite(shoulder_values)]
    shoulder_tilt_range = float(np.ptp(shoulder_values)) if len(shoulder_values) else np.nan

    top_index = int(np.nonzero(angles <= top_angle + 5.0)[0][-1])
    lowering_seconds = max(0.0, good[-1]["time_s"] - good[top_index]["time_s"])
    # Elbow drift: how much the upper arm swings away from the torso during the rep.
    elbow_drift = range_of_motion(elbow_position_values(good, camera_view))

    max_angle_speed = np.nan
    if len(angles) > SPEED_STRIDE:
        dt = times[SPEED_STRIDE:] - times[:-SPEED_STRIDE]
        valid_dt = dt > 1e-6
        if np.any(valid_dt):
            speeds = np.abs(angles[SPEED_STRIDE:] - angles[:-SPEED_STRIDE])[valid_dt] / dt[valid_dt]
            max_angle_speed = float(np.max(speeds))

    rules = []
    def add_rule(name, value, weight, comment):
        if np.isfinite(value):
            rules.append({"name": name, "score": clip01(value), "weight": float(weight), "comment": comment})

    rom_score = (
        0.40 * clip01((elbow_rom - 35.0) / 45.0)
        + 0.30 * clip01((bottom_angle - 120.0) / 30.0)
        + 0.30 * clip01((100.0 - top_angle) / 35.0)
    )
    add_rule("elbow_range", rom_score, 0.30,
             "Use a full range: extend your arm at the bottom, then curl all the way up.")

    if camera_view in {"side", "diagonal"} and np.isfinite(elbow_drift):
        drift_score = clip01((35.0 - elbow_drift) / 25.0)
        add_rule("elbow_stability", drift_score, 0.22,
                 "Keep your elbows pinned to your sides; do not let them swing forward.")

    if camera_view in {"side", "diagonal"} and np.isfinite(trunk_sway):
        stability_score = clip01((18.0 - trunk_sway) / 12.0)
        add_rule("torso_stability", stability_score, 0.18,
                 "Do not swing the weight up with your back; keep your torso still.")

    posture_offset = np.nan
    if np.isfinite(trunk_mean):
        posture_offset = abs(trunk_mean - (POSTURE_REF if POSTURE_REF is not None else 0.0))
    if camera_view in {"side", "diagonal"} and np.isfinite(posture_offset):
        posture_score = clip01((20.0 - posture_offset) / 10.0)
        add_rule("upright_posture", posture_score, 0.05,
                 "Stand tall; do not lean back or forward while curling.")

    if include_lowering:
        lowering_score = clip01(lowering_seconds / 0.70)
        add_rule("controlled_lowering", lowering_score, 0.12,
                 "Lower the weight slowly with control; do not drop it.")

    if np.isfinite(max_angle_speed):
        smoothness_score = clip01((JERK_SPEED_DEG_S - max_angle_speed) / (JERK_SPEED_DEG_S - 450.0))
        add_rule("smoothness", smoothness_score, 0.05,
                 "Move smoothly; avoid jerking the weight.")

    def visible_arm_values(side):
        return [row[f"{side}_elbow_angle"] for row in good
                if np.isfinite(row[f"{side}_elbow_angle"]) and row[f"{side}_arm_conf"] >= ARM_CONF_FOR_SYMMETRY]
    left_rom, right_rom = range_of_motion(visible_arm_values("left")), range_of_motion(visible_arm_values("right"))
    symmetry_difference = np.nan
    if curl_style == "two-arm" and camera_view in {"front", "diagonal"} and np.isfinite(left_rom) and np.isfinite(right_rom):
        symmetry_difference = abs(left_rom - right_rom) / max(left_rom, right_rom, 1.0)
        symmetry_score = clip01((0.55 - symmetry_difference) / 0.35)
        add_rule("side_to_side_range", symmetry_score, 0.10,
                 "Use a similar range on both arms; one arm is moving less than the other.")

    total_weight = sum(rule["weight"] for rule in rules)
    if total_weight <= 0:
        return None
    form_score = 100.0 * sum(rule["score"] * rule["weight"] for rule in rules) / total_weight

    low_rom = elbow_rom < LOW_ROM_DEG
    if low_rom:
        form_score = min(form_score, LOW_ROM_SCORE_CAP)

    comments = []
    for rule in rules:
        if rule["name"] == "elbow_range":
            clear_range_issue = low_rom or bottom_angle < 125.0 or top_angle > 90.0
            if clear_range_issue:
                comments.append(rule["comment"])
        elif rule["score"] < 0.55:
            comments.append(rule["comment"])

    return {
        "score": float(form_score), "comments": comments,
        "rule_scores": {rule["name"]: round(100.0 * rule["score"], 1) for rule in rules},
        "features": {
            "elbow_bottom_deg": round(bottom_angle, 1),
            "elbow_top_deg": round(top_angle, 1),
            "elbow_rom_deg": round(elbow_rom, 1),
            "trunk_lean_mean_deg": round(trunk_mean, 1) if np.isfinite(trunk_mean) else None,
            "posture_offset_deg": round(posture_offset, 1) if np.isfinite(posture_offset) else None,
            "trunk_sway_deg": round(trunk_sway, 1) if np.isfinite(trunk_sway) else None,
            "hip_angle_mean_deg": round(hip_mean, 1) if np.isfinite(hip_mean) else None,
            "elbow_drift_deg": round(elbow_drift, 1) if np.isfinite(elbow_drift) else None,
            "lowering_seconds": round(lowering_seconds, 2),
            "max_elbow_speed_deg_per_s": round(max_angle_speed, 1) if np.isfinite(max_angle_speed) else None,
            "shoulder_tilt_range_deg": round(shoulder_tilt_range, 1) if np.isfinite(shoulder_tilt_range) else None,
            "left_elbow_rom_deg": round(left_rom, 1) if np.isfinite(left_rom) else None,
            "right_elbow_rom_deg": round(right_rom, 1) if np.isfinite(right_rom) else None,
            "side_rom_difference": round(symmetry_difference, 3) if np.isfinite(symmetry_difference) else None,
            "landmark_confidence_mean": round(float(np.mean([row["confidence"] for row in good])), 3),
            "rom_capped": bool(low_rom),
        },
    }

LAST_METRICS = ""

def check_rep_validity(samples, camera_view, check_end=True):
    """Hard gate. Returns (is_valid, reasons). A rep that fails is NOT counted.
    Uses the same robust statistics as score_rep (percentiles, not single frames)."""
    good = [row for row in samples if np.isfinite(row["elbow_angle"]) and row["confidence"] >= 0.30]
    if len(good) < 6:
        return False, ["Pose visibility was too low to judge this rep."]

    angles = np.asarray([row["elbow_angle"] for row in good], dtype=float)
    head = angles[:max(3, len(angles) // 3)]
    start_angle = float(np.percentile(head, 90))
    top_angle = float(np.percentile(angles, 5))
    end_angle = float(np.median(angles[-3:]))
    upper = elbow_position_values(good, camera_view)
    upper_p95 = float(np.percentile(upper, 95)) if len(upper) else np.nan
    trunk = np.asarray([row["trunk_lean_deg"] for row in good], dtype=float)
    trunk = trunk[np.isfinite(trunk)]
    sway = float(np.ptp(trunk)) if len(trunk) else np.nan

    global LAST_METRICS
    LAST_METRICS = (f"start {start_angle:.0f} | top {top_angle:.0f} | end {end_angle:.0f} | "
                    f"upper-arm {upper_p95:.0f} | sway {sway:.0f}")

    reasons = []
    if start_angle < START_MIN_ANGLE:
        reasons.append(f"Start with your arm straight down (needs {START_MIN_ANGLE:.0f}+ deg, you had {start_angle:.0f}).")

    if top_angle > TOP_MAX_ANGLE:
        reasons.append(f"Curl higher: elbow must bend to {TOP_MAX_ANGLE:.0f} deg or less (you reached {top_angle:.0f}).")

    if check_end and end_angle < END_MIN_ANGLE:
        reasons.append(f"Lower all the way down (needs {END_MIN_ANGLE:.0f}+ deg, you ended at {end_angle:.0f}).")

    if np.isfinite(upper_p95) and upper_p95 > MAX_UPPER_ARM_ANGLE:
        reasons.append(f"Elbow moved away from your body ({upper_p95:.0f} deg, max {MAX_UPPER_ARM_ANGLE:.0f}). Keep it at your side.")

    if camera_view in {"side", "diagonal"} and np.isfinite(sway) and sway > MAX_TRUNK_SWAY:
        reasons.append(f"Body swing ({sway:.0f} deg, max {MAX_TRUNK_SWAY:.0f}). Keep your torso still.")

    return len(reasons) == 0, reasons

def new_segmenter():
    return {"phase": "bottom", "rep_samples": [], "bottom_peak": None, "top_min": None,
            "post_peak": None, "post_peak_idx": None}

def segment_step(state, row):
    """Advance the rep state machine by one smoothed frame.
    Returns the finished rep's samples when a valid rep closes, else None."""
    elbow = row["elbow_angle"]
    samples = state["rep_samples"]

    if state["phase"] == "bottom":
        samples.append(row)
        # Drop idle time before the pull so setup movement does not leak into sway/duration.
        cutoff = row["time_s"] - MAX_PREP_SECONDS
        while len(samples) > 1 and samples[0]["time_s"] < cutoff:
            samples.pop(0)
        state["bottom_peak"] = max(sample["elbow_angle"] for sample in samples)
        if state["bottom_peak"] - elbow >= MIN_REP_ROM:
            state["phase"] = "top"
            state["top_min"] = elbow
            state["post_peak"], state["post_peak_idx"] = elbow, len(samples) - 1
        return None

    samples.append(row)
    if elbow < state["top_min"]:
        state["top_min"] = elbow
        state["post_peak"], state["post_peak_idx"] = elbow, len(samples) - 1
    elif elbow > state["post_peak"]:
        state["post_peak"], state["post_peak_idx"] = elbow, len(samples) - 1

    back_to_start = elbow >= state["bottom_peak"] - RETURN_TOL
    started_next = (state["post_peak"] - state["top_min"] >= MIN_REP_ROM
                    and state["post_peak"] - elbow >= RESTART_DROP)
    if not (back_to_start or started_next):
        return None

    if back_to_start:
        rep, carry = samples, [row]
    else:
        split = state["post_peak_idx"]
        rep, carry = samples[:split + 1], samples[split:]

    duration = rep[-1]["time_s"] - rep[0]["time_s"]
    excursion = state["bottom_peak"] - state["top_min"]
    finished = rep if duration >= MIN_REP_DURATION and excursion >= MIN_REP_ROM else None

    state.update(new_segmenter())
    state["rep_samples"] = carry
    state["bottom_peak"] = max(sample["elbow_angle"] for sample in carry)
    return finished

# ---- Display palette (BGR) and small drawing helpers (display only; no effect on scoring) ----
UI_GREEN = (110, 205, 70)
UI_ORANGE = (0, 165, 255)
UI_RED = (70, 70, 240)
UI_CYAN = (255, 210, 40)
UI_WHITE = (245, 245, 245)
UI_GRAY = (165, 165, 165)
UI_DARK = (18, 18, 18)
UI_FONT = cv2.FONT_HERSHEY_DUPLEX

def ui_scale(frame):
    return max(0.6, min(1.4, frame.shape[1] / 800.0))

def ui_text_size(text, scale, thickness=1):
    return cv2.getTextSize(text, UI_FONT, scale, thickness)[0]

def ui_text(frame, text, org, scale, color=UI_WHITE, thickness=1, shadow=True):
    x, y = int(org[0]), int(org[1])
    if shadow:
        cv2.putText(frame, text, (x + 1, y + 1), UI_FONT, scale, (0, 0, 0), thickness, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), UI_FONT, scale, color, thickness, cv2.LINE_AA)

def ui_fit(text, scale, max_width, thickness=1):
    """Trim text with '...' so it fits in max_width pixels."""
    if ui_text_size(text, scale, thickness)[0] <= max_width:
        return text
    while len(text) > 4 and ui_text_size(text + "...", scale, thickness)[0] > max_width:
        text = text[:-1]
    return text + "..."

def ui_panel(img, p1, p2, color=UI_DARK, alpha=0.6, radius=0):
    """Semi-transparent (optionally rounded) rectangle blended into img."""
    x1, y1 = max(0, int(p1[0])), max(0, int(p1[1]))
    x2, y2 = min(img.shape[1], int(p2[0])), min(img.shape[0], int(p2[1]))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    pw, ph = x2 - x1, y2 - y1
    r = max(0, min(int(radius), ph // 2, pw // 2))
    mask = np.zeros((ph, pw), np.uint8)
    cv2.rectangle(mask, (r, 0), (pw - r - 1, ph - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (pw - 1, ph - r - 1), 255, -1)
    for cx, cy in ((r, r), (pw - r - 1, r), (r, ph - r - 1), (pw - r - 1, ph - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1)
    layer = np.empty_like(roi)
    layer[:] = color
    blended = cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0)
    roi[mask > 0] = blended[mask > 0]

def draw_pose(frame, landmarks, active_side=None):
    """Clean skeleton: body in light gray, the scored arm highlighted in cyan."""
    height, width = frame.shape[:2]
    s = ui_scale(frame)
    arm_ids = set()
    if active_side in SIDE_IDS:
        arm_ids = {SIDE_IDS[active_side][k] for k in ("shoulder", "elbow", "wrist")}
    point = lambda i: (int(landmarks[i].x * width), int(landmarks[i].y * height))
    vis = lambda i: getattr(landmarks[i], "visibility", 1.0)

    for a, b in POSE_PAIRS:
        if min(vis(a), vis(b)) < 0.25:
            continue
        is_arm = a in arm_ids and b in arm_ids
        cv2.line(frame, point(a), point(b), UI_CYAN if is_arm else (205, 205, 205),
                 max(2, int((6 if is_arm else 2) * s)), cv2.LINE_AA)
    for i in sorted({i for pair in POSE_PAIRS for i in pair}):
        if vis(i) < 0.25:
            continue
        if i in arm_ids:
            cv2.circle(frame, point(i), max(5, int(8 * s)), (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, point(i), max(3, int(5 * s)), UI_CYAN, -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, point(i), max(2, int(4 * s)), (235, 235, 235), -1, cv2.LINE_AA)

def draw_hud(frame, reps, rejected, camera_view, arm, phase, status, elbow, upper_arm, comments, live_cue):
    """Heads-up display: counters, status chip, elbow-angle gauge, elbow-at-side bar, coaching text."""
    h, w = frame.shape[:2]
    s = ui_scale(frame)

    # --- top bar: counters (left) and view/arm + elbow-at-side bar (right) ---
    bar_h = int(66 * s)
    ui_panel(frame, (0, 0), (w, bar_h), UI_DARK, 0.65)
    x = int(14 * s)
    ui_text(frame, "COUNTED", (x, int(20 * s)), 0.42 * s, UI_GRAY)
    ui_text(frame, str(reps), (x, int(57 * s)), 1.25 * s, UI_GREEN, 2)
    x += max(ui_text_size(str(reps), 1.25 * s, 2)[0], ui_text_size("COUNTED", 0.42 * s)[0]) + int(28 * s)
    ui_text(frame, "REJECTED", (x, int(20 * s)), 0.42 * s, UI_GRAY)
    ui_text(frame, str(rejected), (x, int(57 * s)), 1.25 * s, UI_RED if rejected else UI_GRAY, 2)

    info = f"{camera_view.upper()} VIEW | {str(arm).upper()} ARM | {'IN REP' if phase == 'top' else 'READY'}"
    info = ui_fit(info, 0.42 * s, int(w * 0.55))
    ui_text(frame, info, (w - ui_text_size(info, 0.42 * s)[0] - int(14 * s), int(22 * s)), 0.42 * s, UI_WHITE)

    bw, bh = int(150 * s), max(6, int(9 * s))
    bx, by = w - bw - int(14 * s), int(44 * s)
    limit_span = MAX_UPPER_ARM_ANGLE * 1.6
    arm_ok = np.isfinite(upper_arm) and upper_arm <= MAX_UPPER_ARM_ANGLE
    ui_text(frame, "ELBOW AT SIDE", (bx, by - int(5 * s)), 0.36 * s, UI_GRAY, shadow=False)
    ui_panel(frame, (bx, by), (bx + bw, by + bh), (70, 70, 70), 0.9, radius=bh // 2)
    if np.isfinite(upper_arm):
        fill = int(bw * min(1.0, max(0.0, upper_arm / limit_span)))
        ui_panel(frame, (bx, by), (bx + max(fill, bh), by + bh), UI_GREEN if arm_ok else UI_RED, 0.95, radius=bh // 2)
    tick = bx + int(bw * MAX_UPPER_ARM_ANGLE / limit_span)
    cv2.line(frame, (tick, by - 2), (tick, by + bh + 2), (255, 255, 255), 1, cv2.LINE_AA)

    # --- status chip ---
    if status.startswith("NOT COUNTED"):
        chip = UI_RED
    elif "NEEDS CORRECTION" in status:
        chip = UI_ORANGE
    elif "GOOD" in status:
        chip = UI_GREEN
    else:
        chip = (120, 90, 40)
    fs = 0.62 * s
    text = status.upper()
    while ui_text_size(text, fs)[0] > w - int(70 * s) and fs > 0.34:
        fs -= 0.03
    cw, ch = ui_text_size(text, fs)[0] + int(36 * s), int(38 * s)
    cx, cy = (w - cw) // 2, bar_h + int(12 * s)
    ui_panel(frame, (cx, cy), (cx + cw, cy + ch), chip, 0.85, radius=int(10 * s))
    ui_text(frame, text, (cx + int(18 * s), cy + ch - int(12 * s)), fs, (255, 255, 255), 1, shadow=False)

    # --- bottom coaching panel ---
    lines = []
    if live_cue:
        lines = [("FIX: " + live_cue, (255, 255, 255))]
        panel_color, panel_alpha = UI_RED, 0.85
    else:
        lines = [(c, UI_ORANGE) for c in comments[:2]]
        panel_color, panel_alpha = UI_DARK, 0.65
    bottom_h = 0
    if lines:
        line_h = int(26 * s)
        bottom_h = int(16 * s) + line_h * len(lines)
        ui_panel(frame, (0, h - bottom_h), (w, h), panel_color, panel_alpha)
        for idx, (line, color) in enumerate(lines):
            line = ui_fit(line, 0.5 * s, w - int(28 * s))
            ui_text(frame, line, (int(14 * s), h - bottom_h + int(8 * s) + line_h * (idx + 1) - int(6 * s)),
                    0.5 * s, color, 1)

    # --- elbow angle gauge (right edge): green zones = angles that count ---
    g_top = cy + ch + int(24 * s)
    g_bot = h - bottom_h - int(30 * s)
    if g_bot - g_top >= int(80 * s):
        gx, gw = w - int(44 * s), int(14 * s)
        a_min, a_max = 40.0, 170.0
        to_y = lambda a: g_top + (min(a_max, max(a_min, a)) - a_min) / (a_max - a_min) * (g_bot - g_top)
        ui_panel(frame, (gx, g_top), (gx + gw, g_bot), (70, 70, 70), 0.8, radius=gw // 2)
        ui_panel(frame, (gx, g_top), (gx + gw, to_y(TOP_MAX_ANGLE)), UI_GREEN, 0.85, radius=gw // 2)
        ui_panel(frame, (gx, to_y(START_MIN_ANGLE)), (gx + gw, g_bot), UI_GREEN, 0.85, radius=gw // 2)
        ui_text(frame, "CURL", (gx - int(8 * s), g_top - int(8 * s)), 0.38 * s, UI_GRAY, shadow=False)
        ui_text(frame, "DOWN", (gx - int(8 * s), g_bot + int(18 * s)), 0.38 * s, UI_GRAY, shadow=False)
        if np.isfinite(elbow):
            my = int(to_y(elbow))
            cv2.line(frame, (gx - int(6 * s), my), (gx + gw + int(6 * s), my), (255, 255, 255), 2, cv2.LINE_AA)
            val = f"{int(round(elbow))}"
            ui_text(frame, val, (gx - ui_text_size(val, 0.55 * s)[0] - int(10 * s), my + int(6 * s)), 0.55 * s, UI_WHITE, 1)


# ===== Main loop and summary =====
def draw_centered(frame, text, y, font_scale, color, thickness=2):
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
    x = max(8, (frame.shape[1] - size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

capture = cv2.VideoCapture(CAMERA_INDEX if SOURCE_KIND == "webcam" else VIDEO_PATH)
if not capture.isOpened():
    raise RuntimeError("Could not open the selected webcam or video file.")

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

rep_results = []
rejected_reps = []
segmenter = new_segmenter()
smoother = make_smoother()
active_side = None if WORKING_SIDE == "auto" else WORKING_SIDE
side_locked = WORKING_SIDE != "auto"
side_conf_history = {"left": [], "right": []}
frame_index = 0
last_timestamp_ms = -1
posture_samples = []
other_arm_history = deque()     # (time_s, other arm elbow angle) for single-arm auto switching
recent_frames = deque()         # raw recent frames, replayed for the new arm after a switch
t0 = time.time()
latest_status = "Stand tall with your arms extended to start."
latest_comments = []
latest_score = None
instant_comment = ""
instant_comment_until = -1

try:
    landmarker = vision.PoseLandmarker.create_from_options(options)
except Exception as exc:
    try:
        model_bytes = MODEL_PATH.stat().st_size
    except OSError:
        model_bytes = 0
    capture.release()
    cv2.destroyAllWindows()
    raise RuntimeError(
        "Pose Landmarker initialization failed. "
        f"Model file: {MODEL_PATH} ({model_bytes} bytes). "
        "Re-run the setup cell to refresh the model file. "
        "If it still fails, share the full final traceback line and mediapipe.__version__."
    ) from exc

WINDOW_NAME = "Biceps Curl Form Coach"
print("Coach is running. Press q to stop.")
try:
    with landmarker as detector:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            height, width = frame.shape[:2]
            if width > 960:
                scale = 960.0 / width
                frame = cv2.resize(frame, (960, int(height * scale)))

            # Webcam: real elapsed time (CAP_PROP_FPS is often a fixed 30 that the PC does not reach).
            if SOURCE_KIND == "webcam":
                timestamp_ms = int((time.time() - t0) * 1000.0)
            else:
                timestamp_ms = int(frame_index * 1000.0 / fps)
            timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, timestamp_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_pose(frame, landmarks, active_side)

                world = result.pose_world_landmarks[0] if getattr(result, "pose_world_landmarks", None) else None

                if not side_locked:
                    # Auto arm: average visibility over the first AUTO_SIDE_FRAMES frames, not just one.
                    for side_name in ("left", "right"):
                        side_conf_history[side_name].append(side_confidence(landmarks, side_name))
                    best_side = "left" if np.mean(side_conf_history["left"]) >= np.mean(side_conf_history["right"]) else "right"
                    if best_side != active_side:
                        active_side = best_side
                        segmenter, smoother = new_segmenter(), make_smoother()
                    if len(side_conf_history["left"]) >= AUTO_SIDE_FRAMES:
                        side_locked = True

                frame_h, frame_w = frame.shape[:2]
                recent_frames.append((landmarks, world, frame_index, timestamp_ms / 1000.0))
                while recent_frames and recent_frames[0][3] < timestamp_ms / 1000.0 - MAX_PREP_SECONDS:
                    recent_frames.popleft()
                row = frame_features(landmarks, active_side, frame_index, timestamp_ms / 1000.0,
                                     width=frame_w, height=frame_h, world_landmarks=world)
                elbow = row["elbow_angle"]

                if np.isfinite(elbow) and row["confidence"] >= 0.30:
                    row = smooth_row(row, smoother)
                    elbow = row["elbow_angle"]

                    # Posture reference = how this person stands in this camera setup.
                    if POSTURE_REF is None and np.isfinite(row["trunk_lean_deg"]):
                        posture_samples.append(row["trunk_lean_deg"])
                        if len(posture_samples) >= POSTURE_BASELINE_FRAMES:
                            POSTURE_REF = float(np.median(posture_samples))

                    # Single-arm + auto: if the OTHER arm starts curling while the scored arm
                    # stays straight, follow the other arm (alternating curls).
                    if CURL_STYLE == "single-arm" and WORKING_SIDE == "auto" and side_locked \
                            and segmenter["phase"] == "bottom":
                        other = "right" if active_side == "left" else "left"
                        other_angle = row[f"{other}_elbow_angle"]
                        if np.isfinite(other_angle) and row[f"{other}_arm_conf"] >= ARM_CONF_FOR_SYMMETRY:
                            other_arm_history.append((row["time_s"], other_angle))
                        while other_arm_history and other_arm_history[0][0] < row["time_s"] - MAX_PREP_SECONDS:
                            other_arm_history.popleft()
                        active_recent = [r["elbow_angle"] for r in segmenter["rep_samples"]] + [elbow]
                        if other_arm_history and np.isfinite(other_angle):
                            other_bend = max(a for _, a in other_arm_history) - other_angle
                            active_bend = max(active_recent) - elbow
                            if other_bend >= SWITCH_TRIGGER and active_bend < SWITCH_ACTIVE_STILL:
                                active_side = other
                                other_arm_history.clear()
                                segmenter, smoother = new_segmenter(), make_smoother()
                                # Replay the last MAX_PREP_SECONDS for the new arm so its rep
                                # starts from its real straight-arm position, not mid-curl.
                                for past_lm, past_world, past_idx, past_t in list(recent_frames)[:-1]:
                                    past = frame_features(past_lm, active_side, past_idx, past_t,
                                                          width=frame_w, height=frame_h, world_landmarks=past_world)
                                    if np.isfinite(past["elbow_angle"]) and past["confidence"] >= 0.30:
                                        segment_step(segmenter, smooth_row(past, smoother))
                                row = frame_features(landmarks, active_side, frame_index, timestamp_ms / 1000.0,
                                                     width=frame_w, height=frame_h, world_landmarks=world)
                                row = smooth_row(row, smoother)
                                elbow = row["elbow_angle"]
                    elif segmenter["phase"] == "top":
                        other_arm_history.clear()

                    finished_rep = segment_step(segmenter, row)
                    rep_ok, reject_reasons = (True, [])
                    if finished_rep is not None:
                        rep_ok, reject_reasons = check_rep_validity(finished_rep, CAMERA_VIEW)
                        rep_result = score_rep(finished_rep, CAMERA_VIEW, CURL_STYLE) if rep_ok else None
                        if not rep_ok:
                            rejected_reps.append(reject_reasons)
                            print(f"\nMEASURED: {LAST_METRICS}")
                            latest_status = f"NOT COUNTED (attempt {len(rejected_reps)})"
                            latest_comments = reject_reasons
                            latest_score = None
                            print(f"\n{latest_status}")
                            for reason in reject_reasons:
                                print(" - " + reason)
                        elif rep_result is None:
                            latest_status = "Rep detected; pose visibility was too low to score."
                            latest_comments = ["Keep your shoulder, elbow, wrist, hip, and knee visible."]
                            latest_score = None
                        else:
                            rep_result["rep"] = len(rep_results) + 1
                            rep_results.append(rep_result)
                            latest_score = rep_result["score"]
                            latest_comments = rep_result["comments"]
                            if latest_score < ALERT_THRESHOLD:
                                latest_status = f"REP {len(rep_results)} | FORM SCORE: {latest_score:.0f}% | NEEDS CORRECTION"
                            else:
                                latest_status = f"REP {len(rep_results)} | FORM SCORE: {latest_score:.0f}% | GOOD"

                            print(f"\n{latest_status}")
                            if latest_comments:
                                for comment in latest_comments:
                                    print(" - " + comment)
                            else:
                                print(" - No major rule issue detected.")
                            print("   Rule scores:", rep_result["rule_scores"])
                            print("   Features:", rep_result["features"])

                phase = segmenter["phase"]
                rep_samples = segmenter["rep_samples"]
                bottom_peak = segmenter["bottom_peak"]
                live_cue = None
                if rep_samples and phase in {"bottom", "top"}:
                    trunk_samples = [sample["trunk_lean_deg"] for sample in rep_samples[:5] if np.isfinite(sample["trunk_lean_deg"])]
                    if CAMERA_VIEW in {"side", "diagonal"} and len(rep_samples) >= 6 and trunk_samples and np.isfinite(row["trunk_lean_deg"]):
                        trunk_change = abs(row["trunk_lean_deg"] - float(np.median(trunk_samples)))
                        if trunk_change > 12.0:
                            live_cue = "Do not swing the weight up with your back."

                    if live_cue is None and len(rep_samples) >= 6:
                        arm_key = "upper_arm_frontal" if CAMERA_VIEW == "front" else "upper_arm_angle"
                        arm_samples = [sample[arm_key] for sample in rep_samples[:5] if np.isfinite(sample[arm_key])]
                        if arm_samples and np.isfinite(row[arm_key]):
                            rise = row[arm_key] - float(np.median(arm_samples))
                            if row[arm_key] > MAX_UPPER_ARM_ANGLE or rise > LIVE_ELBOW_RISE:
                                live_cue = "Keep your elbows pinned to your sides."

                    if live_cue is None and len(rep_samples) > SPEED_STRIDE:
                        previous = rep_samples[-1 - SPEED_STRIDE]
                        delta_t = row["time_s"] - previous["time_s"]
                        if delta_t > 0 and abs(row["elbow_angle"] - previous["elbow_angle"]) / delta_t > JERK_SPEED_DEG_S:
                            live_cue = "Move smoothly; avoid jerking the weight."

                if live_cue:
                    instant_comment = live_cue
                    instant_comment_until = frame_index + 20
                elif frame_index > instant_comment_until:
                    instant_comment = ""

                draw_hud(frame, len(rep_results), len(rejected_reps), CAMERA_VIEW, active_side or WORKING_SIDE,
                         segmenter["phase"], latest_status, elbow,
                         row["upper_arm_frontal"] if CAMERA_VIEW == "front" else row["upper_arm_angle"],
                         latest_comments, instant_comment)
            else:
                ui_panel(frame, (0, 0), (frame.shape[1], int(52 * ui_scale(frame))), UI_DARK, 0.7)
                ui_text(frame, ui_fit("POSE NOT DETECTED - step back and keep your full body visible",
                                      0.55 * ui_scale(frame), frame.shape[1] - 24),
                        (12, int(34 * ui_scale(frame))), 0.55 * ui_scale(frame), UI_ORANGE, 1)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_index += 1
finally:
    capture.release()

final_samples = segmenter["rep_samples"]
if segmenter["phase"] == "top" and final_samples and segmenter["top_min"] is not None:
    final_rom = segmenter["bottom_peak"] - segmenter["top_min"]
    final_duration = final_samples[-1]["time_s"] - final_samples[0]["time_s"]
    if final_rom >= MIN_REP_ROM and final_duration >= MIN_REP_DURATION:
        final_ok, final_reasons = check_rep_validity(final_samples, CAMERA_VIEW, check_end=False)
        if not final_ok:
            rejected_reps.append(final_reasons)
            print("\nNOT COUNTED (video-end attempt)")
            for reason in final_reasons:
                print(" - " + reason)
        final_result = score_rep(final_samples, CAMERA_VIEW, CURL_STYLE, include_lowering=False) if final_ok else None
        if final_result is not None:
            final_result["rep"] = len(rep_results) + 1
            rep_results.append(final_result)
            final_comments = final_result["comments"] or ["No major rule issue detected."]
            print(f"\nREP {final_result['rep']} | FORM SCORE: {final_result['score']:.1f}% | VIDEO-END REP")
            for comment in final_comments:
                print(" - " + comment)

PAGE_SIZE = 6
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

if rep_results:
    video_average = float(np.mean([row["score"] for row in rep_results]))
    below_threshold = sum(row["score"] < ALERT_THRESHOLD for row in rep_results)
    print(f"\nVIDEO SUMMARY | reps: {len(rep_results)} | average form score: {video_average:.1f}%")
    print(f"Reps below {ALERT_THRESHOLD:.0f}%: {below_threshold}")
    print(f"Rejected attempts (not counted): {len(rejected_reps)}")
    for row in rep_results:
        comments = " | ".join(row["comments"]) if row["comments"] else "No major rule issue detected."
        print(f"Rep {row['rep']}: FORM SCORE {row['score']:.1f}% | {comments}")
else:
    video_average = None
    below_threshold = 0
    print(f"\nNo valid reps were counted. Rejected attempts: {len(rejected_reps)}.")
    for i, reasons in enumerate(rejected_reps, 1):
        print(f"Attempt {i}: " + " | ".join(reasons))

def make_summary_page(page_number):
    panel = np.full((780, 1000, 3), (28, 26, 24), dtype=np.uint8)
    ui_panel(panel, (0, 0), (1000, 150), (44, 40, 36), 1.0)
    ui_text(panel, "BICEPS CURL  |  SESSION REVIEW", (30, 46), 0.9, UI_WHITE, 2, shadow=False)

    def stat_card(x, label, value, color):
        ui_panel(panel, (x, 70), (x + 300, 134), (60, 56, 52), 1.0, radius=10)
        ui_text(panel, label, (x + 16, 94), 0.45, UI_GRAY, shadow=False)
        ui_text(panel, value, (x + 16, 126), 0.9, color, 2, shadow=False)

    avg_text = f"{video_average:.1f}%" if video_average is not None else "--"
    avg_color = UI_GREEN if (video_average is not None and video_average >= ALERT_THRESHOLD) else UI_ORANGE
    stat_card(30, "AVERAGE FORM SCORE", avg_text, avg_color)
    stat_card(350, "COUNTED REPS", str(len(rep_results)), UI_GREEN)
    stat_card(670, "REJECTED ATTEMPTS", str(len(rejected_reps)), UI_RED if rejected_reps else UI_GRAY)

    start = page_number * PAGE_SIZE
    page_rows = rep_results[start:start + PAGE_SIZE]
    if not page_rows:
        ui_text(panel, "No valid reps were counted.", (30, 200), 0.7, UI_ORANGE, 1, shadow=False)
    y = 168
    for row in page_rows:
        good = row["score"] >= ALERT_THRESHOLD
        color = UI_GREEN if good else UI_ORANGE
        ui_panel(panel, (30, y), (970, y + 90), (46, 43, 40), 1.0, radius=10)
        ui_panel(panel, (30, y), (40, y + 90), color, 1.0, radius=4)
        ui_text(panel, f"REP {row['rep']}", (58, y + 34), 0.8, UI_WHITE, 1, shadow=False)
        label = f"{row['score']:.0f}%  {'GOOD' if good else 'NEEDS CORRECTION'}"
        ui_text(panel, label, (970 - ui_text_size(label, 0.75, 2)[0] - 20, y + 34), 0.75, color, 2, shadow=False)
        comments = " - ".join(row["comments"]) if row["comments"] else "No major rule issue detected."
        for line_idx, line in enumerate(wrap_summary(comments, 95)[:2]):
            ui_text(panel, ui_fit(line, 0.48, 880), (58, y + 60 + line_idx * 22), 0.48, UI_GRAY, 1, shadow=False)
        y += 100
    total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
    ui_text(panel, f"Page {page_number + 1}/{total_pages}   |   n: next   p: previous   q: close",
            (30, 762), 0.5, UI_GRAY, 1, shadow=False)
    return panel

total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
page_number = 0
while True:
    cv2.imshow(WINDOW_NAME, make_summary_page(page_number))
    key = cv2.waitKey(0) & 0xFF
    if key in (ord("q"), 27):
        break
    if key == ord("n"):
        page_number = (page_number + 1) % total_pages
    elif key == ord("p"):
        page_number = (page_number - 1) % total_pages
cv2.destroyAllWindows()