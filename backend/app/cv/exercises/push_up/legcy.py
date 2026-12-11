Python
Pushup
 · PY
"""Push-Up Form Coach
 
Rule-based rep coach using MediaPipe Pose Landmarker (no ML training, no datasets).
Run:   python pushup.py
Needs: pip install mediapipe opencv-python numpy
Keys:  q = stop and show summary | n / p = next / previous summary page
Camera: place it at the SIDE of your body so the shoulder, elbow, wrist, hip and ankle are visible.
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
 
CAMERA_VIEW = "side"          # push-ups are scored from a side view only
WORKING_SIDE = ask_choice("Arm to score", ["left", "right", "auto"], "auto")
ALERT_THRESHOLD = 60.0
 
# ---- COUNTING RULES (angles are the elbow angle: ~180 = arm straight, smaller = lower) ----
TOP_DEFAULT = 150.0            # elbow must reach this to START a rep (upper limit of the calibrated value)
TOP_MIN_START = 135.0          # the calibrated start threshold never goes below this
TOP_MARGIN = 8.0               # start threshold = your own starting elbow angle minus this
CALIB_FRAMES = 30              # first valid frames used to learn YOUR top position
REP_DOWN = 130.0               # elbow must go below this for the rep to count
BOTTOM_TARGET = 90.0           # elbow angle that earns the full depth score (also drawn in the HUD)
LOW_ROM_BOTTOM = 110.0         # a counted rep that never goes below this is capped (half push-up)
LOW_ROM_DEG = 50.0             # ... or one whose elbow range (p95 - p5) is smaller than this
LOW_ROM_SCORE_CAP = 55.0
 
print(f"Setup: {SOURCE_KIND} | {CAMERA_VIEW} view | push-up | {WORKING_SIDE} arm")
print(f"Per-rep alert threshold: below {ALERT_THRESHOLD:.0f}%")
 
 
# ===== Rules and helpers =====
from collections import deque
 
POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28)
]
 
SIDE_IDS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "ankle": 27},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "ankle": 28},
}
 
RULE_WEIGHTS = {
    "depth": 0.30,
    "lockout": 0.20,
    "body_alignment": 0.30,
    "lowering": 0.10,
    "smoothness": 0.10,
}
 
MIN_CONFIDENCE = 0.30
SMOOTH_WINDOW = 5
JERK_SPEED_DEG_S = 750.0
SPEED_STRIDE = 2               # speed = angle change over 2 frames (single-frame differences amplify noise)
AUTO_SIDE_FRAMES = 30          # rolling window used to pick the arm in auto mode
SIDE_SWITCH_MARGIN = 0.05      # the other side must be this much more visible before auto switches
LOCKOUT_MAX_S = 1.0
LOCKOUT_DROP_DEG = 3.0
ALIGNMENT_CUE_DEG = 150.0      # shoulder-hip-ankle angle below this triggers the live alignment cue
HIP_DEVIATION_MIN = 0.01       # hip distance from the shoulder-ankle line (fraction of its length) to call sag/pike
USE_WORLD_LANDMARKS = True     # False = use 2D image angles (compare both on a real side video; see summary)
 
CUES = {
    "depth": "Lower your chest closer to the floor.",
    "lockout": "Extend your elbows more at the top.",
    "body_alignment": "Keep your shoulders, hips, and ankles aligned.",
    "hip_sag": "Your hips are sagging; squeeze your glutes and brace your core.",
    "hip_pike": "Your hips are too high; lower them in line with your shoulders and ankles.",
    "lowering": "Lower your body more slowly and with control.",
    "smoothness": "Avoid sudden or jerky movements.",
}
 
def clip01(value):
    return float(np.clip(value, 0.0, 1.0))
 
def depth_fraction(bottom):
    return (REP_DOWN - bottom) / (REP_DOWN - BOTTOM_TARGET)
 
def lockout_fraction(top):
    return (top - 140.0) / 30.0
 
def alignment_fraction(angle):
    return (angle - 150.0) / 30.0
 
def lowering_fraction(seconds):
    return (seconds - 0.4) / 0.5
 
def smoothness_fraction(speed):
    return (JERK_SPEED_DEG_S - speed) / 350.0
 
def visibility(landmarks, index):
    return float(np.clip(getattr(landmarks[index], "visibility", 1.0), 0.0, 1.0))
 
def side_visibility(landmarks, side):
    """Lowest visibility among the keypoints the push-up needs on one side."""
    ids = SIDE_IDS[side]
    return min(visibility(landmarks, ids[k]) for k in ("shoulder", "elbow", "wrist", "hip", "ankle"))
 
def joint_angle(a, b, c):
    u = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    v = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    if denom < 1e-8:
        return np.nan
    cosine = np.clip(np.dot(u, v) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))
 
def hip_line_offset(shoulder, hip, ankle):
    """Signed hip distance from the shoulder-ankle line, as a fraction of that line's length.
    Image/world y points DOWN, so positive = hip below the line (sag), negative = above it (pike)."""
    line = ankle - shoulder
    length_sq = float(line @ line)
    if length_sq < 1e-10:
        return np.nan
    t = float((hip - shoulder) @ line) / length_sq
    on_line_y = shoulder[1] + t * line[1]
    return float((hip[1] - on_line_y) / np.sqrt(length_sq))
 
def frame_features(landmarks, side, frame_index, elapsed_s, width=1.0, height=1.0, world_landmarks=None):
    """Angles use 3D world landmarks (meters) when available, otherwise pixel-scaled 2D points
    (scaling keeps angles correct when the frame is not square). Confidence comes from image landmarks."""
    ids = SIDE_IDS[side]
 
    def P3(i):
        return np.array([world_landmarks[i].x, world_landmarks[i].y, world_landmarks[i].z], dtype=float)
 
    def P2(i):
        return np.array([landmarks[i].x * width, landmarks[i].y * height], dtype=float)
 
    use_world = world_landmarks is not None and USE_WORLD_LANDMARKS
    P = P3 if use_world else P2
 
    shoulder, elbow, wrist = P(ids["shoulder"]), P(ids["elbow"]), P(ids["wrist"])
    hip, ankle = P(ids["hip"]), P(ids["ankle"])
 
    return {
        "frame": int(frame_index),
        "time_s": float(elapsed_s),
        "elbow_angle": joint_angle(shoulder, elbow, wrist),
        "elbow_angle_2d": joint_angle(P2(ids["shoulder"]), P2(ids["elbow"]), P2(ids["wrist"])),
        "body_angle": joint_angle(shoulder, hip, ankle),
        "hip_offset": hip_line_offset(shoulder, hip, ankle),
        "confidence": side_visibility(landmarks, side),
    }
 
SMOOTH_KEYS = ["elbow_angle", "body_angle", "hip_offset"]
 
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
 
def calibrate_top(angles):
    """Start threshold learned from YOUR top position: your typical starting elbow angle minus a margin,
    limited to [TOP_MIN_START, TOP_DEFAULT]. Someone who only reaches 148 deg still gets counted."""
    reference = float(np.percentile(np.asarray(angles, dtype=float), 90))
    return float(np.clip(reference - TOP_MARGIN, TOP_MIN_START, TOP_DEFAULT)), reference
 
def new_segmenter(top=TOP_DEFAULT):
    return {"phase": "WAITING_FOR_TOP", "samples": [], "bottom_idx": None, "peak_idx": None, "top": float(top)}
 
def segment_step(state, row):
    """Advance the push-up state machine by one smoothed frame.
    Returns the finished rep's samples (top -> bottom -> top) when a rep closes, else None."""
    angle = row["elbow_angle"]
    if not np.isfinite(angle):
        return None
 
    top = state["top"]
    phase = state["phase"]
 
    if phase == "WAITING_FOR_TOP":
        if angle >= top:
            state["phase"] = "GOING_DOWN"
            state["samples"] = [row]
        return None
 
    samples = state["samples"]
    samples.append(row)
 
    if phase == "GOING_DOWN":
        if angle >= top:
            state["samples"] = [row]          # still at the top: restart so setup time does not leak in
        elif angle <= REP_DOWN:
            state["phase"] = "GOING_UP"
            state["bottom_idx"] = len(samples) - 1
        return None
 
    if phase == "GOING_UP":
        if angle < samples[state["bottom_idx"]]["elbow_angle"]:
            state["bottom_idx"] = len(samples) - 1
        if angle >= top:
            state["phase"] = "LOCKOUT"
            state["peak_idx"] = len(samples) - 1
        return None
 
    # LOCKOUT: wait for the next descent (or a timeout), then close the rep at the top.
    if angle > samples[state["peak_idx"]]["elbow_angle"]:
        state["peak_idx"] = len(samples) - 1
    peak = samples[state["peak_idx"]]
    timed_out = row["time_s"] - peak["time_s"] > LOCKOUT_MAX_S
    if angle < peak["elbow_angle"] - LOCKOUT_DROP_DEG or timed_out:
        cut = state["peak_idx"]
        finished = samples[:cut + 1]
        state["phase"] = "GOING_DOWN"
        state["samples"] = samples[cut:]
        state["bottom_idx"] = None
        return finished
    return None
 
def flush_segmenter(state):
    """Close a rep that is still in its lockout window when the video or camera stops."""
    if state["phase"] == "LOCKOUT":
        finished = state["samples"][:state["peak_idx"] + 1]
        state.update(new_segmenter(state["top"]))
        return finished
    return None
 
def max_angle_speed(times, angles, stride=SPEED_STRIDE):
    """Peak |d angle / dt| over `stride` frames (a 2-frame difference averages out landmark noise)."""
    if len(angles) <= stride:
        return np.nan
    dt = times[stride:] - times[:-stride]
    valid = dt > 1e-6
    if not np.any(valid):
        return np.nan
    return float(np.max(np.abs(angles[stride:] - angles[:-stride])[valid] / dt[valid]))
 
def hip_cue(offset):
    """Sag vs pike message from the signed hip offset (falls back to the generic alignment cue)."""
    if np.isfinite(offset) and offset >= HIP_DEVIATION_MIN:
        return CUES["hip_sag"]
    if np.isfinite(offset) and offset <= -HIP_DEVIATION_MIN:
        return CUES["hip_pike"]
    return CUES["body_alignment"]
 
def score_pushup_rep(samples):
    usable = [s for s in samples if np.isfinite(s["elbow_angle"])]
    if len(usable) < 6:
        return None
 
    times = np.array([s["time_s"] for s in usable], dtype=float)
    elbow = np.array([s["elbow_angle"] for s in usable], dtype=float)
    body = np.array([s["body_angle"] for s in usable], dtype=float)
    hip_offsets = np.array([s["hip_offset"] for s in usable], dtype=float)
 
    # Robust extremes (95th / 5th percentile) instead of single noisy frames.
    top_angle = float(np.percentile(elbow, 95))
    bottom_angle = float(np.percentile(elbow, 5))
    rom = top_angle - bottom_angle
    bottom_idx = int(np.argmin(elbow))
 
    body_ok = np.isfinite(body)
    body_alignment = float(np.percentile(body[body_ok], 10)) if np.any(body_ok) else np.nan
 
    # Sag or pike: judged at the frame where the body line was worst.
    worst_offset = np.nan
    if np.any(body_ok):
        worst = int(np.nanargmin(np.where(body_ok, body, np.inf)))
        worst_offset = float(hip_offsets[worst]) if np.isfinite(hip_offsets[worst]) else np.nan
 
    # Lowering time = top -> bottom. The bottom of a push-up is flat, so a single-frame argmin can land
    # early by chance and shorten the time; use the centre of the frames near the bottom instead.
    bottom_time = float(np.median(times[elbow <= bottom_angle + 4.0]))
    pre_bottom = np.nonzero(times <= bottom_time)[0]
    pre_bottom = pre_bottom if len(pre_bottom) else np.array([bottom_idx])
    descent_top = float(np.percentile(elbow[pre_bottom], 90))
    top_region = np.nonzero(elbow[pre_bottom] >= descent_top - 3.0)[0]
    start_idx = int(pre_bottom[top_region[-1]]) if len(top_region) else int(pre_bottom[0])
    lowering = max(0.0, bottom_time - float(times[start_idx]))
 
    peak_speed = max_angle_speed(times, elbow)
 
    fractions = {
        "depth": depth_fraction(bottom_angle),
        "lockout": lockout_fraction(top_angle),
        "body_alignment": alignment_fraction(body_alignment),
        "lowering": lowering_fraction(lowering),
        "smoothness": smoothness_fraction(peak_speed),
    }
    rules = {k: clip01(v) for k, v in fractions.items() if np.isfinite(v)}
 
    total_weight = sum(RULE_WEIGHTS[k] for k in rules)
    if total_weight == 0:
        return None
 
    score = 100.0 * sum(rules[k] * RULE_WEIGHTS[k] for k in rules) / total_weight
 
    # A rep that is counted (below REP_DOWN) but shallow (half push-up) is capped.
    low_rom = bottom_angle > LOW_ROM_BOTTOM or rom < LOW_ROM_DEG
    if low_rom:
        score = min(score, LOW_ROM_SCORE_CAP)
 
    comments = []
    for k, v in rules.items():
        if v < 0.55:
            comments.append(hip_cue(worst_offset) if k == "body_alignment" else CUES[k])
 
    return {
        "score": float(score),
        "comments": comments,
        "rule_scores": {k: round(100.0 * v, 1) for k, v in rules.items()},
        "features": {
            "elbow_top_deg": round(top_angle, 1),
            "elbow_bottom_deg": round(bottom_angle, 1),
            "elbow_rom_deg": round(rom, 1),
            "body_alignment_deg": round(body_alignment, 1) if np.isfinite(body_alignment) else None,
            "hip_line_offset_pct": round(100.0 * worst_offset, 1) if np.isfinite(worst_offset) else None,
            "lowering_seconds": round(lowering, 2),
            "max_elbow_speed_deg_per_s": round(peak_speed, 1) if np.isfinite(peak_speed) else None,
            "rom_capped": bool(low_rom),
        },
    }
 
PHASE_LABELS = {
    "WAITING_FOR_TOP": "Waiting for top position",
    "GOING_DOWN": "Lowering",
    "GOING_UP": "Pushing up",
    "LOCKOUT": "Top position",
}
 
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
 
def draw_hud(frame, reps, alerts, arm, phase, status, elbow, body_angle, top_threshold, comments, live_cue):
    """Heads-up display: counters, status chip, elbow-angle gauge, body-line bar, coaching text."""
    h, w = frame.shape[:2]
    s = ui_scale(frame)
 
    # --- top bar: counters (left) and view/arm + body-line bar (right) ---
    bar_h = int(66 * s)
    ui_panel(frame, (0, 0), (w, bar_h), UI_DARK, 0.65)
    x = int(14 * s)
    ui_text(frame, "COUNTED", (x, int(20 * s)), 0.42 * s, UI_GRAY)
    ui_text(frame, str(reps), (x, int(57 * s)), 1.25 * s, UI_GREEN, 2)
    x += max(ui_text_size(str(reps), 1.25 * s, 2)[0], ui_text_size("COUNTED", 0.42 * s)[0]) + int(28 * s)
    ui_text(frame, f"BELOW {ALERT_THRESHOLD:.0f}%", (x, int(20 * s)), 0.42 * s, UI_GRAY)
    ui_text(frame, str(alerts), (x, int(57 * s)), 1.25 * s, UI_RED if alerts else UI_GRAY, 2)
 
    in_rep = phase != "WAITING_FOR_TOP"
    info = f"{CAMERA_VIEW.upper()} VIEW | {str(arm).upper()} ARM | {'IN REP' if in_rep else 'READY'}"
    info = ui_fit(info, 0.42 * s, int(w * 0.55))
    ui_text(frame, info, (w - ui_text_size(info, 0.42 * s)[0] - int(14 * s), int(22 * s)), 0.42 * s, UI_WHITE)
 
    bw, bh = int(150 * s), max(6, int(9 * s))
    bx, by = w - bw - int(14 * s), int(44 * s)
    bar_min, bar_max = 120.0, 180.0
    line_ok = np.isfinite(body_angle) and body_angle >= ALIGNMENT_CUE_DEG
    ui_text(frame, "BODY LINE", (bx, by - int(5 * s)), 0.36 * s, UI_GRAY, shadow=False)
    ui_panel(frame, (bx, by), (bx + bw, by + bh), (70, 70, 70), 0.9, radius=bh // 2)
    if np.isfinite(body_angle):
        fill = int(bw * min(1.0, max(0.0, (body_angle - bar_min) / (bar_max - bar_min))))
        ui_panel(frame, (bx, by), (bx + max(fill, bh), by + bh), UI_GREEN if line_ok else UI_RED, 0.95, radius=bh // 2)
    tick = bx + int(bw * (ALIGNMENT_CUE_DEG - bar_min) / (bar_max - bar_min))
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
 
    # --- elbow angle gauge (right edge): arms straight at the top, green zones = angles that count ---
    g_top = cy + ch + int(24 * s)
    g_bot = h - bottom_h - int(30 * s)
    if g_bot - g_top >= int(80 * s):
        gx, gw = w - int(44 * s), int(14 * s)
        a_min, a_max = 60.0, 180.0
        to_y = lambda a: g_top + (a_max - min(a_max, max(a_min, a))) / (a_max - a_min) * (g_bot - g_top)
        ui_panel(frame, (gx, g_top), (gx + gw, g_bot), (70, 70, 70), 0.8, radius=gw // 2)
        ui_panel(frame, (gx, g_top), (gx + gw, to_y(top_threshold)), UI_GREEN, 0.85, radius=gw // 2)
        ui_panel(frame, (gx, to_y(REP_DOWN)), (gx + gw, g_bot), UI_GREEN, 0.85, radius=gw // 2)
        cv2.line(frame, (gx - 3, int(to_y(BOTTOM_TARGET))), (gx + gw + 3, int(to_y(BOTTOM_TARGET))),
                 (255, 255, 255), 1, cv2.LINE_AA)
        ui_text(frame, "UP", (gx - int(2 * s), g_top - int(8 * s)), 0.38 * s, UI_GRAY, shadow=False)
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
segmenter = new_segmenter()
smoother = make_smoother()
active_side = None if WORKING_SIDE == "auto" else WORKING_SIDE
side_locked = WORKING_SIDE != "auto"
side_conf_history = {"left": deque(maxlen=AUTO_SIDE_FRAMES), "right": deque(maxlen=AUTO_SIDE_FRAMES)}
calib_angles = []               # first valid elbow angles: define "your top" for this camera setup
calib_done = False
top_reference = None
frame_index = 0
last_timestamp_ms = -1
t0 = time.time()
latest_status = "Get into the top push-up position (arms extended)."
latest_comments = []
latest_score = None
instant_comment = ""
instant_comment_until = -1
last_body_angle = np.nan
 
# Diagnostics, printed when no rep is counted (is the problem the thresholds or the visibility?)
diag = {"frames": 0, "pose_frames": 0, "valid_frames": 0, "elbow_min": np.inf, "elbow_max": -np.inf,
        "elbow_3d": [], "elbow_2d": []}
 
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
        "Delete the .task file and run again to refresh it. "
        "If it still fails, share the full final traceback line and mediapipe.__version__."
    ) from exc
 
WINDOW_NAME = "Push-Up Form Coach"
print("Coach is running. Press q to stop.")
try:
    with landmarker as detector:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            diag["frames"] += 1
 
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
                diag["pose_frames"] += 1
                landmarks = result.pose_landmarks[0]
                world = result.pose_world_landmarks[0] if getattr(result, "pose_world_landmarks", None) else None
                frame_h, frame_w = frame.shape[:2]
 
                # Auto arm: keep re-evaluating (rolling window) while waiting for the first rep,
                # lock as soon as a rep starts. Before that you are usually still getting into position.
                if not side_locked:
                    for side_name in ("left", "right"):
                        side_conf_history[side_name].append(side_visibility(landmarks, side_name))
                    left_mean = float(np.mean(side_conf_history["left"]))
                    right_mean = float(np.mean(side_conf_history["right"]))
                    best_side = "left" if left_mean >= right_mean else "right"
                    gap = abs(left_mean - right_mean)
                    if active_side is None or (best_side != active_side and gap >= SIDE_SWITCH_MARGIN):
                        active_side = best_side
                        segmenter, smoother = new_segmenter(), make_smoother()
                        calib_angles, calib_done, top_reference = [], False, None
 
                draw_pose(frame, landmarks, active_side)
 
                row = frame_features(landmarks, active_side, frame_index, timestamp_ms / 1000.0,
                                     width=frame_w, height=frame_h, world_landmarks=world)
                elbow = row["elbow_angle"]
 
                if np.isfinite(elbow) and row["confidence"] >= MIN_CONFIDENCE:
                    diag["valid_frames"] += 1
                    diag["elbow_3d"].append(row["elbow_angle"])
                    if np.isfinite(row["elbow_angle_2d"]):
                        diag["elbow_2d"].append(row["elbow_angle_2d"])
                    row = smooth_row(row, smoother)
                    elbow = row["elbow_angle"]
                    last_body_angle = row["body_angle"]
                    diag["elbow_min"] = min(diag["elbow_min"], elbow)
                    diag["elbow_max"] = max(diag["elbow_max"], elbow)
 
                    # Learn your own top position from the first frames (before the first rep).
                    if not calib_done and segmenter["phase"] == "WAITING_FOR_TOP":
                        calib_angles.append(elbow)
                        if len(calib_angles) >= CALIB_FRAMES:
                            segmenter["top"], top_reference = calibrate_top(calib_angles)
                            calib_done = True
 
                    finished_rep = segment_step(segmenter, row)
 
                    if not calib_done and segmenter["phase"] != "WAITING_FOR_TOP":
                        calib_done = True      # a rep already started from the default threshold
                    if not side_locked and segmenter["phase"] != "WAITING_FOR_TOP":
                        side_locked = True     # first rep started: stop re-evaluating the arm
 
                    if finished_rep is not None:
                        rep_result = score_pushup_rep(finished_rep)
                        if rep_result is None:
                            latest_status = "Rep detected; pose visibility was too low to score."
                            latest_comments = ["Keep your shoulder, elbow, wrist, hip, and ankle visible."]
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
                live_cue = None
                if phase in {"GOING_DOWN", "GOING_UP"} and np.isfinite(row["elbow_angle"]):
                    if np.isfinite(row["body_angle"]) and row["body_angle"] < ALIGNMENT_CUE_DEG:
                        live_cue = hip_cue(row["hip_offset"])
                    else:
                        rep_samples = segmenter["samples"]
                        if len(rep_samples) > SPEED_STRIDE:
                            previous = rep_samples[-1 - SPEED_STRIDE]
                            delta_t = row["time_s"] - previous["time_s"]
                            if delta_t > 0 and abs(row["elbow_angle"] - previous["elbow_angle"]) / delta_t > JERK_SPEED_DEG_S:
                                live_cue = CUES["smoothness"]
 
                if live_cue:
                    instant_comment = live_cue
                    instant_comment_until = frame_index + 20
                elif frame_index > instant_comment_until:
                    instant_comment = ""
 
                alerts = sum(r["score"] < ALERT_THRESHOLD for r in rep_results)
                draw_hud(frame, len(rep_results), alerts, active_side or WORKING_SIDE,
                         segmenter["phase"], latest_status, elbow, last_body_angle, segmenter["top"],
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
 
final_samples = flush_segmenter(segmenter)
if final_samples is not None:
    final_result = score_pushup_rep(final_samples)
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
    for row in rep_results:
        comments = " | ".join(row["comments"]) if row["comments"] else "No major rule issue detected."
        print(f"Rep {row['rep']}: FORM SCORE {row['score']:.1f}% | {comments}")
else:
    video_average = None
    below_threshold = 0
    print("\nNo complete reps were counted.")
    print(f"Frames read: {diag['frames']} | pose found: {diag['pose_frames']} | "
          f"usable (visible enough): {diag['valid_frames']}")
    if diag["valid_frames"] == 0:
        print("Diagnosis: the selected arm was never visible enough. Move the camera to your side and "
              "keep your shoulder, elbow, wrist, hip, and ankle in view.")
    else:
        start_threshold = segmenter["top"]
        print(f"Elbow angle seen: highest {diag['elbow_max']:.0f} deg | lowest {diag['elbow_min']:.0f} deg")
        ref_text = f" (your top was about {top_reference:.0f} deg)" if top_reference is not None else ""
        print(f"A rep needs: reach {start_threshold:.0f} deg at the top{ref_text}, "
              f"then go below {REP_DOWN:.0f} deg, then come back up.")
        if diag["elbow_max"] < start_threshold:
            print(f"Diagnosis: the elbow never reached {start_threshold:.0f} deg. Straighten your arms at the "
                  "top, or check that the arm is tracked correctly (wrong side / low visibility).")
        elif diag["elbow_min"] > REP_DOWN:
            print(f"Diagnosis: the elbow never went below {REP_DOWN:.0f} deg. Lower your chest further.")
        else:
            print("Diagnosis: the angles were reached but no full cycle was completed. "
                  "Finish each rep by returning to the top, or keep the video running until you do.")
 
if len(diag["elbow_3d"]) >= 5 and len(diag["elbow_2d"]) >= 5:
    e3, e2 = np.asarray(diag["elbow_3d"]), np.asarray(diag["elbow_2d"])
    print(f"\nElbow range check (5th-95th percentile): "
          f"{'3D world' if USE_WORLD_LANDMARKS else 'selected'} {np.percentile(e3, 5):.0f}-{np.percentile(e3, 95):.0f} deg | "
          f"2D image {np.percentile(e2, 5):.0f}-{np.percentile(e2, 95):.0f} deg")
    print("If the 3D range looks compressed versus a true side view, set USE_WORLD_LANDMARKS = False.")
 
def make_summary_page(page_number):
    panel = np.full((780, 1000, 3), (28, 26, 24), dtype=np.uint8)
    ui_panel(panel, (0, 0), (1000, 150), (44, 40, 36), 1.0)
    ui_text(panel, "PUSH-UP  |  SESSION REVIEW", (30, 46), 0.9, UI_WHITE, 2, shadow=False)
 
    def stat_card(x, label, value, color):
        ui_panel(panel, (x, 70), (x + 300, 134), (60, 56, 52), 1.0, radius=10)
        ui_text(panel, label, (x + 16, 94), 0.45, UI_GRAY, shadow=False)
        ui_text(panel, value, (x + 16, 126), 0.9, color, 2, shadow=False)
 
    avg_text = f"{video_average:.1f}%" if video_average is not None else "--"
    avg_color = UI_GREEN if (video_average is not None and video_average >= ALERT_THRESHOLD) else UI_ORANGE
    stat_card(30, "AVERAGE FORM SCORE", avg_text, avg_color)
    stat_card(350, "COUNTED REPS", str(len(rep_results)), UI_GREEN)
    stat_card(670, f"REPS BELOW {ALERT_THRESHOLD:.0f}%", str(below_threshold), UI_RED if below_threshold else UI_GRAY)
 
    start = page_number * PAGE_SIZE
    page_rows = rep_results[start:start + PAGE_SIZE]
    if not page_rows:
        ui_text(panel, "No complete reps were counted.", (30, 200), 0.7, UI_ORANGE, 1, shadow=False)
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
