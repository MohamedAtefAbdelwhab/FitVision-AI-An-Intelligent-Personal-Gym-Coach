VIDEO_PATH=r"D:\Downoad\Bent Over Dumbbell Row.mp4"
from pathlib import Path
print(repr(VIDEO_PATH))
print(Path(VIDEO_PATH).is_file())

from pathlib import Path
import urllib.request
import zipfile

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path.cwd() / "pose_landmarker_lite.task"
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
ROW_STYLE = ask_choice("Row style", ["two-arm", "single-arm"], "two-arm")
WORKING_SIDE = ask_choice("Arm to score", ["left", "right", "auto"], "auto")
ALERT_THRESHOLD = 60.0
MIN_REP_DURATION = 0.40
MIN_REP_ROM = 25.0

print(f"Setup: {SOURCE_KIND} | {CAMERA_VIEW} view | {ROW_STYLE} | {WORKING_SIDE} arm")
print(f"Per-rep alert threshold: below {ALERT_THRESHOLD:.0f}%")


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
JERK_SPEED_DEG_S = 750.0    
SPEED_STRIDE = 2             
LOW_ROM_DEG = 30.0          
LOW_ROM_SCORE_CAP = 55.0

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
    if torso_norm < 1e-8:
        trunk_lean = np.nan
    else:
        trunk_lean = float(np.degrees(np.arccos(np.clip(np.dot(torso_vector, vertical_up) / torso_norm, -1.0, 1.0))))

    # Normalize by torso length: shoulder width collapses in side/diagonal views.
    wrist_hip_distance = float(np.linalg.norm(wrist - hip) / max(torso_norm, 1e-5))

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
        visibility(landmarks, ids["knee"]),
    )

    return {
        "frame": int(frame_index), "time_s": float(elapsed_s), "side": side,
        "elbow_angle": joint_angle(shoulder, elbow, wrist),
        "left_elbow_angle": left_elbow, "right_elbow_angle": right_elbow,
        "left_arm_conf": arm_confidence(landmarks, "left"),
        "right_arm_conf": arm_confidence(landmarks, "right"),
        "trunk_lean_deg": trunk_lean, "hip_angle_deg": hip_angle,
        "wrist_hip_distance": wrist_hip_distance,
        "shoulder_tilt_deg": shoulder_tilt, "confidence": float(confidence),
    }

SMOOTH_KEYS = ["elbow_angle", "left_elbow_angle", "right_elbow_angle",
               "trunk_lean_deg", "hip_angle_deg", "wrist_hip_distance"]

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

def score_rep(samples, camera_view, row_style, include_lowering=True):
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
    wrist_distances = np.asarray([row["wrist_hip_distance"] for row in good], dtype=float)
    wrist_distances = wrist_distances[np.isfinite(wrist_distances)]
    wrist_reduction = np.nan
    if len(wrist_distances) >= 5:
        start_distance = float(np.percentile(wrist_distances, 95))
        if start_distance > 1e-5:
            wrist_reduction = float((start_distance - np.min(wrist_distances)) / start_distance)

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
        0.55 * clip01((elbow_rom - 10.0) / 35.0)
        + 0.25 * clip01((bottom_angle - 110.0) / 35.0)
        + 0.20 * clip01((130.0 - top_angle) / 35.0)
    )
    add_rule("elbow_range", rom_score, 0.35,
             "Use a fuller range: let your arm extend at the bottom, then pull your elbow back toward your torso.")

    if camera_view in {"side", "diagonal"} and np.isfinite(trunk_mean):
        hinge_score = min(clip01((trunk_mean - 25.0) / 15.0), clip01((95.0 - trunk_mean) / 15.0))
        add_rule("hip_hinge", hinge_score, 0.20,
                 "Set your hip hinge and keep a steady forward torso angle.")

    if camera_view in {"side", "diagonal"} and np.isfinite(trunk_sway):
        stability_score = clip01((25.0 - trunk_sway) / 15.0)
        add_rule("torso_stability", stability_score, 0.20,
                 "Keep your torso steady; avoid rocking or twisting during the row.")

    if include_lowering:
        lowering_score = clip01(lowering_seconds / 0.60)
        add_rule("controlled_lowering", lowering_score, 0.12,
                 "Lower the weight with control; avoid dropping it quickly.")

    if camera_view in {"side", "diagonal"} and np.isfinite(wrist_reduction):
        path_score = clip01(wrist_reduction / 0.30)
        add_rule("pull_path", path_score, 0.08,
                 "Pull your elbow back toward your hip and keep the weight close to your torso.")

    if np.isfinite(max_angle_speed):
        smoothness_score = clip01((JERK_SPEED_DEG_S - max_angle_speed) / (JERK_SPEED_DEG_S - 400.0))
        add_rule("smoothness", smoothness_score, 0.05,
                 "Move smoothly; avoid jerking the weight.")

    def visible_arm_values(side):
        return [row[f"{side}_elbow_angle"] for row in good
                if np.isfinite(row[f"{side}_elbow_angle"]) and row[f"{side}_arm_conf"] >= ARM_CONF_FOR_SYMMETRY]
    left_rom, right_rom = range_of_motion(visible_arm_values("left")), range_of_motion(visible_arm_values("right"))
    symmetry_difference = np.nan
    if row_style == "two-arm" and camera_view in {"front", "diagonal"} and np.isfinite(left_rom) and np.isfinite(right_rom):
        symmetry_difference = abs(left_rom - right_rom) / max(left_rom, right_rom, 1.0)
        symmetry_score = clip01((0.55 - symmetry_difference) / 0.35)
        add_rule("side_to_side_range", symmetry_score, 0.15,
                 "Use a similar range on both sides; one arm is moving less than the other.")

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
            clear_range_issue = low_rom or bottom_angle < 125.0 or top_angle > 135.0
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
            "trunk_sway_deg": round(trunk_sway, 1) if np.isfinite(trunk_sway) else None,
            "hip_angle_mean_deg": round(hip_mean, 1) if np.isfinite(hip_mean) else None,
            "wrist_hip_reduction": round(wrist_reduction, 3) if np.isfinite(wrist_reduction) else None,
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

def draw_pose(frame, landmarks):
    height, width = frame.shape[:2]
    for start, end in POSE_PAIRS:
        a, b = landmarks[start], landmarks[end]
        if min(getattr(a, "visibility", 1.0), getattr(b, "visibility", 1.0)) >= 0.25:
            cv2.line(frame, (int(a.x * width), int(a.y * height)),
                     (int(b.x * width), int(b.y * height)), (40, 220, 40), 2)
    for point in landmarks:
        if getattr(point, "visibility", 1.0) >= 0.25:
            cv2.circle(frame, (int(point.x * width), int(point.y * height)), 3, (40, 80, 255), -1)


import base64
from IPython.display import HTML, display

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
side_conf_history = {"left": [], "right": []}
frame_index = 0
last_timestamp_ms = -1
latest_status = "Move into the bent-over row start position."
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

preview_handle = None
PREVIEW_EVERY = 5
WINDOW_NAME = "Bent-Over Row Form Coach"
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

            timestamp_ms = max(int(frame_index * 1000.0 / fps), last_timestamp_ms + 1)
            last_timestamp_ms = timestamp_ms
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(image, timestamp_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_pose(frame, landmarks)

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
                row = frame_features(landmarks, active_side, frame_index, timestamp_ms / 1000.0,
                                     width=frame_w, height=frame_h, world_landmarks=world)
                elbow = row["elbow_angle"]

                if np.isfinite(elbow) and row["confidence"] >= 0.30:
                    row = smooth_row(row, smoother)
                    elbow = row["elbow_angle"]
                    finished_rep = segment_step(segmenter, row)
                    if finished_rep is not None:
                        rep_result = score_rep(finished_rep, CAMERA_VIEW, ROW_STYLE)
                        if rep_result is None:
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
                    if len(rep_samples) >= 6 and trunk_samples and np.isfinite(row["trunk_lean_deg"]):
                        trunk_change = abs(row["trunk_lean_deg"] - float(np.median(trunk_samples)))
                        if trunk_change > 18.0:
                            live_cue = "Keep your torso steady; avoid rocking or twisting."

                    if live_cue is None and phase == "top" and len(rep_samples) >= 3:
                        distances = [s["wrist_hip_distance"] for s in rep_samples if np.isfinite(s["wrist_hip_distance"])]
                        start_distance = max(distances) if distances else 0.0
                        current_distance = row["wrist_hip_distance"]
                        if bottom_peak is not None and bottom_peak - elbow >= MIN_REP_ROM and start_distance > 1e-5:
                            reduction = (start_distance - current_distance) / start_distance
                            if reduction < 0.08:
                                live_cue = "Pull your elbow back toward your hip."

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

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 178), (12, 12, 12), -1)
                cv2.putText(frame, f"Camera: {CAMERA_VIEW} | Arm: {active_side or WORKING_SIDE}", (12, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                cv2.putText(frame, f"Phase: {segmenter['phase']} | Reps: {len(rep_results)}", (12, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
                status_color = (0, 220, 0) if latest_score is not None and latest_score >= ALERT_THRESHOLD else (0, 190, 255)
                draw_centered(frame, latest_status[:58], 96, 0.72, status_color, 2)
                visible_comments = [instant_comment] if instant_comment else latest_comments[:2]
                for idx, comment in enumerate(visible_comments[:2]):
                    draw_centered(frame, ("FIX: " + comment)[:82] if instant_comment else comment[:82], 128 + idx * 23, 0.43, (0, 0, 255), 2 if instant_comment else 1)
            else:
                cv2.putText(frame, "Pose not detected. Step back and keep your full body visible.", (12, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 190, 255), 2)

            cv2.imshow(WINDOW_NAME, frame)
            if frame_index % PREVIEW_EVERY == 0:
                preview_h, preview_w = frame.shape[:2]
                preview_scale = min(1.0, 720.0 / preview_w)
                if preview_scale < 1.0:
                    preview_frame = cv2.resize(frame, (int(preview_w * preview_scale), int(preview_h * preview_scale)))
                else:
                    preview_frame = frame
                encoded, jpeg = cv2.imencode(".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
                if encoded:
                    image_html = HTML('<img style="max-width:720px" src="data:image/jpeg;base64,' + base64.b64encode(jpeg.tobytes()).decode("ascii") + '">')
                    if preview_handle is None:
                        preview_handle = display(image_html, display_id=True)
                    else:
                        preview_handle.update(image_html)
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
        final_result = score_rep(final_samples, CAMERA_VIEW, ROW_STYLE, include_lowering=False)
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
    print("\nNo complete reps were scored. Keep the selected arm visible and complete a full row.")

def make_summary_page(page_number):
    panel = np.zeros((780, 1000, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (1000, 145), (18, 18, 18), -1)
    draw_centered(panel, "BENT-OVER ROW | VIDEO REVIEW", 38, 0.76, (255, 255, 255), 2)
    if video_average is None:
        draw_centered(panel, "No complete reps were scored.", 92, 0.64, (0, 190, 255), 2)
    else:
        avg_color = (0, 220, 0) if video_average >= ALERT_THRESHOLD else (0, 190, 255)
        draw_centered(panel, f"VIDEO AVERAGE: {video_average:.1f}%", 83, 0.82, avg_color, 2)
        draw_centered(panel, f"Completed reps: {len(rep_results)} | Below {ALERT_THRESHOLD:.0f}%: {below_threshold}", 122, 0.50, (230, 230, 230), 1)
    start = page_number * PAGE_SIZE
    page_rows = rep_results[start:start + PAGE_SIZE]
    y = 180
    for row in page_rows:
        color = (0, 220, 0) if row["score"] >= ALERT_THRESHOLD else (0, 190, 255)
        draw_centered(panel, f"REP {row['rep']}  |  FORM SCORE: {row['score']:.1f}%", y, 0.66, color, 2)
        y += 27
        comments = row["comments"] or ["No major rule issue detected."]
        for comment in comments[:2]:
            for line in wrap_summary(comment, 100):
                draw_centered(panel, line[:105], y, 0.41, (235, 235, 235), 1)
                y += 20
        y += 8
    total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
    cv2.putText(panel, f"Page {page_number + 1}/{total_pages}  |  n: next  p: previous  q: close", (28, 755),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1)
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
