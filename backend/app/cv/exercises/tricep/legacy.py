import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ============================== SETUP ==============================
SOURCE_KIND = "video"          # "video" or "webcam"
VIDEO_PATH = r"C:\DEPI\CV_project\AI_personal_trainer\test4.mp4"
CAMERA_INDEX = 0
CAMERA_VIEW = "side"           # "side", "diagonal" or "front"
WORKING_SIDE = "right"         # "left", "right" or "auto"
TWO_ARM = True                 # compare left/right range (front/diagonal views only)
USE_WORLD_LANDMARKS = True     # False = pixel (2D) angles, like the old version
# ===================================================================

# ===================== EDIT ANGLES HERE (start) =====================
SIDE_IDS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24},
}
START_POSITION = "flexed"      # cable pushdown: rep starts with elbows bent (~90 deg), presses down to lockout, returns
                               # use "extended" for movements that start at lockout (skull crusher, overhead extension)
TARGET_FLEXED = 85.0           # elbow angle at the top of a pushdown (forearms about parallel to the floor)
TARGET_EXTENDED = 165.0        # elbow angle at full lockout at the bottom (pose estimates rarely read a true 180)
RANGE_TOLERANCE = 35.0         # degrees away from a target where that part of the score hits 0
ECCENTRIC_TARGET_S = 1.0       # return phase this long (or longer) gets full "controlled" credit
# ====================== EDIT ANGLES HERE (end) ======================

MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_lite.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"

ALERT_THRESHOLD = 60.0
MIN_REP_DURATION = 0.60
MIN_REP_ROM = 30.0
MAX_FRAME_WIDTH = 960

SMOOTH_WINDOW = 5
RETURN_TOL = 12.0
RESTART_DROP = 12.0
MAX_PREP_SECONDS = 1.5
MAX_DESCENT_SECONDS = 8.0      # keep the start-of-rep peak this long while the elbow is slowly lowering
DESCENT_GUARD = 8.0            # degrees below the peak at which a descent is considered started
REP_START_TOL = 1.0            # a rep starts at the last frame within this many degrees of its peak
AUTO_SIDE_FRAMES = 30
ARM_CONF_FOR_SYMMETRY = 0.50
JERK_SPEED_DEG_S = 750.0
SPEED_STRIDE = 2
LOW_ROM_DEG = 40.0
LOW_ROM_SCORE_CAP = 55.0

POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28),
]

WINDOW_NAME = "Triceps Form Coach"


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
    return min(visibility(landmarks, ids["shoulder"]),
               visibility(landmarks, ids["elbow"]),
               visibility(landmarks, ids["wrist"]))


def frame_features(landmarks, side, frame_index, elapsed_s, width=1.0, height=1.0, world_landmarks=None):
    # Angles use 3D world landmarks when available, otherwise pixel-scaled 2D points.
    # Visibility always comes from the image landmarks.
    if world_landmarks is not None:
        P = lambda i: point_xyz(world_landmarks, i)
        vertical_up = np.array([0.0, -1.0, 0.0])
    else:
        P = lambda i: point_xy(landmarks, i, width, height)
        vertical_up = np.array([0.0, -1.0])

    ids = SIDE_IDS[side]
    left, right = SIDE_IDS["left"], SIDE_IDS["right"]
    left_elbow = joint_angle(P(left["shoulder"]), P(left["elbow"]), P(left["wrist"]))
    right_elbow = joint_angle(P(right["shoulder"]), P(right["elbow"]), P(right["wrist"]))

    trunk_lean = np.nan
    # Use every side whose shoulder AND hip are visible (the far side is often hidden in side view).
    # Same-side pairs only, so a missing landmark never skews the vector sideways.
    torso_vectors = [P(s_ids["shoulder"]) - P(s_ids["hip"]) for s_ids in (left, right)
                     if min(visibility(landmarks, s_ids["shoulder"]), visibility(landmarks, s_ids["hip"])) >= 0.30]
    if torso_vectors:
        torso_vector = np.mean(torso_vectors, axis=0)
        torso_norm = float(np.linalg.norm(torso_vector))
        if torso_norm > 1e-8:
            trunk_lean = float(np.degrees(np.arccos(np.clip(np.dot(torso_vector, vertical_up) / torso_norm, -1.0, 1.0))))

    return {
        "frame": int(frame_index), "time_s": float(elapsed_s), "side": side,
        "elbow_angle": joint_angle(P(ids["shoulder"]), P(ids["elbow"]), P(ids["wrist"])),
        "left_elbow_angle": left_elbow, "right_elbow_angle": right_elbow,
        "left_arm_conf": arm_confidence(landmarks, "left"),
        "right_arm_conf": arm_confidence(landmarks, "right"),
        "trunk_lean_deg": trunk_lean,
        "confidence": arm_confidence(landmarks, side),
    }


SMOOTH_KEYS = ["elbow_angle", "left_elbow_angle", "right_elbow_angle", "trunk_lean_deg"]


def make_smoother():
    return {key: deque(maxlen=SMOOTH_WINDOW) for key in SMOOTH_KEYS}


def smooth_row(row, history):
    # Rolling median over the last SMOOTH_WINDOW frames to remove landmark jitter.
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
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.nan
    return float(np.percentile(values, 95) - np.percentile(values, 5))


def score_rep(samples, camera_view, two_arm, include_descent=True):
    good = [row for row in samples if np.isfinite(row["elbow_angle"]) and row["confidence"] >= 0.30]
    if len(good) < 6:
        return None

    angles = np.asarray([row["elbow_angle"] for row in good], dtype=float)
    times = np.asarray([row["time_s"] for row in good], dtype=float)
    # The window is now just the rep itself (and the angles are already median-smoothed), so use the true
    # extremes; percentiles of a tight window would drop the few frames at the top of the rep.
    extended_angle = float(np.max(angles))
    flexed_angle = float(np.min(angles))
    elbow_rom = float(extended_angle - flexed_angle)

    trunk_values = np.asarray([row["trunk_lean_deg"] for row in good], dtype=float)
    trunk_values = trunk_values[np.isfinite(trunk_values)]
    trunk_mean = float(np.mean(trunk_values)) if len(trunk_values) else np.nan
    trunk_sway = float(np.ptp(trunk_values)) if len(trunk_values) else np.nan

    # Controlled phase = the elbow bending back down, from the end of lockout to the flexed position.
    if START_POSITION == "flexed":
        # pushdown: window = start (flexed) -> lockout -> return, so look AFTER the last lockout frame.
        start_index = int(np.nonzero(angles >= extended_angle - 5.0)[0][-1])
        reached = np.nonzero(angles[start_index:] <= flexed_angle + 5.0)[0]
        flexed_index = start_index + int(reached[0]) if len(reached) else len(angles) - 1
    else:
        flexed_index = int(np.nonzero(angles <= flexed_angle + 5.0)[0][0])
        extended_frames = np.nonzero(angles[:flexed_index + 1] >= extended_angle - 5.0)[0]
        start_index = int(extended_frames[-1]) if len(extended_frames) else 0
    descent_seconds = max(0.0, float(times[flexed_index] - times[start_index]))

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

    rom_target = 0.8 * (TARGET_EXTENDED - TARGET_FLEXED)
    rom_score = (
        0.50 * clip01((elbow_rom - 10.0) / (rom_target - 10.0))
        + 0.25 * clip01((extended_angle - (TARGET_EXTENDED - RANGE_TOLERANCE)) / RANGE_TOLERANCE)
        + 0.25 * clip01(((TARGET_FLEXED + RANGE_TOLERANCE) - flexed_angle) / RANGE_TOLERANCE)
    )
    short_lockout = extended_angle < TARGET_EXTENDED - 25.0
    short_flexion = flexed_angle > TARGET_FLEXED + 25.0
    range_tips = []
    if short_lockout:
        range_tips.append("Press all the way down until your arms are fully straight.")
    if short_flexion:
        range_tips.append("Let the handle come back up until your elbows are bent about 90 degrees.")
    add_rule("elbow_range", rom_score, 0.40,
             " ".join(range_tips) or "Use a fuller range: about 90 degrees at the top, fully straight at the bottom.")

    if camera_view in {"side", "diagonal"} and np.isfinite(trunk_sway):
        add_rule("torso_stability", clip01((25.0 - trunk_sway) / 15.0), 0.20,
                 "Keep your torso steady; avoid rocking or swinging during the rep.")

    if include_descent:
        add_rule("controlled_descent", clip01(descent_seconds / ECCENTRIC_TARGET_S), 0.15,
                 "Control the return: let the handle rise slowly instead of letting the weight pull your arms up.")

    if np.isfinite(max_angle_speed):
        add_rule("smoothness", clip01((JERK_SPEED_DEG_S - max_angle_speed) / (JERK_SPEED_DEG_S - 400.0)), 0.10,
                 "Move smoothly; avoid jerking.")

    def visible_arm_values(side):
        return [row[f"{side}_elbow_angle"] for row in good
                if np.isfinite(row[f"{side}_elbow_angle"]) and row[f"{side}_arm_conf"] >= ARM_CONF_FOR_SYMMETRY]

    left_rom, right_rom = range_of_motion(visible_arm_values("left")), range_of_motion(visible_arm_values("right"))
    symmetry_difference = np.nan
    if two_arm and camera_view in {"front", "diagonal"} and np.isfinite(left_rom) and np.isfinite(right_rom):
        symmetry_difference = abs(left_rom - right_rom) / max(left_rom, right_rom, 1.0)
        add_rule("side_to_side_range", clip01((0.55 - symmetry_difference) / 0.35), 0.15,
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
            if low_rom or short_lockout or short_flexion:
                comments.append(rule["comment"])
        elif rule["score"] < 0.55:
            comments.append(rule["comment"])

    return {
        "score": float(form_score), "comments": comments,
        "rule_scores": {rule["name"]: round(100.0 * rule["score"], 1) for rule in rules},
        "features": {
            "elbow_extended_deg": round(extended_angle, 1),
            "elbow_flexed_deg": round(flexed_angle, 1),
            "elbow_rom_deg": round(elbow_rom, 1),
            "trunk_lean_mean_deg": round(trunk_mean, 1) if np.isfinite(trunk_mean) else None,
            "trunk_sway_deg": round(trunk_sway, 1) if np.isfinite(trunk_sway) else None,
            "descent_seconds": round(descent_seconds, 2),
            "max_elbow_speed_deg_per_s": round(max_angle_speed, 1) if np.isfinite(max_angle_speed) else None,
            "left_elbow_rom_deg": round(left_rom, 1) if np.isfinite(left_rom) else None,
            "right_elbow_rom_deg": round(right_rom, 1) if np.isfinite(right_rom) else None,
            "side_rom_difference": round(symmetry_difference, 3) if np.isfinite(symmetry_difference) else None,
            "landmark_confidence_mean": round(float(np.mean([row["confidence"] for row in good])), 3),
            "rom_capped": bool(low_rom),
        },
    }


REP_SIGN = -1.0 if START_POSITION == "flexed" else 1.0


def rep_value(sample):
    # The rep state machine always works on a signal whose "start position" is the HIGH end, so the same
    # logic serves both exercises. The stored samples keep the real elbow angle.
    return REP_SIGN * sample["elbow_angle"]


def new_segmenter():
    return {"phase": "extended", "rep_samples": [], "ext_peak": None, "flex_min": None,
            "post_peak": None, "post_peak_idx": None, "start_idx": 0}


def segment_step(state, row):
    # Advance the rep state machine by one smoothed frame.
    # Returns the finished rep's samples when a valid rep closes, else None.
    elbow = rep_value(row)
    samples = state["rep_samples"]

    if state["phase"] == "extended":
        samples.append(row)
        # While the elbow is lowering away from the peak, don't let the window slide past that peak:
        # otherwise a slow (controlled) descent keeps "forgetting" its own start and is never detected.
        descending = max(rep_value(sample) for sample in samples) - elbow >= DESCENT_GUARD
        cutoff = row["time_s"] - (MAX_DESCENT_SECONDS if descending else MAX_PREP_SECONDS)
        while len(samples) > 1 and samples[0]["time_s"] < cutoff:
            samples.pop(0)
        state["ext_peak"] = max(rep_value(sample) for sample in samples)
        if state["ext_peak"] - elbow >= MIN_REP_ROM:
            # The rep itself starts where the elbow left the peak; earlier frames are only idle/prep time.
            state["start_idx"] = max((i for i, sample in enumerate(samples)
                                      if rep_value(sample) >= state["ext_peak"] - REP_START_TOL), default=0)
            state["phase"] = "flexed"
            state["flex_min"] = elbow
            state["post_peak"], state["post_peak_idx"] = elbow, len(samples) - 1
        return None

    samples.append(row)
    if elbow < state["flex_min"]:
        state["flex_min"] = elbow
        state["post_peak"], state["post_peak_idx"] = elbow, len(samples) - 1
    elif elbow > state["post_peak"]:
        state["post_peak"], state["post_peak_idx"] = elbow, len(samples) - 1

    back_to_start = elbow >= state["ext_peak"] - RETURN_TOL
    started_next = (state["post_peak"] - state["flex_min"] >= MIN_REP_ROM
                    and state["post_peak"] - elbow >= RESTART_DROP)
    if not (back_to_start or started_next):
        return None

    start = state["start_idx"]
    if back_to_start:
        rep, carry = samples[start:], [row]
    else:
        split = state["post_peak_idx"]
        rep, carry = samples[start:split + 1], samples[split:]

    duration = rep[-1]["time_s"] - rep[0]["time_s"]
    excursion = state["ext_peak"] - state["flex_min"]
    finished = rep if duration >= MIN_REP_DURATION and excursion >= MIN_REP_ROM else None

    state.update(new_segmenter())
    state["rep_samples"] = carry
    state["ext_peak"] = max(rep_value(sample) for sample in carry)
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


def draw_centered(frame, text, y, font_scale, color, thickness=2):
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
    x = max(8, (frame.shape[1] - size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)


def wrap_summary(text, max_chars=92):
    lines, current = [], ""
    for word in text.split():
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


def make_summary_page(page_number, rep_results, video_average, below_threshold):
    panel = np.zeros((780, 1000, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (1000, 145), (18, 18, 18), -1)
    draw_centered(panel, "TRICEPS | VIDEO REVIEW", 38, 0.76, (255, 255, 255), 2)
    if video_average is None:
        draw_centered(panel, "No complete reps were scored.", 92, 0.64, (0, 190, 255), 2)
    else:
        avg_color = (0, 220, 0) if video_average >= ALERT_THRESHOLD else (0, 190, 255)
        draw_centered(panel, f"VIDEO AVERAGE: {video_average:.1f}%", 83, 0.82, avg_color, 2)
        draw_centered(panel, f"Completed reps: {len(rep_results)} | Below {ALERT_THRESHOLD:.0f}%: {below_threshold}",
                      122, 0.50, (230, 230, 230), 1)
    start = page_number * PAGE_SIZE
    y = 180
    for row in rep_results[start:start + PAGE_SIZE]:
        color = (0, 220, 0) if row["score"] >= ALERT_THRESHOLD else (0, 190, 255)
        draw_centered(panel, f"REP {row['rep']}  |  FORM SCORE: {row['score']:.1f}%", y, 0.66, color, 2)
        y += 27
        for comment in (row["comments"] or ["No major rule issue detected."])[:2]:
            for line in wrap_summary(comment, 100):
                draw_centered(panel, line[:105], y, 0.41, (235, 235, 235), 1)
                y += 20
        y += 8
    total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
    cv2.putText(panel, f"Page {page_number + 1}/{total_pages}  |  n: next  p: previous  q: close", (28, 755),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1)
    return panel


def run():
    ensure_model()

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
    clock_start = time.time()
    latest_status = "Get into the triceps start position."
    latest_comments = []
    latest_score = None
    instant_comment = ""
    instant_comment_until = -1

    try:
        landmarker = vision.PoseLandmarker.create_from_options(options)
    except Exception as exc:
        capture.release()
        cv2.destroyAllWindows()
        raise RuntimeError(f"Pose Landmarker initialization failed. Model file: {MODEL_PATH}. "
                           "Delete it and run again to re-download.") from exc

    print("Coach is running. Press q to stop.")
    try:
        with landmarker as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                height, width = frame.shape[:2]
                if width > MAX_FRAME_WIDTH:
                    scale = MAX_FRAME_WIDTH / width
                    frame = cv2.resize(frame, (MAX_FRAME_WIDTH, int(height * scale)))

                if SOURCE_KIND == "webcam":
                    timestamp_ms = int((time.time() - clock_start) * 1000.0)
                else:
                    timestamp_ms = int(frame_index * 1000.0 / fps)
                timestamp_ms = max(timestamp_ms, last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(image, timestamp_ms)

                pose_found = bool(result.pose_landmarks)
                if pose_found:
                    landmarks = result.pose_landmarks[0]
                    draw_pose(frame, landmarks)

                    world = None
                    if USE_WORLD_LANDMARKS and getattr(result, "pose_world_landmarks", None):
                        world = result.pose_world_landmarks[0]

                    if not side_locked:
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
                            rep_result = score_rep(finished_rep, CAMERA_VIEW, TWO_ARM)
                            if rep_result is None:
                                latest_status = "Rep detected; pose visibility was too low to score."
                                latest_comments = ["Keep your shoulder, elbow, and wrist visible."]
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
                                for comment in latest_comments or ["No major rule issue detected."]:
                                    print(" - " + comment)
                                print("   Rule scores:", rep_result["rule_scores"])
                                print("   Features:", rep_result["features"])

                    rep_samples = segmenter["rep_samples"]
                    live_cue = None
                    if rep_samples:
                        if CAMERA_VIEW != "front" and len(rep_samples) >= 6:
                            trunk_samples = [s["trunk_lean_deg"] for s in rep_samples[:5] if np.isfinite(s["trunk_lean_deg"])]
                            if trunk_samples and np.isfinite(row["trunk_lean_deg"]):
                                if abs(row["trunk_lean_deg"] - float(np.median(trunk_samples))) > 18.0:
                                    live_cue = "Keep your torso steady; avoid rocking or swinging."

                        if live_cue is None and len(rep_samples) > SPEED_STRIDE:
                            previous = rep_samples[-1 - SPEED_STRIDE]
                            delta_t = row["time_s"] - previous["time_s"]
                            if delta_t > 0 and abs(row["elbow_angle"] - previous["elbow_angle"]) / delta_t > JERK_SPEED_DEG_S:
                                live_cue = "Move smoothly; avoid jerking."

                    if live_cue:
                        instant_comment = live_cue
                        instant_comment_until = frame_index + 20
                    elif frame_index > instant_comment_until:
                        instant_comment = ""

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 178), (12, 12, 12), -1)
                if pose_found:
                    cv2.putText(frame, f"Camera: {CAMERA_VIEW} | Arm: {active_side or WORKING_SIDE}", (12, 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                    cv2.putText(frame, f"Phase: {segmenter['phase']} | Reps: {len(rep_results)}", (12, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
                    status_color = (0, 220, 0) if latest_score is not None and latest_score >= ALERT_THRESHOLD else (0, 190, 255)
                    draw_centered(frame, latest_status[:58], 96, 0.72, status_color, 2)
                    visible_comments = [instant_comment] if instant_comment else latest_comments[:2]
                    for idx, comment in enumerate(visible_comments[:2]):
                        text = ("FIX: " + comment)[:82] if instant_comment else comment[:82]
                        draw_centered(frame, text, 128 + idx * 23, 0.43, (0, 0, 255), 2 if instant_comment else 1)
                else:
                    cv2.putText(frame, f"Reps: {len(rep_results)}", (12, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
                    cv2.putText(frame, "Pose not detected. Step back and keep your upper body visible.", (12, 96),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 190, 255), 2)

                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                frame_index += 1
    finally:
        capture.release()

    final_samples = segmenter["rep_samples"][segmenter["start_idx"]:]
    if segmenter["phase"] == "flexed" and final_samples and segmenter["flex_min"] is not None:
        final_rom = segmenter["ext_peak"] - segmenter["flex_min"]
        final_duration = final_samples[-1]["time_s"] - final_samples[0]["time_s"]
        if final_rom >= MIN_REP_ROM and final_duration >= MIN_REP_DURATION:
            final_result = score_rep(final_samples, CAMERA_VIEW, TWO_ARM, include_descent=False)
            if final_result is not None:
                final_result["rep"] = len(rep_results) + 1
                rep_results.append(final_result)
                print(f"\nREP {final_result['rep']} | FORM SCORE: {final_result['score']:.1f}% | VIDEO-END REP")
                for comment in final_result["comments"] or ["No major rule issue detected."]:
                    print(" - " + comment)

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
        print("\nNo complete reps were scored. Keep the selected arm visible and complete a full rep.")

    total_pages = max(1, (len(rep_results) + PAGE_SIZE - 1) // PAGE_SIZE)
    page_number = 0
    while True:
        cv2.imshow(WINDOW_NAME, make_summary_page(page_number, rep_results, video_average, below_threshold))
        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("n"):
            page_number = (page_number + 1) % total_pages
        elif key == ord("p"):
            page_number = (page_number - 1) % total_pages
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
