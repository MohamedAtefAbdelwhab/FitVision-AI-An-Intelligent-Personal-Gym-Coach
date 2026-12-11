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

from collections import deque
import numpy as np

TOP = 150.0
BOTTOM = 100.0
REP_DOWN = 130.0
ALERT_THRESHOLD = 60.0
GOOD_FORM_THRESHOLD = 80.0
LOW_ROM_CAP = 55.0
LOW_ROM_BOTTOM = 130.0
LOW_ROM_DEG = 50.0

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
AUTO_SIDE_FRAMES = 30
LOCKOUT_MAX_S = 1.0
LOCKOUT_DROP_DEG = 3.0
ALIGNMENT_CUE_DEG = 150.0

CUES = {
    "depth": "Lower your chest closer to the floor.",
    "lockout": "Extend your elbows more at the top.",
    "body_alignment": "Keep your shoulders, hips, and ankles aligned.",
    "lowering": "Lower your body more slowly and with control.",
    "smoothness": "Avoid sudden or jerky movements.",
}

def clip01(value):
    return float(np.clip(value, 0.0, 1.0))

def depth_fraction(bottom):
    return (130.0 - bottom) / 40.0

def lockout_fraction(top):
    return (top - 140.0) / 30.0

def alignment_fraction(angle):
    return (angle - 150.0) / 30.0

def lowering_fraction(seconds):
    return (seconds - 0.4) / 0.5

def smoothness_fraction(speed):
    return (JERK_SPEED_DEG_S - speed) / 350.0

def rating_label(score):
    if score >= GOOD_FORM_THRESHOLD:
        return "GOOD"
    if score >= ALERT_THRESHOLD:
        return "FAIR"
    return "POOR"

SMOOTH_KEYS = ["elbow_angle", "body_angle"]

def make_smoother():
    return {key: deque(maxlen=SMOOTH_WINDOW) for key in SMOOTH_KEYS}

def smooth_row(row, history):
    """Rolling median over recent frames to remove landmark jitter before thresholds."""
    for key in SMOOTH_KEYS:
        value = row[key]
        if np.isfinite(value):
            history[key].append(value)
        if history[key]:
            row[key] = float(np.median(history[key]))
    return row

def new_segmenter():
    return {"phase": "WAITING_FOR_TOP", "samples": [], "bottom_idx": None}

def segment_step(state, row):
    """Advance the push-up state machine by one smoothed frame.
    Returns the finished rep's samples (top -> bottom -> top) when a rep closes, else None."""
    angle = row["elbow_angle"]
    if not np.isfinite(angle):
        return None

    phase = state["phase"]

    if phase == "WAITING_FOR_TOP":
        if angle >= TOP:
            state["phase"] = "GOING_DOWN"
            state["samples"] = [row]
        return None

    samples = state["samples"]
    samples.append(row)

    if phase == "GOING_DOWN":
        if angle >= TOP:

            state["samples"] = [row]
        elif angle <= REP_DOWN:
            state["phase"] = "GOING_UP"
            state["bottom_idx"] = len(samples) - 1
        return None

    if phase == "GOING_UP":

        if angle < samples[state["bottom_idx"]]["elbow_angle"]:
            state["bottom_idx"] = len(samples) - 1
        if angle >= TOP:
            state["phase"] = "LOCKOUT"
            state["peak_idx"] = len(samples) - 1
        return None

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
        state.update(new_segmenter())
        return finished
    return None

def score_pushup_rep(samples):
    usable = [s for s in samples if np.isfinite(s["elbow_angle"])]
    if len(usable) < 6:
        return None

    times = np.array([s["time_s"] for s in usable], dtype=float)
    elbow = np.array([s["elbow_angle"] for s in usable], dtype=float)
    body = np.array([s["body_angle"] for s in usable], dtype=float)

    top_angle = float(np.max(elbow))
    bottom_idx = int(np.argmin(elbow))
    bottom_angle = float(elbow[bottom_idx])
    rom = top_angle - bottom_angle

    body = body[np.isfinite(body)]
    body_alignment = float(np.percentile(body, 10)) if len(body) else np.nan

    top_region = np.nonzero(elbow[:bottom_idx + 1] >= top_angle - 3.0)[0]
    start_idx = int(top_region[-1]) if len(top_region) else 0
    lowering = float(times[bottom_idx] - times[start_idx])

    dt = np.diff(times)
    da = np.abs(np.diff(elbow))
    valid = dt > 1e-6
    peak_speed = float(np.max(da[valid] / dt[valid])) if np.any(valid) else np.nan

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

    low_rom = bottom_angle > LOW_ROM_BOTTOM or rom < LOW_ROM_DEG
    if low_rom:
        score = min(score, LOW_ROM_CAP)

    comments = [CUES[k] for k, v in rules.items() if v < 0.55]

    return {
        "score": float(score),
        "comments": comments,
        "rule_scores": {k: round(100.0 * v, 1) for k, v in rules.items()},
        "features": {
            "elbow_top_deg": round(top_angle, 1),
            "elbow_bottom_deg": round(bottom_angle, 1),
            "elbow_rom_deg": round(rom, 1),
            "body_alignment_deg": round(body_alignment, 1) if np.isfinite(body_alignment) else None,
            "lowering_seconds": round(lowering, 2),
            "max_elbow_speed_deg_per_s": round(peak_speed, 1) if np.isfinite(peak_speed) else None,
            "rom_capped": bool(low_rom),
        },
    }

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

CAMERA_VIEW = "side"
WORKING_SIDE = ask_choice("Arm to score", ["left", "right", "auto"], "auto")

print(f"Setup: {SOURCE_KIND} | side view | push-up | {WORKING_SIDE} arm")
print(f"Per-rep alert threshold: below {ALERT_THRESHOLD:.0f}%")

SIDE_IDS = {
    "left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "ankle": 27},
    "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "ankle": 28},
}

POSE_PAIRS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28)
]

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

def frame_features(landmarks, side, frame_index, elapsed_s, width=1.0, height=1.0, world_landmarks=None):
    """Angles use 3D world landmarks (meters) when available, otherwise pixel-scaled 2D points
    (scaling keeps angles correct when the frame is not square)."""
    ids = SIDE_IDS[side]
    if world_landmarks is not None:
        def P(i):
            return np.array([world_landmarks[i].x, world_landmarks[i].y, world_landmarks[i].z], dtype=float)
    else:
        def P(i):
            return np.array([landmarks[i].x * width, landmarks[i].y * height], dtype=float)

    shoulder, elbow, wrist = P(ids["shoulder"]), P(ids["elbow"]), P(ids["wrist"])
    hip, ankle = P(ids["hip"]), P(ids["ankle"])

    return {
        "frame": int(frame_index),
        "time_s": float(elapsed_s),
        "elbow_angle": joint_angle(shoulder, elbow, wrist),
        "body_angle": joint_angle(shoulder, hip, ankle),
        "confidence": side_visibility(landmarks, side),
    }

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

PHASE_LABELS = {
    "WAITING_FOR_TOP": "Waiting for top position",
    "GOING_DOWN": "Lowering",
    "GOING_UP": "Pushing up",
    "LOCKOUT": "Lockout",
}

import base64
from IPython.display import HTML, display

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

try:
    landmarker = vision.PoseLandmarker.create_from_options(options)
except Exception as exc:
    capture.release()
    cv2.destroyAllWindows()
    raise RuntimeError(
        "Pose Landmarker initialization failed. "
        f"Model file: {MODEL_PATH}. "
        "Re-run the setup cell to refresh the model file. "
        "If it still fails, share the full final traceback line and mediapipe.__version__."
    ) from exc

rep_results = []
frame_log = []
segmenter = new_segmenter()
smoother = make_smoother()
active_side = None if WORKING_SIDE == "auto" else WORKING_SIDE
side_locked = WORKING_SIDE != "auto"
side_conf_history = {"left": [], "right": []}
prev_row = None
frame_index = 0
last_timestamp_ms = -1
latest_status = "Start in the top push-up position."
latest_comments = []
latest_score = None
instant_comment = ""
instant_comment_until = -1
WINDOW_NAME = "Push-Up Form Coach"
PREVIEW_EVERY = 5
preview_handle = None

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
            frame_h, frame_w = frame.shape[:2]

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

                    for side_name in ("left", "right"):
                        side_conf_history[side_name].append(side_visibility(landmarks, side_name))
                    best_side = "left" if np.mean(side_conf_history["left"]) >= np.mean(side_conf_history["right"]) else "right"
                    if best_side != active_side:
                        active_side = best_side
                        segmenter, smoother = new_segmenter(), make_smoother()
                    if len(side_conf_history["left"]) >= AUTO_SIDE_FRAMES:
                        side_locked = True

                row = frame_features(landmarks, active_side, frame_index, timestamp_ms / 1000.0,
                                     width=frame_w, height=frame_h, world_landmarks=world)
                live_cue = None

                if np.isfinite(row["elbow_angle"]) and row["confidence"] >= MIN_CONFIDENCE:
                    row = smooth_row(row, smoother)
                    frame_log.append((row["time_s"], row["elbow_angle"], row["body_angle"]))

                    finished_rep = segment_step(segmenter, row)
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
                            latest_status = (f"REP {rep_result['rep']} | FORM SCORE: {latest_score:.0f}% | "
                                             f"{rating_label(latest_score)}")
                            print(f"\n{latest_status}")
                            for comment in latest_comments or ["No major rule issue detected."]:
                                print(" - " + comment)
                            print("   Rule scores:", rep_result["rule_scores"])
                            print("   Features:", rep_result["features"])

                    if (segmenter["phase"] in {"GOING_DOWN", "GOING_UP"}
                            and np.isfinite(row["body_angle"]) and row["body_angle"] < ALIGNMENT_CUE_DEG):
                        live_cue = CUES["body_alignment"]
                    elif prev_row is not None:
                        dt = row["time_s"] - prev_row["time_s"]
                        if dt > 0 and abs(row["elbow_angle"] - prev_row["elbow_angle"]) / dt > JERK_SPEED_DEG_S:
                            live_cue = CUES["smoothness"]
                    prev_row = row

                if live_cue:
                    instant_comment = live_cue
                    instant_comment_until = frame_index + 20
                elif frame_index > instant_comment_until:
                    instant_comment = ""

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 178), (12, 12, 12), -1)
                cv2.putText(frame, f"Camera: side | Arm: {active_side or WORKING_SIDE}", (12, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1)
                cv2.putText(frame, f"Phase: {PHASE_LABELS[segmenter['phase']]} | Reps: {len(rep_results)}", (12, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1)
                status_color = (0, 220, 0) if latest_score is not None and latest_score >= ALERT_THRESHOLD else (0, 190, 255)
                draw_centered(frame, latest_status[:58], 96, 0.72, status_color, 2)
                visible_comments = [instant_comment] if instant_comment else latest_comments[:2]
                for idx, comment in enumerate(visible_comments[:2]):
                    text = ("FIX: " + comment) if instant_comment else comment
                    draw_centered(frame, text[:82], 128 + idx * 23, 0.43, (0, 0, 255), 2 if instant_comment else 1)
            else:
                cv2.putText(frame, "Pose not detected. Step back and keep your full body visible.", (12, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 190, 255), 2)

            cv2.imshow(WINDOW_NAME, frame)
            if frame_index % PREVIEW_EVERY == 0:
                preview_h, preview_w = frame.shape[:2]
                preview_scale = min(1.0, 720.0 / preview_w)
                preview_frame = (cv2.resize(frame, (int(preview_w * preview_scale), int(preview_h * preview_scale)))
                                 if preview_scale < 1.0 else frame)
                encoded, jpeg = cv2.imencode(".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
                if encoded:
                    image_html = HTML('<img style="max-width:720px" src="data:image/jpeg;base64,'
                                      + base64.b64encode(jpeg.tobytes()).decode("ascii") + '">')
                    if preview_handle is None:
                        preview_handle = display(image_html, display_id=True)
                    else:
                        preview_handle.update(image_html)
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
        print(f"\nREP {final_result['rep']} | FORM SCORE: {final_result['score']:.1f}% | "
              f"{rating_label(final_result['score'])} | ended with the video")
        for comment in final_result["comments"] or ["No major rule issue detected."]:
            print(" - " + comment)

if rep_results:
    video_average = float(np.mean([row["score"] for row in rep_results]))
    below_threshold = sum(row["score"] < ALERT_THRESHOLD for row in rep_results)
    print(f"\nVIDEO SUMMARY | reps: {len(rep_results)} | average form score: {video_average:.1f}%")
    print(f"Reps below {ALERT_THRESHOLD:.0f}%: {below_threshold}")
    for row in rep_results:
        comments = " | ".join(row["comments"]) if row["comments"] else "No major rule issue detected."
        print(f"Rep {row['rep']}: FORM SCORE {row['score']:.1f}% ({rating_label(row['score'])}) | {comments}")
else:
    video_average = None
    below_threshold = 0
    print("\nNo complete reps were scored. Keep the selected arm visible and complete a full push-up.")

PAGE_SIZE = 6

def wrap_summary(text, max_chars=100):
    words = text.split()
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

def make_summary_page(page_number):
    panel = np.zeros((780, 1000, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (1000, 145), (18, 18, 18), -1)
    draw_centered(panel, "PUSH-UP | VIDEO REVIEW", 38, 0.76, (255, 255, 255), 2)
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
        draw_centered(panel, f"REP {row['rep']}  |  FORM SCORE: {row['score']:.1f}%  |  {rating_label(row['score'])}",
                      y, 0.66, color, 2)
        y += 27
        for comment in (row["comments"] or ["No major rule issue detected."])[:2]:
            for line in wrap_summary(comment):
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

import matplotlib.pyplot as plt

if frame_log:
    log = np.array(frame_log, dtype=float)
    t, elbow, body = log[:, 0], log[:, 1], log[:, 2]

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(t, elbow, label="Elbow angle")
    axes[0].axhline(TOP, linestyle="--", color="gray", label=f"Top ({TOP:.0f} deg)")
    axes[0].axhline(BOTTOM, linestyle="--", color="red", label=f"Bottom ({BOTTOM:.0f} deg)")
    axes[0].set_ylabel("Elbow angle (deg)")
    axes[0].set_title("Push-up elbow movement")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(t, body, color="green", label="Body alignment")
    axes[1].axhline(ALIGNMENT_CUE_DEG, linestyle="--", color="gray", label=f"Alignment cue ({ALIGNMENT_CUE_DEG:.0f} deg)")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Shoulder-hip-ankle (deg)")
    axes[1].set_title("Push-up body alignment")
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    plt.show()

if rep_results:
    scores = [r["score"] for r in rep_results]
    good = sum(s >= GOOD_FORM_THRESHOLD for s in scores)
    fair = sum(ALERT_THRESHOLD <= s < GOOD_FORM_THRESHOLD for s in scores)
    poor = sum(s < ALERT_THRESHOLD for s in scores)

    print("=" * 40)
    print("       PUSH-UP PERFORMANCE REPORT")
    print("=" * 40)
    print("Total reps:", len(scores))
    print("Average form score:", round(float(np.mean(scores)), 2), "%")
    print("Good reps:", good, "| Fair reps:", fair, "| Poor reps:", poor)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(["Good", "Fair", "Poor"], [good, fair, poor])
    axes[0].set_title("Push-up form classification")
    axes[0].set_ylabel("Number of reps")
    axes[1].plot(range(1, len(scores) + 1), scores, marker="o")
    axes[1].axhline(GOOD_FORM_THRESHOLD, linestyle="--", label="Good form threshold")
    axes[1].set_xlabel("Rep number")
    axes[1].set_ylabel("Form score")
    axes[1].set_title("Form score per rep")
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    plt.show()
else:
    print("No repetitions detected.")
