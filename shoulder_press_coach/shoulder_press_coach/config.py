"""Settings that control rep detection and the score."""

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_FILENAME = "pose_landmarker_lite.task"

VIEWS = ("front", "side", "diagonal")
ARMS = ("left", "right", "auto")

ALERT_THRESHOLD = 60.0
PASS_MARK = 0.6
SMOOTH_WINDOW = 5
MAX_FRAME_WIDTH = 1280
DISPLAY_WINDOW_WIDTH = 1280
DISPLAY_WINDOW_HEIGHT = 720
AUTO_ARM_FRAMES = 30
MIN_CONFIDENCE = 0.30
ARM_CONFIDENCE_FOR_SYMMETRY = 0.50

# A rep needs this much elbow travel before it counts.
MIN_REP_RANGE_DEG = 35.0
MIN_REP_SECONDS = 0.6
RETURN_TOLERANCE_DEG = 12.0
RESTART_DROP_DEG = 12.0
MAX_PREP_SECONDS = 1.5

# A short pump is capped so it cannot look like a good rep.
SHALLOW_RANGE_DEG = 40.0
SHALLOW_SCORE_CAP = 55.0

# Review prompt only. It does not change a rep's score or pass/fail checks.
SHORT_RANGE_REVIEW_DEG = 55.0

# A rule that scores zero still leaves a little room, so one fault does not zero the rep.
MIN_RULE_SCORE = 0.02
