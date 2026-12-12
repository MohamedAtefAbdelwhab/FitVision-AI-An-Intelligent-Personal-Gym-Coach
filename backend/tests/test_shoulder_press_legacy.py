from collections import deque

from app.cv.exercises.shoulder_press.legacy import (
    MIN_CONFIDENCE,
    MIN_REP_SECONDS,
    FrameFeatures,
    PoseTracker,
    RepSegmenter,
    check_rep,
    frame_timestamp_ms,
    is_usable_rep_frame,
    unfinished_rep,
)


def feature(angle, time_s, confidence=1.0):
    return FrameFeatures(
        frame=int(time_s * 10),
        time_s=time_s,
        side="left",
        elbow_angle=angle,
        arm_from_torso=10.0,
        wrist_above_shoulder=0.5,
        elbow_below_shoulder=0.0,
        elbow_spread=0.5,
        wrist_over_elbow=0.05,
        wrist_drift=0.05,
        back_arch=0.0,
        head_forward=0.0,
        trunk_lean=2.0,
        left_elbow=angle,
        right_elbow=angle,
        left_arm_conf=confidence,
        right_arm_conf=confidence,
        confidence=confidence,
    )


def feed(segmenter, angles, interval, confidence_by_index=None):
    finished = []
    for index, angle in enumerate(angles):
        confidence = (confidence_by_index or {}).get(index, 1.0)
        row = feature(angle, index * interval, confidence)
        if is_usable_rep_frame(row):
            rep = segmenter.step(row)
            if rep is not None:
                finished.append(rep)
    return finished


def test_normal_rep_counts_and_fast_rep_is_rejected():
    assert MIN_REP_SECONDS == 0.40
    normal = RepSegmenter()
    completed = feed(normal, [90, 95, 110, 130, 145, 130, 110, 95, 90], 0.1)
    assert len(completed) == 1
    assert completed[0][-1].time_s - completed[0][0].time_s >= MIN_REP_SECONDS

    fast = RepSegmenter()
    assert feed(fast, [90, 95, 110, 130, 145, 130, 110, 95, 90], 0.04) == []


def test_live_timestamp_uses_elapsed_clock_at_about_ten_fps():
    start = 100.0
    stamps = [
        frame_timestamp_ms(index, 30.0, live=True, started_at=start,
                           now=start + index * 0.1, last_timestamp_ms=(index - 1) * 100)
        for index in range(9)
    ]
    assert stamps == [index * 100 for index in range(9)]

    video_stamps = [
        frame_timestamp_ms(index, 30.0, live=False, started_at=start,
                           now=start + index * 0.1, last_timestamp_ms=(index - 1) * 33)
        for index in range(3)
    ]
    assert video_stamps == [0, 33, 66]


def test_low_confidence_and_nonfinite_frames_never_reach_segmenter():
    segmenter = RepSegmenter()
    valid = feature(90.0, 0.0)
    segmenter.step(valid)
    initial_count = len(segmenter.samples)

    low_confidence = feature(150.0, 0.1, MIN_CONFIDENCE - 0.01)
    assert not is_usable_rep_frame(low_confidence)
    assert segmenter.step(low_confidence) is None
    assert len(segmenter.samples) == initial_count
    assert segmenter.phase == "bottom"

    invalid_angle = feature(float("nan"), 0.2)
    assert not is_usable_rep_frame(invalid_angle)
    assert segmenter.step(invalid_angle) is None
    assert len(segmenter.samples) == initial_count


def test_switching_arms_can_clear_pose_smoothing_history():
    tracker = PoseTracker.__new__(PoseTracker)
    tracker.history = {"elbow_angle": deque([95.0, 120.0])}

    tracker.reset_smoothing()

    assert not tracker.history["elbow_angle"]


def test_unfinished_last_rep_skips_tempo_check():
    segmenter = RepSegmenter()
    feed(segmenter, [90, 100, 115, 130, 145, 150, 150], 0.1)
    last = unfinished_rep(segmenter)
    assert last is not None

    result = check_rep(last, "front", skip_tempo=True)
    assert result is not None
    assert "tempo" not in result["rule_scores"]

