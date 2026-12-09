import cv2
import numpy as np

from .config import ALERT_THRESHOLD

POSE_LINKS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28),
]

HONESTY_LINE = "Rule based pose score. No ground truth, no accuracy figure."

GREEN = (60, 200, 60)
AMBER = (0, 170, 255)
RED = (60, 60, 235)
WHITE = (240, 240, 240)


def draw_pose(frame, landmarks):
    height, width = frame.shape[:2]
    for start, end in POSE_LINKS:
        a, b = landmarks[start], landmarks[end]
        if min(getattr(a, "visibility", 1.0), getattr(b, "visibility", 1.0)) >= 0.25:
            cv2.line(
                frame,
                (int(a.x * width), int(a.y * height)),
                (int(b.x * width), int(b.y * height)),
                (40, 220, 40),
                2,
            )
    for point in landmarks:
        if getattr(point, "visibility", 1.0) >= 0.25:
            cv2.circle(frame, (int(point.x * width), int(point.y * height)), 3, (40, 80, 255), -1)


def left_text(frame, text, x, y, scale, colour, thickness=1):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)


def centred_text(frame, text, y, scale, colour, thickness=1):
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x = max(8, (frame.shape[1] - size[0]) // 2)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)


class Hud:
    def __init__(self, view, alert_threshold=ALERT_THRESHOLD):
        self.view = view
        self.alert_threshold = alert_threshold

    def draw(self, frame, arm, phase, reps, status, comments, live_cue, score, framing_tip=""):
        height, width = frame.shape[:2]
        has_fault = bool(comments) or "FAILED" in status
        colour = AMBER if has_fault else GREEN

        panel_width = min(width - 24, max(370, int(width * 0.48)))
        panel_height = 72
        detail = framing_tip or live_cue or (comments[0] if comments else "All visible checks passed")
        detail = _fit_text(detail, max_chars=max(26, int((panel_width - 24) / 7)))
        header = _fit_text(
            f"{self.view.upper()} | {arm or 'auto'} arm | {status}",
            max_chars=max(32, int((panel_width - 24) / 8)),
        )
        x = width - panel_width - 12
        y = height - panel_height - 12
        roi = frame[y:y + panel_height, x:x + panel_width]
        tint = roi.copy()
        cv2.rectangle(tint, (0, 0), (panel_width, panel_height), (18, 18, 18), -1)
        cv2.addWeighted(tint, 0.72, roi, 0.28, 0, roi)
        cv2.rectangle(frame, (x, y), (width - 12, height - 12), colour, 1)

        cv2.putText(frame, header, (x + 12, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, WHITE, 1)
        cv2.putText(frame, detail, (x + 12, y + 49), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    AMBER if framing_tip else (RED if live_cue or comments else WHITE), 1)
        if score is not None:
            score_text = f"{score:.0f}/100"
            score_size = cv2.getTextSize(score_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
            cv2.putText(frame, score_text, (width - 22 - score_size[0], y + 67),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)


def framing_guidance(landmarks):
    """Prompt for a wider camera setup when key upper-body joints are missing or cropped."""
    required = (0, 11, 12, 13, 14, 15, 16, 23, 24)
    for index in required:
        point = landmarks[index]
        visibility = float(getattr(point, "visibility", 1.0))
        if (visibility < 0.35 or point.x < 0.01 or point.x > 0.99
                or point.y < 0.01 or point.y > 0.99):
            return "Move farther back: keep head, shoulders, arms and hips in frame."
    return ""


def _fit_text(text, max_chars):
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 3].rstrip() + "..."


class ConsoleReport:
    def __init__(self, alert_threshold=ALERT_THRESHOLD):
        self.alert_threshold = alert_threshold

    def status_line(self, result):
        if not result.failed:
            return f"REP {result.rep} | ALL CHECKS PASSED"
        count = len(result.failed)
        return f"REP {result.rep} | {count} CHECK FAILED" if count == 1 else f"REP {result.rep} | {count} CHECKS FAILED"

    def print_rep(self, result, note=None):
        print(f"\nRep {result.rep}")
        if note:
            print("  " + note)
        for flag in result.review_flags:
            print("  Review: " + flag)
        if result.failed:
            print("  What to fix:")
            for sentence in result.failed:
                print("   - " + sentence)
        else:
            print("  What to fix: nothing. Every check passed.")
        if result.capped:
            print("  Short range, so the score is capped.")
        if result.passed:
            print("  What went right:")
            for sentence in result.passed:
                print("   - " + sentence)
        print(f"  Score: {result.score:.0f}/100")

    def print_summary(self, summary):
        print("\nVideo summary")
        print(f"  Source: {summary.source}")
        print(f"  View: {summary.view} | arm: {summary.arm}")
        if not summary.reps:
            print("  No complete reps were scored. Keep the working arm in frame and do a full press.")
        else:
            print(f"  Verdict: {summary.verdict}")
            print(f"  Reps scored: {len(summary.reps)}")
            print(f"  Score summary: {summary.average:.0f}/100, a coarse summary of the checks")
            print(f"  Reps below {self.alert_threshold:.0f}: {summary.below_threshold}")
            print("  Scores: " + ", ".join(f"{rep.score:.0f}" for rep in summary.reps))
        if summary.drift is not None:
            print("  Set drift:")
            for note in summary.drift.notes:
                print("   - " + note)
        print("  " + HONESTY_LINE)


def summary_panel(reps, average, below, page, alert_threshold=ALERT_THRESHOLD, per_page=4, drift_note=None, verdict=None):
    panel = np.zeros((780, 1000, 3), dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (1000, 150), (18, 18, 18), -1)
    centred_text(panel, "SHOULDER PRESS | VIDEO REVIEW", 36, 0.72, WHITE, 2)
    if average is None:
        centred_text(panel, "No complete reps were scored.", 96, 0.6, AMBER, 2)
    else:
        if verdict:
            centred_text(panel, verdict[:96], 86, 0.42, WHITE, 1)
        centred_text(panel, f"{len(reps)} reps, {below} with a failed check, score summary {average:.0f}/100", 116, 0.42, (205, 205, 205), 1)
    if drift_note:
        centred_text(panel, drift_note[:88], 140, 0.38, (200, 200, 200), 1)

    y = 190
    for rep in reps[page * per_page:(page + 1) * per_page]:
        colour = GREEN if rep.score >= alert_threshold else AMBER
        centred_text(panel, f"REP {rep.rep}", y, 0.56, WHITE, 2)
        y += 24
        lines = rep.failed[:2] if rep.failed else ["Nothing to fix. Every check passed."]
        for sentence in lines:
            for line in _wrap(sentence, 98):
                left_text(panel, line, 90, y, 0.36, RED if rep.failed else GREEN, 1)
                y += 17
        for sentence in rep.passed[:1]:
            for line in _wrap(sentence, 98):
                left_text(panel, line, 90, y, 0.36, (205, 205, 205), 1)
                y += 17
        centred_text(panel, f"Score {rep.score:.0f}/100", y + 12, 0.5, colour, 2)
        y += 46

    total_pages = max(1, (len(reps) + per_page - 1) // per_page)
    cv2.putText(panel, HONESTY_LINE, (30, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (195, 195, 195), 1)
    cv2.putText(panel, f"Page {page + 1}/{total_pages}  |  n: next  p: previous  q: close", (30, 752),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (200, 200, 200), 1)
    return panel


def _wrap(text, width):
    words = text.split()
    lines, current = [], ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) > width and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines or [""]
