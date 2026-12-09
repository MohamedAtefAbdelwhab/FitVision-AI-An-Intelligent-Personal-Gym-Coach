import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from . import config
from .features import FeatureSmoother, extract_features, side_confidence
from .feedback import HONESTY_LINE, ConsoleReport, Hud, draw_pose, framing_guidance, summary_panel
from .pose import PoseTracker
from .scoring import RepResult, RepScorer, SetDrift, analyse_set
from .segmentation import RepSegmenter

WINDOW_NAME = "Shoulder Press Form Coach"


@dataclass
class Summary:
    source: str
    view: str
    arm: str
    reps: List[RepResult] = field(default_factory=list)
    alert_threshold: float = config.ALERT_THRESHOLD
    drift: Optional[SetDrift] = None

    @property
    def average(self) -> Optional[float]:
        if not self.reps:
            return None
        return float(np.mean([rep.score for rep in self.reps]))

    @property
    def verdict(self) -> str:
        """One plain sentence for the set: which check failed most often, and the cue for it."""
        if not self.reps:
            return "No complete reps were scored."
        counts = {}
        for rep in self.reps:
            for check in rep.checks:
                if not check["passed"]:
                    counts[check["name"]] = counts.get(check["name"], 0) + 1
        if not counts:
            return f"All {len(self.reps)} reps passed every check."
        name, hits = max(counts.items(), key=lambda item: (item[1], item[0]))
        cue = next(check["cue"] for rep in self.reps for check in rep.checks if check["name"] == name)
        return f"{hits} of {len(self.reps)} reps failed the same check. {cue}"

    @property
    def below_threshold(self) -> int:
        return sum(1 for rep in self.reps if rep.score < self.alert_threshold)

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "view": self.view,
            "arm": self.arm,
            "note": HONESTY_LINE,
            "verdict": self.verdict,
            "reps": [
                {
                    "rep": rep.rep,
                    "checks": rep.checks,
                    "failed": rep.failed,
                    "passed": rep.passed,
                    "score": round(rep.score, 1),
                    "rule_scores": rep.rule_scores,
                    "metrics": rep.metrics,
                    "capped": rep.capped,
                    "review_flags": rep.review_flags,
                }
                for rep in self.reps
            ],
            "average": round(self.average, 1) if self.average is not None else None,
            "below_threshold": self.below_threshold,
            "set_drift": self.drift.as_dict() if self.drift is not None else None,
        }


class FormCoach:
    def __init__(
        self,
        view: str = "front",
        arm: str = "auto",
        model_path: Optional[str] = None,
        alert_threshold: float = config.ALERT_THRESHOLD,
        show_window: bool = True,
        save_video: Optional[str] = None,
        report_path: Optional[str] = None,
        max_frames: Optional[int] = None,
    ):
        if view not in config.VIEWS:
            raise ValueError(f"view must be one of {config.VIEWS}")
        if arm not in config.ARMS:
            raise ValueError(f"arm must be one of {config.ARMS}")
        if view == "side" and arm == "auto":
            raise ValueError("the side view needs an explicit arm, pass arm='left' or arm='right'")

        self.view = view
        self.arm = arm
        self.model_path = model_path
        self.show_window = show_window
        self.save_video = save_video
        self.report_path = report_path
        self.max_frames = max_frames
        self.scorer = RepScorer(alert_threshold=alert_threshold)
        self.hud = Hud(view, alert_threshold)
        self.console = ConsoleReport(alert_threshold)

    def run(self, source: str = "webcam", camera_index: int = 0) -> Summary:
        target = camera_index if source == "webcam" else source
        capture = cv2.VideoCapture(target)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open {source}. Check the path or the camera index.")
        if source == "webcam":
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < 1.0:
            fps = 30.0

        try:
            with PoseTracker(self.model_path) as tracker:
                summary = self.process(capture, tracker, fps, source)
        finally:
            capture.release()
            if self.show_window:
                cv2.destroyAllWindows()

        if self.report_path:
            Path(self.report_path).write_text(json.dumps(summary.as_dict(), indent=2))
            print(f"\nReport written to {self.report_path}")
        return summary

    def process(self, capture, tracker, fps: float, source: str) -> Summary:
        segmenter = RepSegmenter()
        smoother = FeatureSmoother()
        results: List[RepResult] = []
        bottoms: List[float] = []
        arm = None if self.arm == "auto" else self.arm
        arm_locked = self.arm != "auto"
        arm_votes = {"left": [], "right": []}

        status = "Move into the press start position."
        comments: List[str] = []
        latest_score = None
        live_cue = ""
        live_cue_until = -1
        writer = None
        window_ready = False
        frame_index = 0
        last_timestamp = -1

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if self.max_frames is not None and frame_index >= self.max_frames:
                break

            height, width = frame.shape[:2]
            if width > config.MAX_FRAME_WIDTH:
                scale = config.MAX_FRAME_WIDTH / float(width)
                frame = cv2.resize(frame, (config.MAX_FRAME_WIDTH, int(height * scale)))

            if self.show_window and not window_ready:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                scale = min(
                    config.DISPLAY_WINDOW_WIDTH / frame.shape[1],
                    config.DISPLAY_WINDOW_HEIGHT / frame.shape[0],
                )
                cv2.resizeWindow(
                    WINDOW_NAME,
                    max(1, int(frame.shape[1] * scale)),
                    max(1, int(frame.shape[0] * scale)),
                )
                window_ready = True

            timestamp = max(int(frame_index * 1000.0 / fps), last_timestamp + 1)
            last_timestamp = timestamp
            pose = tracker.read(frame, timestamp)

            framing_tip = ""
            if pose is None:
                status = "No pose found."
                comments = []
                framing_tip = "Move farther back: keep head, shoulders, arms and hips in frame."
            else:
                draw_pose(frame, pose.landmarks)
                framing_tip = framing_guidance(pose.landmarks)

                if not arm_locked:
                    for name in ("left", "right"):
                        arm_votes[name].append(side_confidence(pose.landmarks, name))
                    pick = "left" if np.mean(arm_votes["left"]) >= np.mean(arm_votes["right"]) else "right"
                    if pick != arm:
                        arm = pick
                        segmenter = RepSegmenter()
                        smoother = FeatureSmoother()
                    if len(arm_votes["left"]) >= config.AUTO_ARM_FRAMES:
                        arm_locked = True

                features = extract_features(pose, arm, frame_index, timestamp / 1000.0, frame.shape[1], frame.shape[0])
                if np.isfinite(features.elbow_angle) and features.confidence >= config.MIN_CONFIDENCE:
                    features = smoother.apply(features)
                    finished = segmenter.step(features)

                    if finished is not None:
                        result = self.scorer.score(finished, self.view, bottoms)
                        if result is None:
                            status = "Rep seen, but the pose was too unclear to score."
                            comments = ["Keep the shoulder, elbow and wrist visible."]
                            latest_score = None
                        else:
                            result.rep = len(results) + 1
                            results.append(result)
                            bottoms.append(result.metrics["bottom_elbow_deg"])
                            latest_score = result.score
                            comments = [check["cue"] for check in result.checks if not check["passed"]]
                            status = self.console.status_line(result)
                            self.console.print_rep(result)

                    if live_cue and frame_index > live_cue_until:
                        live_cue = ""
                    cue = self.live_cue(features, segmenter)
                    if cue:
                        live_cue = cue
                        live_cue_until = frame_index + 20

            self.hud.draw(
                frame, arm, segmenter.phase, len(results), status, comments, live_cue, latest_score, framing_tip
            )

            if self.save_video:
                if writer is None:
                    writer = cv2.VideoWriter(
                        self.save_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0])
                    )
                writer.write(frame)

            if self.show_window:
                cv2.imshow(WINDOW_NAME, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1

        if writer is not None:
            writer.release()

        if segmenter.phase == "top" and segmenter.samples:
            travel = segmenter.top_angle - segmenter.bottom_angle
            duration = segmenter.samples[-1].time_s - segmenter.samples[0].time_s
            if travel >= config.MIN_REP_RANGE_DEG and duration >= config.MIN_REP_SECONDS:
                result = self.scorer.score(segmenter.samples, self.view, bottoms)
                if result is not None:
                    result.rep = len(results) + 1
                    results.append(result)
                    bottoms.append(result.metrics["bottom_elbow_deg"])
                    self.console.print_rep(result, note="last rep runs to the end of the video")

        summary = Summary(
            source=source,
            view=self.view,
            arm=arm or self.arm,
            reps=results,
            alert_threshold=self.scorer.alert_threshold,
            drift=analyse_set(results),
        )
        self.console.print_summary(summary)

        if self.show_window:
            self.show_summary_pages(summary)
        return summary

    def live_cue(self, features, segmenter) -> str:
        if np.isfinite(features.elbow_below_shoulder) and features.elbow_below_shoulder > 0.22:
            return "Keep the elbow at shoulder height."
        if len(segmenter.samples) >= 6:
            baseline = [s.trunk_lean for s in segmenter.samples[:5] if np.isfinite(s.trunk_lean)]
            if baseline and np.isfinite(features.trunk_lean):
                if abs(features.trunk_lean - float(np.median(baseline))) > 12.0:
                    return "Keep the torso still."
        return ""

    def show_summary_pages(self, summary: Summary):
        per_page = 6
        total_pages = max(1, (len(summary.reps) + per_page - 1) // per_page)
        page = 0
        while True:
            cv2.imshow(
                WINDOW_NAME,
                summary_panel(summary.reps, summary.average, summary.below_threshold, page,
                              summary.alert_threshold, per_page,
                              summary.drift.notes[0] if summary.drift and summary.drift.notes else None,
                              verdict=summary.verdict),
            )
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                page = (page + 1) % total_pages
            elif key == ord("p"):
                page = (page - 1) % total_pages
