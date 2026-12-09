import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from .config import MODEL_FILENAME, MODEL_URL


def default_model_path() -> Path:
    return Path.home() / ".cache" / "shoulder_press_coach" / MODEL_FILENAME


def is_valid_task_file(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return bool(archive.namelist()) and archive.testzip() is None
    except (OSError, zipfile.BadZipFile):
        return False


def ensure_model(path: Optional[str] = None) -> Path:
    """Return a working pose model file, downloading it once if needed."""
    model_path = Path(path) if path else default_model_path()
    if is_valid_task_file(model_path):
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    partial = model_path.with_suffix(".download")
    print(f"Downloading the MediaPipe pose model to {model_path}")
    try:
        urllib.request.urlretrieve(MODEL_URL, partial)
        if not is_valid_task_file(partial):
            raise RuntimeError(
                "The pose model download is incomplete. Check the internet connection and run again."
            )
        partial.replace(model_path)
    finally:
        if partial.exists():
            partial.unlink()
    return model_path


@dataclass
class PoseFrame:
    landmarks: list
    world: Optional[list]


class PoseTracker:
    """Opens the pose model once and reads one frame at a time."""

    def __init__(self, model_path: Optional[str] = None):
        self.model_path = ensure_model(model_path)
        self._landmarker = None

    def __enter__(self):
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        return self

    def __exit__(self, *exc_info):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def read(self, frame, timestamp_ms: int) -> Optional[PoseFrame]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.pose_landmarks:
            return None
        world = result.pose_world_landmarks[0] if result.pose_world_landmarks else None
        return PoseFrame(result.pose_landmarks[0], world)
