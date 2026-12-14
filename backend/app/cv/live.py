"""Purpose: run one coach and stream annotated webcam or uploaded-video frames."""
import json
import os
import struct
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from app.cv import runner
from app.cv.registry import get_adapter


class FrameStreamer:
    """Downscale and stream every annotated frame, paced to file FPS if set."""

    def __init__(self, send, fps: float = 0.0, max_width: int = 640) -> None:
        self.send = send
        self.frame_interval = 1.0 / fps if fps > 0 else 0.0
        self.max_width = max_width
        self.next_frame_at = 0.0

    def __call__(self, _window, image) -> None:
        if self.frame_interval:
            now = time.monotonic()
            if not self.next_frame_at:
                self.next_frame_at = now
            elif now < self.next_frame_at:
                time.sleep(self.next_frame_at - now)
            self.next_frame_at = max(self.next_frame_at, time.monotonic()) + self.frame_interval

        height, width = image.shape[:2]
        if width > self.max_width:
            image = cv2.resize(image, (self.max_width, round(height * self.max_width / width)))
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            self.send(b"F", encoded.tobytes())


class PipeCapture:
    """Stands in for cv2.VideoCapture. Like a real camera it hands out the newest frame only."""

    def __init__(self, stream) -> None:
        self.frame = None
        self.ended = False
        self.changed = threading.Condition()
        threading.Thread(target=self._receive, args=(stream,), daemon=True).start()

    def _receive(self, stream) -> None:
        while len(header := stream.read(4)) == 4 and (size := struct.unpack(">I", header)[0]):
            image = cv2.imdecode(np.frombuffer(stream.read(size), np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                with self.changed:
                    self.frame, self.size = image, image.shape[:2]
                    self.changed.notify_all()
        with self.changed:
            self.ended = True
            self.changed.notify_all()

    def read(self):
        with self.changed:
            self.changed.wait_for(lambda: self.frame is not None or self.ended)
            frame, self.frame = self.frame, None
        return frame is not None, frame

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return 30.0
        with self.changed:
            self.changed.wait_for(lambda: hasattr(self, "size") or self.ended)
        height, width = getattr(self, "size", (0, 0))
        return {cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height}.get(prop, 0.0)

    def isOpened(self):
        return True

    def set(self, *args):
        return False

    def release(self):
        pass


def main() -> None:
    key, options = sys.argv[1], json.loads(sys.argv[2])
    video_path = Path(sys.argv[4]) if len(sys.argv) > 3 and sys.argv[3] == "--video" else None
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # the scripts print a lot; keep that out of the frame stream

    def send(kind: bytes, data: bytes) -> None:
        out.write(kind + struct.pack(">I", len(data)) + data)
        out.flush()

    try:
        runner.live = video_path is None
        runner.stop_requested.clear()
        fps = 30.0
        if video_path is None:
            capture = PipeCapture(sys.stdin.buffer)
            cv2.VideoCapture = lambda *args: capture
        else:
            # Read metadata only; the exercise coach opens and reads the original
            # file itself, preserving its native VIDEO-mode timestamps.
            metadata_capture = cv2.VideoCapture(str(video_path))
            if metadata_capture.isOpened():
                reported_fps = float(metadata_capture.get(cv2.CAP_PROP_FPS))
                if np.isfinite(reported_fps) and reported_fps > 0:
                    fps = reported_fps
            metadata_capture.release()

            def read_control() -> None:
                if sys.stdin.buffer.readline().strip() == b"stop":
                    runner.stop_requested.set()

            threading.Thread(target=read_control, daemon=True).start()

        runner.show = FrameStreamer(send, fps if video_path is not None else 0.0)
        adapter = get_adapter(key)
        from mediapipe.tasks.python import vision
        original_create = vision.PoseLandmarker.create_from_options
        ready_sent = False

        def create_when_ready(*args, **kwargs):
            nonlocal ready_sent
            landmarker = original_create(*args, **kwargs)
            if not ready_sent:
                send(b"K", b"")
                ready_sent = True
            return landmarker

        # Every exercise uses MediaPipe PoseLandmarker; signal only after its model loads.
        vision.PoseLandmarker.create_from_options = staticmethod(create_when_ready)
        if video_path is not None:
            native = adapter.run_native(video_path, options)
        else:
            with tempfile.NamedTemporaryFile() as unused:  # some scripts require a path value
                native = adapter.run_native(Path(unused.name), options)
        native = runner.json_safe(native)
        payload = adapter.to_result(native, options).model_dump(mode="json")
    except BaseException as exc:
        traceback.print_exc()
        payload = {"error_code": "analysis_failed", "message": f"{type(exc).__name__}: {exc}"}
    send(b"R", json.dumps(payload).encode())


if __name__ == "__main__":
    main()
