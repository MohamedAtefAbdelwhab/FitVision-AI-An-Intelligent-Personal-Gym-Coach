"""Purpose: child process that runs one coach on webcam frames sent by the browser.

stdin:  [4-byte length][JPEG] per frame; length 0 ends the set.
stdout: [b"F" or b"R"][4-byte length][annotated JPEG or result JSON].
K = CV model ready; F = annotated JPEG; R = final result. Frames stay in memory.
"""
import json
import os
import struct
import sys
import tempfile
import threading
import traceback
from pathlib import Path

import cv2
import numpy as np

from app.cv import runner
from app.cv.registry import get_adapter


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
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # the scripts print a lot; keep that out of the frame stream

    def send(kind: bytes, data: bytes) -> None:
        out.write(kind + struct.pack(">I", len(data)) + data)
        out.flush()

    try:
        capture = PipeCapture(sys.stdin.buffer)
        cv2.VideoCapture = lambda *args: capture
        runner.live = True
        runner.show = lambda window, image: send(b"F", cv2.imencode(".jpg", image)[1].tobytes())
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
        with tempfile.NamedTemporaryFile() as unused:  # some scripts want a path to exist
            native = runner.json_safe(adapter.run_native(Path(unused.name), options))
        payload = adapter.to_result(native, options).model_dump(mode="json")
    except BaseException as exc:
        traceback.print_exc()
        payload = {"error_code": "analysis_failed", "message": f"{type(exc).__name__}: {exc}"}
    send(b"R", json.dumps(payload).encode())


if __name__ == "__main__":
    main()
