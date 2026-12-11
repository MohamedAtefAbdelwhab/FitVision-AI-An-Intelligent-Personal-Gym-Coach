"""Purpose: parent-side handle for one live webcam set (see live.py)."""
import json
import struct
import subprocess
import sys

from app.cv.base import BACKEND_DIR
from app.cv.registry import get_adapter


class LiveSession:
    def __init__(self, exercise_key: str, options: dict | None = None) -> None:
        adapter = get_adapter(exercise_key)
        if adapter is None:
            raise ValueError("Unknown exercise")
        self.options = adapter.validate_options(options)
        self.process = subprocess.Popen(
            [sys.executable, "-m", "app.cv.live", exercise_key, json.dumps(self.options)],
            cwd=BACKEND_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def send(self, jpeg: bytes) -> None:
        self.process.stdin.write(struct.pack(">I", len(jpeg)) + jpeg)
        self.process.stdin.flush()

    def stop(self) -> None:
        """End the set; the coach then produces the result."""
        self.process.stdin.write(struct.pack(">I", 0))
        self.process.stdin.flush()

    def receive(self) -> tuple[str, bytes]:
        """Blocks for the next message: ("F", jpeg) or ("R", result json)."""
        header = self.process.stdout.read(5)
        if len(header) < 5:
            return "R", json.dumps({"error_code": "analysis_failed"}).encode()
        return header[:1].decode(), self.process.stdout.read(struct.unpack(">I", header[1:])[0])

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()
        for pipe in (self.process.stdin, self.process.stdout):
            try:
                pipe.close()
            except OSError:
                pass
