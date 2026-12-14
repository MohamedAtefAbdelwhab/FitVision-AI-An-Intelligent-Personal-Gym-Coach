"""Runtime tests for streamed frame pacing and the parent/child live wiring."""
import io
import json
import struct
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.cv import runner
from app.cv.live import FrameStreamer, PipeCapture
from app.cv.live_session import LiveSession


class FrameStreamerTests(unittest.TestCase):
    def collect(self):
        sent = []
        return sent, (lambda kind, data: sent.append((kind, data)))

    def test_downscales_wide_frames_to_640_without_cropping(self) -> None:
        sent, send = self.collect()
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        FrameStreamer(send)(None, image)
        self.assertEqual(len(sent), 1)
        kind, data = sent[0]
        self.assertEqual(kind, b"F")
        decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (360, 640))

    def test_keeps_frames_that_are_already_narrow(self) -> None:
        sent, send = self.collect()
        FrameStreamer(send)(None, np.zeros((240, 320, 3), dtype=np.uint8))
        decoded = cv2.imdecode(np.frombuffer(sent[0][1], np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (240, 320))

    def test_paces_frames_to_the_video_fps(self) -> None:
        _, send = self.collect()
        streamer = FrameStreamer(send, fps=20)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        streamer(None, image)
        started = time.monotonic()
        streamer(None, image)
        self.assertGreaterEqual(time.monotonic() - started, 0.03)


class PipeCaptureTests(unittest.TestCase):
    def test_reassembles_frames_and_reports_dimensions(self) -> None:
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        payload = encoded.tobytes()
        capture = PipeCapture(io.BytesIO(struct.pack(">I", len(payload)) + payload))

        readable, frame = capture.read()
        self.assertTrue(readable)
        self.assertEqual(frame.shape[:2], (48, 64))
        self.assertEqual(capture.get(cv2.CAP_PROP_FPS), 30.0)
        self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_WIDTH), 64)
        self.assertEqual(capture.get(cv2.CAP_PROP_FRAME_HEIGHT), 48)
        self.assertFalse(capture.read()[0])


class RunnerHeadlessTests(unittest.TestCase):
    def tearDown(self) -> None:
        runner.stop_requested.clear()
        runner.show = None

    def test_stop_request_turns_waitkey_into_q(self) -> None:
        runner.stop_requested.set()
        with runner.headless({}):
            self.assertEqual(cv2.waitKey(5), ord("q"))
            cv2.destroyAllWindows()

    def test_waitkey_is_blocking_without_stop_and_zero_delay_is_q(self) -> None:
        with runner.headless({}):
            self.assertEqual(cv2.waitKey(5), -1)
            self.assertEqual(cv2.waitKey(0), ord("q"))

    def test_show_callback_receives_annotated_frames(self) -> None:
        seen = []
        runner.show = lambda window, image: seen.append((window, image.shape))
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        with runner.headless({}):
            cv2.imshow("coach", frame)
        self.assertEqual(seen, [("coach", (10, 10, 3))])


class FakeProcess:
    def __init__(self, *_args, **_kwargs) -> None:
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO()
        self.stderr = None
        self.killed = False

    def poll(self):
        return None

    def kill(self) -> None:
        self.killed = True

    def wait(self) -> None:
        return None


class LiveSessionTests(unittest.TestCase):
    def start(self, **kwargs):
        commands = []

        def factory(*args, **_kwargs):
            commands.append(args[0])
            return FakeProcess()

        with patch("app.cv.live_session.subprocess.Popen", side_effect=factory):
            session = LiveSession("lateral_raise", {}, **kwargs)
        return session, commands[0]

    def test_video_mode_passes_the_file_and_stops_with_a_line(self) -> None:
        session, command = self.start(video_path=Path("unused.mp4"))
        self.assertIn("--video", command)
        self.assertEqual(command[-1], str(session.video_path))
        session.stop()
        self.assertEqual(session.process.stdin.getvalue(), b"stop\n")

    def test_webcam_mode_sends_a_zero_length_frame_to_stop(self) -> None:
        session, command = self.start()
        self.assertNotIn("--video", command)
        session.stop()
        self.assertEqual(session.process.stdin.getvalue(), struct.pack(">I", 0))

    def test_receive_returns_result_when_child_closes_the_pipe(self) -> None:
        session, _ = self.start()
        kind, data = session.receive()
        self.assertEqual(kind, "R")
        self.assertEqual(json.loads(data), {"error_code": "analysis_failed"})


if __name__ == "__main__":
    unittest.main()
