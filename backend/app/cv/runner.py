"""Purpose: child-process entry point that runs one legacy coach headless.

Usage: python -m app.cv.runner <exercise_key> <video> <options-json> <output-json>

The legacy scripts ask questions with input() and open OpenCV windows. Here those
calls are replaced, so the scripts (and their scoring rules) stay unmodified.
A separate process also keeps their module-level state from leaking between jobs.
"""
import builtins
import json
import sys
import traceback
import threading
from contextlib import contextmanager
from pathlib import Path

import cv2

from app.cv.base import json_safe
from app.cv.registry import get_adapter


# These flags describe different concerns: ``live`` selects webcam behavior,
# while ``show`` streams annotated frames for either a webcam or a video file.
live = False
show = None
stop_requested = threading.Event()


def video_answers(
    video_path: Path,
    options: dict[str, str],
    prompt_to_option: dict[str, str],
) -> dict[str, str]:
    """Build the same video-input answer map for each prompt-driven exercise."""
    source_kind, source_value = input_source(video_path)
    answers = {"Input source": source_kind, "Video file path": source_value}
    answers.update({prompt: options[key] for prompt, key in prompt_to_option.items()})
    return answers


def input_source(video_path: Path, live_mode: bool = False) -> tuple[str, str]:
    """Normalize video and webcam source values for legacy and native coaches."""
    return ("webcam", "0") if live_mode else ("video", str(video_path))


@contextmanager
def headless(answers: dict[str, str]):
    """Answer prompts by their text and disable every window call."""
    if live:
        answers = {**answers, "Input source": "webcam", "Camera index": "0"}

    def fake_input(prompt: str = "") -> str:
        for start, answer in answers.items():
            if prompt.startswith(start):
                return answer
        raise RuntimeError(f"Unexpected prompt from legacy script: {prompt!r}")

    originals = {name: getattr(cv2, name, None) for name in ("imshow", "waitKey", "destroyAllWindows")}
    original_input = builtins.input
    builtins.input = fake_input
    cv2.imshow = show or (lambda *args: None)
    cv2.destroyAllWindows = lambda: None
    def controlled_wait_key(delay=0):
        # The WebSocket's "Finish set" request becomes a normal q key to every
        # legacy coach, so its existing loop exits and returns partial results.
        # Batch video runs have no keyboard input either; q closes coaches'
        # paginated summary windows after their final report is captured.
        return ord("q") if stop_requested.is_set() or delay <= 0 else -1

    cv2.waitKey = controlled_wait_key
    try:
        yield
    finally:
        builtins.input = original_input
        for name, function in originals.items():
            setattr(cv2, name, function)


def check_video(path: str) -> bool:
    capture = cv2.VideoCapture(path)
    ok = capture.isOpened() and capture.read()[0]
    capture.release()
    return ok


def main() -> None:
    key, video, options, out = sys.argv[1:5]
    try:
        if not check_video(video):
            payload = {"error_code": "video_unreadable"}
        else:
            payload = json_safe(get_adapter(key).run_native(Path(video), json.loads(options)))
    except BaseException as exc:  # legacy code also raises SystemExit
        traceback.print_exc()
        payload = {"error_code": "analysis_failed", "message": f"{type(exc).__name__}: {exc}"}
    Path(out).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

