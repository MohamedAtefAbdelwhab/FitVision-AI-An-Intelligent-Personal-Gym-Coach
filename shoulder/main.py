"""Run the coach on a webcam or a video file."""

import argparse

from coach import ARMS, VIEWS, FormCoach


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="shoulder_press_coach",
        description="Rule based form coach for the dumbbell shoulder press.",
    )
    parser.add_argument("source", nargs="?", default="webcam",
                        help="'webcam' or a path to a video file (default: webcam)")
    parser.add_argument("--camera", type=int, default=0, help="camera index for the webcam (default: 0)")
    parser.add_argument("--view", choices=VIEWS, default="front",
                        help="camera view: front, side or diagonal (default: front)")
    parser.add_argument("--arm", choices=ARMS, default="auto",
                        help="arm to follow (default: auto, front and diagonal only)")
    parser.add_argument("--report", default=None, help="write the checks to a JSON file")
    parser.add_argument("--save-video", default=None, help="save the annotated video to this path")
    parser.add_argument("--model", default=None, help="path to the pose model file")
    parser.add_argument("--headless", action="store_true", help="no window, print to the terminal only")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    args = parser.parse_args(argv)

    if args.view == "side" and args.arm == "auto":
        parser.error("the side view needs an explicit arm, pass --arm left or --arm right")

    coach = FormCoach(
        view=args.view,
        arm=args.arm,
        model_path=args.model,
        show_window=not args.headless,
        save_video=args.save_video,
        report_path=args.report,
        max_frames=args.max_frames,
    )
    print(f"Setup: {args.source} | {args.view} view | {args.arm} arm")
    if not args.headless:
        print("Press q in the window to stop.")
    coach.run(args.source, args.camera)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
