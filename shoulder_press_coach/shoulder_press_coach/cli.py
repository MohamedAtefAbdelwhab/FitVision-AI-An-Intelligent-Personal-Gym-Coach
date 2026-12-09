import argparse

from . import config
from .coach import FormCoach


def build_parser():
    parser = argparse.ArgumentParser(
        prog="shoulder_press_coach",
        description="Rule based form coach for the dumbbell shoulder press.",
    )
    parser.add_argument("source", nargs="?", default="webcam",
                        help="'webcam' or a path to a video file (default: webcam)")
    parser.add_argument("--camera", type=int, default=0, help="camera index for the webcam (default: 0)")
    parser.add_argument("--view", choices=config.VIEWS, default="front",
                        help="camera view: front, side or diagonal (default: front)")
    parser.add_argument("--arm", choices=config.ARMS, default="auto",
                        help="arm to score (default: auto)")
    parser.add_argument("--alert-below", type=float, default=config.ALERT_THRESHOLD,
                        help="reps under this score are flagged (default: 60)")
    parser.add_argument("--report", default=None, help="write a JSON report to this path")
    parser.add_argument("--save-video", default=None, help="save the annotated video to this path")
    parser.add_argument("--model", default=None, help="path to the pose model file")
    parser.add_argument("--headless", action="store_true", help="no window, print to the terminal only")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.view == "side" and args.arm == "auto":
        parser.error("the side view needs an explicit arm, pass --arm left or --arm right")
    coach = FormCoach(
        view=args.view,
        arm=args.arm,
        model_path=args.model,
        alert_threshold=args.alert_below,
        show_window=not args.headless,
        save_video=args.save_video,
        report_path=args.report,
        max_frames=args.max_frames,
    )
    print(f"Setup: {args.source} | {args.view} view | {args.arm} arm")
    print(f"Per rep alert under {args.alert_below:.0f}")
    if not args.headless:
        print("Press q in the window to stop and see the summary.")
    coach.run(args.source, args.camera)
    return 0
