"""Run the coach on the webcam, or on a video file passed as an argument."""

import sys

from shoulder_press_coach import FormCoach


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "webcam"
    coach = FormCoach(view="front", arm="auto", show_window=True, report_path="reps.json")
    summary = coach.run(path)
    if summary.average is None:
        print("\nNo complete reps were scored.")
        return
    print(f"\n{len(summary.reps)} reps, average {summary.average:.0f}/100")
    for rep in summary.reps:
        print(f"Rep {rep.rep}: {rep.score:.0f}/100")
        for sentence in rep.failed:
            print("  - " + sentence)


if __name__ == "__main__":
    main()
