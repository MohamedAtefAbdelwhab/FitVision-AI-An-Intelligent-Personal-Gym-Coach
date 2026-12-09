# Shoulder Press Form Coach

A rule based form coach for the dumbbell shoulder press. It finds the body with MediaPipe Pose Landmarker, cuts the movement into reps, and checks every rep against a list of rules tied to the bottom of the press, the top, or the turn between them.

Each check gets a plain sentence with the measured value, and the rep ends with a score from 0 to 100 that summarises the checks. The app reports the faults and the score for every rep, then a verdict and a summary for the whole set, on screen and in the terminal.

The score is a weighted blend of the checks, so it is a coaching weight, not a measurement of the lift. The checks are hand set rules, not a trained model, there is no ground truth behind them, and there is no accuracy figure anywhere in this project. Use them as coaching cues.

## What it needs

- Python 3.9 or newer
- A webcam, or a video file of the press

Install the three packages once, from this folder:

    pip install mediapipe opencv-python numpy

The first run downloads the official MediaPipe pose model (about 6 MB) into `~/.cache/shoulder_press_coach`. That is a general pose model, not exercise data.

## Run it

From this folder, with a video file:

    python main.py press.mp4

With the webcam:

    python main.py webcam --view front --arm auto

Flags:

    --camera 0            camera index for the webcam
    --view                front, side or diagonal
    --arm                 left, right or auto
    --report reps.json    write every rep, every check and every measurement to a JSON file
    --save-video out.mp4  save the annotated video
    --headless            no window, terminal output only
    --max-frames 300      stop early, useful while testing

Press q in the window to stop. The terminal prints the faults as each rep finishes, then a summary of the run, and the window shows the summary panel when the video ends.

The same run from Python, from this folder:

    from coach import FormCoach

    coach = FormCoach(view="front", arm="auto", show_window=False, report_path="reps.json")
    report = coach.run("press.mp4")
    for rep in report["reps"]:
        print(rep["rep"], rep["failed"])

## Which view to use

Use the front camera. It is the recommended view for this exercise:

- It sees both arms, so the elbow height against the shoulder and the elbow flare both work.
- It sees the wrist stacked over the elbow at the top.
- The side view hides one arm behind the body, and the checks that need the front view are skipped there.

The side view adds the torso checks and the bar path, so it is worth running once in a while to look at the lower back and the head. It needs an explicit arm, `--arm left` or `--arm right`, because auto cannot tell which arm is nearer the camera. Auto is front and diagonal only.

## What a rep looks like

The terminal prints the faults for the rep, with the value that failed the check:

    Rep 7
      What to fix:
       - At the bottom, the elbow sat 0.24 of a torso below the shoulder, too low.
       - At the top, the elbow stopped at 144 degrees, not straight enough.
      What went right:
       - The torso angle held to 4 degrees of movement.
      Score: 66/100

A rep with nothing wrong prints "What to fix: nothing. Every check passed."

The JSON report has the same shape: for each rep a `checks` list with `name`, `phase`, `passed`, `sentence`, `cue`, `score` and `weight`, the `failed` and `passed` lists of sentences, the rep `score`, the per check `rule_scores`, a `capped` flag and the raw `metrics`.

## The score and the summary

While the video plays, a small box in the bottom right corner of the frame shows the view, the arm, the rep number, how many checks failed on that rep, the cue to fix, and the score. The border and the score are green at 60 and above, amber below it.

The score is the weighted blend described below, 0 to 100, and a check fails below 60. A rep with less than 40 degrees of elbow travel is capped at 55, and the terminal says so under the faults. A score under 60 is flagged as one to review.

When the run ends, the window shows a summary panel, four reps per page:

    n   next page
    p   previous page
    q   close

Each block has the rep number, up to two faults, one thing that went right, and the score. The top of the panel carries the verdict for the set, which names the check that failed most often and the cue for it, and the bottom carries the honesty line and the page number.

`--headless` skips the panel and prints the same summary to the terminal:

    Video summary
      Source: press.mp4
      View: front | arm: left
      Verdict: 7 of 13 reps failed the same check. Finish higher with a straighter arm at the top.
      Reps scored: 13
      Score summary: 81/100, a coarse summary of the checks
      Reps below 60: 2
      Scores: 55, 55, 94, 62, 74, 70, 97, 97, 80, 98, 78, 96, 99
      Set drift:
       - The set held steady from start to end.

Set drift compares the first third of the set with the last third and says if the reps got slower, faster, shorter, or lower scoring. The JSON report carries the same set numbers as `verdict`, `average`, `below_threshold`, `alert_threshold` and `set_drift`.

## The checks

| Check | Phase | Views | What it measures | Cue on screen |
|---|---|---|---|---|
| bottom_elbow_angle | bottom | all | elbow angle at the bottom of the rep | Do not fold the elbow under at the bottom. A shallow rep gets caught by the range check instead. |
| elbow_depth | bottom | front, diagonal | how far the elbow sits below the shoulder line at the bottom | Keep the elbow at shoulder height at the bottom. It is dropping below the shoulder. |
| elbow_flare | bottom | front, diagonal | how far the elbow sits out from the midline, in shoulder widths | Keep the elbows closer to your sides instead of letting them wing out. |
| top_lockout | top | all | elbow angle at the top | Finish higher with a straighter arm at the top. |
| wrist_height | top | front, diagonal | wrist height above the shoulder at the top | Press the wrist clearly above the shoulder at the top. |
| wrist_stack | top | front, diagonal | wrist over the elbow at the top | Stack the wrist over the elbow at the top instead of letting it drift. |
| back_arch | top | side, diagonal | lower back extension gained between the bottom and the top | Do not arch the lower back under the press. |
| head_forward | top | side, diagonal | head moving forward from the bottom to the top | Keep the head back instead of pushing it forward at the top. |
| range_of_motion | turn | all | elbow travel from bottom to top | Use the full range: down to a right angle, up to a straight arm. |
| bar_path | turn | side | how far the wrist moves forward or back during the press | Keep the wrist moving straight up instead of drifting forward or back. |
| tempo | turn | all | rep duration, bottom to bottom | Slow the rep down. Aim for about two seconds up and two seconds down. |
| trunk_lean | turn | side, diagonal | torso angle away from upright | Stand tall. Keep the torso upright. |
| trunk_stability | turn | all | how much the torso angle moves during the rep | Keep the trunk still through the whole rep. |

A check passes when its measurement lands inside the range the rule allows. When the view cannot see what a check needs, the check is skipped and the other weights are rescaled, so a rep is never marked wrong for something the camera cannot measure.

Each check returns a score between 0 and 1, and a check passes at 0.6. The rep score is a weighted geometric mean of those check scores, so one clear fault costs more than a few small slips. A rep with less than 40 degrees of elbow travel is capped at 55.

Coordinates: joint angles come from the 3D world landmarks in metres, which do not change with how far you stand from the camera, and heights, offsets and drift use the image coordinates, because they describe where a joint sits in the frame.

The front to back axis is an estimate from one camera, not a measurement, so no check reads it from the front view. Bar path is a side view check for that reason.

The thresholds are hand set from a small number of labelled clips. They are a starting point, not a calibrated measurement, and they were tuned on the clips that were available rather than on a proper sample.

## How a rep is found

The elbow angle of the working arm is smoothed with a short rolling median. The arm rests at the bottom with a bent elbow, presses up to a straighter elbow, and comes back down. A rep opens when the elbow angle rises 35 degrees above the bottom of the last 1.5 seconds, and closes when the arm comes back near that bottom. Wobbles at the bottom are ignored, and a rep that is shorter than 0.6 seconds or 35 degrees is thrown away.

`--arm auto` watches the first 30 frames and picks the arm with the clearer shoulder, elbow and wrist. You can also pin the arm with `--arm left` or `--arm right`. In a side view, pin the near arm by hand.

## What it cannot see

A camera and a pose model cannot check the load, pain, breathing, muscle tension or the spine. A side view hides one arm and cannot see elbow flare. A front view cannot see forward lean or the bar path, which is why those checks only run in the side and diagonal views. Low light, loose clothes and a body that is half out of frame all hurt the landmarks. When the pose is unclear the rep is skipped instead of checked.

## Files

    main.py      the entry point, run as python main.py press.mp4
    pose.py      PoseTracker, the pose model and the measurements for one frame
    coach.py     RepSegmenter, the checks, the drawing, and FormCoach
    README.md

## About the classifier project

There is a separate project that trains a classifier on labelled shoulder press videos. That work asks a different question: whether a model can separate clips that were labelled good and bad. It stays separate. This coach does not use that model and does not validate it.
