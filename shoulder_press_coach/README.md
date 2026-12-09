# Shoulder Press Form Coach

A rule based form coach for the dumbbell shoulder press. It finds the body with MediaPipe Pose Landmarker, cuts the movement into reps, and checks every rep against a list of rules tied to the bottom of the press, the top, or the turn between them.

Each check gets a plain sentence with the measured value, either a pass or a fail. The rep ends with a score from 0 to 100 that summarises the checks.

The score is a deterministic pose heuristic. It is not trained on labelled data, it has no ground truth, and there is no accuracy figure anywhere in this project. Use it as coaching feedback, not as a measurement of your form.

The score is not calibrated to a probability or a validated quality scale. Treat the checks and their measurements as the primary output. A short observed elbow excursion adds a review prompt; it does not automatically lower the score or prove that the rep was incomplete.

## What it needs

- Python 3.10 or newer
- A webcam, or a video file of the press

Install the packages once:

    python -m venv .venv
    .venv\\Scripts\\python.exe -m pip install -r requirements.txt

## Open in PyCharm

Open this project folder in PyCharm. The project is configured to use the local virtual environment at `.venv\\Scripts\\python.exe` (Python 3.10). If you extracted a fresh copy and `.venv` does not exist, run the two setup commands above first. If PyCharm asks you to select an interpreter, choose **Add Interpreter → Select Existing**, then point it to that file. To start the webcam without using the terminal, open `example.py` and click the green Run button; with no arguments, it starts the webcam. To use a video file, add its path to the run configuration's **Script parameters**.

The first run downloads the official MediaPipe pose model (about 6 MB) into `~/.cache/shoulder_press_coach`. That is a general pose model, not exercise data.

## Which view to use

Use the front camera. It is the recommended view for this exercise, for three reasons:

- It sees both arms, so the elbow height against the shoulder and the left against the right comparison work.
- It sees the elbow flare, which the side view hides behind the body.
- The labelled data for this project had its signal in the front clips, so the front rules are the ones with evidence behind them.

For a useful camera frame, set the camera horizontally around chest height and move it back until your head, shoulders, elbows, wrists and hips stay visible through the full press. The program requests a 1280×720 webcam frame, enlarges the display window, and shows a small framing prompt when these landmarks are missing or cut off. It cannot widen the webcam lens; move the camera/laptop farther away or use a wider camera view if the hips and arms still fall outside the image.

The side view adds the torso checks and the bar path, and it is worth running once in a while to look at the lower back and the head. It needs an explicit arm, `--arm left` or `--arm right`, because auto cannot tell which arm is nearer the camera. Auto is front and diagonal only, and the wrist height check does not run in a side view at all. The diagonal view is a mix of the two. Neither is the main mode.

## Run it

Webcam, front camera:

    python -m shoulder_press_coach webcam --view front --arm auto

A saved video:

    python -m shoulder_press_coach "D:\videos\press.mp4" --view front --arm auto

Flags:

    --camera 0            camera index for the webcam
    --view                front, side or diagonal
    --arm                 left, right or auto
    --alert-below 60      reps under this score are flagged
    --report reps.json    write every rep, every check and every measurement to a JSON file
    --save-video out.mp4  save the annotated video
    --headless            no window, terminal output only
    --max-frames 300      stop early, useful while testing

Press q in the window to stop and see the summary. On the summary pages, n and p move between pages.

The same run from Python:

    from shoulder_press_coach import FormCoach

    coach = FormCoach(view="front", arm="auto", show_window=False, report_path="reps.json")
    summary = coach.run("press.mp4")
    for rep in summary.reps:
        print(rep.rep, rep.score, rep.failed)

`example.py` is the short version of that.

## What a rep looks like

The terminal prints the failed checks first, then the ones that passed, then the score:

    Rep 1
      What to fix:
       - At the bottom, the elbow sat 0.37 of a torso below the shoulder, too low.
       - At the top, the elbow stopped at 144 degrees, not straight enough.
      What went right:
       - At the bottom, the elbow stopped at 70 degrees instead of folding under.
       - At the top, the wrist finished 0.77 of a torso above the shoulder.
       - Through the rep, the elbow moved 74 degrees, a full range.
       - At the bottom, the elbow sat 1.06 shoulder widths out from the midline, within range.
       - At the top, the wrist stacked over the elbow, 0.02 of a torso off the line.
       - The rep took 3.1 seconds, a controlled pace.
       - The torso angle held to 2 degrees of movement.
      Score: 66/100

The JSON report has the same shape: for each rep a `checks` list with `name`, `phase`, `passed`, `sentence`, `score` and `weight`, plus `failed` and `passed` lists of the sentences, the `score`, the raw `metrics` and the `rule_scores`.

It also contains `review_flags`. These are prompts to inspect the video and rep boundaries, separate from the scored checks. A short elbow excursion can mean a partial rep, a missed boundary, or a valid rep for that lifter; the pose trace alone does not decide which.

## The rules

| Rule | Phase | Views | What it measures | Cue on screen |
|---|---|---|---|---|
| bottom_elbow_angle | bottom | all | elbow angle at the bottom of the rep | Stop lowering sooner. The elbow folds too tight at the bottom. |
| elbow_depth | bottom | front, diagonal | how far the elbow sits below the shoulder line at the bottom | Keep the elbow at shoulder height at the bottom. |
| elbow_flare | bottom | front, diagonal | how far the elbow sits out from the midline, in shoulder widths | Keep the elbows closer to your sides. |
| top_lockout | top | all | elbow angle at the top | Finish higher with a straighter arm. |
| wrist_height | top | front, diagonal | wrist height above the shoulder at the top | Press the wrist clearly above the shoulder. |
| wrist_stack | top | front, diagonal | wrist over the elbow at the top | Stack the wrist over the elbow at the top. |
| back_arch | top | side, diagonal | lower back extension gained between the bottom and the top | Do not arch the lower back under the press. |
| head_forward | top | side, diagonal | head moving forward from the bottom to the top | Keep the head back instead of pushing it forward. |
| range_of_motion | turn | all | elbow travel from bottom to top | Use the full range. |
| bar_path | turn | side | how far the wrist moves forward or back during the press | Keep the wrist moving straight up. |
| tempo | turn | all | rep duration, bottom to bottom | Slow the rep down. |
| trunk_lean | turn | side, diagonal | torso angle away from upright | Stand tall. |
| trunk_stability | turn | all | how much the torso angle moves during the rep | Keep the trunk still. |

Each rule returns a score between 0 and 1, and a check passes at 0.6. The rep score is a weighted geometric mean of the rule scores, so one clear fault costs more than a few small slips. A rep with less than 40 degrees of elbow travel is capped at 55.

When the view cannot see what a rule needs, the rule is dropped and the other weights are rescaled, so a rep is never punished for something the camera cannot measure.

Coordinates: joint angles come from the 3D world landmarks in metres, which do not change with how far he stands from the camera, and heights, offsets and the wrist path use the image coordinates, because they describe where a joint sits in the frame.

The front to back axis is an estimate from one camera, not a measurement, so no rule reads it from the front view.

## Where the numbers come from

The thresholds were set by running twenty-five pairs of his labelled front clips, fifty clips in all, one good and one bad from each subject, and looking at what each rule scored on them. The labels are per clip, so a rep inside a clip labelled bad can still be clean. Agreeing with those labels is not an accuracy figure. It is agreement with his own labels on a small sample.

On that sample the good clip scored higher in 19 of the 25 pairs. Five of those 19 were within three points, which is a tie, so 14 pairs came out clearly the right way and 6 came out the wrong way. The good clips averaged 82 and the bad ones 76. Two of his good clips scored under 60.

This is a descriptive result on the tuning set, not a held-out evaluation. The unit is the subject pair, not the many reps within each clip. See `EVALUATION_PROTOCOL.md` for a proposed next evaluation.

Read the failed checks, not the number. Three checks do most of the separating: the elbow angle at the bottom, the elbow height at the bottom, and the lockout at the top. The other checks fire rarely and about as often on good reps as on bad ones. Zeroing the ones that never separate was tried on the same 25 pairs and made the ordering worse, 17 of 25 instead of 19, with 6 good clips under 60 instead of 2. A check that fires wrongly on a good rep does less damage when it carries a small weight, which is why they keep one. That is the honest version of what they are worth.

The terminal summary opens with a verdict: which check failed most often in the set, and the cue for it. The score under it is a coarse summary of the checks. It is not a ranking of the lifter.

## Set drift

After the set, the summary compares the first third of the reps with the last third and reports whether the reps got slower, got shorter, or scored lower. It lives in the summary and in the JSON under `set_drift`, not in the per rep blend.

## How a rep is found

The elbow angle of the working arm is smoothed with a short rolling median. The arm rests at the bottom with a bent elbow, presses up to a straighter elbow, and comes back down. A rep opens when the elbow angle rises 35 degrees above the bottom of the last 1.5 seconds, and closes when the arm comes back near that bottom. Wobbles at the bottom are ignored, and a rep that is shorter than 0.6 seconds or 35 degrees is thrown away.

`--arm auto` watches the first 30 frames and picks the arm with the clearer shoulder, elbow and wrist. You can also pin the arm with `--arm left` or `--arm right`.

In a side view, pin the near arm by hand. The auto pick has no way of knowing which arm is nearer the camera, and on the test side clips it chose the far arm, whose elbow signal was noise. The side numbers were unusable until the arm was pinned.

## What it cannot see

A camera and a pose model cannot check the load, pain, breathing, muscle tension or the spine. A side view hides one arm and cannot see elbow flare. A front view cannot see forward lean or the wrist path, which is why the bar path and the lower back checks only run in the side and diagonal views. Low light, loose clothes and a body that is half out of frame all hurt the landmarks. When the pose is unclear the rep is skipped instead of scored.

## Files

    shoulder_press_coach/
      config.py        thresholds and constants
      pose.py          pose model download and per frame inference
      features.py      angles and heights for one frame
      segmentation.py  cuts the elbow angle into reps
      rules.py         one class per rule, with its phase, weight, cue and sentences
      scoring.py       builds the rep measurements, the checks and the score
      feedback.py      on screen text, pose drawing and the summary pages
      coach.py         the run loop for webcam and video
      cli.py           command line entry point
    example.py         a short script that runs a video and prints the summary
    requirements.txt

## About the classifier project

There is a separate project that trains a classifier on labelled shoulder press videos. That work asks a different question: whether a model can separate clips that were labelled good and bad. It stays separate. This coach does not use that model and does not validate it.
