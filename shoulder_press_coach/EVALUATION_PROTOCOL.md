# Evaluation protocol

## What the current numbers mean

The 25 front-view subject pairs are a development set because they were used to tune the rules. Report the pair outcomes exactly as descriptive agreement with one annotator's clip labels: 14 clear wins, 5 ties (absolute score gap at most 3), and 6 wrong orderings. The means are 81.6 for clips labelled good and 76.0 for clips labelled bad. Do not call these accuracy, validation performance, or generalization.

The independent unit is the subject, not a rep. Reps within a clip share a person, camera, session, and clip-level label. Counting them as independent examples would make uncertainty look much smaller than it is.

## What to collect next

1. Freeze the current thresholds and model version before collecting a new test set. Keep the current 25 subjects as development data.
2. Recruit new lifters and record the same three views, but define the target label precisely. “Good/bad” is too broad: record specific observable faults and whether a set meets a written rubric.
3. Have two or more trained reviewers label each clip independently, blinded to the coach output. Preserve disagreement and adjudicate only after independent labels are recorded. Include an “uncertain/not visible” option.
4. Add rep-level annotations on a subset: rep start/end, bottom/top frames, and per-fault presence. This is needed to tell segmentation errors from rule errors. Clip labels alone cannot say whether each rep inside a bad clip is bad.
5. Include repeated recordings, clothing/body variation, camera distance, lighting, and valid form variations. Hold out entire subjects, never random reps or clips from the same subjects.

## Primary reporting

For the existing paired design, report subject-level pairwise ranking with ties as a separate category. Include the raw 25 pair gaps and a subject-bootstrap 95% interval for the proportion of clear wins / pairwise concordance. Also report the two label-group means, their paired difference, and uncertainty intervals. Keep the three outcomes visible; do not turn ties into wins.

For rep-level faults, report per-fault sensitivity, specificity, precision, and false cue rate against adjudicated rep labels, with confidence intervals clustered by subject. Report detection coverage separately: how many reps could not be scored because pose visibility or segmentation failed. A missing prediction is not a pass.

Report results by view and relevant recording conditions. The front view is currently the only view with any stated label-based signal, so side and diagonal results should remain exploratory until they have their own annotated evaluation set.

## Tuning discipline

Use subject-grouped development folds for rule and threshold selection. After selection, evaluate once on a subject-held-out test set and do not revise thresholds against that set. If the test set is used to change the coach, it becomes development data and a new held-out set is needed.

Keep a change log with rule name, geometry, threshold, rationale, affected subjects, before/after pair outcomes, ties, and newly introduced false cues. Prefer a fault-specific metric over one blended score. Do not choose weights to maximize the current 25 pairs and then present those same pairs as validation.

## Review queue for this project

For every short-range review flag, save the video excerpt and inspect: (a) whether the segmenter found a full cycle, (b) whether the elbow angle trace agrees with the visible movement, and (c) whether reviewers consider the rep incomplete under the written rubric. This distinguishes a boundary failure from a rule threshold issue and from a label disagreement.
