"""One class per rule. Each rule has a name, a weight, a phase, the views it works in,
a cue for the live screen, and a plain sentence for the pass and for the fail."""

import numpy as np

from .geometry import clamp01, ramp, std

ALL_VIEWS = ("front", "side", "diagonal")


class Rule:
    name = "rule"
    weight = 0.0
    phase = "turn"
    cue = ""
    views = ALL_VIEWS

    def score(self, metrics):
        raise NotImplementedError

    def fail_text(self, metrics):
        raise NotImplementedError

    def pass_text(self, metrics):
        raise NotImplementedError

    def applies(self, metrics, view):
        if view not in self.views:
            return False
        value = self.score(metrics)
        return bool(np.isfinite(value))

    def as_score(self, metrics):
        return clamp01(self.score(metrics))


class BottomElbowAngle(Rule):
    name = "bottom_elbow_angle"
    weight = 0.13
    phase = "bottom"
    cue = "Do not fold the elbow under at the bottom. A shallow rep gets caught by the range check instead."

    def score(self, metrics):
        return ramp(metrics.bottom_elbow, 55.0, 80.0)

    def fail_text(self, metrics):
        return f"At the bottom, the elbow folded to {metrics.bottom_elbow:.0f} degrees, tighter than it should be."

    def pass_text(self, metrics):
        return f"At the bottom, the elbow stopped at {metrics.bottom_elbow:.0f} degrees instead of folding under."


class ElbowDepth(Rule):
    name = "elbow_depth"
    weight = 0.14
    phase = "bottom"
    views = ("front", "diagonal")
    cue = "Keep the elbow at shoulder height at the bottom. It is dropping below the shoulder."

    def score(self, metrics):
        return ramp(metrics.elbow_below_shoulder, 0.45, 0.15)

    def fail_text(self, metrics):
        return (
            f"At the bottom, the elbow sat {metrics.elbow_below_shoulder:.2f} of a torso below the shoulder, too low."
        )

    def pass_text(self, metrics):
        return (
            f"At the bottom, the elbow stayed {metrics.elbow_below_shoulder:.2f} of a torso below the shoulder line, high enough."
        )


class TopLockout(Rule):
    name = "top_lockout"
    weight = 0.13
    phase = "top"
    cue = "Finish higher with a straighter arm at the top."

    def score(self, metrics):
        return ramp(metrics.top_elbow, 130.0, 160.0)

    def fail_text(self, metrics):
        return f"At the top, the elbow stopped at {metrics.top_elbow:.0f} degrees, not straight enough."

    def pass_text(self, metrics):
        return f"At the top, the elbow reached {metrics.top_elbow:.0f} degrees, a straight finish."


class WristHeight(Rule):
    # Front and diagonal only. In a side view the wrist-above-shoulder measure came out negative on every rep.
    name = "wrist_height"
    weight = 0.1
    phase = "top"
    views = ("front", "diagonal")
    cue = "Press the wrist clearly above the shoulder at the top."

    def score(self, metrics):
        return ramp(metrics.wrist_above_shoulder_top, 0.05, 0.35)

    def fail_text(self, metrics):
        return (
            f"At the top, the wrist only got {metrics.wrist_above_shoulder_top:.2f} of a torso above the shoulder, not high enough."
        )

    def pass_text(self, metrics):
        return f"At the top, the wrist finished {metrics.wrist_above_shoulder_top:.2f} of a torso above the shoulder."


class RangeOfMotion(Rule):
    name = "range_of_motion"
    weight = 0.1
    phase = "turn"
    cue = "Use the full range: down to a right angle, up to a straight arm."

    def score(self, metrics):
        return ramp(metrics.elbow_range, 30.0, 60.0)

    def fail_text(self, metrics):
        return f"Through the rep, elbow travel was {metrics.elbow_range:.0f} degrees, below the current range-check target."

    def pass_text(self, metrics):
        return f"Through the rep, elbow travel was {metrics.elbow_range:.0f} degrees, meeting the current range check."


class ElbowFlare(Rule):
    # No weight. It fired on 2% of good reps and 1% of bad ones, no separation.
    name = "elbow_flare"
    weight = 0.07
    phase = "bottom"
    views = ("front", "diagonal")
    cue = "Keep the elbows closer to your sides instead of letting them wing out."

    def score(self, metrics):
        return ramp(metrics.elbow_spread, 1.9, 1.3)

    def fail_text(self, metrics):
        return f"At the bottom, the elbow sat {metrics.elbow_spread:.2f} shoulder widths out from the midline, too wide."

    def pass_text(self, metrics):
        return f"At the bottom, the elbow sat {metrics.elbow_spread:.2f} shoulder widths out from the midline, within range."


class WristStack(Rule):
    # No weight. It fired on 0% of good reps and 2% of bad ones, no separation.
    name = "wrist_stack"
    weight = 0.08
    phase = "top"
    views = ("front", "diagonal")
    cue = "Stack the wrist over the elbow at the top instead of letting it drift."

    def score(self, metrics):
        return ramp(metrics.wrist_over_elbow_top, 0.30, 0.10)

    def fail_text(self, metrics):
        return (
            f"At the top, the wrist sat {metrics.wrist_over_elbow_top:.2f} of a torso off the elbow line, not stacked."
        )

    def pass_text(self, metrics):
        return (
            f"At the top, the wrist stacked over the elbow, {metrics.wrist_over_elbow_top:.2f} of a torso off the line."
        )


class BarPath(Rule):
    name = "bar_path"
    weight = 0.03
    phase = "turn"
    views = ("side",)
    cue = "Keep the wrist moving straight up instead of drifting forward or back."

    def score(self, metrics):
        return ramp(metrics.wrist_drift_range, 0.75, 0.30)

    def fail_text(self, metrics):
        return (
            f"Through the rep, the wrist moved {metrics.wrist_drift_range:.2f} of a torso forward or back, not straight up."
        )

    def pass_text(self, metrics):
        return (
            f"Through the rep, the wrist kept to {metrics.wrist_drift_range:.2f} of a torso forward or back."
        )


class WristPath(Rule):
    # Weight 0. It failed on 17% of good reps and 14% of bad ones, so it was not telling them apart.
    """Front view only. How far the wrist path bows away from a straight line in the image plane.
    The hands come closer together as they rise, so a normal rep already bows a little."""

    name = "wrist_path"
    weight = 0.0
    phase = "turn"
    views = ("front",)
    cue = "Keep the wrist on a straight line as it rises."

    def score(self, metrics):
        return ramp(metrics.path_bow, 0.65, 0.35)

    def fail_text(self, metrics):
        return f"Through the rep, the wrist path bowed {metrics.path_bow:.2f} of a torso off a straight line."

    def pass_text(self, metrics):
        return f"Through the rep, the wrist path stayed near a straight line, {metrics.path_bow:.2f} of a torso of bow."


class Tempo(Rule):
    # No weight. Reps in good and bad clips took the same time.
    name = "tempo"
    weight = 0.06
    phase = "turn"
    cue = "Slow the rep down. Aim for about two seconds up and two seconds down."

    def score(self, metrics):
        return ramp(metrics.duration, 1.0, 2.0)

    def fail_text(self, metrics):
        return f"The rep took {metrics.duration:.1f} seconds, quicker than a controlled press."

    def pass_text(self, metrics):
        return f"The rep took {metrics.duration:.1f} seconds, a controlled pace."


class Smoothness(Rule):
    # Weight 0. It failed on more good reps than bad ones, which is tracker jitter more than form.
    name = "smoothness"
    weight = 0.0
    phase = "turn"
    cue = "Press smoothly instead of jerking the weight up."

    def score(self, metrics):
        return ramp(metrics.peak_elbow_speed, 600.0, 250.0)

    def fail_text(self, metrics):
        return f"The elbow peaked at {metrics.peak_elbow_speed:.0f} degrees per second, a jerk rather than a press."

    def pass_text(self, metrics):
        return f"The elbow peaked at {metrics.peak_elbow_speed:.0f} degrees per second, a smooth press."


class BottomBounce(Rule):
    """Not in the default set. The turn lasts two or three frames at 15 fps and the
    speed ratio came out as noise on the test clips. Enable it for 30 fps footage."""

    name = "bottom_bounce"
    weight = 0.0
    phase = "turn"
    cue = "Stop the weight at the bottom instead of bouncing it off the turn."

    def score(self, metrics):
        return ramp(metrics.bounce_ratio, 0.85, 0.40)

    def fail_text(self, metrics):
        return (
            f"The turn at the bottom kept {metrics.bounce_ratio:.2f} of the peak speed, a bounce instead of a stop."
        )

    def pass_text(self, metrics):
        return (
            f"The turn at the bottom slowed to {metrics.bounce_ratio:.2f} of the peak speed, a controlled stop."
        )


class TrunkLean(Rule):
    name = "trunk_lean"
    weight = 0.05
    phase = "turn"
    views = ("side", "diagonal")
    cue = "Stand tall. Keep the torso upright."

    def score(self, metrics):
        return ramp(metrics.trunk_lean, 18.0, 6.0)

    def fail_text(self, metrics):
        return f"Through the rep, the torso leaned {metrics.trunk_lean:.0f} degrees off upright."

    def pass_text(self, metrics):
        return f"Through the rep, the torso stayed {metrics.trunk_lean:.0f} degrees off upright."


class BackArch(Rule):
    name = "back_arch"
    weight = 0.05
    phase = "top"
    views = ("side", "diagonal")
    cue = "Do not arch the lower back under the press."

    def score(self, metrics):
        return ramp(metrics.back_arch_change, 0.20, 0.04)

    def fail_text(self, metrics):
        return (
            f"At the top, the lower back arched {metrics.back_arch_change:.2f} of a torso further back than at the bottom."
        )

    def pass_text(self, metrics):
        return (
            f"At the top, the lower back held, {metrics.back_arch_change:.2f} of a torso of extra extension."
        )


class HeadForward(Rule):
    name = "head_forward"
    weight = 0.03
    phase = "top"
    views = ("side", "diagonal")
    cue = "Keep the head back instead of pushing it forward at the top."

    def score(self, metrics):
        return ramp(metrics.head_forward_change, 0.20, 0.05)

    def fail_text(self, metrics):
        return f"At the top, the head pushed {metrics.head_forward_change:.2f} of a torso forward of where it started."

    def pass_text(self, metrics):
        return f"At the top, the head stayed put, {metrics.head_forward_change:.2f} of a torso of movement."


class TrunkStability(Rule):
    # No weight. It fired on 1% of good reps and 5% of bad ones, too rare to carry the score.
    name = "trunk_stability"
    weight = 0.03
    phase = "turn"
    cue = "Keep the trunk still through the whole rep."

    def score(self, metrics):
        return ramp(metrics.trunk_sway, 10.0, 3.0)

    def fail_text(self, metrics):
        return f"The torso angle moved {metrics.trunk_sway:.0f} degrees during the rep."

    def pass_text(self, metrics):
        return f"The torso angle held to {metrics.trunk_sway:.0f} degrees of movement."


class LeftRightSymmetry(Rule):
    # Weight 0. 5% of good reps failed it and 7% of bad ones, no separation.
    name = "left_right_symmetry"
    weight = 0.0
    phase = "turn"
    views = ("front", "diagonal")
    cue = "Press both arms through the same range. One arm is moving less."

    def score(self, metrics):
        return ramp(metrics.left_right_gap, 0.60, 0.25)

    def fail_text(self, metrics):
        return f"The two arms differed by {metrics.left_right_gap:.2f} of their range, one arm doing less work."

    def pass_text(self, metrics):
        return f"The two arms stayed within {metrics.left_right_gap:.2f} of each other in range."


class BottomConsistency(Rule):
    # Weight 0. The bad clips came out more consistent than the good ones.
    name = "bottom_consistency"
    weight = 0.0
    phase = "bottom"
    cue = "Lower to the same point every rep."

    def score(self, metrics):
        if len(metrics.bottom_angles) < 3:
            return float("nan")
        return ramp(std(metrics.bottom_angles), 12.0, 5.0)

    def fail_text(self, metrics):
        return f"The bottom position moved {std(metrics.bottom_angles):.0f} degrees between reps."

    def pass_text(self, metrics):
        return f"The bottom position held within {std(metrics.bottom_angles):.0f} degrees between reps."


def default_rules():
    """The thirteen rules with weight. WristPath, Smoothness, LeftRightSymmetry and BottomConsistency
    are in this file with weight 0 and a note saying why."""
    return [
        BottomElbowAngle(),
        ElbowDepth(),
        ElbowFlare(),
        TopLockout(),
        WristHeight(),
        WristStack(),
        BackArch(),
        HeadForward(),
        RangeOfMotion(),
        BarPath(),
        Tempo(),
        TrunkLean(),
        TrunkStability(),
    ]
