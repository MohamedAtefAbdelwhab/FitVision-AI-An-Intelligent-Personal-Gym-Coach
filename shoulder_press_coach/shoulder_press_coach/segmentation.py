from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import config


@dataclass
class RepSegmenter:
    """Turns the elbow angle stream into reps.

    The arm rests at the bottom with the elbow bent, presses up to a straighter
    elbow, then comes back down. One rep is bottom to bottom.
    """

    phase: str = "bottom"
    samples: List = field(default_factory=list)
    bottom_angle: Optional[float] = None
    top_angle: Optional[float] = None
    low_since_top: Optional[float] = None
    low_index: Optional[int] = None

    def reset(self):
        self.phase = "bottom"
        self.samples = []
        self.bottom_angle = None
        self.top_angle = None
        self.low_since_top = None
        self.low_index = None

    def step(self, features) -> Optional[list]:
        angle = features.elbow_angle
        if angle is None or not np.isfinite(angle):
            return None

        self.samples.append(features)

        if self.phase == "bottom":
            cutoff = features.time_s - config.MAX_PREP_SECONDS
            while len(self.samples) > 1 and self.samples[0].time_s < cutoff:
                self.samples.pop(0)
            self.bottom_angle = min(sample.elbow_angle for sample in self.samples)
            if angle - self.bottom_angle >= config.MIN_REP_RANGE_DEG:
                self.phase = "top"
                self.top_angle = angle
                self.low_since_top = angle
                self.low_index = len(self.samples) - 1
            return None

        if angle > self.top_angle:
            self.top_angle = angle
            self.low_since_top = angle
            self.low_index = len(self.samples) - 1
        elif angle < self.low_since_top:
            self.low_since_top = angle
            self.low_index = len(self.samples) - 1

        back_at_bottom = angle <= self.bottom_angle + config.RETURN_TOLERANCE_DEG
        pressed_again = (
            self.top_angle - self.low_since_top >= config.MIN_REP_RANGE_DEG
            and angle - self.low_since_top >= config.RESTART_DROP_DEG
        )
        if not (back_at_bottom or pressed_again):
            return None

        if back_at_bottom:
            rep, carry = self.samples, [features]
        else:
            split = self.low_index
            rep, carry = self.samples[: split + 1], self.samples[split:]

        duration = rep[-1].time_s - rep[0].time_s
        angles = [sample.elbow_angle for sample in rep]
        own_travel = max(angles) - min(angles)
        if duration >= config.MIN_REP_SECONDS and own_travel >= config.MIN_REP_RANGE_DEG:
            self.reset()
            self.samples = list(carry)
            self.bottom_angle = min(sample.elbow_angle for sample in carry)
            return rep

        # The arm only wobbled near the bottom. Keep the samples and wait for the real press.
        self.phase = "bottom"
        self.top_angle = None
        self.low_since_top = None
        self.low_index = None
        self.samples = list(rep) if back_at_bottom else list(carry)
        self.bottom_angle = min(sample.elbow_angle for sample in self.samples)
        return None
