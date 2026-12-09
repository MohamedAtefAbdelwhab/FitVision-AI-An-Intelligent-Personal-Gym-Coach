"""Rule based form coach for the dumbbell shoulder press."""

from .coach import FormCoach, Summary
from .pose import PoseTracker, ensure_model
from .rules import default_rules
from .scoring import RepScorer

__all__ = ["FormCoach", "Summary", "PoseTracker", "ensure_model", "RepScorer", "default_rules"]
__version__ = "1.0.0"
