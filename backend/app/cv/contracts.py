"""Purpose: common result envelope returned by every exercise adapter."""
from typing import Any

from pydantic import BaseModel, Field


class RepResult(BaseModel):
    rep: int
    score: float | None = None
    comments: list[str] = Field(default_factory=list)
    rule_scores: dict[str, float | None] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)


class MistakeResult(BaseModel):
    code: str
    message: str
    occurrences: int = Field(ge=0)


class ExerciseResult(BaseModel):
    exercise_key: str
    total_reps: int = Field(ge=0)
    overall_score: float | None = Field(default=None, ge=0, le=100)
    repetitions: list[RepResult] = Field(default_factory=list)
    mistakes: list[MistakeResult] = Field(default_factory=list)
    exercise_details: dict[str, Any] = Field(default_factory=dict)


class AnalysisError(Exception):
    """Failure with a stable code that is safe to store and show to the user."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code
