"""Purpose: define validated CV evidence and AI report shapes without merging exercise scoring rules."""
from pydantic import BaseModel, Field, field_validator, model_validator


class EvidenceFact(BaseModel):
    """A single fact supplied by the CV implementation, plus its exercise-specific cue."""

    id: str = Field(min_length=1, max_length=80)
    statement: str = Field(min_length=1, max_length=500)
    coaching_cue: str | None = Field(default=None, max_length=500)


class AnalysisFacts(BaseModel):
    """Minimal report input assembled server-side from one saved analysis."""

    analysis_id: str
    exercise_key: str
    exercise_name: str
    total_reps: int | None = Field(default=None, ge=0)
    overall_score: float | None = Field(default=None, ge=0, le=100)
    evidence: list[EvidenceFact] = Field(default_factory=list, max_length=100)

    @field_validator("exercise_key", "exercise_name")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value must not be blank")
        return value.strip()

    @model_validator(mode="after")
    def unique_fact_ids(self):
        ids = [fact.id for fact in self.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("Evidence fact IDs must be unique")
        return self


class ReportPoint(BaseModel):
    """One report sentence that must point to at least one supplied CV fact."""

    text: str = Field(min_length=1, max_length=700)
    evidence_ids: list[str] = Field(min_length=1, max_length=10)


class WorkoutReport(BaseModel):
    """Structured Egyptian Arabic explanation of a completed single-exercise analysis."""

    language: str = "ar-EG"
    summary: ReportPoint
    strengths: list[ReportPoint] = Field(default_factory=list, max_length=5)
    improvements: list[ReportPoint] = Field(default_factory=list, max_length=8)
    next_session_tips: list[ReportPoint] = Field(default_factory=list, max_length=5)

    def validate_evidence(self, allowed_ids: set[str]) -> "WorkoutReport":
        points = [self.summary, *self.strengths, *self.improvements, *self.next_session_tips]
        unknown = {fact_id for point in points for fact_id in point.evidence_ids} - allowed_ids
        if unknown:
            raise ValueError(f"Report references unknown CV evidence IDs: {sorted(unknown)}")
        return self

    def as_spoken_text(self) -> str:
        """Flatten the report into a concise text transcript for TTS."""
        sections = [self.summary.text]
        if self.strengths:
            sections.append("حاجات عملتها كويس: " + "، ".join(point.text for point in self.strengths))
        if self.improvements:
            sections.append("حاجات تركز عليها: " + "، ".join(point.text for point in self.improvements))
        if self.next_session_tips:
            sections.append("في التمرينة الجاية: " + "، ".join(point.text for point in self.next_session_tips))
        return " ".join(sections)
