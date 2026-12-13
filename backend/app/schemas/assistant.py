"""Purpose: define bounded user-history context and validated replies for the fitness assistant."""
from pydantic import BaseModel, Field, field_validator


class FitnessContextFact(BaseModel):
    """A small, already-authorized fact loaded by a backend repository for one user."""

    id: str = Field(min_length=1, max_length=80)
    statement: str = Field(min_length=1, max_length=500)


class AssistantTurn(BaseModel):
    """A bounded prior user/coach message used only to preserve chat continuity."""

    role: str = Field(pattern="^(user|assistant)$")
    text: str = Field(min_length=1, max_length=1000)


class AssistantReply(BaseModel):
    """Assistant answer plus IDs for any personal-history facts it uses."""

    answer: str = Field(min_length=1, max_length=3000)
    based_on: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("based_on")
    @classmethod
    def unique_fact_ids(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("based_on fact IDs must be unique")
        return value
