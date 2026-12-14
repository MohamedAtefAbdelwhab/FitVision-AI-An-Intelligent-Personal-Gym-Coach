"""Purpose: define bounded user-history context and validated replies for the fitness assistant."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class AssistantTurn(BaseModel):
    """One bounded message from the recent conversation sent by the client."""

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def turn_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Conversation messages must not be blank")
        return value


class FitnessContextFact(BaseModel):
    """A small, already-authorized fact loaded by a backend repository for one user."""

    id: str = Field(min_length=1, max_length=80)
    statement: str = Field(min_length=1, max_length=500)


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
