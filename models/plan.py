"""
models/plan.py — ResearchRequest and ResearchPlan models.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ResearchRequest(BaseModel):
    """Represents a user's research request."""

    topic: str = Field(..., description="The research topic or question.")
    depth: int = Field(
        default=2,
        ge=1,
        le=5,
        description="Research depth (1=shallow, 5=deep). Controls retries in graph.",
    )
    max_sources: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of web sources to fetch.",
    )

    @field_validator("topic")
    @classmethod
    def topic_not_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("topic must not be empty")
        return v


class ResearchPlan(BaseModel):
    """Structured research plan produced by the planner."""

    goal: str = Field(..., description="One-sentence research goal.")
    subtopics: list[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="3–5 focused subtopics to investigate.",
    )
    queries: list[str] = Field(
        ...,
        min_length=2,
        max_length=5,
        description="One search query per subtopic (parallel order).",
    )

    @field_validator("queries")
    @classmethod
    def queries_match_subtopics(cls, v: list[str], info) -> list[str]:
        subtopics = info.data.get("subtopics", [])
        if len(v) != len(subtopics):
            raise ValueError(
                f"queries length ({len(v)}) must equal subtopics length ({len(subtopics)})"
            )
        return v
