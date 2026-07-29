"""
models/result.py — Finding and FinalReport models.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Finding(BaseModel):
    """A single extracted and optionally verified claim."""

    claim: str = Field(..., description="A specific, factual claim extracted from the source.")
    evidence: str = Field(..., description="Verbatim or paraphrased supporting evidence.")
    source_url: str = Field(..., description="URL of the source document.")
    confidence: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Confidence score assigned by the verifier (0–1).",
    )


class FinalReport(BaseModel):
    """The finished research report."""

    summary: str = Field(..., description="Executive summary paragraph.")
    sections: dict[str, str] = Field(
        ...,
        description=(
            "Ordered report sections. "
            "Keys: 'Background', 'Key Findings', 'Evidence', 'Limitations', etc."
        ),
    )
    citations: list[str] = Field(
        default_factory=list,
        description="Deduplicated list of source URLs cited in the report.",
    )
