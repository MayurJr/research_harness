"""
models/source.py — SearchResult and Document models.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, HttpUrl, field_validator


class SearchResult(BaseModel):
    """A single result returned by the web search tool."""

    title: str = Field(..., description="Page title from search result.")
    url: str = Field(..., description="URL of the page.")
    snippet: str = Field(default="", description="Short excerpt from the search result.")
    score: float = Field(default=0.0, ge=0.0, le=1.0, description="Relevance score (0–1).")
    origin_query: str = Field(default="", description="The query that retrieved this result.")

    @field_validator("url")
    @classmethod
    def url_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("url must not be empty")
        return v.strip()


class Document(BaseModel):
    """A fetched and parsed web document."""

    title: str = Field(default="", description="Page title.")
    content: str = Field(..., description="Cleaned main text content.")
    source: str = Field(default="", description="Source domain/name.")
    url: str = Field(..., description="Original URL.")
    date: str | None = Field(default=None, description="Publication date if available.")
    origin_query: str = Field(default="", description="The query that retrieved this result.")

    @field_validator("content")
    @classmethod
    def content_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Document content must not be empty")
        return v
