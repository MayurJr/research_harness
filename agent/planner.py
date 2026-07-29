"""
agent/planner.py — Converts a ResearchRequest into a structured ResearchPlan.

The LLM is prompted to return strict JSON that maps directly onto ResearchPlan.
"""
from __future__ import annotations

import json
import re

from llm.client import get_client
from models.plan import ResearchPlan, ResearchRequest

_SYSTEM = """\
You are an expert research planner. Your sole job is to produce a structured
JSON research plan — nothing else. Always respond with valid JSON and no
additional text, markdown, or code fences.
"""

_PROMPT_TEMPLATE = """\
Create a structured research plan for the following topic.

Topic: {topic}
Research depth: {depth} (scale 1=shallow, 5=deep)
Max sources available: {max_sources}

Return a JSON object with EXACTLY this schema (no extra keys):
{{
  "goal": "<one sentence stating the research goal>",
  "subtopics": ["<subtopic 1>", "<subtopic 2>", "<subtopic 3>"],
  "queries": ["<web search query for subtopic 1>", "<web search query for subtopic 2>", "<web search query for subtopic 3>"]
}}

Rules:
- Include 3 to 5 subtopics (more for higher depth).
- Each subtopic must have exactly one corresponding search query in the same order.
- Queries must be specific web-search strings (not questions).
- Return ONLY the JSON object, no markdown, no explanation.
"""


def _strip_fences(text: str) -> str:
    """Remove markdown code fences if the LLM added them despite instructions."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def create(request: ResearchRequest) -> ResearchPlan:
    """
    Call the LLM and parse its response into a :class:`ResearchPlan`.

    Parameters
    ----------
    request:
        The user's research request.

    Returns
    -------
    ResearchPlan
        A validated plan with 3–5 subtopics and matching queries.

    Raises
    ------
    ValueError
        If the LLM response cannot be parsed or validated.
    """
    client = get_client()
    prompt = _PROMPT_TEMPLATE.format(
        topic=request.topic,
        depth=request.depth,
        max_sources=request.max_sources,
    )

    raw = client.generate(prompt, system=_SYSTEM, category="Planning")
    cleaned = _strip_fences(raw)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Planner LLM returned invalid JSON: {exc}\n\nRaw:\n{raw}") from exc

    return ResearchPlan.model_validate(data)
