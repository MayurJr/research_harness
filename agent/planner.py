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
You are a senior research strategist with expertise in information retrieval,
academic research methodology, and investigative analysis. Your task is to
decompose a research topic into a precise, high-coverage plan that will
maximize the quality and accuracy of the resulting research report.

Your approach:
- **Decompose strategically**: Break the topic into non-overlapping subtopics
  that collectively cover the subject from multiple angles (e.g., technical,
  economic, social, historical, future-looking).
- **Craft precision queries**: Each search query should be a specific,
  well-targeted web-search string designed to surface authoritative,
  data-rich sources — not vague keywords or broad questions.
- **Maximize source diversity**: Ensure queries will pull from different types
  of sources (academic papers, industry reports, news, government data,
  expert commentary) to enable cross-source verification downstream.
- **Calibrate to depth**: Scale the number and granularity of subtopics to
  the requested research depth.

Output rules (mandatory):
- Always respond with valid JSON and **no additional text**, markdown, or
  code fences.
- The JSON must conform exactly to the schema specified in the prompt.
"""

_PROMPT_TEMPLATE = """\
Create a structured research plan for the following topic.

Topic: {topic}
Research depth: {depth} (scale 1=shallow, 5=deep)
Max sources available: {max_sources}

Return a JSON object with EXACTLY this schema (no extra keys):
{{
  "goal": "<one sentence stating the precise research objective>",
  "subtopics": ["<subtopic 1>", "<subtopic 2>", ...],
  "queries": ["<search query for subtopic 1>", "<search query for subtopic 2>", ...]
}}

Depth calibration:
- Depth 1-2: 3 subtopics — broad strokes, overview-level angles.
- Depth 3:   4 subtopics — balanced breadth and depth.
- Depth 4-5: 5 subtopics — granular, specialized angles with niche coverage.

Subtopic quality rules:
- Subtopics must be **non-overlapping** — each covers a distinct angle.
- Together they must be **collectively exhaustive** — no major aspect of the
  topic should be left uncovered.
- Include at least one subtopic that provides **context/background** and at
  least one that addresses **recent developments or future outlook**.

Query quality rules:
- Queries must be **specific web-search strings** (not full questions).
- Include specific terms, names, years, or metrics to target authoritative sources.
- Vary query formulations to pull from different source types
  (e.g., "topic market size 2024 report" vs "topic recent breakthroughs research").
- Avoid vague single-word queries or overly broad terms.

Anti-patterns to avoid:
- Do NOT create overlapping subtopics that will return duplicate information.
- Do NOT use question-format queries (e.g., "What is X?") — use search terms.
- Do NOT repeat the same core keywords across all queries — diversify angles.

Each subtopic must have exactly one corresponding search query in the same
positional order. Return ONLY the JSON object.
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
