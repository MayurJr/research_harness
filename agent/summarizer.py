"""
agent/summarizer.py — Synthesizes verified findings into a narrative summary.

Produces one synthesis paragraph per subtopic group (not per document).
The subtopic grouping is inferred by asking the LLM to cluster findings.
"""
from __future__ import annotations

from llm.client import get_client
from models.result import Finding

_SYSTEM = """\
You are an expert research analyst. Write clear, objective synthesis paragraphs
based only on the provided claims and evidence. Do not invent information.
"""

_PROMPT_TEMPLATE = """\
Below are verified research findings on the topic: "{topic}"

Findings:
{findings_block}

Write a cohesive synthesis organized by theme/subtopic. Each theme should be
one well-developed paragraph. Focus on patterns, agreements, and significant
points across the findings. Do NOT list findings one by one — synthesize them.

Format:
## [Theme Name]
<synthesis paragraph>

## [Theme Name]
<synthesis paragraph>

(repeat for each major theme — aim for 3-5 themes)
"""


def _format_findings(findings: list[Finding]) -> str:
    lines = []
    for i, f in enumerate(findings, 1):
        lines.append(
            f"{i}. CLAIM: {f.claim}\n"
            f"   EVIDENCE: {f.evidence}\n"
            f"   SOURCE: {f.source_url}\n"
            f"   CONFIDENCE: {f.confidence:.0%}"
        )
    return "\n\n".join(lines)


def summarize(verified: list[Finding], topic: str = "the research topic") -> str:
    """
    Produce a thematic synthesis of *verified* findings.

    Parameters
    ----------
    verified:
        High-confidence findings from the verifier.
    topic:
        The original research topic string (used for prompt context).

    Returns
    -------
    str
        Multi-section synthesis text (markdown-formatted).
    """
    if not verified:
        return "No verified findings were available to summarize."

    client = get_client()
    findings_block = _format_findings(verified)
    prompt = _PROMPT_TEMPLATE.format(topic=topic, findings_block=findings_block)
    return client.generate(prompt, system=_SYSTEM, category="Synthesis")
