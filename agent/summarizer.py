"""
agent/summarizer.py — Synthesizes verified findings into a narrative summary.

Produces a deep, multi-paragraph thematic synthesis that blends source findings
with the LLM's own domain expertise. Uses rich markdown formatting (headers,
tables, bullet points, bold/italic) for publication-quality output.
"""
from __future__ import annotations

from llm.client import get_client
from models.result import Finding

_SYSTEM = """\
You are a senior research analyst with deep domain expertise. Your task is to
produce a comprehensive, publication-quality thematic synthesis that goes well
beyond simply restating the provided findings.

Your approach:
- Use the provided verified findings as **anchors** and primary evidence.
- **Augment with your own domain knowledge** to provide deeper context,
  explain underlying mechanisms, draw connections, and fill analytical gaps.
- Clearly distinguish between source-backed claims and your own expert analysis.

Formatting rules (mandatory):
- Use ## headers for each major theme
- Use ### subheaders for sub-topics within a theme when appropriate
- Use **bold** for key terms, important findings, and critical concepts
- Use *italic* for nuanced points and emphasis
- Use bullet points and numbered lists for clarity
- Use markdown tables when comparing data, features, metrics, or timelines
- Use > blockquotes for notable statistics or particularly important claims
"""

_PROMPT_TEMPLATE = """\
Below are verified research findings on the topic: "{topic}"

Findings:
{findings_block}

Write a comprehensive, in-depth synthesis organized by major themes. This is a
**research document**, so depth and thoroughness are paramount.

Requirements for each theme:
1. Start with a `## Theme Name` header
2. Write **2-3 well-developed paragraphs** per theme (not just one)
3. Open with the key insight, then provide supporting detail and context
4. Integrate the source findings as evidence but **expand with your own
   domain knowledge** — explain why things matter, how they connect to the
   broader landscape, and what the underlying mechanisms are
5. Where relevant, include:
   - A markdown **table** comparing related data points, approaches, or metrics
   - **Bullet points** summarizing key takeaways at the end of the theme
   - Notable statistics or quotes in **blockquote** format

Aim for **4-6 major themes**, each deeply explored. The total synthesis should
read like a thorough research briefing — not a shallow summary.

Format:
## [Theme Name]
<2-3 detailed paragraphs blending source evidence with expert analysis>

**Key Takeaways:**
- <bullet point>
- <bullet point>

## [Theme Name]
<2-3 detailed paragraphs>

(repeat for each major theme)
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
    Produce a deep, richly-formatted thematic synthesis of *verified* findings.

    The synthesis blends source evidence with the LLM's own domain expertise
    to create a comprehensive research narrative with markdown formatting
    (tables, bullet points, headers, bold/italic).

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

