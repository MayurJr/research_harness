"""
agent/report.py — Assembles the final structured research report.

Merges synthesis and report generation into a two-phase concurrent pipeline:
  Phase 1 (concurrent): Synthesis + Evidence + Limitations
  Phase 2 (concurrent): Exec Summary + Background + Key Findings
                         (these depend on synthesis from Phase 1)

Sections produced:
  - Executive Summary
  - Background
  - Key Findings
  - Evidence
  - Limitations  (includes low-confidence findings)
  - References
"""
from __future__ import annotations

from llm.client import get_client
from models.result import FinalReport, Finding

_SYSTEM = """\
You are a professional research report writer. Produce well-structured,
evidence-based reports. Be precise and objective.
"""

_EXEC_SUMMARY_PROMPT = """\
Based on the following research synthesis, write a 2-3 sentence executive
summary. Be concise and highlight the most important findings.

Synthesis:
{synthesis}
"""

_BACKGROUND_PROMPT = """\
Based on the topic "{topic}" and the following research synthesis, write a
1-2 paragraph background section explaining the context and why this topic
matters.

Synthesis:
{synthesis}
"""

_KEY_FINDINGS_PROMPT = """\
Extract and present the 5-8 most important findings from the synthesis below
as a numbered list. Each item should be one clear sentence.

Synthesis:
{synthesis}
"""

_EVIDENCE_PROMPT = """\
Based on the following verified findings, write a detailed evidence section
(2-4 paragraphs) that describes the supporting data, studies, or sources.

Verified findings:
{findings_block}
"""

_LIMITATIONS_PROMPT = """\
Write a brief limitations section (1-2 paragraphs) for a research report.
Consider: {n_low} findings had low confidence (insufficient corroboration).

Low-confidence claims:
{low_conf_block}

Describe what is uncertain and what additional research would strengthen these areas.
"""


def _format_findings(findings: list[Finding]) -> str:
    return "\n".join(
        f"- {f.claim} (confidence: {f.confidence:.0%}, source: {f.source_url})"
        for f in findings
    )


def _collect_citations(
    verified: list[Finding], low_confidence: list[Finding]
) -> list[str]:
    """Return a deduplicated, sorted list of all cited URLs."""
    urls: set[str] = set()
    for f in verified + low_confidence:
        urls.add(f.source_url)
    return sorted(urls)


def create(
    verified: list[Finding],
    low_confidence: list[Finding],
    topic: str = "the research topic",
) -> FinalReport:
    """
    Build a :class:`FinalReport` by synthesizing findings and generating
    all report sections with a two-phase concurrent pipeline.

    Phase 1 runs synthesis, evidence, and limitations concurrently.
    Phase 2 runs exec summary, background, and key findings concurrently
    (these depend on the synthesis produced in Phase 1).

    Parameters
    ----------
    verified:
        High-confidence findings (used for synthesis and evidence).
    low_confidence:
        Findings below the confidence threshold.
    topic:
        Original research topic string.

    Returns
    -------
    FinalReport
    """
    from concurrent.futures import ThreadPoolExecutor

    from agent.summarizer import summarize as _synthesize

    client = get_client()

    # Prepare inputs that don't need LLM calls
    findings_block = _format_findings(verified) if verified else "No verified findings."
    low_conf_block = _format_findings(low_confidence) if low_confidence else "None."
    citations = _collect_citations(verified, low_confidence)
    references = "\n".join(f"[{i+1}] {url}" for i, url in enumerate(citations))

    # ── Phase 1: synthesis + evidence + limitations (all independent) ─────
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_synthesis = pool.submit(_synthesize, verified, topic)
        fut_evidence = pool.submit(
            client.generate,
            _EVIDENCE_PROMPT.format(findings_block=findings_block),
            _SYSTEM,
            "Report Assembly",
        )
        fut_limitations = pool.submit(
            client.generate,
            _LIMITATIONS_PROMPT.format(
                n_low=len(low_confidence), low_conf_block=low_conf_block
            ),
            _SYSTEM,
            "Report Assembly",
        )

    synthesis = fut_synthesis.result()
    evidence = fut_evidence.result()
    limitations = fut_limitations.result()

    # ── Phase 2: sections that depend on synthesis (all independent) ──────
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_summary = pool.submit(
            client.generate,
            _EXEC_SUMMARY_PROMPT.format(synthesis=synthesis),
            _SYSTEM,
            "Report Assembly",
        )
        fut_background = pool.submit(
            client.generate,
            _BACKGROUND_PROMPT.format(topic=topic, synthesis=synthesis),
            _SYSTEM,
            "Report Assembly",
        )
        fut_key_findings = pool.submit(
            client.generate,
            _KEY_FINDINGS_PROMPT.format(synthesis=synthesis),
            _SYSTEM,
            "Report Assembly",
        )

    sections = {
        "Background": fut_background.result(),
        "Key Findings": fut_key_findings.result(),
        "Evidence": evidence,
        "Limitations": limitations,
        "References": references,
    }

    return FinalReport(
        summary=fut_summary.result(),
        sections=sections,
        citations=citations,
    )
