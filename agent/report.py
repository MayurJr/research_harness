"""
agent/report.py — Assembles the final structured research report.

Merges synthesis and report generation into a two-phase concurrent pipeline:
  Phase 1 (concurrent): Synthesis + Evidence + Limitations
  Phase 2 (concurrent): Exec Summary + Background + Key Findings
                         + Analysis & Discussion + Future Outlook
                         (these depend on synthesis from Phase 1)

Sections produced (all markdown-formatted):
  - Executive Summary
  - Background
  - Key Findings
  - Evidence
  - Analysis & Discussion
  - Future Outlook
  - Limitations
  - References

After generation, all sections are assembled into a single markdown document
stored in FinalReport.full_markdown for downstream export (.md, .pdf, .docx).
"""
from __future__ import annotations

from datetime import datetime, timezone

from llm.client import get_client
from models.result import FinalReport, Finding

_SYSTEM = """\
You are an expert research analyst producing a comprehensive, publication-quality
research report. Blend the provided source evidence with your own domain expertise
to create thorough, insightful content.

Your approach:
- Use the provided findings and synthesis as **primary evidence and anchors**.
- **Augment with your own expert knowledge** to provide deeper context, explain
  mechanisms, draw connections, and offer informed analysis.
- Clearly note when you are extending beyond the provided sources.

Formatting rules (mandatory — this report must render beautifully in markdown):
- Use ### subheaders to organize subsections within each report section
- Use **bold** for key terms, important findings, and critical concepts
- Use *italic* for emphasis on nuanced points
- Use bullet points and numbered lists for clarity and scannability
- Use markdown tables when comparing data, features, metrics, or approaches
- Use > blockquotes for notable quotes, key statistics, or critical takeaways
"""

_EXEC_SUMMARY_PROMPT = """\
Based on the following research synthesis, write a comprehensive executive
summary for a research report on "{topic}".

Synthesis:
{synthesis}

Requirements:
- Write **3-5 paragraphs** covering:
  1. The scope and context of the research
  2. The most significant findings and their implications
  3. Key patterns and trends identified
  4. Notable limitations and areas requiring further investigation
- End with a **bullet-point list** of the 4-6 most critical takeaways under
  a `### Critical Takeaways` subheader
- Use **bold** for the most important points
- This should read as a standalone briefing that a busy reader can rely on
"""

_BACKGROUND_PROMPT = """\
Based on the topic "{topic}" and the following research synthesis, write a
thorough background section for a research report.

Synthesis:
{synthesis}

Requirements:
- Write **3-5 paragraphs** organized with `###` subheaders:
  - ### Historical Context — evolution of this topic, how we got here
  - ### Current Landscape — the state of affairs today, key players/developments
  - ### Scope of This Research — what this report covers and why it matters
- Use a **timeline table** if there are key dates or milestones worth highlighting:
  | Year/Period | Development | Significance |
  |---|---|---|
- Use **bold** for key terms and *italic* for nuanced points
- Augment the synthesis with your own domain knowledge for richer context
"""

_KEY_FINDINGS_PROMPT = """\
Extract and present the most important findings from the synthesis below as a
detailed, richly-formatted section of a research report.

Synthesis:
{synthesis}

Requirements:
- Start with a **summary table** mapping each finding to its significance:
  | # | Finding | Significance | Confidence |
  |---|---|---|---|
- Then present **6-10 findings**, each as a `###` subsection:
  ### Finding 1: [Concise Title]
  <A full paragraph explaining the finding in depth — what was discovered,
  why it matters, how it connects to other findings, and what the broader
  implications are. Augment with your own expert knowledge.>
- Use **bold** for the core claim in each finding
- Use bullet points for supporting details within each finding
- Where relevant, include comparison tables or data summaries
"""

_EVIDENCE_PROMPT = """\
Based on the following verified findings, write a thorough evidence section
for a research report on "{topic}".

Verified findings:
{findings_block}

Requirements:
- Write **5-8 paragraphs** with `###` subheaders organized by evidence type:
  - ### Source Analysis — describe the sources, their credibility, and methodology
  - ### Cross-Source Corroboration — where multiple sources agree or diverge
  - ### Data and Metrics — quantitative evidence, statistics, measurable claims
  - ### Expert and Institutional Evidence — authoritative sources and their positions
- Include a **source comparison table**:
  | Source | Key Contribution | Corroborated By | Confidence |
  |---|---|---|---|
- Use **bold** for key evidence points
- Use > blockquotes for notable statistics or particularly strong evidence
- Augment with your own knowledge to contextualize the evidence
"""

_ANALYSIS_PROMPT = """\
Based on the following research synthesis and findings on "{topic}", write a
deep analytical discussion section for a research report.

Synthesis:
{synthesis}

Verified findings:
{findings_block}

Requirements:
- Write **4-6 paragraphs** with `###` subheaders:
  - ### Interpretation of Results — what the findings mean in broader context
  - ### Patterns and Trends — recurring themes, emerging directions
  - ### Comparative Analysis — how different approaches/viewpoints compare
  - ### Implications — practical, theoretical, or policy implications
- Include a **comparison table** where relevant (e.g., approaches, frameworks)
- Use > blockquotes for key analytical insights
- **This is where your expert knowledge matters most** — go beyond the sources
  to provide informed analysis, draw connections to the broader field, and
  offer professional perspective
- Use bullet points for concise analytical observations
"""

_FUTURE_PROMPT = """\
Based on the following research synthesis on "{topic}", write a forward-looking
section for a research report.

Synthesis:
{synthesis}

Requirements:
- Write **2-4 paragraphs** with `###` subheaders:
  - ### Emerging Trends — where this field/topic is heading
  - ### Open Questions — unresolved issues that need further research
  - ### Predictions — informed projections based on current evidence
- Include a **predictions table** with confidence qualifiers:
  | Prediction | Timeframe | Likelihood | Based On |
  |---|---|---|---|
- Use bullet points for specific open research questions
- Use **bold** for high-confidence predictions
- Use *italic* for speculative but informed observations
- Blend source evidence with your own expert foresight
"""

_LIMITATIONS_PROMPT = """\
Write a thorough limitations section for a research report on "{topic}".

Context: {n_low} findings had low confidence (insufficient cross-source corroboration).

Low-confidence claims:
{low_conf_block}

Requirements:
- Write **2-4 paragraphs** with `###` subheaders:
  - ### Methodological Limitations — constraints of the research approach
  - ### Evidence Gaps — areas where evidence is thin or contradictory
  - ### Potential Biases — source biases, selection biases, or coverage gaps
- End with a **bullet-point list** under `### Recommended Further Research`:
  - Specific follow-up studies or data collection that would strengthen findings
  - Alternative approaches that could validate uncertain claims
- Use **bold** for the most significant limitations
- Be honest and constructive — limitations add credibility to research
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


def _assemble_markdown(
    topic: str,
    summary: str,
    sections: dict[str, str],
    citations: list[str],
    n_sources: int,
) -> str:
    """
    Assemble all report sections into a single, well-structured markdown
    document ready for export to .md, .pdf, or .docx.

    Parameters
    ----------
    topic:
        The research topic.
    summary:
        The executive summary text (markdown).
    sections:
        Ordered dict of section_name → markdown content.
    citations:
        List of source URLs.
    n_sources:
        Number of unique sources used.

    Returns
    -------
    str
        Complete markdown document.
    """
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = []
    lines.append(f"# Research Report: {topic}\n")
    lines.append(f"*Generated on {now} | Sources: {n_sources}*\n")
    lines.append("---\n")

    # Table of Contents
    lines.append("## Table of Contents\n")
    toc_items = ["Executive Summary"] + list(sections.keys())
    for item in toc_items:
        anchor = item.lower().replace(" ", "-").replace("&", "").replace("--", "-")
        lines.append(f"- [{item}](#{anchor})")
    lines.append("")

    # Executive Summary
    lines.append("---\n")
    lines.append("## Executive Summary\n")
    lines.append(summary)
    lines.append("")

    # All sections
    for section_name, section_body in sections.items():
        lines.append("---\n")
        lines.append(f"## {section_name}\n")
        lines.append(section_body)
        lines.append("")

    lines.append("---\n")
    lines.append(f"*End of report — {len(citations)} sources cited*\n")

    return "\n".join(lines)


def create(
    verified: list[Finding],
    low_confidence: list[Finding],
    topic: str = "the research topic",
) -> FinalReport:
    """
    Build a :class:`FinalReport` by synthesizing findings and generating
    all report sections with a two-phase concurrent pipeline.

    Phase 1 runs synthesis, evidence, and limitations concurrently.
    Phase 2 runs exec summary, background, key findings, analysis &
    discussion, and future outlook concurrently (these depend on the
    synthesis produced in Phase 1).

    All sections are richly formatted in markdown (tables, bullet points,
    headers, bold/italic). The complete document is assembled into
    ``full_markdown`` for export.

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
            _EVIDENCE_PROMPT.format(
                topic=topic, findings_block=findings_block
            ),
            _SYSTEM,
            "Report Assembly",
        )
        fut_limitations = pool.submit(
            client.generate,
            _LIMITATIONS_PROMPT.format(
                topic=topic,
                n_low=len(low_confidence),
                low_conf_block=low_conf_block,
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
            _EXEC_SUMMARY_PROMPT.format(topic=topic, synthesis=synthesis),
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
        fut_analysis = pool.submit(
            client.generate,
            _ANALYSIS_PROMPT.format(
                topic=topic, synthesis=synthesis, findings_block=findings_block
            ),
            _SYSTEM,
            "Report Assembly",
        )
        fut_future = pool.submit(
            client.generate,
            _FUTURE_PROMPT.format(topic=topic, synthesis=synthesis),
            _SYSTEM,
            "Report Assembly",
        )

    sections = {
        "Background": fut_background.result(),
        "Key Findings": fut_key_findings.result(),
        "Evidence": evidence,
        "Analysis & Discussion": fut_analysis.result(),
        "Future Outlook": fut_future.result(),
        "Limitations": limitations,
        "References": references,
    }

    exec_summary = fut_summary.result()

    # Assemble the complete markdown document
    full_markdown = _assemble_markdown(
        topic=topic,
        summary=exec_summary,
        sections=sections,
        citations=citations,
        n_sources=len(citations),
    )

    return FinalReport(
        summary=exec_summary,
        sections=sections,
        citations=citations,
        full_markdown=full_markdown,
    )
