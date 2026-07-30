"""
agent/controller.py — Linear research pipeline.

Wires planner → researcher → extractor → verifier → summarizer → report
into a single run(request) -> FinalReport call.

CLI usage (from the research_harness/ directory):
    python -m agent.controller
    python -m agent.controller --topic "quantum computing" --depth 2 --max-sources 8
    python -m agent.controller --provider groq --topic "quantum computing"
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import textwrap
from datetime import datetime, timezone
from collections import Counter
from urllib.parse import urlparse

from colorama import Fore, Style, init

init(autoreset=True)

# Ensure stdout can handle Unicode (e.g. ⚠) on Windows charmap consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import config
from agent import extractor, planner, report, researcher, verifier
from llm.client import set_provider
from logs.run_logger import RunLogger
from models.plan import ResearchRequest
from models.result import FinalReport


def run(request: ResearchRequest, logger: RunLogger | None = None) -> FinalReport:
    """
    Execute the full linear research pipeline.

    Parameters
    ----------
    request:
        The research request specifying topic, depth, and source limit.
    logger:
        Optional :class:`RunLogger` for capturing pipeline output.
        Defaults to a ``RunLogger(sink=print)`` so CLI behaviour is
        unchanged.

    Returns
    -------
    FinalReport
        The fully assembled research report.
    """
    if logger is None:
        logger = RunLogger()

    # ── Announce active provider ──────────────────────────────────────────
    from llm.client import get_client as _gc
    _c = _gc()
    logger.log(f"\n  Provider : {_c.provider.upper()}  |  Model: {_c.model}")

    # ── Step 1: Plan ──────────────────────────────────────────────────────
    logger.log(Fore.BLUE + Style.BRIGHT + f"\n[1/6] Planning research for: {request.topic!r}")
    plan = planner.create(request)
    logger.log(Fore.BLUE + f"      Goal   : {plan.goal}")
    logger.log(Fore.BLUE + f"      Topics : {', '.join(plan.subtopics)}")
    logger.log(Fore.BLUE + f"      Queries: {', '.join(plan.queries)}")

    # ── Step 2: Search ────────────────────────────────────────────────────
    logger.log(Fore.CYAN + Style.BRIGHT + f"\n[2/6] Searching the web ({len(plan.queries)} queries, max {request.max_sources} sources)...")
    search_results = researcher.search(plan, max_sources=request.max_sources)
    logger.log(Fore.CYAN + f"      Found {len(search_results)} unique search results:")
    for i, r in enumerate(search_results, 1):
        domain = urlparse(r.url).netloc
        title = (r.title[:60] + "...") if len(r.title) > 60 else r.title
        logger.log(Fore.CYAN + f"        {i}. [{domain}] {title}")

    # ── Step 3: Read ──────────────────────────────────────────────────────
    logger.log(Fore.MAGENTA + Style.BRIGHT + f"\n[3/6] Fetching & parsing {len(search_results)} pages...")
    documents = researcher.read(search_results)
    logger.log(Fore.MAGENTA + f"      Successfully parsed {len(documents)} documents:")
    for i, doc in enumerate(documents, 1):
        title = (doc.title[:60] + "...") if len(doc.title) > 60 else doc.title
        logger.log(Fore.MAGENTA + f"        {i}. {title or 'Untitled'} ({len(doc.content)} chars)")

    if not documents:
        raise RuntimeError(
            "No documents could be fetched. Check your network connection and API keys."
        )

    # ── Step 4: Extract ───────────────────────────────────────────────────
    logger.log(Fore.YELLOW + Style.BRIGHT + f"\n[4/6] Extracting findings from {len(documents)} documents...")

    # Pre-warm the embedding model in the background while extraction runs
    import threading
    _warmup_thread = threading.Thread(
        target=lambda: verifier._get_embedding_model(logger=logger), daemon=True
    )
    _warmup_thread.start()

    findings = extractor.extract(documents, logger=logger)

    # Ensure model is ready before verification
    _warmup_thread.join()

    logger.log(Fore.YELLOW + f"      Extracted {len(findings)} unique findings.")
    
    # Show finding distribution
    source_counts = Counter([urlparse(f.source_url).netloc for f in findings])
    for domain, count in source_counts.most_common():
        logger.log(Fore.YELLOW + f"        - {domain}: {count} findings")

    if not findings:
        raise RuntimeError(
            "No findings extracted. The documents may not contain factual content."
        )

    # ── Step 5: Verify ────────────────────────────────────────────────────
    logger.log(Fore.CYAN + Style.BRIGHT + f"\n[5/6] Verifying {len(findings)} findings...")
    verified, low_confidence = verifier.check(
        findings,
        max_sources=request.max_sources,
        parsed_sources=len(documents)
    )
    logger.log(Fore.GREEN + f"      Verified (corroborated) : {len(verified)}")
    logger.log(Fore.GREEN + f"      Low-confidence (single) : {len(low_confidence)}")

    # ── Fallback: use all findings if none were cross-source corroborated ─
    synthesis_input = verified
    if not verified and low_confidence:
        logger.log(Fore.GREEN + Style.BRIGHT + "\n      ⚠ No cross-source corroboration found.")
        logger.log(Fore.GREEN + "        Falling back to all single-source findings for synthesis.")
        synthesis_input = low_confidence

    # ── Step 5b+6: Synthesize & assemble report (2-phase concurrent) ─────
    logger.log(Fore.MAGENTA + Style.BRIGHT + "\n[5b+6/6] Synthesizing & assembling report concurrently...")
    final_report = report.create(
        verified=synthesis_input,
        low_confidence=low_confidence if verified else [],
        topic=request.topic,
    )
    logger.log(Fore.WHITE + Style.BRIGHT + "      Report assembled OK")

    # ── Save markdown report to disk ──────────────────────────────────────
    from agent.exporter import export_markdown

    os.makedirs(config.REPORT_OUTPUT_DIR, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", request.topic.lower()).strip("_")[:60]
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    md_path = os.path.join(config.REPORT_OUTPUT_DIR, f"{slug}_{ts}.md")
    saved_path = export_markdown(final_report, md_path)
    logger.log(Fore.GREEN + f"\n[INFO] Markdown report saved to: {saved_path}")

    # ── Dump token usage logs ─────────────────────────────────────────────
    from llm.tracker import tracker
    log_file = tracker.dump_to_log(provider=_c.provider, model=_c.model)
    logger.log(Fore.CYAN + f"[INFO] Token usage saved to: {log_file}")

    return final_report


def _print_report(r: FinalReport, topic: str) -> None:
    """Pretty-print the FinalReport to stdout."""
    divider = "=" * 72
    print(f"\n{divider}")
    print(f"  RESEARCH REPORT: {topic.upper()}")
    print(divider)

    print("\n── EXECUTIVE SUMMARY ──────────────────────────────────────────────")
    print(textwrap.fill(r.summary, width=72))

    for section_name, section_body in r.sections.items():
        print(f"\n── {section_name.upper()} {'─' * (66 - len(section_name))}")
        # Wrap long lines but preserve intentional newlines
        for line in section_body.splitlines():
            if line.strip():
                print(textwrap.fill(line, width=72))
            else:
                print()

    print(f"\n── CITATIONS ({len(r.citations)}) {'─' * 55}")
    for i, url in enumerate(r.citations, 1):
        print(f"  [{i}] {url}")

    print(f"\n{divider}\n")


def _parse_args() -> argparse.Namespace:
    available = config.available_providers()
    parser = argparse.ArgumentParser(
        description="Run the Research Harness linear pipeline from the CLI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            f"Configured providers (API key present): {available or ['none']}"
        ),
    )
    parser.add_argument(
        "--topic",
        default="AI safety and alignment challenges in 2024",
        help="Research topic (default: AI safety)",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=2,
        choices=range(1, 6),
        help="Research depth 1-5 (default: 2)",
    )
    parser.add_argument(
        "--max-sources",
        type=int,
        default=8,
        dest="max_sources",
        help="Maximum number of sources (default: 8)",
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "groq", "gemini", "ollama", "huggingface"],
        default=None,
        help=(
            "LLM provider to use. If omitted, the first provider with a "
            "configured API key is used automatically. "
            f"Currently configured: {available or ['none']}"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # ── Configure provider singleton before any agent module uses it ──────
    if args.provider:
        try:
            set_provider(args.provider)
            print(f"[provider] Using {args.provider!r} (explicit --provider flag)")
        except EnvironmentError as e:
            print(f"[ERROR] {e}", file=sys.stderr)
            available = config.available_providers()
            if available:
                print(f"[provider] Falling back to {available[0]!r}", file=sys.stderr)
                set_provider(available[0])
            else:
                sys.exit(1)
    else:
        available = config.available_providers()
        if not available:
            print(
                "[ERROR] No LLM provider API keys found. "
                "Set ANTHROPIC_API_KEY, GROQ_API_KEY, or GEMINI_API_KEY in your .env",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"[provider] Auto-selected {available[0]!r} (first configured provider)")

    request = ResearchRequest(
        topic=args.topic,
        depth=args.depth,
        max_sources=args.max_sources,
    )

    try:
        final_report = run(request)
        _print_report(final_report, args.topic)
        sys.exit(0)
    except Exception as exc:
        print(f"\n[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)
