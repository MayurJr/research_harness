"""
models/state.py — GraphState TypedDict for LangGraph.

This wraps all pipeline models into a single state envelope used
across every node in the compiled StateGraph.
"""
from __future__ import annotations

from typing import TypedDict

from models.plan import ResearchPlan, ResearchRequest
from models.result import FinalReport, Finding
from models.source import Document, SearchResult


class GraphState(TypedDict, total=False):
    """
    Shared state dictionary passed between every LangGraph node.

    Fields are written by individual nodes and read by downstream ones.
    `total=False` means all keys are optional so nodes can add them
    incrementally without KeyErrors.
    """

    # ── Input ─────────────────────────────────────────────────────────────
    request: ResearchRequest

    # ── Planning ──────────────────────────────────────────────────────────
    plan: ResearchPlan

    # ── Search & Read ──────────────────────────────────────────────────────
    search_results: list[SearchResult]
    documents: list[Document]

    # ── Extraction & Verification ─────────────────────────────────────────
    findings: list[Finding]
    verified_findings: list[Finding]
    low_confidence_findings: list[Finding]

    # ── Synthesis ─────────────────────────────────────────────────────────
    synthesis: str

    # ── Output ────────────────────────────────────────────────────────────
    report: FinalReport

    # ── Control flow ──────────────────────────────────────────────────────
    retries: int            # number of verify→plan retry loops consumed
    cache_hit: bool         # True when the cache node found a stored report
    thread_id: str          # LangGraph checkpointer thread identifier
