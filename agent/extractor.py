"""
agent/extractor.py — Extracts structured findings from documents.

Pipeline per document:
  1. Semantic Chunking: Split content by paragraphs (double newlines).
  2. BM25 Ranking: Rank chunks against the document's originating query and keep the top K.
  3. LLM call per top chunk → JSON array of {claim, evidence} objects.
  4. Attach source_url and a default confidence of 0.4.
  5. Deduplicate near-identical claims (SequenceMatcher ≥ DEDUP_SIMILARITY_THRESHOLD).
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from logs.run_logger import RunLogger

import config
from llm.client import get_client
from models.result import Finding
from models.source import Document

_SYSTEM = """\
You are a precise research assistant. Extract factual claims from the provided
text. Return ONLY a JSON array — no prose, no markdown.
"""

_PROMPT_TEMPLATE = """\
Extract factual claims from the following text excerpts (all from the same source).

Source URL: {url}

{chunks_block}

Return a JSON array where each element has EXACTLY these keys:
{{
  "claim": "<a single, specific, verifiable factual claim>",
  "evidence": "<the verbatim or closely paraphrased text supporting the claim>"
}}

Rules:
- Include only claims that are directly supported by the text.
- Each claim must be self-contained (readable without the original text).
- Skip opinions, speculation, or vague statements.
- Return an empty array [] if no factual claims are found.
- Return ONLY the JSON array, nothing else.
"""


def _strip_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE_CHARS) -> list[str]:
    """
    Split *text* into chunks of at most *chunk_size* characters.

    Tries to break on sentence boundaries ('. ') so chunks are coherent.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break

        # Prefer a sentence boundary
        boundary = text.rfind(". ", start, end)
        if boundary == -1 or boundary <= start:
            boundary = end  # hard split

        chunks.append(text[start : boundary + 1].strip())
        start = boundary + 1

    return [c for c in chunks if c.strip()]


def _semantic_chunk(text: str, chunk_size: int = config.CHUNK_SIZE_CHARS) -> list[str]:
    """
    Split text semantically on double-newlines (paragraphs),
    combining short paragraphs up to chunk_size.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current_chunk = ""
    
    for p in paragraphs:
        if len(current_chunk) + len(p) + 2 > chunk_size:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = p
            else:
                # Paragraph itself is larger than chunk_size, fallback to old hard split
                if len(p) > chunk_size:
                    chunks.extend(_chunk_text(p, chunk_size))
                else:
                    chunks.append(p)
                current_chunk = ""
        else:
            if current_chunk:
                current_chunk += "\n\n" + p
            else:
                current_chunk = p
                
    if current_chunk:
        chunks.append(current_chunk)
        
    return chunks


def _rank_chunks(chunks: list[str], query: str, top_k: int = 3) -> list[str]:
    """Rank chunks using BM25 against the query and return the top K."""
    if not chunks:
        return []
    if len(chunks) <= top_k:
        return chunks
        
    from rank_bm25 import BM25Okapi
    
    # Simple whitespace tokenization
    tokenized_corpus = [c.lower().split() for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    
    tokenized_query = query.lower().split()
    top_chunks = bm25.get_top_n(tokenized_query, chunks, n=top_k)
    return top_chunks


def _format_chunks_block(chunks: list[str]) -> str:
    """Format multiple chunks into a single prompt block."""
    if len(chunks) == 1:
        return f"Text:\n{chunks[0]}"
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"--- Excerpt {i} of {len(chunks)} ---\n{chunk}")
    return "\n\n".join(parts)


def _extract_from_chunks(chunks: list[str], url: str) -> list[Finding]:
    """
    Run a single batched LLM call on all chunks from one document.

    Combines multiple text excerpts into one prompt, reducing API
    round-trips from N to 1 per document.
    """
    client = get_client()
    chunks_block = _format_chunks_block(chunks)
    prompt = _PROMPT_TEMPLATE.format(url=url, chunks_block=chunks_block)
    raw = client.generate(prompt, system=_SYSTEM, category="Extraction")
    cleaned = _strip_fences(raw)

    try:
        items = json.loads(cleaned)
    except json.JSONDecodeError:
        return []

    if not isinstance(items, list):
        return []

    from pydantic import ValidationError

    findings: list[Finding] = []
    for item in items:
        try:
            claim = item["claim"]
            evidence = item["evidence"]

            if isinstance(claim, list):
                claim = " ".join(str(c) for c in claim)
            if isinstance(evidence, list):
                evidence = " ".join(str(e) for e in evidence)

            findings.append(
                Finding(
                    claim=str(claim),
                    evidence=str(evidence),
                    source_url=url,
                    confidence=0.4,  # default; overwritten by verifier
                )
            )
        except (KeyError, TypeError, ValidationError):
            continue

    return findings


def _is_duplicate(claim_a: str, claim_b: str) -> bool:
    """Return True if two claims are near-identical by SequenceMatcher ratio."""
    ratio = SequenceMatcher(
        None,
        claim_a.lower().strip(),
        claim_b.lower().strip(),
    ).ratio()
    return ratio >= config.DEDUP_SIMILARITY_THRESHOLD


def _deduplicate(findings: list[Finding]) -> list[Finding]:
    """Remove near-duplicate claims, keeping the first occurrence."""
    unique: list[Finding] = []
    for candidate in findings:
        if not any(_is_duplicate(candidate.claim, kept.claim) for kept in unique):
            unique.append(candidate)
    return unique


def extract(documents: list[Document], logger: "RunLogger | None" = None) -> list[Finding]:
    """
    Extract and deduplicate findings from a list of documents.

    Uses Semantic Chunking and BM25 ranking to strictly limit LLM extraction
    to the most relevant sections of each document based on the originating query.
    Processes documents concurrently to speed up LLM network calls.

    Parameters
    ----------
    documents:
        Parsed documents to process.
    logger:
        Optional :class:`RunLogger` for capturing pipeline output.

    Returns
    -------
    list[Finding]
        Deduplicated findings with default confidence 0.4.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from urllib.parse import urlparse
    from colorama import Fore
    from logs.run_logger import RunLogger

    if logger is None:
        logger = RunLogger()

    provider = get_client().provider
    chunk_size = config.CHUNK_SIZE_BY_PROVIDER.get(provider, config.CHUNK_SIZE_CHARS)

    def _process_doc(doc: Document) -> list[Finding]:
        # 1. Semantic Chunking
        chunks = _semantic_chunk(doc.content, chunk_size=chunk_size)

        # 2. BM25 Ranking against originating query (Top 3 chunks max)
        query = doc.origin_query or doc.title
        top_chunks = _rank_chunks(chunks, query, top_k=3)

        # Transparency log
        domain = urlparse(doc.url).netloc
        logger.log(Fore.YELLOW + f"        - [{domain}] Chunked into {len(chunks)} paragraphs. BM25 selected top {len(top_chunks)} for query: {query!r}")

        # 3. Single batched LLM call per document (all top chunks combined)
        doc_findings = _extract_from_chunks(top_chunks, doc.url)
        return _deduplicate(doc_findings)

    all_findings: list[Finding] = []

    # Process all documents concurrently
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(_process_doc, doc) for doc in documents]
        for future in as_completed(futures):
            all_findings.extend(future.result())

    return all_findings
