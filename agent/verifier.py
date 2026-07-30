"""
agent/verifier.py — Scores finding confidence by source-agreement count.

Uses sentence-transformer embeddings for semantic claim comparison,
falling back to SequenceMatcher if sentence-transformers is unavailable.

Confidence scoring:
  - 3+ sources agree on a claim → 0.95
  - 2 sources agree             → 0.75
  - 1 source (unique)           → 0.50

Split on config.CONFIDENCE_THRESHOLD (default 0.45):
  - verified        : confidence >= threshold
  - low_confidence  : confidence <  threshold
"""
from __future__ import annotations

import sys
from difflib import SequenceMatcher
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from logs.run_logger import RunLogger

import numpy as np

import config
from models.result import Finding

# ── Lazy-loaded embedding model singleton ────────────────────────────────────
_embedding_model: Optional[object] = None
_embedding_ready: bool = False


def _get_embedding_model(logger: "RunLogger | None" = None):
    """Load the sentence-transformer model once and cache it."""
    global _embedding_model, _embedding_ready
    if _embedding_ready:
        return _embedding_model

    from logs.run_logger import RunLogger

    if logger is None:
        logger = RunLogger()

    try:
        import os
        import logging
        import warnings
        
        # Suppress HuggingFace progress bars and unauthenticated warnings
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore")

        from sentence_transformers import SentenceTransformer

        logger.log(f"  [verifier] Loading embedding model: {config.EMBEDDING_MODEL!r} ...")
        try:
            _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL)
        except (OSError, ConnectionError, Exception) as net_err:
            # Model weights may be cached but a secondary network check failed;
            # retry in offline mode.
            logger.log(
                f"  [verifier] Online load failed ({net_err}); "
                f"retrying with cached model..."
            )
            _embedding_model = SentenceTransformer(
                config.EMBEDDING_MODEL, local_files_only=True
            )
        logger.log("  [verifier] Embedding model loaded OK")
    except Exception as exc:
        print(
            f"  [verifier] WARNING: Could not load sentence-transformers "
            f"({exc}); falling back to SequenceMatcher.",
            file=sys.stderr,
        )
        _embedding_model = None

    _embedding_ready = True
    return _embedding_model


def _compute_similarity_matrix(claims: list[str]) -> np.ndarray:
    """
    Return an NxN cosine-similarity matrix for the given claim strings.

    Uses sentence-transformer embeddings when available;
    falls back to SequenceMatcher pairwise ratios otherwise.
    """
    n = len(claims)
    model = _get_embedding_model()

    if model is not None:
        # Batch-encode all claims at once (much faster than pairwise calls)
        embeddings = model.encode(claims, normalize_embeddings=True)
        # Cosine similarity on L2-normalised vectors = dot product
        return embeddings @ embeddings.T
    else:
        # Fallback: SequenceMatcher pairwise (O(n²) string comparisons)
        matrix = np.eye(n, dtype=float)
        lowered = [c.lower().strip() for c in claims]
        for i in range(n):
            for j in range(i + 1, n):
                ratio = SequenceMatcher(None, lowered[i], lowered[j]).ratio()
                matrix[i][j] = ratio
                matrix[j][i] = ratio
        return matrix


def _score_confidence(source_count: int) -> float:
    """Map source agreement count → confidence score per spec."""
    if source_count >= 3:
        return config.CONFIDENCE_MULTI
    return config.CONFIDENCE_BY_SOURCES.get(source_count, 0.40)


def check(
    findings: list[Finding],
    max_sources: int = 0,
    parsed_sources: int = 0,
) -> tuple[list[Finding], list[Finding]]:
    """
    Group findings by semantic claim similarity and assign confidence scores.

    Parameters
    ----------
    findings:
        Findings extracted from documents (with default confidence 0.4).
    max_sources:
        The maximum number of sources requested.
    parsed_sources:
        The actual number of sources successfully parsed.

    Returns
    -------
    (verified, low_confidence)
        Two lists split at config.CONFIDENCE_THRESHOLD.
    """
    if not findings:
        return [], []

    threshold = config.SEMANTIC_SIMILARITY_THRESHOLD
    confidence_threshold = config.CONFIDENCE_THRESHOLD

    # Adaptive logic — relax thresholds when source count is too low for
    # meaningful cross-source corroboration.
    if parsed_sources <= 3:
        # Very few sources: corroboration is structurally unlikely.
        # Aggressively relax so single-source claims can pass.
        threshold = 0.45
        confidence_threshold = 0.40
    elif max_sources >= 5:
        success_rate = parsed_sources / max_sources if max_sources > 0 else 0
        if success_rate > 0.5:
            # Moderate relaxation for decent parse rates
            threshold = 0.50
            confidence_threshold = 0.45

    claims = [f.claim for f in findings]
    sim_matrix = _compute_similarity_matrix(claims)

    # Build clusters via single-linkage: each cluster = list of indices
    n = len(findings)
    assigned = [False] * n
    clusters: list[list[int]] = []

    for i in range(n):
        if assigned[i]:
            continue
        cluster = [i]
        assigned[i] = True
        for j in range(i + 1, n):
            if not assigned[j] and sim_matrix[i][j] >= threshold:
                cluster.append(j)
                assigned[j] = True
        clusters.append(cluster)

    # Score: distinct source URLs per cluster determine confidence
    scored: list[Finding] = []
    for cluster in clusters:
        distinct_sources = len({findings[idx].source_url for idx in cluster})
        confidence = _score_confidence(distinct_sources)

        # Keep the first (canonical) finding per cluster, update its confidence
        canonical = findings[cluster[0]].model_copy(update={"confidence": confidence})
        scored.append(canonical)

    verified = [f for f in scored if f.confidence >= confidence_threshold]
    low_confidence = [f for f in scored if f.confidence < confidence_threshold]

    return verified, low_confidence
