"""
agent/researcher.py — Searches the web and reads the resulting pages.

Two pure functions:
  search(plan)   -> list[SearchResult]
  read(results)  -> list[Document]
"""
from __future__ import annotations

from models.plan import ResearchPlan
from models.source import Document, SearchResult
from tools import parser as page_parser
from tools import web_search


def search(plan: ResearchPlan, max_sources: int = 10) -> list[SearchResult]:
    """
    Execute every query in *plan* and return deduplicated SearchResults.

    Sources are distributed evenly across queries; total is capped at
    *max_sources*.

    Parameters
    ----------
    plan:
        The research plan containing queries.
    max_sources:
        Total upper bound on results returned.
    """
    n_queries = len(plan.queries)
    per_query = max(1, max_sources // n_queries)

    seen_urls: set[str] = set()
    all_results: list[SearchResult] = []

    for query in plan.queries:
        results = web_search.search(query, max_results=per_query)
        for r in results:
            if r.url not in seen_urls:
                r.origin_query = query
                seen_urls.add(r.url)
                all_results.append(r)

    # Sort by score and enforce the global cap
    all_results.sort(key=lambda r: r.score, reverse=True)
    return all_results[:max_sources]


def read(results: list[SearchResult]) -> list[Document]:
    """
    Fetch and parse each URL in *results* into a :class:`Document`.

    URLs that fail to fetch or produce no meaningful content are silently
    dropped. The returned list preserves the input ordering.

    Parameters
    ----------
    results:
        Search results to hydrate.

    Returns
    -------
    list[Document]
        Successfully parsed documents.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch_one(result: SearchResult) -> Document | None:
        doc = page_parser.parse(result.url)
        if doc is not None:
            doc.origin_query = result.origin_query
        return doc

    documents: list[Document] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {executor.submit(_fetch_one, r): r for r in results}
        for future in as_completed(futures):
            doc = future.result()
            if doc is not None:
                documents.append(doc)

    return documents
