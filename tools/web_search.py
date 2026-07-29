"""
tools/web_search.py — Tavily search wrapper.

Returns at most `max_results` SearchResult objects, ordered by score.
"""
from __future__ import annotations

from tavily import TavilyClient

import config
from models.source import SearchResult

_client: TavilyClient | None = None


def _get_client() -> TavilyClient:
    global _client
    if _client is None:
        _client = TavilyClient(api_key=config.TAVILY_API_KEY)
    return _client


def search(query: str, max_results: int = 10) -> list[SearchResult]:
    """
    Run a Tavily web search and return up to *max_results* results.

    Parameters
    ----------
    query:
        The search query string.
    max_results:
        Maximum number of results to return (capped to this value).

    Returns
    -------
    list[SearchResult]
        Results sorted descending by score.
    """
    client = _get_client()
    # Tavily max_results param must be between 1 and 20
    capped = min(max_results, 20)
    response = client.search(
        query=query,
        max_results=capped,
        search_depth="advanced",
        include_answer=False,
    )

    results: list[SearchResult] = []
    for item in response.get("results", []):
        try:
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                    score=float(item.get("score", 0.0)),
                )
            )
        except Exception:
            # Skip malformed results
            continue

    # Already sorted by Tavily, but ensure order
    results.sort(key=lambda r: r.score, reverse=True)
    return results[:max_results]
