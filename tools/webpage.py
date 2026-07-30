"""
tools/webpage.py — Fetches raw HTML from a URL via httpx.
"""
from __future__ import annotations

import httpx

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_TIMEOUT = httpx.Timeout(15.0, connect=5.0)


def fetch(url: str) -> str | None:
    """
    Fetch the raw HTML of *url*.

    Returns
    -------
    str | None
        Raw HTML string, or None if the request failed.
    """
    try:
        with httpx.Client(headers=_HEADERS, timeout=_TIMEOUT, follow_redirects=True) as client:
            response = client.get(url)
            response.raise_for_status()
            return response.text
    except Exception as exc:
        # Log silently; caller decides how to handle None
        print(f"[webpage] Failed to fetch {url!r}: {exc}")
        return None
