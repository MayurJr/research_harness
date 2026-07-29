"""
tools/parser.py — Cleans raw HTML with trafilatura and assembles a Document.
"""
from __future__ import annotations

from urllib.parse import urlparse

import trafilatura

from models.source import Document
from tools.webpage import fetch


def parse(url: str, html: str | None = None) -> Document | None:
    """
    Fetch (if needed) and parse *url* into a clean :class:`Document`.

    Parameters
    ----------
    url:
        Target URL.
    html:
        Pre-fetched HTML string. If None, :func:`tools.webpage.fetch` is called.

    Returns
    -------
    Document | None
        A populated Document, or None if extraction fails.
    """
    if html is None:
        html = fetch(url)
    if html is None:
        return None

    extracted = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True,
        no_fallback=False,
        favor_precision=True,
    )
    if not extracted or len(extracted.strip()) < 100:
        return None

    # Try to get metadata
    meta = trafilatura.extract_metadata(html)
    title = ""
    date = None
    if meta:
        title = meta.title or ""
        date = str(meta.date) if meta.date else None

    source = urlparse(url).netloc or url

    try:
        return Document(
            title=title,
            content=extracted.strip(),
            source=source,
            url=url,
            date=date,
        )
    except Exception:
        return None
