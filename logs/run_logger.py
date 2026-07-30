"""
logs/run_logger.py — Lightweight logger that routes pipeline messages to a sink.

Used by controller, extractor, and verifier to emit step-by-step progress
messages.  The default sink is ``print`` (CLI usage); the Streamlit app
swaps in a UI-aware sink at runtime.
"""
from __future__ import annotations

from typing import Callable


class RunLogger:
    """
    Simple logger that delegates to a configurable *sink* callable.

    All messages are also accumulated in :attr:`lines` so callers
    (e.g. the Streamlit UI) can inspect them after the pipeline completes.

    Parameters
    ----------
    sink:
        Any callable that accepts a single string argument.
        Defaults to ``print`` for CLI usage.
    """

    def __init__(self, sink: Callable[[str], None] = print) -> None:
        self._sink = sink
        self.lines: list[str] = []

    def log(self, message: str) -> None:
        """Send *message* to the configured sink and store it."""
        self.lines.append(message)
        self._sink(message)
