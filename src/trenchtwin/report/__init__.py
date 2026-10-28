"""Self-contained HTML inspection report."""

from __future__ import annotations

from trenchtwin.model import Analysis


def render_html(analysis: Analysis, *, title: str | None = None, project: str | None = None) -> str:
    """Return a single self-contained, printable HTML document."""
    raise NotImplementedError  # implemented by the report work package


__all__ = ["render_html"]
