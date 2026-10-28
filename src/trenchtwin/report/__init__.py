"""Self-contained HTML inspection report."""

from __future__ import annotations

from datetime import UTC, datetime

from trenchtwin.model import Analysis
from trenchtwin.report.document import render_document


def render_html(analysis: Analysis, *, title: str | None = None, project: str | None = None) -> str:
    """Return a single self-contained, printable HTML document.

    The document embeds its stylesheet and draws every chart as inline SVG, so it
    needs no network access. It adapts to phone widths and dark mode and prints
    on A4. ``title`` defaults to "Trench inspection report"; ``project`` is shown
    under it when given. All data-derived text is HTML-escaped.
    """
    return render_document(analysis, title=title, project=project, generated_at=datetime.now(UTC))


__all__ = ["render_html"]
