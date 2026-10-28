"""Status visuals: icon shapes, pills and the overall verdict badge.

Each status has its own shape (pass: circle with a check, warning: triangle with
an exclamation mark, fail: octagon with a cross) so status never relies on colour
alone. The shapes are defined once in a hidden SVG sprite and referenced with
``<use>``; they take their colour from ``currentColor`` and the knocked-out glyph
from the ``--icon-glyph`` custom property, so they follow the colour scheme.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from trenchtwin.model import STATUS_RANK, QACheck, Status
from trenchtwin.report.formatting import DOT_SEP, esc, plural

#: Short status names used in pills and tables.
STATUS_LABELS: dict[Status, str] = {
    Status.PASS: "Pass",
    Status.WARN: "Warning",
    Status.FAIL: "Fail",
}
#: Overall verdict wording for the report header.
VERDICT_LABELS: dict[Status, str] = {
    Status.PASS: "Pass",
    Status.WARN: "Pass with warnings",
    Status.FAIL: "Fail",
}

_GLYPH = (
    'fill="none" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
    'style="stroke:var(--icon-glyph)"'
)
_SHAPES: dict[Status, str] = {
    Status.PASS: (
        '<circle cx="8" cy="8" r="7.5" fill="currentColor"/>'
        f'<path d="M4.75 8.25 7 10.5l4.25-4.75" {_GLYPH}/>'
    ),
    Status.WARN: (
        '<path d="M6.63 1.82a1.58 1.58 0 0 1 2.74 0l6.1 10.8A1.58 1.58 0 0 1 14.1 15H1.9'
        'A1.58 1.58 0 0 1 .53 12.62Z" fill="currentColor"/>'
        f'<path d="M8 5.4v4.1" {_GLYPH}/>'
        '<circle cx="8" cy="12.3" r="1" style="fill:var(--icon-glyph)"/>'
    ),
    Status.FAIL: (
        '<path d="M5.1.9h5.8l4.2 4.2v5.8l-4.2 4.2H5.1L.9 10.9V5.1Z" fill="currentColor" '
        'stroke="currentColor" stroke-width="1" stroke-linejoin="round"/>'
        f'<path d="m5.6 5.6 4.8 4.8m0-4.8-4.8 4.8" {_GLYPH}/>'
    ),
}


def sprite() -> str:
    """Hidden SVG holding one ``<symbol>`` per status; include once per document."""
    symbols = "".join(
        f'<symbol id="tt-icon-{status.value}" viewBox="0 0 16 16">{shape}</symbol>'
        for status, shape in _SHAPES.items()
    )
    return f'<svg class="sprite" aria-hidden="true"><defs>{symbols}</defs></svg>'


def status_icon(status: Status, cls: str = "icon") -> str:
    """Decorative status icon; the accompanying text carries the meaning."""
    return (
        f'<svg class="{cls} is-{status.value}" viewBox="0 0 16 16" aria-hidden="true">'
        f'<use href="#tt-icon-{status.value}"/></svg>'
    )


def status_pill(status: Status) -> str:
    """Rounded label with icon and text, e.g. ``(!) Warning``."""
    return (
        f'<span class="pill is-{status.value}">{status_icon(status)}'
        f"<span>{STATUS_LABELS[status]}</span></span>"
    )


def worst_status(statuses: Iterable[Status]) -> Status:
    """Most severe status (PASS for an empty collection)."""
    return max(statuses, key=STATUS_RANK.__getitem__, default=Status.PASS)


def status_counts(checks: list[QACheck]) -> list[tuple[Status, str]]:
    """Non-zero tallies, most severe first: ``[(FAIL, "1 failed"), (WARN, "2 warnings")]``."""
    counts = Counter(check.status for check in checks)
    labels = {
        Status.FAIL: f"{counts[Status.FAIL]:,} failed",
        Status.WARN: plural(counts[Status.WARN], "warning"),
        Status.PASS: f"{counts[Status.PASS]:,} passed",
    }
    return [
        (status, labels[status])
        for status in (Status.FAIL, Status.WARN, Status.PASS)
        if counts[status]
    ]


def qa_summary(checks: list[QACheck]) -> str:
    """Plain-text tally such as ``"1 failed · 2 warnings · 37 passed"``."""
    return DOT_SEP.join(label for _, label in status_counts(checks)) or "No checks were run"


def verdict(status: Status, checks: list[QACheck]) -> str:
    """Large overall status badge for the report header.

    Without any check the badge stays neutral ("Not assessed") instead of
    claiming a pass that nothing has verified.
    """
    if not checks:
        return (
            '<div class="verdict is-none">'
            '<svg class="icon verdict-icon" viewBox="0 0 16 16" aria-hidden="true">'
            '<circle cx="8" cy="8" r="7.5" fill="currentColor"/>'
            f'<path d="M4.75 8h6.5" {_GLYPH}/></svg>'
            '<div class="verdict-text">'
            '<p class="verdict-label">Overall status</p>'
            '<p class="verdict-value">Not assessed</p>'
            '<p class="verdict-detail">No quality checks were run</p>'
            "</div></div>"
        )
    return (
        f'<div class="verdict is-{status.value}">'
        f"{status_icon(status, 'icon verdict-icon')}"
        '<div class="verdict-text">'
        '<p class="verdict-label">Overall status</p>'
        f'<p class="verdict-value">{VERDICT_LABELS[status]}</p>'
        f'<p class="verdict-detail">{esc(qa_summary(checks))}</p>'
        "</div></div>"
    )
