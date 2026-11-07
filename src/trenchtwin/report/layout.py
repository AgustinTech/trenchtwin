"""Shared HTML building blocks: section blocks, chart figures, legends and empty states."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from trenchtwin.report.formatting import esc


@dataclass(frozen=True, slots=True)
class Canvas:
    """Drawing surface of one chart variant, in SVG user units.

    Charts are rendered twice: a ``wide`` variant for desktop and print and a
    ``compact`` one for phones. Both are designed to be displayed close to 1:1,
    so their text stays legible without a horizontal scroll.
    """

    name: str
    width: float
    #: Smallest horizontal distance between two station labels.
    label_spacing: float


WIDE = Canvas("wide", 760.0, 76.0)
COMPACT = Canvas("compact", 340.0, 64.0)
CANVASES: tuple[Canvas, ...] = (WIDE, COMPACT)

#: Font size of chart labels (user units); must match ``.tt-svg text`` in the CSS.
CHART_FONT_SIZE = 11.0


def section_block(slug: str, heading: str, lead: str | None, body: str) -> str:
    """A titled report section, exposed as a labelled region landmark."""
    lead_html = f'<p class="block-lead">{esc(lead)}</p>' if lead else ""
    return (
        f'<section class="block block-{slug}" id="{slug}" aria-labelledby="{slug}-heading">'
        f'<div class="block-head"><h2 id="{slug}-heading">{esc(heading)}</h2>{lead_html}</div>'
        f"{body}</section>"
    )


def chart_figure(variants: dict[str, str], caption: str, *, cls: str) -> str:
    """A card with the wide and compact renderings of a chart and a shared caption."""
    bodies = "".join(
        f'<div class="chart-variant chart-{name}">{svg}</div>' for name, svg in variants.items()
    )
    return f'<figure class="card chart {cls}">{bodies}<figcaption>{caption}</figcaption></figure>'


#: Legend glyphs (16 × 10 units) drawn with the same classes as the chart marks.
LEGEND_KEYS: dict[str, str] = {
    "outline": '<rect class="outline" x="1" y="1" width="14" height="8" rx="1.5"/>',
    "centerline": '<path class="centerline" d="M0 5H16"/>',
    "section": '<path class="section-mark" d="M8 0V10"/>',
    "utility": '<circle class="utility" cx="8" cy="5" r="4"/>',
    "ground": '<path class="ground" d="M1 5H15"/>',
    "floor": '<path class="floor" d="M1 5H15"/>',
    "wall": '<path class="wall" d="M1 5H15"/>',
    "excavation": '<rect class="excavation" width="16" height="10" rx="2"/>',
    "gap": '<rect class="gap" width="16" height="10" rx="2"/>',
    "points": '<path class="points" d="M3 5h0M8 5h0M13 5h0"/>',
}


def legend(items: Iterable[tuple[str, str]]) -> str:
    """Legend entries as ``(key name, label)`` pairs; key names index :data:`LEGEND_KEYS`."""
    entries = "".join(
        f'<li><svg class="tt-svg key" viewBox="0 0 16 10" aria-hidden="true">{LEGEND_KEYS[key]}'
        f"</svg>{esc(label)}</li>"
        for key, label in items
    )
    return f'<ul class="legend">{entries}</ul>' if entries else ""


def note(content: str) -> str:
    """Secondary caption text (plain text, escaped here)."""
    return f'<p class="note">{esc(content)}</p>' if content else ""


def empty_state(message: str) -> str:
    """Card shown in place of a chart or table without data."""
    return f'<div class="card empty"><p>{esc(message)}</p></div>'
