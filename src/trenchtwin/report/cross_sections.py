"""Cross-sections as small multiples, all drawn at one common scale.

Each panel shows the scan points of the slice as tiny dots and the fitted
section: ground either side, both walls and the floor. Every panel uses the same
scale and window size (no vertical exaggeration); the window is anchored at the
panel's own trench centre and ground level, the way cross-section sheets give
each section its own datum. Shapes therefore compare directly even where the
terrain rises or falls along a long trench.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from trenchtwin.model import Analysis, CrossSection, FloatArray
from trenchtwin.report.derive import centerline_offset_at, finite_rows
from trenchtwin.report.formatting import (
    DOT_SEP,
    MISSING,
    esc,
    format_length,
    format_station,
    plural,
)
from trenchtwin.report.layout import empty_state, legend, section_block
from trenchtwin.report.svg import dots_path, el, nice_step, num, polygon_points, svg_root

#: Most panels shown; longer series are evenly sub-sampled.
MAX_PANELS = 12
#: Most scan points drawn per panel (evenly sub-sampled beyond that).
_MAX_POINTS = 1500
_PANEL_WIDTH = 220.0
_PAD = 10.0
#: Bounds of the drawing's height / width ratio, so panels tile into a calm grid.
_MIN_ASPECT, _MAX_ASPECT = 0.45, 0.8


def pick_sections(sections: list[CrossSection], limit: int = MAX_PANELS) -> list[CrossSection]:
    """Sections with a finite station, sorted, evenly sub-sampled to at most ``limit``."""
    usable = sorted((s for s in sections if math.isfinite(s.station)), key=lambda s: s.station)
    if len(usable) <= limit:
        return usable
    picks = np.unique(np.round(np.linspace(0, len(usable) - 1, limit)).astype(int))
    return [usable[i] for i in picks]


@dataclass(frozen=True, slots=True)
class _Extent:
    """Window size shared by all panels, in metres around each panel's anchor."""

    half_width: float
    above: float
    below: float

    @property
    def scale(self) -> float:
        """User units per metre (identical for every panel)."""
        return (_PANEL_WIDTH - 2 * _PAD) / (2 * self.half_width)

    @property
    def height(self) -> float:
        return (self.above + self.below) * self.scale + 2 * _PAD

    @property
    def grid_step(self) -> float:
        return nice_step(max(2 * self.half_width, self.above + self.below) / 6)


@dataclass(frozen=True, slots=True)
class _Window:
    """One panel: the shared extent anchored at the section's centre and ground level."""

    extent: _Extent
    #: Across-axis offset of the trench centre, m.
    center: float
    #: Reference (ground) elevation, local z.
    level: float

    def contains(self, points: FloatArray) -> NDArray[np.bool_]:
        """Mask of the (offset, z) points that fall inside this panel."""
        e = self.extent
        return (
            (np.abs(points[:, 0] - self.center) <= e.half_width)
            & (points[:, 1] <= self.level + e.above)
            & (points[:, 1] >= self.level - e.below)
        )

    def screen(self, points: FloatArray) -> FloatArray:
        e = self.extent
        return np.column_stack(
            [
                _PAD + (points[:, 0] - self.center + e.half_width) * e.scale,
                _PAD + (self.level + e.above - points[:, 1]) * e.scale,
            ]
        )

    def point(self, offset: float, z: float) -> tuple[float, float]:
        e = self.extent
        return (
            _PAD + (offset - self.center + e.half_width) * e.scale,
            _PAD + (self.level + e.above - z) * e.scale,
        )


def _level(section: CrossSection) -> float:
    """Reference elevation of a section: its ground, else its best estimate."""
    if math.isfinite(section.ground_z):
        return section.ground_z
    if math.isfinite(section.floor_z) and math.isfinite(section.depth):
        return section.floor_z + section.depth
    points = finite_rows(section.points, 2)
    if len(points):
        return float(np.percentile(points[:, 1], 98))
    return section.floor_z if math.isfinite(section.floor_z) else 0.0


def _relative_size(section: CrossSection, center: float, level: float) -> tuple[float, float]:
    """Half width and depth of a section relative to its anchor (NaN when unknown)."""
    widths = [w for w in (section.top_width, section.bottom_width) if math.isfinite(w) and w > 0]
    points = finite_rows(section.points, 2)
    half = max(widths) / 2 if widths else math.nan
    if not widths and len(points):
        half = float(np.percentile(np.abs(points[:, 0] - center), 95))
    depth = level - section.floor_z if math.isfinite(section.floor_z) else math.nan
    if not math.isfinite(depth) and len(points):
        depth = level - float(np.percentile(points[:, 1], 2))
    return half, depth


def _extent(sizes: list[tuple[float, float]]) -> _Extent:
    """Common window: widest section plus margin, deepest section plus padding."""
    halves = [h for h, _ in sizes if math.isfinite(h) and h > 0]
    depths = [d for _, d in sizes if math.isfinite(d) and d > 0]
    widest = 2 * max(halves) if halves else 1.0
    deepest = max(depths) if depths else 1.0
    half_width = widest / 2 + max(0.5, 0.4 * widest)
    pad = max(0.15, 0.08 * deepest)
    above, below = pad, deepest + pad
    # Keep every panel within a calm aspect ratio by showing more ground or air.
    half_width = max(half_width, (above + below) / _MAX_ASPECT / 2)
    missing = 2 * half_width * _MIN_ASPECT - (above + below)
    if missing > 0:
        above, below = above + missing / 2, below + missing / 2
    return _Extent(half_width=half_width, above=above, below=below)


def _multiples(lo: float, hi: float, step: float) -> FloatArray:
    """Multiples of ``step`` inside ``[lo, hi]``."""
    first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return np.arange(first, last + 1, dtype=np.float64) * step


def _grid(extent: _Extent) -> str:
    """Square grid anchored at the trench centre and the ground level (same in every panel)."""
    step, scale = extent.grid_step, extent.scale
    offsets = _multiples(-extent.half_width, extent.half_width, step)
    heights = _multiples(-extent.below, extent.above, step)
    xs = _PAD + (offsets + extent.half_width) * scale
    ys = _PAD + (extent.above - heights) * scale
    d = "".join(f"M{num(x)},{num(_PAD)}V{num(extent.height - _PAD)}" for x in xs)
    d += "".join(f"M{num(_PAD)},{num(y)}H{num(_PANEL_WIDTH - _PAD)}" for y in ys)
    return el("path", d=d, class_="grid")


def _fitted(section: CrossSection, window: _Window) -> str:
    """Excavation fill and fitted ground, wall and floor lines (whatever is known)."""
    g, f, top, bottom = section.ground_z, section.floor_z, section.top_width, section.bottom_width
    c, e = window.center, window.extent
    has_top = math.isfinite(g) and math.isfinite(top) and top > 0
    has_floor = math.isfinite(f) and math.isfinite(bottom) and bottom > 0
    tl, tr = window.point(c - top / 2, g), window.point(c + top / 2, g)
    bl, br = window.point(c - bottom / 2, f), window.point(c + bottom / 2, f)
    parts = []
    if has_top and has_floor:
        parts.append(el("polygon", points=polygon_points([tl, bl, br, tr]), class_="excavation"))
    if math.isfinite(g):
        left, right = window.point(c - e.half_width, g), window.point(c + e.half_width, g)
        ground = f"M{num(left[0])},{num(left[1])}"
        ground += f"H{num(tl[0])}M{num(tr[0])},{num(tr[1])}" if has_top else ""
        parts.append(el("path", d=f"{ground}H{num(right[0])}", class_="ground"))
    if has_top and has_floor:
        walls = f"M{num(tl[0])},{num(tl[1])}L{num(bl[0])},{num(bl[1])}"
        walls += f"M{num(br[0])},{num(br[1])}L{num(tr[0])},{num(tr[1])}"
        parts.append(el("path", d=walls, class_="wall"))
    if has_floor:
        parts.append(el("path", d=f"M{num(bl[0])},{num(bl[1])}H{num(br[0])}", class_="floor"))
    return "".join(parts)


def _points(section: CrossSection, window: _Window) -> tuple[str, int]:
    """Dots for the slice points inside the window, and how many points the slice has."""
    points = finite_rows(section.points, 2)
    count = len(points)
    points = points[window.contains(points)]
    if len(points) > _MAX_POINTS:
        points = points[np.linspace(0, len(points) - 1, _MAX_POINTS).astype(int)]
    if not len(points):
        return "", count
    return el("path", d=dots_path(window.screen(points)), class_="points"), count


def _station_decimals(sections: list[CrossSection]) -> int:
    stations = np.array([s.station for s in sections], dtype=np.float64)
    return 0 if np.all(np.abs(stations - np.round(stations)) < 5e-3) else 2


def _panel(section: CrossSection, window: _Window, grid: str, uid: str, decimals: int) -> str:
    station = format_station(section.station, decimals)
    dots, count = _points(section, window)
    depth, top, bottom = (
        format_length(section.depth),
        format_length(section.top_width),
        format_length(section.bottom_width),
    )
    description = (
        f"Depth {depth}, top width {top}, bottom width {bottom}; "
        f"{plural(count, 'scan point')} in the slice."
    )
    svg = svg_root(
        uid,
        _PANEL_WIDTH,
        window.extent.height,
        f"Cross-section at station {station}",
        description,
        grid + _fitted(section, window) + dots,
        cls="section",
    )
    widths = esc(DOT_SEP).join(
        f"<span>{esc(label)} {esc(value)}</span>"
        for label, value in (("Top", top), ("Bottom", bottom))
        if value != MISSING
    )
    return (
        f'<figure class="panel">{svg}<figcaption>'
        f'<span class="panel-head"><span class="panel-station">{esc(station)}</span>'
        f'<span class="panel-depth">Depth {esc(depth)}</span></span>'
        f'<span class="panel-widths">{widths or "Width unknown"}</span>'
        "</figcaption></figure>"
    )


def _grid_label(step: float) -> str:
    return f"{step * 100:g} cm" if step < 1 else f"{step:g} m"


def cross_sections_section(analysis: Analysis) -> str:
    """Small multiples of up to :data:`MAX_PANELS` evenly spaced cross-sections."""
    lead = "Slices across the trench, all drawn at the same scale without exaggeration."
    total = sum(math.isfinite(section.station) for section in analysis.geometry.sections)
    shown = pick_sections(analysis.geometry.sections)
    if not shown:
        body = empty_state("No cross-sections available.")
        return section_block("sections", "Cross-sections", lead, body)
    centers = centerline_offset_at(analysis, [s.station for s in shown])
    levels = [_level(section) for section in shown]
    extent = _extent(
        [
            _relative_size(section, float(center), level)
            for section, center, level in zip(shown, centers, levels, strict=True)
        ]
    )
    grid = _grid(extent)
    decimals = _station_decimals(shown)
    panels = "".join(
        _panel(section, _Window(extent, float(center), level), grid, f"section-{i}", decimals)
        for i, (section, center, level) in enumerate(zip(shown, centers, levels, strict=True))
    )
    selection = (
        plural(total, "section")
        if len(shown) == total
        else f"{len(shown)} of {total:,} sections, evenly spaced"
    )
    keys = [("points", "Scan points"), ("ground", "Ground"), ("wall", "Wall"), ("floor", "Floor")]
    caption = legend(keys) + (
        f'<p class="note">{esc(selection)}. Each section is drawn around its own centre and '
        f"ground level; grid {esc(_grid_label(extent.grid_step))}.</p>"
    )
    body = (
        f'<div class="card sections"><div class="panels">{panels}</div>'
        f'<div class="sections-caption">{caption}</div></div>'
    )
    return section_block("sections", "Cross-sections", lead, body)
