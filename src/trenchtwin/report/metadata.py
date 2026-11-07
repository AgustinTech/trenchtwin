"""Metadata footer: coordinate system, extents, point statistics, timings, versions."""

from __future__ import annotations

import math

import numpy as np

from trenchtwin.model import Analysis, FloatArray
from trenchtwin.report.formatting import (
    DOT_SEP,
    EN_DASH,
    MISSING,
    NBSP,
    crs_label,
    esc,
    format_duration,
    format_number,
    format_quantity,
    plural,
)
from trenchtwin.report.plan import PlanFrame

#: Calm statement of what the numbers are, and what they are not.
DISCLAIMER = (
    "Measurements are derived automatically from the point cloud. "
    "Validated on synthetic data only; not a certified survey."
)


def _vector(values: FloatArray) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr if arr.size == 3 else np.full(3, np.nan)


def _axis_names(analysis: Analysis) -> tuple[str, str, str]:
    """Easting/northing for a georeferenced cloud, plain X/Y otherwise."""
    crs = analysis.cloud.crs
    return ("E", "N", "Z") if crs and crs.strip() else ("X", "Y", "Z")


def _coordinates(values: FloatArray, names: tuple[str, str, str], decimals: int) -> str:
    return " ".join(
        f"{name}{NBSP}{format_number(float(v), decimals, grouping=False)}"
        for name, v in zip(names, _vector(values), strict=True)
    )


def _coordinate_range(lo: float, hi: float) -> str:
    low, high = (format_number(value, 2, grouping=False) for value in (lo, hi))
    if MISSING in (low, high):
        return high if low == MISSING else low
    return f"{low} {EN_DASH} {high}"


def _bounds(analysis: Analysis, names: tuple[str, str, str]) -> str:
    lo, hi = _vector(analysis.cloud.bounds_min), _vector(analysis.cloud.bounds_max)
    return "".join(
        f'<span class="line">{name}{NBSP}{esc(_coordinate_range(float(a), float(b)))}</span>'
        for name, a, b in zip(names, lo, hi, strict=True)
    )


def _density(analysis: Analysis) -> str:
    cloud = analysis.cloud
    parts = [format_quantity(cloud.density_pts_m2, "pts/m²", 0)]
    if math.isfinite(cloud.spacing_m):
        parts.append(f"median spacing {format_quantity(1000 * cloud.spacing_m, 'mm', 0)}")
    return DOT_SEP.join(part for part in parts if part != MISSING) or MISSING


def _timings(timings: dict[str, float]) -> str:
    if not timings:
        return MISSING
    ordered = sorted(timings.items(), key=lambda item: item[0] == "total")
    return DOT_SEP.join(f"{name} {format_duration(ms)}" for name, ms in ordered)


def _warnings(warnings: list[str]) -> str:
    if not warnings:
        return "None"
    items = "".join(f"<li>{esc(warning)}</li>" for warning in warnings)
    return f'<ul class="warnings">{items}</ul>'


def _axis(analysis: Analysis, names: tuple[str, str, str]) -> str:
    frame = PlanFrame.from_frame(analysis.frame)
    origin = _vector(analysis.frame.origin) + _vector(analysis.cloud.offset)
    bearing = format_quantity(frame.bearing_deg, "°", 1)
    return (
        f'<span class="line">Bearing {esc(bearing)} from grid north</span>'
        f'<span class="line">Station 0 at {esc(_coordinates(origin, names, 2))}</span>'
    )


def _item(term: str, description: str) -> str:
    return f"<div><dt>{esc(term)}</dt><dd>{description}</dd></div>"


def footer(analysis: Analysis, renderer_version: str) -> str:
    """Small-print metadata footer (the document's ``contentinfo`` landmark)."""
    cloud = analysis.cloud
    names = _axis_names(analysis)
    used = (
        f" ({format_quantity(100 * cloud.n_used / cloud.n_points, '%', 1)})"
        if cloud.n_points > 0
        else ""
    )
    software = (
        f"TrenchTwin {analysis.version}"
        if analysis.version == renderer_version
        else f"Analysis TrenchTwin {analysis.version}{DOT_SEP}report TrenchTwin {renderer_version}"
    )
    items = [
        _item("Coordinate system", esc(crs_label(cloud.crs))),
        _item("Local origin offset", esc(_coordinates(cloud.offset, names, 3))),
        _item("Scan bounds", _bounds(analysis, names)),
        _item("Trench axis", _axis(analysis, names)),
        _item(
            "Points",
            esc(f"{plural(cloud.n_points, 'input point')}{DOT_SEP}{cloud.n_used:,} used{used}"),
        ),
        _item("Density", esc(_density(analysis))),
        _item("Processing time", esc(_timings(analysis.timings_ms))),
        _item("Analysis warnings", _warnings(analysis.warnings)),
        _item("Software", esc(software)),
    ]
    return (
        '<footer class="colophon" aria-labelledby="metadata-heading">'
        '<h2 id="metadata-heading">Scan metadata</h2>'
        f'<dl class="metadata">{"".join(items)}</dl>'
        f'<p class="disclaimer">{esc(DISCLAIMER)}</p>'
        "</footer>"
    )
