"""Measured-vs-truth table for synthetic scenes (printed by ``trenchtwin demo``).

The truth is the dictionary returned by :func:`trenchtwin.synthetic.generate_trench`; its
points (pipe axes) are in the same local coordinates as the generated cloud, and therefore
as the analysis. Nothing here feeds back into the analysis: it only scores it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from trenchtwin.model import Analysis, Utility

__all__ = [
    "PIPE_MATCH_GATE_M",
    "TRUTH_NOTES",
    "TruthRow",
    "axis_max_depth",
    "compare_to_truth",
    "format_truth_table",
    "gross_volume",
]

#: A detected pipe further than this from a true pipe axis is not a match for it.
PIPE_MATCH_GATE_M = 0.25

#: Footnotes printed under the table.
TRUTH_NOTES = (
    "Volume is gross on both sides: excavated volume below ground, pipes not subtracted.",
    "Axis offset: distance from the detected pipe axis point to the true axis line.",
    "Depths are on the trench axis (ground on the axis minus floor), as the analysis measures;",
    "the deepest-corner row adds the cross-trench ground rise, which the axis cannot see.",
)


@dataclass(frozen=True)
class TruthRow:
    """One line of the table; all cells already formatted."""

    metric: str
    measured: str
    truth: str
    error: str
    error_pct: str = ""


def _signed(value: float, decimals: int) -> str:
    """``+0.012`` / ``-0.012``; a value that rounds to zero is unsigned (no ``-0.000``)."""
    if round(value, decimals) == 0:
        return f"{0.0:.{decimals}f}"
    return f"{value:+.{decimals}f}"


def _row(label: str, measured: float, expected: float, decimals: int = 3) -> TruthRow:
    err = measured - expected
    pct = f"{_signed(err / expected * 100.0, 1)} %" if abs(expected) > 1e-12 else ""
    return TruthRow(
        label, f"{measured:.{decimals}f}", f"{expected:.{decimals}f}", _signed(err, decimals), pct
    )


def _line_distance(point: np.ndarray, line_point: np.ndarray, direction: np.ndarray) -> float:
    """Distance from ``point`` to the infinite line through ``line_point`` along ``direction``."""
    rel = np.asarray(point, float) - np.asarray(line_point, float)
    d = np.asarray(direction, float)
    n = float(np.linalg.norm(d))
    if n < 1e-12:
        return float(np.linalg.norm(rel))
    d = d / n
    return float(np.linalg.norm(rel - (rel @ d) * d))


def _match(
    utilities: Sequence[Utility], truth_pipes: Sequence[Mapping[str, Any]]
) -> list[tuple[int, int, float]]:
    """Optimal one-to-one matches ``(detected, true, axis distance)`` within the gate."""
    if not utilities or not truth_pipes:
        return []
    from scipy.optimize import linear_sum_assignment

    cost = np.array(
        [
            [_line_distance(u.axis_point, t["axis_point"], t["direction"]) for t in truth_pipes]
            for u in utilities
        ]
    )
    rows, cols = linear_sum_assignment(cost)
    return [
        (int(r), int(c), float(cost[r, c]))
        for r, c in zip(rows, cols, strict=True)
        if cost[r, c] <= PIPE_MATCH_GATE_M
    ]


def axis_max_depth(truth: Mapping[str, Any]) -> float:
    """Truth of the deepest point *on the trench axis*, which is what the analysis reports.

    The analysis measures depth along the axis (ground on the axis minus the floor), so its
    maximum is ``depth + |gu| * length / 2`` with ``gu`` the ground gradient along the axis.
    ``truth["max_depth_m"]`` is the deepest *corner* instead: it adds the cross-trench rise
    ``|gv| * width / 2``, which no axis measurement can see. ``gu`` comes from the true
    ground normal and axis; a truth without them is a level scene.
    """
    depth = float(truth["depth"])
    normal, axis = truth.get("ground_normal"), truth.get("axis")
    if normal is None or axis is None:
        return depth
    n = np.asarray(normal, dtype=np.float64)
    a = np.asarray(axis, dtype=np.float64)
    if n.shape != (3,) or a.shape != (3,) or abs(float(n[2])) < 1e-12:
        return depth
    gu = -float(n @ a) / float(n[2])  # normal ~ (-gu, -gv, 1) in the trench frame
    return depth + abs(gu) * float(truth["length"]) / 2.0


def gross_volume(truth: Mapping[str, Any]) -> float:
    """Truth volume below ground with the pipes *not* subtracted, like the measured one.

    ``truth["volume_m3"]`` is net of the pipes; the analysis integrates ground-to-floor depth.
    """
    pipes = truth.get("pipes", [])
    pipe_volume = sum(math.pi * float(p["radius"]) ** 2 for p in pipes) * float(truth["length"])
    return float(truth["volume_m3"]) + pipe_volume


def compare_to_truth(analysis: Analysis, truth: Mapping[str, Any]) -> list[TruthRow]:
    """Rows comparing the measured geometry and pipes with the scene's exact truth."""
    g = analysis.geometry
    rows = [
        _row("Length (m)", g.length, truth["length"]),
        _row("Top width (m)", g.width_top, truth["width"]),
        _row("Bottom width (m)", g.width_bottom, truth["width"]),
        _row("Mean depth (m)", g.depth_mean, truth["depth"]),
        _row("Max depth on axis (m)", g.depth_max, axis_max_depth(truth)),
    ]
    if "max_depth_m" in truth:
        # The reports' max depth against the deepest corner of the scene: on tilted ground
        # the axis maximum under-reports it by the cross-trench rise (a known limit).
        rows.append(_row("Max depth vs deepest corner (m)", g.depth_max, truth["max_depth_m"]))
    rows.append(_row("Volume, gross (m³)", g.volume, gross_volume(truth), 2))
    truth_pipes = list(truth.get("pipes", []))
    n_det, n_true = len(analysis.utilities), len(truth_pipes)
    rows.append(TruthRow("Pipes detected", str(n_det), str(n_true), f"{n_det - n_true:+d}"))
    matches = sorted(_match(analysis.utilities, truth_pipes), key=lambda m: m[1])
    for d, t, dist in matches:
        u, tp = analysis.utilities[d], truth_pipes[t]
        rows.append(_row(f"{u.id} diameter (mm)", u.diameter_mm, 2000.0 * tp["radius"], 1))
        rows.append(TruthRow(f"{u.id} axis offset (mm)", f"{1000 * dist:.1f}", "0.0", ""))
    matched_det = {d for d, _, _ in matches}
    matched_true = {t for _, t, _ in matches}
    for d, u in enumerate(analysis.utilities):
        if d not in matched_det:
            rows.append(TruthRow(f"{u.id} (no true pipe)", f"Ø{u.diameter_mm:.0f} mm", "-", ""))
    for t, tp in enumerate(truth_pipes):
        if t not in matched_true:
            rows.append(TruthRow("Missed pipe", "-", f"Ø{2000 * tp['radius']:.0f} mm", ""))
    return rows


def format_truth_table(rows: Sequence[TruthRow]) -> str:
    """Plain-text table with right-aligned numbers and the footnotes."""
    head = TruthRow("Metric", "Measured", "Truth", "Error", "Error %")
    cells = [(r.metric, r.measured, r.truth, r.error, r.error_pct) for r in (head, *rows)]
    widths = [max(len(c[i]) for c in cells) for i in range(5)]

    def line(c: tuple[str, ...]) -> str:
        first = c[0].ljust(widths[0])
        rest = "  ".join(v.rjust(w) for v, w in zip(c[1:], widths[1:], strict=True))
        return f"  {first}  {rest}".rstrip()

    rule = "  " + "-" * (sum(widths) + 2 * (len(widths) - 1))
    out = [line(cells[0]), rule, *(line(c) for c in cells[1:])]
    out += [f"  {n}" for n in TRUTH_NOTES]
    return "\n".join(out)
