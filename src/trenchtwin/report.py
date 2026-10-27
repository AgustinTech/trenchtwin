"""PDF as-built report for a :class:`~trenchtwin.models.TwinResult`.

The report is built with reportlab only (platypus for the layout, ``reportlab.graphics`` for the
drawings, no matplotlib). It contains

* a title block with the overall QA verdict,
* a measurements table,
* a QA table (rows coloured by severity, banner coloured by pass/fail),
* a pipe table,
* a plan view (top view) and a cross-section drawn from the fitted geometry.

Drawings are produced in a trench-aligned 2-D frame that is derived from the result itself, so the
trench may have any yaw in the XY plane of the input cloud.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from . import __version__
from .models import QAIssue, TwinResult

__all__ = ["build_pdf"]

# --------------------------------------------------------------------------------------------
# Palette and page geometry
# --------------------------------------------------------------------------------------------
_NAVY = colors.HexColor("#1f3a5f")
_INK = colors.HexColor("#222a35")
_MUTED = colors.HexColor("#5f6b7a")
_RULE = colors.HexColor("#c9d1db")
_ZEBRA = colors.HexColor("#f4f6f9")
_HEAD_BG = colors.HexColor("#e6ebf2")

_PASS_FG = colors.HexColor("#17703a")
_PASS_BG = colors.HexColor("#dff3e6")
_FAIL_FG = colors.HexColor("#b3261e")
_FAIL_BG = colors.HexColor("#fbe2df")
_SEVERITY_FG = {
    "error": colors.HexColor("#b3261e"),
    "warning": colors.HexColor("#9a5b00"),
    "info": colors.HexColor("#1f5f9e"),
}
_SEVERITY_BG = {
    "error": colors.HexColor("#fdecea"),
    "warning": colors.HexColor("#fff4de"),
    "info": colors.HexColor("#e8f1fb"),
}
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}

_GROUND = colors.HexColor("#ece5d6")
_GROUND_EDGE = colors.HexColor("#4b4130")
_TRENCH_FLOOR = colors.HexColor("#d4ccb9")
_PIPE_FILL = colors.HexColor("#a9c4e0")
_PIPE_EDGE = colors.HexColor("#1f4e79")
_DIM = colors.HexColor("#44505e")
_SECTION_MARK = colors.HexColor("#b3261e")

_PAGE_W, _PAGE_H = A4
_MARGIN_X = 18 * mm
_MARGIN_TOP = 16 * mm
_MARGIN_BOTTOM = 20 * mm
_CONTENT_W = _PAGE_W - 2 * _MARGIN_X

_FONT = "Helvetica"
_FONT_B = "Helvetica-Bold"
_FONT_I = "Helvetica-Oblique"


# --------------------------------------------------------------------------------------------
# Text helpers (the built-in PDF fonts only cover cp1252, so sanitise everything we print)
# --------------------------------------------------------------------------------------------
_TEXT_REPLACEMENTS = {
    "\u2212": "-",
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2265": ">=",
    "\u2264": "<=",
    "\u2192": "->",
    "\u2190": "<-",
    "\u2248": "~",
    "\u2260": "!=",
    "\u00a0": " ",
    "\u2009": " ",
    "\u202f": " ",
    "\u2032": "'",
    "\u2033": '"',
    "\u2205": "-",
    "\u00b5": "u",
}


def _safe(text: object) -> str:
    """Return ``text`` as a string that the Helvetica (cp1252) fonts can render."""
    s = str(text)
    for src, dst in _TEXT_REPLACEMENTS.items():
        s = s.replace(src, dst)
    s = "".join(ch if (ch >= " " or ch == "\n") else " " for ch in s)
    return s.encode("cp1252", "replace").decode("cp1252")


def _esc(text: object) -> str:
    """Sanitise and XML-escape text for use inside a platypus Paragraph."""
    return escape(_safe(text))


def _f(value: Any, default: float = 0.0) -> float:
    """Coerce to a finite float, falling back to ``default``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _num(value: Any, decimals: int = 2, unit: str = "", signed: bool = False) -> str:
    """Format a number with thousands separators; ``n/a`` for None / NaN / inf."""
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    text = f"{v:+,.{decimals}f}" if signed else f"{v:,.{decimals}f}"
    return f"{text} {unit}".strip()


def _compact(value: float | None) -> str:
    """Compact number for the QA value / limit columns (no trailing zeros)."""
    if value is None:
        return "-"
    v = _f(value, math.nan)
    if not math.isfinite(v):
        return "n/a"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    text = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


# --------------------------------------------------------------------------------------------
# Geometry in a trench-aligned 2-D frame
# --------------------------------------------------------------------------------------------
@dataclass
class _PipeGeom:
    """One pipe expressed in the trench frame (s along the axis, offset lateral, metres)."""

    index: int
    radius: float
    offset: float
    s0: float
    s1: float
    z_axis: float
    depth_axis: float
    cover: float
    length: float
    n_inliers: int
    rms_mm: float

    @property
    def diameter_mm(self) -> float:
        return 2000.0 * self.radius


@dataclass
class _Geometry:
    """Everything the drawings and the pipe table need, independent of the cloud's yaw."""

    yaw_deg: float
    s_lo: float
    s_hi: float
    s_mid: float
    width: float
    depth: float
    length: float
    ground_z: float
    floor_z: float
    pipes: list[_PipeGeom] = field(default_factory=list)

    @property
    def ext_lo(self) -> float:
        """Smallest axial coordinate that must be drawn (trench or pipes)."""
        return min([self.s_lo] + [p.s0 for p in self.pipes])

    @property
    def ext_hi(self) -> float:
        return max([self.s_hi] + [p.s1 for p in self.pipes])

    @property
    def half_lat(self) -> float:
        """Largest lateral distance from the axis that must be drawn."""
        return max([self.width / 2.0] + [abs(p.offset) + p.radius for p in self.pipes])


def _vec(value: Any, n: int = 3) -> np.ndarray:
    arr = np.asarray(value, dtype=float).reshape(-1)
    if arr.size < n or not np.isfinite(arr[:n]).all():
        return np.zeros(n)
    return arr[:n]


def _points(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return np.zeros((0, 3))
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.zeros(arr.shape[0])])
    arr = arr[:, :3]
    return arr[np.isfinite(arr).all(axis=1)]


def _build_geometry(result: TwinResult) -> _Geometry:
    """Derive the trench frame (axis, lateral) from the centre line / pipes and project pipes."""
    trench = result.trench
    centre = _points(trench.centre_line)
    origin = np.zeros(2)
    axis: np.ndarray | None = None

    if len(centre) >= 2:
        xy = centre[:, :2]
        mean = xy.mean(axis=0)
        _, sv, vt = np.linalg.svd(xy - mean, full_matrices=False)
        if sv[0] > 1e-9:
            axis, origin = vt[0], mean
    if axis is None:
        dirs: list[np.ndarray] = []
        for p in result.pipes:
            d = _vec(p.direction)[:2]
            norm = float(np.linalg.norm(d))
            if norm > 1e-6:
                d = d / norm
                if dirs and float(np.dot(d, dirs[0])) < 0:
                    d = -d
                dirs.append(d)
        if dirs:
            v = np.mean(dirs, axis=0)
            axis = v / max(float(np.linalg.norm(v)), 1e-12)
        if len(centre):
            origin = centre[:, :2].mean(axis=0)
        elif result.pipes:
            origin = np.mean(
                [(_vec(p.start)[:2] + _vec(p.end)[:2]) / 2.0 for p in result.pipes], axis=0
            )
    if axis is None:
        axis = np.array([1.0, 0.0])
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    if axis[0] < -1e-9 or (abs(axis[0]) <= 1e-9 and axis[1] < 0):
        axis = -axis  # canonical sign: yaw in (-90, 90]
    lateral = np.array([-axis[1], axis[0]])
    yaw_deg = math.degrees(math.atan2(axis[1], axis[0]))

    if len(centre):
        s_c = (centre[:, :2] - origin) @ axis
        s_mid = float(0.5 * (s_c.min() + s_c.max()))
        span = float(s_c.max() - s_c.min())
    else:
        s_mid, span = 0.0, 0.0

    # Pipes in the trench frame.
    raw: list[tuple[float, _PipeGeom]] = []
    for p in result.pipes:
        ap, d = _vec(p.axis_point), _vec(p.direction)
        st, en = _vec(p.start), _vec(p.end)
        s0, s1 = sorted([float((st[:2] - origin) @ axis), float((en[:2] - origin) @ axis)])
        denom = float(d[:2] @ axis)
        s_ap = float((ap[:2] - origin) @ axis)
        t = (s_mid - s_ap) / denom if abs(denom) > 1e-6 else 0.0
        pm = ap + t * d
        raw.append(
            (
                float((pm[:2] - origin) @ lateral),
                _PipeGeom(
                    index=0,
                    radius=max(_f(p.radius), 0.0),
                    offset=float((pm[:2] - origin) @ lateral),
                    s0=s0,
                    s1=s1,
                    z_axis=float(pm[2]),
                    depth_axis=0.0,
                    cover=0.0,
                    length=float(np.linalg.norm(en - st)),
                    n_inliers=int(p.n_inliers),
                    rms_mm=1000.0 * _f(p.rms_error),
                ),
            )
        )
    raw.sort(key=lambda item: item[0])

    ground_z = _f(trench.ground_z)
    floor_z = _f(trench.floor_z, ground_z - _f(trench.depth))
    depth = ground_z - floor_z
    if depth <= 1e-6:
        depth = _f(trench.depth)
    width = _f(trench.width)
    length = _f(trench.length)
    if length <= 0:
        length = span
    if length <= 0 and raw:
        length = max(g.s1 for _, g in raw) - min(g.s0 for _, g in raw)
        s_mid = 0.5 * (max(g.s1 for _, g in raw) + min(g.s0 for _, g in raw))
    if length <= 0:
        length = 1.0
    if width <= 0:
        width = max([0.5] + [2.0 * (abs(g.offset) + g.radius) for _, g in raw])
    if depth <= 0:
        depth = max([0.5] + [ground_z - (g.z_axis - g.radius) for _, g in raw])

    pipes: list[_PipeGeom] = []
    for i, (_, g) in enumerate(raw, start=1):
        g.index = i
        g.depth_axis = ground_z - g.z_axis
        g.cover = ground_z - (g.z_axis + g.radius)
        pipes.append(g)

    return _Geometry(
        yaw_deg=yaw_deg,
        s_lo=s_mid - length / 2.0,
        s_hi=s_mid + length / 2.0,
        s_mid=s_mid,
        width=width,
        depth=depth,
        length=length,
        ground_z=ground_z,
        floor_z=floor_z,
        pipes=pipes,
    )


# --------------------------------------------------------------------------------------------
# Small drawing helpers (reportlab.graphics)
# --------------------------------------------------------------------------------------------
def _text(
    d: Drawing,
    x: float,
    y: float,
    s: str,
    size: float = 7.0,
    anchor: str = "start",
    font: str = _FONT,
    fill: colors.Color = _INK,
) -> None:
    d.add(
        String(
            x, y, _safe(s), fontName=font, fontSize=size, textAnchor=anchor, fillColor=fill
        )
    )


def _line(
    d: Drawing,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    colour: colors.Color = _DIM,
    width: float = 0.6,
    dash: list[float] | None = None,
) -> None:
    d.add(
        Line(
            x1, y1, x2, y2, strokeColor=colour, strokeWidth=width, strokeDashArray=dash
        )
    )


def _arrow(d: Drawing, x: float, y: float, dx: float, dy: float, size: float = 4.0) -> None:
    """Filled arrow head with its tip at (x, y) pointing along (dx, dy)."""
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = x - ux * size, y - uy * size
    px, py = -uy * size * 0.35, ux * size * 0.35
    d.add(
        Polygon(
            [x, y, bx + px, by + py, bx - px, by - py],
            fillColor=_DIM,
            strokeColor=_DIM,
            strokeWidth=0.3,
        )
    )


def _dim_h(
    d: Drawing, x1: float, x2: float, y: float, label: str, label_below: bool = True
) -> None:
    """Horizontal dimension line from x1 to x2 at height y with a centred label."""
    _line(d, x1, y, x2, y)
    _arrow(d, x1, y, -1, 0)
    _arrow(d, x2, y, 1, 0)
    ty = y - 9.5 if label_below else y + 3.5
    _text(d, 0.5 * (x1 + x2), ty, label, 7.5, "middle", _FONT_B)


def _dim_v(d: Drawing, x: float, y1: float, y2: float, label: str, label_left: bool = True) -> None:
    """Vertical dimension line from y1 to y2 at x with a label beside its middle."""
    _line(d, x, y1, x, y2)
    _arrow(d, x, y1, 0, -1 if y1 < y2 else 1)
    _arrow(d, x, y2, 0, 1 if y1 < y2 else -1)
    ty = 0.5 * (y1 + y2) - 2.5
    if label_left:
        _text(d, x - 4, ty, label, 7.5, "end", _FONT_B)
    else:
        _text(d, x + 4, ty, label, 7.5, "start", _FONT_B)


def _nice_length(max_len: float) -> float:
    """Largest 'round' length (1/2/5 x 10^k) that does not exceed ``max_len``."""
    if max_len <= 0:
        return 1.0
    exp = math.floor(math.log10(max_len))
    for mult in (5.0, 2.0, 1.0):
        cand = mult * 10.0**exp
        if cand <= max_len:
            return cand
    return 10.0**exp


def _fmt_len(value: float) -> str:
    return f"{value:g} m" if value >= 1 else f"{value:.2g} m"


def _scale_bar(d: Drawing, x: float, y: float, px_per_m: float, max_px: float) -> None:
    length = _nice_length(max_px / px_per_m)
    w = length * px_per_m
    _line(d, x, y, x + w, y, _INK, 1.2)
    _line(d, x, y - 2.5, x, y + 2.5, _INK, 0.8)
    _line(d, x + w, y - 2.5, x + w, y + 2.5, _INK, 0.8)
    _text(d, x + w + 4, y - 2.5, _fmt_len(length), 7, "start", _FONT)


# --------------------------------------------------------------------------------------------
# Plan view (top view)
# --------------------------------------------------------------------------------------------
def _plan_drawing(g: _Geometry, width: float) -> tuple[Drawing, float]:
    """Top view of trench and pipes. Returns the drawing and the lateral exaggeration factor."""
    left, right, top, bottom = 58.0, 86.0, 30.0, 62.0
    pad = 10.0
    plot_w = width - left - right
    max_plot_h = 130.0

    s_range = max(g.ext_hi - g.ext_lo, 1e-6)
    lat_ext = max(2.0 * g.half_lat, 1e-6)
    ly_max = max_plot_h / lat_ext
    sx = min(plot_w / s_range, ly_max)
    # Long thin trenches would be unreadable at true scale: exaggerate the lateral direction.
    sy = min(max(sx, 48.0 / lat_ext), ly_max)
    exaggeration = sy / sx if sx > 0 else 1.0
    # Room for the pipe labels in the right margin (they are at least 10 pt apart).
    plot_h = max(lat_ext * sy, 10.0 * len(g.pipes) + 10.0)
    height = top + bottom + plot_h
    d = Drawing(width, height)

    x0 = left + (plot_w - sx * s_range) / 2.0
    ymid = bottom + plot_h / 2.0

    def px(s: float) -> float:
        return x0 + (s - g.ext_lo) * sx

    def py(lat: float) -> float:
        return ymid + lat * sy

    gx1, gx2 = px(g.ext_lo) - pad, px(g.ext_hi) + pad
    gy1, gy2 = py(-g.half_lat) - pad, py(g.half_lat) + pad
    d.add(
        Rect(gx1, gy1, gx2 - gx1, gy2 - gy1, fillColor=_GROUND, strokeColor=_RULE,
             strokeWidth=0.5)
    )

    # Trench opening.
    tx1, tx2 = px(g.s_lo), px(g.s_hi)
    ty1, ty2 = py(-g.width / 2.0), py(g.width / 2.0)
    d.add(
        Rect(tx1, ty1, tx2 - tx1, ty2 - ty1, fillColor=_TRENCH_FLOOR, strokeColor=_GROUND_EDGE,
             strokeWidth=1.2)
    )

    # Pipes as strips with a dashed axis.
    for p in g.pipes:
        x1, x2 = px(p.s0), px(p.s1)
        y1, y2 = py(p.offset - p.radius), py(p.offset + p.radius)
        d.add(
            Rect(x1, y1, max(x2 - x1, 0.5), max(y2 - y1, 0.8), fillColor=_PIPE_FILL,
                 strokeColor=_PIPE_EDGE, strokeWidth=0.7)
        )
        _line(d, x1, py(p.offset), x2, py(p.offset), _PIPE_EDGE, 0.4, [3, 2])

    # Pipe labels in the right margin, pushed apart so they never overlap.
    label_x = gx2 + 8
    targets = sorted(((py(p.offset), p) for p in g.pipes), key=lambda item: item[0])
    ys: list[float] = []
    for i, (y, _) in enumerate(targets):
        ys.append(y if i == 0 else max(y, ys[-1] + 10.0))
    # Shift the whole stack down if pushing apart moved the last label out of the plot.
    overshoot = (ys[-1] - (gy2 - 4)) if ys else 0.0
    if overshoot > 0:
        ys = [y - overshoot for y in ys]
    for (y_pipe, p), y_lab in zip(targets, ys):
        _line(d, px(p.s1), y_pipe, label_x - 2, y_lab + 2.5, _MUTED, 0.4)
        _text(d, label_x, y_lab, f"P{p.index}  \u00d8{p.diameter_mm:.0f} mm", 7, "start", _FONT_B,
              _PIPE_EDGE)

    # Section A-A marker at mid-length.
    sm = px(g.s_mid)
    _line(d, sm, gy1 - 4, sm, gy2 + 4, _SECTION_MARK, 0.8, [6, 2, 1, 2])
    _text(d, sm, gy2 + 7, "A", 8, "middle", _FONT_B, _SECTION_MARK)
    _text(d, sm, gy1 - 13, "A", 8, "middle", _FONT_B, _SECTION_MARK)

    # Dimensions: length below, width to the left, both with thin extension lines.
    ydim = gy1 - 26
    _line(d, tx1, ty1 - 2, tx1, ydim - 3, _MUTED, 0.4, [2, 2])
    _line(d, tx2, ty1 - 2, tx2, ydim - 3, _MUTED, 0.4, [2, 2])
    _dim_h(d, tx1, tx2, ydim, _num(g.length, 2, "m"))
    xdim = gx1 - 14
    _line(d, tx1 - 2, ty1, xdim - 3, ty1, _MUTED, 0.4, [2, 2])
    _line(d, tx1 - 2, ty2, xdim - 3, ty2, _MUTED, 0.4, [2, 2])
    _dim_v(d, xdim, ty1, ty2, _num(g.width, 2, "m"))

    _scale_bar(d, px(g.ext_lo), 8, sx, 0.3 * plot_w)
    return d, exaggeration


# --------------------------------------------------------------------------------------------
# Cross-section at mid-length
# --------------------------------------------------------------------------------------------
def _section_drawing(g: _Geometry, width: float) -> Drawing:
    """Cross-section perpendicular to the trench axis, with cover / depth / width dimensions."""
    top, bottom, left = 60.0, 26.0, 8.0
    legend_w, gap = 138.0, 26.0
    max_plot_h = 230.0

    side = max(0.6 * g.width, 0.5)
    x_half = g.half_lat + side
    deepest = max([g.depth] + [p.depth_axis + p.radius for p in g.pipes])
    y_range = deepest + max(0.3 * deepest, 0.25)
    plot_w = width - left - legend_w - gap
    sc = min(plot_w / (2.0 * x_half), max_plot_h / y_range)
    # Keep the soil block tall enough to hold the pipe key on its right.
    legend_h = 24.0 + 24.0 * min(len(g.pipes), 6)
    y_range = max(y_range, legend_h / sc)
    height = top + bottom + y_range * sc
    d = Drawing(width, height)

    block_w = 2.0 * x_half * sc + gap + legend_w
    gx = max((width - block_w) / 2.0, left)      # left edge of the ground block
    cx = gx + x_half * sc                          # lateral zero
    yg = height - top                              # ground surface
    yb = yg - y_range * sc                         # bottom of the drawn soil
    yf = yg - g.depth * sc                         # trench floor
    xl, xr = gx, gx + 2.0 * x_half * sc
    xwl, xwr = cx - g.width / 2.0 * sc, cx + g.width / 2.0 * sc

    # Soil block with the trench cut out.
    d.add(
        Polygon([xl, yb, xl, yg, xwl, yg, xwl, yf, xwr, yf, xwr, yg, xr, yg, xr, yb],
                fillColor=_GROUND, strokeColor=None)
    )
    d.add(Line(xl, yb, xr, yb, strokeColor=_RULE, strokeWidth=0.5))
    d.add(Line(xl, yb, xl, yg, strokeColor=_RULE, strokeWidth=0.5))
    d.add(Line(xr, yb, xr, yg, strokeColor=_RULE, strokeWidth=0.5))
    d.add(
        PolyLine([xl, yg, xwl, yg, xwl, yf, xwr, yf, xwr, yg, xr, yg],
                 strokeColor=_GROUND_EDGE, strokeWidth=1.3, strokeLineJoin=1)
    )
    _text(d, xl + 4, yg - 10, "Ground", 6.5, "start", _FONT_I, _MUTED)

    # Pipes.
    for p in g.pipes:
        pcx, pcy, pr = cx + p.offset * sc, yg - p.depth_axis * sc, max(p.radius * sc, 0.8)
        d.add(Circle(pcx, pcy, pr, fillColor=_PIPE_FILL, strokeColor=_PIPE_EDGE, strokeWidth=1.0))
        if pr >= 6.5:
            _text(d, pcx, pcy - 2.4, f"P{p.index}", min(7.0, pr * 0.95), "middle", _FONT_B,
                  _PIPE_EDGE)
        elif pcx + pr + 14 <= xwr:
            _text(d, pcx + pr + 2.5, max(pcy - 2.4, yf + 3), f"P{p.index}", 6.5, "start", _FONT_B,
                  _PIPE_EDGE)
        else:
            _text(d, pcx - pr - 2.5, max(pcy - 2.4, yf + 3), f"P{p.index}", 6.5, "end", _FONT_B,
                  _PIPE_EDGE)

    # Cover dimensions (crown to ground); labels stack in rows above the surface so that
    # neighbouring labels never overlap.
    row_last_x = [-1e9, -1e9, -1e9]
    for p in sorted(g.pipes, key=lambda q: q.offset):
        pcx, pcy, pr = cx + p.offset * sc, yg - p.depth_axis * sc, max(p.radius * sc, 0.8)
        y_crown = pcy + pr
        if y_crown >= yg - 2:
            continue
        free = [r for r in range(3) if pcx - row_last_x[r] >= 34.0]
        row = free[0] if free else max(range(3), key=lambda r: pcx - row_last_x[r])
        row_last_x[row] = pcx
        y_lab = yg + 9 + 11 * row
        _line(d, pcx, y_crown, pcx, yg, _DIM, 0.6)
        _arrow(d, pcx, y_crown, 0, -1, 3.2)
        _arrow(d, pcx, yg, 0, 1, 3.2)
        if row:
            _line(d, pcx, yg, pcx, y_lab - 1, _MUTED, 0.4, [1.5, 1.5])
        _text(d, pcx, y_lab, _num(p.cover, 2, "m"), 7, "middle", _FONT_B)

    # Width (top) and depth (right) dimensions.
    ywd = yg + 46
    _line(d, xwl, yg + 3, xwl, ywd + 3, _MUTED, 0.4, [2, 2])
    _line(d, xwr, yg + 3, xwr, ywd + 3, _MUTED, 0.4, [2, 2])
    _dim_h(d, xwl, xwr, ywd, _num(g.width, 2, "m"), label_below=False)
    xd = xwr + 14
    _line(d, xwr + 2, yg, xd + 3, yg, _MUTED, 0.4, [2, 2])
    _line(d, xwr + 2, yf, xd + 3, yf, _MUTED, 0.4, [2, 2])
    _dim_v(d, xd, yf, yg, _num(g.depth, 2, "m"), label_left=False)

    _scale_bar(d, xl, 9, sc, 0.45 * (xr - xl))

    # Legend / pipe key on the right.
    lx = xr + gap
    ly = yg - 2
    _text(d, lx, ly, "Pipes in section", 7.5, "start", _FONT_B, _NAVY)
    if not g.pipes:
        _text(d, lx, ly - 13, "No pipes detected", 7, "start", _FONT, _MUTED)
    max_rows = max(int((ly - yb) // 24), 1)
    for k, p in enumerate(g.pipes[:max_rows]):
        y = ly - 16 - 24 * k
        d.add(Circle(lx + 3.5, y + 2.2, 3.5, fillColor=_PIPE_FILL, strokeColor=_PIPE_EDGE,
                     strokeWidth=0.8))
        _text(d, lx + 12, y, f"P{p.index}  \u00d8{p.diameter_mm:.0f} mm", 7.5, "start", _FONT_B)
        detail = f"cover {_num(p.cover, 2, 'm')}   offset {_num(p.offset, 2, 'm', True)}"
        _text(d, lx + 12, y - 9.5, detail, 6.8, "start", _FONT, _MUTED)
    if len(g.pipes) > max_rows:
        _text(d, lx, ly - 16 - 24 * max_rows, f"+ {len(g.pipes) - max_rows} more", 7, "start",
              _FONT, _MUTED)
    return d


# --------------------------------------------------------------------------------------------
# Platypus content
# --------------------------------------------------------------------------------------------
def _styles() -> dict[str, ParagraphStyle]:
    def style(name: str, **kw: Any) -> ParagraphStyle:
        base = {"fontName": _FONT, "fontSize": 8.5, "leading": 11, "textColor": _INK}
        base.update(kw)
        return ParagraphStyle(name, **base)

    return {
        "title": style("title", fontName=_FONT_B, fontSize=20, leading=24, textColor=_NAVY),
        "subtitle": style("subtitle", fontSize=9, leading=12, textColor=_MUTED),
        "h2": style("h2", fontName=_FONT_B, fontSize=12, leading=15, textColor=_NAVY,
                    spaceBefore=12, spaceAfter=2),
        "body": style("body"),
        "small": style("small", fontSize=7.5, leading=10, textColor=_MUTED),
        "caption": style("caption", fontName=_FONT_I, fontSize=7.5, leading=10, textColor=_MUTED,
                         spaceBefore=3),
        "cell": style("cell", fontSize=8, leading=10),
        "cell_b": style("cell_b", fontName=_FONT_B, fontSize=8, leading=10),
        "cell_head": style("cell_head", fontName=_FONT_B, fontSize=7.5, leading=9, textColor=_NAVY),
        "cell_r": style("cell_r", fontSize=8, leading=10, alignment=2),
        "cell_head_r": style("cell_head_r", fontName=_FONT_B, fontSize=7.5, leading=9,
                             textColor=_NAVY, alignment=2),
        "banner": style("banner", fontName=_FONT_B, fontSize=13, leading=16, alignment=1),
        "banner_sub": style("banner_sub", fontSize=7.5, leading=10, alignment=1),
    }


def _section(title: str, st: dict[str, ParagraphStyle]) -> list[Any]:
    return [
        Paragraph(_esc(title), st["h2"]),
        HRFlowable(width="100%", thickness=0.8, color=_NAVY, spaceBefore=0, spaceAfter=5),
    ]


def _issue_counts(issues: list[QAIssue]) -> dict[str, int]:
    counts = {"error": 0, "warning": 0, "info": 0}
    for issue in issues:
        sev = str(issue.severity).lower()
        counts[sev] = counts.get(sev, 0) + 1
    return counts


def _meta_line(result: TwinResult) -> str:
    """Generation stamp plus up to a handful of scalar ``meta`` entries."""
    stamp = result.meta.get("generated_at") if isinstance(result.meta, dict) else None
    if not stamp:
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    parts = [f"Generated {stamp}", f"trenchtwin {__version__}"]
    if isinstance(result.meta, dict):
        shown = 0
        for key, value in result.meta.items():
            if key == "generated_at" or not isinstance(value, (str, int, float, bool)):
                continue
            text = str(value)
            if len(text) > 60:
                text = text[:57] + "..."
            parts.append(f"{str(key).replace('_', ' ')}: {text}")
            shown += 1
            if shown >= 6:
                break
    return "  |  ".join(parts)


def _title_block(result: TwinResult, st: dict[str, ParagraphStyle]) -> list[Any]:
    qa = result.qa
    counts = _issue_counts(qa.issues)
    if qa.passed:
        verdict, fg, bg = "QA PASSED", _PASS_FG, _PASS_BG
        if counts["warning"]:
            note = f"with {counts['warning']} warning{'s' if counts['warning'] != 1 else ''}"
        else:
            note = "no blocking issues"
    else:
        verdict, fg, bg = "QA FAILED", _FAIL_FG, _FAIL_BG
        note = f"{counts['error']} blocking issue{'s' if counts['error'] != 1 else ''}"
    banner = [
        Paragraph(f'<font color="{fg.hexval()}">{verdict}</font>', st["banner"]),
        Paragraph(_esc(note), ParagraphStyle("bn", parent=st["banner_sub"], textColor=fg)),
    ]
    head = Table(
        [[[Paragraph("TrenchTwin As-Built Report", st["title"]),
           Paragraph("Digital twin of an open trench: measurements, quality assurance and "
                     "as-built drawings", st["subtitle"])],
          banner]],
        colWidths=[_CONTENT_W - 44 * mm, 44 * mm],
    )
    head.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BACKGROUND", (1, 0), (1, 0), bg),
                ("BOX", (1, 0), (1, 0), 1.0, fg),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("TOPPADDING", (1, 0), (1, 0), 7),
                ("BOTTOMPADDING", (1, 0), (1, 0), 7),
            ]
        )
    )
    return [head, Spacer(1, 4), Paragraph(_esc(_meta_line(result)), st["small"])]


def _measurements_table(result: TwinResult, st: dict[str, ParagraphStyle]) -> Table:
    m = result.measurements
    diameters = ", ".join(f"{d:.0f}" for d in m.pipe_diameters_mm) if m.pipe_diameters_mm else "-"
    if m.pipe_diameters_mm:
        diameters += " mm"
    rows = [
        ("Trench length", _num(m.length_m, 2, "m"), "Mean width", _num(m.mean_width_m, 2, "m")),
        ("Max depth", _num(m.max_depth_m, 2, "m"), "Mean depth", _num(m.mean_depth_m, 2, "m")),
        ("Excavation volume", _num(m.volume_m3, 2, "m\u00b3"), "Points in cloud",
         _num(m.point_count, 0)),
        ("Pipes detected", _num(m.n_pipes, 0), "Pipe diameters", diameters),
    ]
    data = [
        [Paragraph(_esc(a), st["cell"]), Paragraph(_esc(b), st["cell_b"]),
         Paragraph(_esc(c), st["cell"]), Paragraph(_esc(e), st["cell_b"])]
        for a, b, c, e in rows
    ]
    w = _CONTENT_W
    table = Table(data, colWidths=[0.22 * w, 0.28 * w, 0.22 * w, 0.28 * w])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, _ZEBRA]),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, _RULE),
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, _NAVY),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def _qa_table(result: TwinResult, st: dict[str, ParagraphStyle]) -> list[Any]:
    qa = result.qa
    counts = _issue_counts(qa.issues)
    verdict_colour = _PASS_FG if qa.passed else _FAIL_FG
    verdict = "PASS" if qa.passed else "FAIL"
    summary = (
        f'Result: <font color="{verdict_colour.hexval()}"><b>{verdict}</b></font>  -  '
        f"{counts['error']} error(s), {counts['warning']} warning(s), {counts['info']} info"
    )
    flow: list[Any] = [Paragraph(summary, st["body"]), Spacer(1, 4)]

    issues = sorted(qa.issues, key=lambda i: _SEVERITY_ORDER.get(str(i.severity).lower(), 3))
    head = [
        Paragraph("Severity", st["cell_head"]),
        Paragraph("Code", st["cell_head"]),
        Paragraph("Message", st["cell_head"]),
        Paragraph("Value", st["cell_head_r"]),
        Paragraph("Limit", st["cell_head_r"]),
    ]
    w = _CONTENT_W
    col_w = [20 * mm, 32 * mm, w - (20 + 32 + 20 + 20) * mm, 20 * mm, 20 * mm]
    cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), _HEAD_BG),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, _NAVY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, _NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    data: list[list[Any]] = [head]
    if not issues:
        msg = Paragraph("No QA issues were raised. All checked rules are satisfied.", st["cell"])
        data.append([msg, "", "", "", ""])
        cmds += [
            ("SPAN", (0, 1), (-1, 1)),
            ("BACKGROUND", (0, 1), (-1, 1), _PASS_BG if qa.passed else _ZEBRA),
        ]
    for row, issue in enumerate(issues, start=1):
        sev = str(issue.severity).lower()
        fg = _SEVERITY_FG.get(sev, _INK)
        sev_style = ParagraphStyle(f"sev_{sev}", parent=st["cell_b"], textColor=fg)
        data.append(
            [
                Paragraph(_esc(sev.upper()), sev_style),
                Paragraph(_esc(issue.code), st["cell_b"]),
                Paragraph(_esc(issue.message), st["cell"]),
                Paragraph(_esc(_compact(issue.value)), st["cell_r"]),
                Paragraph(_esc(_compact(issue.limit)), st["cell_r"]),
            ]
        )
        cmds += [
            ("BACKGROUND", (0, row), (-1, row), _SEVERITY_BG.get(sev, colors.white)),
            ("LINEBELOW", (0, row), (-1, row), 0.4, _RULE),
            ("LINEBEFORE", (0, row), (0, row), 3, fg),
        ]
    table = Table(data, colWidths=col_w, repeatRows=1)
    table.setStyle(TableStyle(cmds))
    flow.append(table)
    return flow


def _pipe_table(g: _Geometry, st: dict[str, ParagraphStyle]) -> Any:
    if not g.pipes:
        return Paragraph("No pipes were detected in this trench.", st["body"])
    heads = ["Pipe", "Diameter\n(mm)", "Lateral offset\n(m)", "Axis depth\n(m)", "Cover\n(m)",
             "Length\n(m)", "Inliers", "RMS\n(mm)"]
    data: list[list[Any]] = [
        [Paragraph(_esc(h).replace("\n", "<br/>"), st["cell_head" if i == 0 else "cell_head_r"])
         for i, h in enumerate(heads)]
    ]
    for p in g.pipes:
        data.append(
            [
                Paragraph(f"P{p.index}", st["cell_b"]),
                Paragraph(_num(p.diameter_mm, 0), st["cell_r"]),
                Paragraph(_num(p.offset, 2, signed=True), st["cell_r"]),
                Paragraph(_num(p.depth_axis, 2), st["cell_r"]),
                Paragraph(_num(p.cover, 2), st["cell_r"]),
                Paragraph(_num(p.length, 2), st["cell_r"]),
                Paragraph(_num(p.n_inliers, 0), st["cell_r"]),
                Paragraph(_num(p.rms_mm, 1), st["cell_r"]),
            ]
        )
    w = _CONTENT_W
    table = Table(data, colWidths=[0.09 * w, 0.12 * w, 0.17 * w, 0.14 * w, 0.11 * w, 0.12 * w,
                                   0.12 * w, 0.13 * w], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), _HEAD_BG),
                ("LINEABOVE", (0, 0), (-1, 0), 0.8, _NAVY),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, _NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _ZEBRA]),
                ("LINEBELOW", (0, 1), (-1, -1), 0.4, _RULE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return table


def _story(result: TwinResult, g: _Geometry) -> list[Any]:
    st = _styles()
    story: list[Any] = []
    story += _title_block(result, st)
    story += _section("Measurements", st)
    story.append(_measurements_table(result, st))
    story += _section("Quality assurance", st)
    story += _qa_table(result, st)
    story += _section("Detected pipes", st)
    story.append(_pipe_table(g, st))

    plan, exaggeration = _plan_drawing(g, _CONTENT_W)
    note = (
        f"Top view in the trench-aligned frame (trench axis at {g.yaw_deg:.1f} deg from the "
        "cloud's +X axis). Pipes are drawn as strips with their axis dashed; the red line marks "
        "section A-A at mid-length."
    )
    if exaggeration > 1.05:
        note += f" Lateral direction exaggerated x{exaggeration:.1f} for legibility."
    story.append(
        KeepTogether(
            _section("Plan view", st) + [plan, Paragraph(_esc(note), st["caption"])]
        )
    )

    section = _section_drawing(g, _CONTENT_W)
    story.append(
        KeepTogether(
            _section("Cross-section A-A", st)
            + [
                section,
                Paragraph(
                    _esc(
                        "Section at mid-length, drawn to a single scale for both axes. "
                        "Cover is measured from the top of the pipe to the ground surface; "
                        "depth is measured from the ground surface to the trench floor."
                    ),
                    st["caption"],
                ),
            ]
        )
    )
    return story


class _NumberedCanvas(canvas.Canvas):
    """Canvas that draws a footer with 'Page x of y' once the page count is known."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total: int) -> None:
        self.saveState()
        self.setStrokeColor(_NAVY)
        self.setLineWidth(2.5)
        self.line(_MARGIN_X, _PAGE_H - 9 * mm, _PAGE_W - _MARGIN_X, _PAGE_H - 9 * mm)
        self.setStrokeColor(_RULE)
        self.setLineWidth(0.5)
        self.line(_MARGIN_X, 13 * mm, _PAGE_W - _MARGIN_X, 13 * mm)
        self.setFont(_FONT, 7.5)
        self.setFillColor(_MUTED)
        self.drawString(_MARGIN_X, 9 * mm, "TrenchTwin as-built report")
        self.drawRightString(_PAGE_W - _MARGIN_X, 9 * mm, f"Page {self._pageNumber} of {total}")
        self.restoreState()


def build_pdf(result: TwinResult, path: str | Path) -> None:
    """Write the PDF report for ``result`` to ``path``.

    The report has a title block with the QA verdict, a measurements table, a QA table (rows
    coloured by severity, banner coloured by pass/fail), a pipe table, and reportlab-graphics
    drawings of the plan view and of the mid-length cross-section. Missing parent directories
    are created. ``result.meta["generated_at"]`` (a string), if present, replaces the
    timestamp printed in the header so that the output can be made reproducible.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    geometry = _build_geometry(result)
    story = _story(result, geometry)

    doc = BaseDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=_MARGIN_X,
        rightMargin=_MARGIN_X,
        topMargin=_MARGIN_TOP,
        bottomMargin=_MARGIN_BOTTOM,
        title="TrenchTwin As-Built Report",
        author="TrenchTwin",
        subject="Trench digital twin: measurements and QA",
        creator=f"trenchtwin {__version__}",
    )
    frame = Frame(
        doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body",
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame])])
    doc.build(story, canvasmaker=_NumberedCanvas)
