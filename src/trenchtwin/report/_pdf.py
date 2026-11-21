"""Print-grade PDF as-built report (A4, reportlab only).

Contents: title block with the QA verdict, key figures, a plan and a
cross-section drawn at standard engineering scales, the longitudinal profile,
measurement / utility / QA tables, the coordinate reference, the control-point
georeferencing (transform, residual per point, leave-one-out checks) when the scan
went through one, warnings and the method notes. Drawings come from
:func:`trenchtwin.asbuilt.build_view`, the same geometry the DXF uses, so the two
deliverables agree.

The built-in PDF fonts (Helvetica) keep the file small and need no font files
at runtime; text is mapped to their WinAnsi character set by :func:`_safe`
(Western European; other letters become their base letter, "Ł" -> "L", "ź" -> "z";
anything else "?", with a note, while the document properties keep the full title).
"""

from __future__ import annotations

import datetime as _dt
import io
import math
import re
import unicodedata
from collections.abc import Callable, Sequence
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from reportlab.graphics.shapes import (
    Circle,
    Drawing,
    Ellipse,
    Group,
    Line,
    Polygon,
    PolyLine,
    Rect,
    String,
)
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Flowable,
    Frame,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from trenchtwin.asbuilt import (
    Box,
    Clearance,
    Disc,
    PipeView,
    TrenchView,
    build_view,
    cover_value_box,
    format_station,
    inside_convex,
    place_pipe_label,
    station_marks,
)
from trenchtwin.georef import Georeference, GeorefFit
from trenchtwin.model import Analysis, QACheck, Status

__all__ = ["STANDARD_SCALES", "render_pdf"]

# ---------------------------------------------------------------------------
# Palette (Apple HIG inks, tuned for print) and page geometry
# ---------------------------------------------------------------------------
_INK = colors.HexColor("#1D1D1F")
_INK2 = colors.HexColor("#6E6E73")
_INK3 = colors.HexColor("#8E8E93")
_RULE = colors.HexColor("#D2D2D7")
_FILL = colors.HexColor("#F5F5F7")
_ACCENT = colors.HexColor("#007AFF")
_SOIL = colors.HexColor("#EFE7DA")
_SOIL_EDGE = colors.HexColor("#7A6A4F")
_PIPE_FILL = colors.HexColor("#FFD9A6")
_PIPE_EDGE = colors.HexColor("#B25E00")
_POINTS = colors.HexColor("#5E5E63")
_CUT = colors.HexColor("#E0352B")
_AXIS = colors.HexColor("#E0352B")

_STATUS_FILL = {
    Status.PASS: colors.HexColor("#E3F7E8"),
    Status.WARN: colors.HexColor("#FFF1DB"),
    Status.FAIL: colors.HexColor("#FDE4E2"),
}
_STATUS_INK = {
    Status.PASS: colors.HexColor("#0E6B2B"),
    Status.WARN: colors.HexColor("#8A4B00"),
    Status.FAIL: colors.HexColor("#B3261E"),
}
_STATUS_ORDER = {Status.FAIL: 0, Status.WARN: 1, Status.PASS: 2}

_PAGE_W, _PAGE_H = A4
_MX = 16 * mm
_MT = 18 * mm
_MB = 18 * mm
_W = _PAGE_W - 2 * _MX

_F = "Helvetica"
_FB = "Helvetica-Bold"
_FI = "Helvetica-Oblique"

_PT_PER_MM = 72.0 / 25.4
#: Engineering drawing scales tried from the largest drawing down (1:n).
STANDARD_SCALES = (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000)

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
_REPLACE = {
    "≥": ">=",
    "≤": "<=",
    "−": "-",
    "‐": "-",
    "‑": "-",
    "→": "->",
    "≈": "~",
    "≠": "!=",
    " ": " ",
    " ": " ",  # narrow no-break space -> no-break space (in WinAnsi)
    "′": "'",
    "″": '"',
    "⌀": "Ø",
    "∅": "Ø",
}


#: Letters that do not decompose into a WinAnsi letter and accents (see :func:`_fold`).
_FOLD = {
    "Ł": "L", "ł": "l", "Đ": "D", "đ": "d", "Ħ": "H", "ħ": "h", "ı": "i", "Ŀ": "L",
    "ŀ": "l", "Ŧ": "T", "ŧ": "t", "Ŋ": "N", "ŋ": "n", "ĸ": "k", "ſ": "s",
}  # fmt: skip


def _in_winansi(ch: str) -> bool:
    try:
        ch.encode("cp1252")
    except UnicodeEncodeError:
        return False
    return True


def _fold(ch: str) -> str:
    """The closest WinAnsi text for a character outside it: "ź" -> "z", "Ł" -> "L",
    "ﬁ" -> "fi"; "?" when there is none (a CJK character, say)."""
    if ch in _FOLD:
        return _FOLD[ch]
    base = "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))
    return base if base and all(_in_winansi(c) for c in base) else "?"


def _safe(text: object) -> str:
    """Map text onto the WinAnsi (cp1252) set of the built-in fonts; drop control chars.

    Characters outside it become their closest letters (:func:`_fold`), or "?".
    """
    s = str(text)
    for src, dst in _REPLACE.items():
        s = s.replace(src, dst)
    s = "".join(ch if ch >= " " or ch == "\n" else " " for ch in s)
    return "".join(ch if _in_winansi(ch) else _fold(ch) for ch in s)


def _unshowable(text: str) -> bool:
    """Whether :func:`_safe` has to replace a character of ``text`` by "?"."""
    s = str(text)
    for src, dst in _REPLACE.items():
        s = s.replace(src, dst)
    return any(not _in_winansi(ch) and _fold(ch) == "?" for ch in s if ch >= " ")


def _esc(text: object) -> str:
    return escape(_safe(text))


def _num(value: float | None, decimals: int = 2, unit: str = "", signed: bool = False) -> str:
    """Fixed-point number with thousands separators; ``signed`` adds +/- (never to zero).

    Value and unit are joined by a no-break space so they never wrap apart.
    """
    if value is None or not math.isfinite(float(value)):
        return "–"
    v = float(value)
    if round(v, decimals) == 0:
        v, signed = 0.0, False  # no "-0.00" and no "+0.00"
    text = f"{v:+,.{decimals}f}" if signed else f"{v:,.{decimals}f}"
    return f"{text} {unit}" if unit else text


def _qa_in_mm(value: float | None, unit: str) -> bool:
    """Whether a QA value in metres is shown in millimetres (0.4 mm, not "0.000 m")."""
    return (
        unit == "m" and value is not None and math.isfinite(float(value)) and 0 < abs(value) < 0.01
    )


def _qa_value(value: float | None, unit: str) -> str:
    """A QA check value in its unit, with a precision suited to the unit and magnitude."""
    if value is None or not math.isfinite(float(value)):
        return "–"
    v = float(value)
    if unit == "fraction":
        return _num(100.0 * v, 0, "%")
    a = abs(v)
    if _qa_in_mm(v, unit):
        return _num(1000.0 * v, 1, "mm")
    if unit in ("pts", "count") or a >= 1000:
        decimals = 0
    elif unit == "m":
        decimals = 2 if a >= 0.1 else 3
    elif a >= 100:
        decimals = 0
    elif a >= 10:
        decimals = 1
    else:
        decimals = 2
    return _num(v, decimals, "" if unit == "count" else unit)


_NUMBER = re.compile(r"\d+(?:\.(\d+))?")
#: A length in metres in a QA limit: one number or a range ("0.50–6.00 m"), then "m".
_METRES = re.compile(r"(\d+(?:\.\d+)?(?:\s*[–-]\s*\d+(?:\.\d+)?)?)\s*m\b")


def _qa_limit(limit: str, value: float | None, unit: str) -> str:
    """A QA limit in the unit its value is shown in: "<= 50 mm" next to "0.5 mm"."""
    if not _qa_in_mm(value, unit):
        return limit

    def number_mm(n: re.Match[str]) -> str:
        decimals = max(len(n.group(1) or "") - 3, 0)
        return f"{1000.0 * float(n.group(0)):.{decimals}f}"

    return _METRES.sub(lambda m: _NUMBER.sub(number_mm, m.group(1)) + "\u00a0mm", limit)


def _width(text: str, size: float, font: str = _F) -> float:
    return float(stringWidth(_safe(text), font, size))


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------


def _text(
    d: Drawing | Group,
    x: float,
    y: float,
    s: str,
    size: float = 7.0,
    anchor: str = "start",
    font: str = _F,
    fill: colors.Color = _INK,
    angle: float = 0.0,
) -> None:
    item = String(0, 0, _safe(s), fontName=font, fontSize=size, textAnchor=anchor, fillColor=fill)
    if angle:
        c, s_ = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        d.add(Group(item, transform=(c, s_, -s_, c, x, y)))
    else:
        item.x, item.y = x, y
        d.add(item)


def _line(
    d: Drawing,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    colour: colors.Color = _INK2,
    width: float = 0.5,
    dash: Sequence[float] | None = None,
) -> None:
    d.add(
        Line(
            x1,
            y1,
            x2,
            y2,
            strokeColor=colour,
            strokeWidth=width,
            strokeDashArray=list(dash) if dash else None,
        )
    )


def _arrow(d: Drawing, x: float, y: float, dx: float, dy: float, size: float = 3.6) -> None:
    """Filled arrow head with its tip at (x, y), pointing along (dx, dy)."""
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    bx, by = x - ux * size, y - uy * size
    px, py = -uy * size * 0.32, ux * size * 0.32
    d.add(
        Polygon(
            [x, y, bx + px, by + py, bx - px, by - py],
            fillColor=_INK2,
            strokeColor=None,
        )
    )


def _dim_h(
    d: Drawing, x1: float, x2: float, y: float, label: str, below: bool = False
) -> tuple[float, float, float, float]:
    """Horizontal dimension; returns the box of its value."""
    _line(d, x1, y, x2, y, _INK2, 0.5)
    _arrow(d, x1, y, -1, 0)
    _arrow(d, x2, y, 1, 0)
    ty = y - 8.5 if below else y + 2.6
    _text(d, 0.5 * (x1 + x2), ty, label, 7, "middle", _FB, _INK)
    return _text_box(0.5 * (x1 + x2), ty, label, 7, "middle", _FB)


def _dim_v(
    d: Drawing, x: float, y1: float, y2: float, label: str, left: bool = True
) -> tuple[float, float, float, float]:
    """Vertical dimension; returns the box of its value."""
    lo, hi = min(y1, y2), max(y1, y2)
    _line(d, x, lo, x, hi, _INK2, 0.5)
    _arrow(d, x, lo, 0, -1)
    _arrow(d, x, hi, 0, 1)
    ty = 0.5 * (lo + hi) - 2.4
    tx, anchor = (x - 3.5, "end") if left else (x + 3.5, "start")
    _text(d, tx, ty, label, 7, anchor, _FB, _INK)
    return _text_box(tx, ty, label, 7, anchor, _FB)


def _nice(max_len: float) -> float:
    """Largest 1/2/5 x 10^k not above ``max_len``."""
    if max_len <= 0:
        return 1.0
    exp = math.floor(math.log10(max_len))
    for mult in (5.0, 2.0, 1.0):
        if mult * 10.0**exp <= max_len + 1e-12:
            return mult * 10.0**exp
    return 10.0**exp  # pragma: no cover


def _scale_bar(d: Drawing, x: float, y: float, pt_per_m: float, max_pt: float, note: str) -> None:
    length = _nice(max_pt / pt_per_m)
    w = length * pt_per_m
    half = 0.5 * w
    d.add(Rect(x, y, half, 2.2, fillColor=_INK, strokeColor=_INK, strokeWidth=0.4))
    d.add(Rect(x + half, y, half, 2.2, fillColor=colors.white, strokeColor=_INK, strokeWidth=0.4))
    label = f"{length:g} m" if length >= 1 else f"{length * 100:g} cm"
    _text(d, x, y - 7.5, "0", 6.5, "middle", _F, _INK2)
    _text(d, x + w, y - 7.5, label, 6.5, "middle", _F, _INK2)
    _text(d, x + w + 14 + _width(label, 6.5) / 2, y - 1, note, 6.5, "start", _F, _INK2)


#: Scales beyond :data:`STANDARD_SCALES`, only for drawings too big for 1:10000 (a scan in
#: millimetres read as metres, say): 1/2/5 x 10^k up to 1:10^9, so a drawing always fits.
_FALLBACK_SCALES = tuple(m * 10**k for k in range(4, 9) for m in (2, 5, 10))


def _choose_scale(span_x_m: float, span_y_m: float, max_x_pt: float, max_y_pt: float) -> int:
    """Largest standard drawing (smallest 1:n) that fits both spans."""
    for n in STANDARD_SCALES + _FALLBACK_SCALES:
        ppm = 1000.0 / n * _PT_PER_MM
        if span_x_m * ppm <= max_x_pt and span_y_m * ppm <= max_y_pt:
            return n
    return _FALLBACK_SCALES[-1]


def _ppm(scale: int) -> float:
    return 1000.0 / scale * _PT_PER_MM


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


#: Height of the plan's drawing area across the axis (pt): the scale and any lateral
#: exaggeration keep the plan within it, so the figure always fits on a page.
_PLAN_LATERAL_PT = 250.0
#: A trench narrower than this on paper (pt) is exaggerated across the axis to be legible...
_PLAN_MIN_TRENCH_PT = 26.0
#: ...but never by more than this.
_PLAN_MAX_EXAGGERATION = 20.0


def _plan_exaggeration(width_top: float, half_lateral: float, pt_per_m: float) -> float:
    """Lateral exaggeration of the plan: a multiple of 0.5 in [1, _PLAN_MAX_EXAGGERATION].

    Large enough to draw the trench at least ``_PLAN_MIN_TRENCH_PT`` wide, small enough that
    ``2 * half_lateral`` (trench and pipes) stays within ``_PLAN_LATERAL_PT``. A width that
    would still be under 1 pt (a degenerate measurement) is not exaggerated at all: that
    would only add empty ground to the drawing.
    """
    if not width_top > 0 or width_top * pt_per_m >= _PLAN_MIN_TRENCH_PT:
        return 1.0
    wanted = math.ceil(2.0 * _PLAN_MIN_TRENCH_PT / (width_top * pt_per_m)) / 2.0
    fits = math.floor(2.0 * _PLAN_LATERAL_PT / (2.0 * half_lateral * pt_per_m)) / 2.0
    exaggeration = max(1.0, min(wanted, fits, _PLAN_MAX_EXAGGERATION))
    return exaggeration if width_top * pt_per_m * exaggeration >= 1.0 else 1.0


def _plan(view: TrenchView, width: float) -> tuple[Drawing, str]:
    """Top view in the trench frame: stations to the right, left of the axis up."""
    left, right, top, bottom = 50.0, 96.0, 30.0, 64.0
    lo, hi = view.station_range
    pad = 0.35
    s_lo, s_hi = lo - pad, hi + pad
    half_lat = view.half_lateral + pad
    plot_w = width - left - right
    scale = _choose_scale(s_hi - s_lo, 2 * half_lat, plot_w, _PLAN_LATERAL_PT)
    sx = _ppm(scale)
    exaggeration = _plan_exaggeration(view.width_top, half_lat, sx)
    sy = sx * exaggeration
    plot_h = 2 * half_lat * sy
    n_trans = sum(not p.is_longitudinal for p in view.pipes)
    top += 17.0 if n_trans else 0.0
    # Room for the stacked labels of longitudinal pipes (bounded: the figure must fit a page).
    n_lon = sum(p.is_longitudinal for p in view.pipes)
    plot_h = max(plot_h, min(11.0 * n_lon + 6.0, 2.0 * _PLAN_LATERAL_PT))
    height = top + plot_h + bottom
    d = Drawing(width, height)
    x0 = left + (plot_w - (s_hi - s_lo) * sx) / 2.0
    ymid = bottom + plot_h / 2.0

    def px(s: float) -> float:
        return x0 + (s - s_lo) * sx

    def py(o: float) -> float:
        return ymid + o * sy

    gx1, gx2, gy1, gy2 = px(s_lo), px(s_hi), py(-half_lat), py(half_lat)
    d.add(Rect(gx1, gy1, gx2 - gx1, gy2 - gy1, fillColor=_SOIL, strokeColor=None))
    wt2, wb2, L = 0.5 * view.width_top, 0.5 * view.width_bottom, view.length
    d.add(
        Rect(
            px(0),
            py(-wt2),
            px(L) - px(0),
            py(wt2) - py(-wt2),
            fillColor=colors.white,
            strokeColor=_INK,
            strokeWidth=1.1,
        )
    )
    if abs(wt2 - wb2) > 0.0025:
        d.add(
            Rect(
                px(0),
                py(-wb2),
                px(L) - px(0),
                py(wb2) - py(-wb2),
                fillColor=None,
                strokeColor=_INK2,
                strokeWidth=0.5,
                strokeDashArray=[3, 2],
            )
        )
    _line(d, px(0) - 6, py(0), px(L) + 6, py(0), _AXIS, 0.5, [8, 2, 1.5, 2])

    for p in view.pipes:
        _plan_pipe(d, p, px, py)

    # Pipe labels: longitudinal ones in the right margin, transverse ones above.
    lon = sorted((p for p in view.pipes if p.is_longitudinal), key=lambda p: p.o1)
    ys: list[float] = []
    for p in lon:
        y = py(p.o1) - 2.5
        ys.append(y if not ys else max(y, ys[-1] + 10.5))
    if ys and ys[-1] > gy2 + 6:
        shift = ys[-1] - (gy2 + 6)
        ys = [y - shift for y in ys]
    lx = gx2 + 9
    for p, y in zip(lon, ys, strict=True):
        _line(d, px(max(p.s0, p.s1)), py(p.o1), lx - 2, y + 2.5, _INK3, 0.4)
        _text(d, lx, y, f"{p.id}  Ø{p.diameter_mm:.0f} mm", 7, "start", _FB, _PIPE_EDGE)
    last_x = -1e9
    for p in sorted((p for p in view.pipes if not p.is_longitudinal), key=lambda p: p.s_mid):
        label = f"{p.id}  Ø{p.diameter_mm:.0f}"
        w = _width(label, 7, _FB)
        cx = max(px(p.s_mid), last_x + w / 2 + 6)
        last_x = cx + w / 2
        ytop = py(max(p.o0, p.o1)) + p.radius * sy
        if abs(px(p.s_mid) - px(view.section.station)) < w / 2 + 4:
            # The cut line runs through this pipe: the label goes above the section mark.
            ytop = max(ytop, gy2 + 10)
            ylab = gy2 + 13
        else:
            ylab = gy2 + 8
        _line(d, px(p.s_mid), ytop, cx, ylab - 2, _INK3, 0.4)
        _text(d, cx, ylab, label, 7, "middle", _FB, _PIPE_EDGE)

    # Section cut A-A, viewing towards increasing stations.
    xa = px(view.section.station)
    _line(d, xa, gy1 - 6, xa, gy2 + 4, _CUT, 0.8, [8, 2, 1.5, 2])
    for y in (gy1 - 6, gy2 + 4):
        _line(d, xa, y, xa + 9, y, _CUT, 0.8)
        d.add(Polygon([xa + 12, y, xa + 8, y + 2, xa + 8, y - 2], fillColor=_CUT, strokeColor=None))
    _text(d, xa - 2.5, gy2 + 3, "A", 8, "end", _FB, _CUT)
    _text(d, xa - 2.5, gy1 - 9, "A", 8, "end", _FB, _CUT)

    # Stations below the ground band.
    step, decimals = _plan_station_step(L, sx)
    y_label = gy1 - 18
    label_spans: list[tuple[float, float]] = []
    for s, mark in station_marks(L, step, decimals, lambda t: _width(t, 6.5) / sx, 6.0 / sx):
        x = px(s)
        _line(d, x, py(0) - 2.5, x, py(0) + 2.5, _INK, 0.5)
        if mark is None:
            continue
        _text(d, x, y_label, mark, 6.5, "middle", _F, _INK2)
        half = 0.5 * _width(mark, 6.5)
        label_spans.append((x - half, x + half))

    # Dimensions: length under the stations, top width to the left. The extension lines
    # at both ends break around a station label instead of striking through it.
    yd = gy1 - 32
    for x in (px(0), px(L)):
        y_from, y_to = py(-wt2) - 1.5, yd - 2.5
        if any(a - 1.5 <= x <= b + 1.5 for a, b in label_spans):
            _line(d, x, y_from, x, y_label + 6.5, _INK3, 0.35, [1.5, 1.5])
            _line(d, x, y_label - 3.0, x, y_to, _INK3, 0.35, [1.5, 1.5])
        else:
            _line(d, x, y_from, x, y_to, _INK3, 0.35, [1.5, 1.5])
    _dim_h(d, px(0), px(L), yd, _num(L, 2, "m"), below=True)
    xd = gx1 - 10
    _line(d, px(0) - 1.5, py(-wt2), xd - 2.5, py(-wt2), _INK3, 0.35, [1.5, 1.5])
    _line(d, px(0) - 1.5, py(wt2), xd - 2.5, py(wt2), _INK3, 0.35, [1.5, 1.5])
    _dim_v(d, xd, py(-wt2), py(wt2), _num(view.width_top, 2, "m"))

    _north_arrow(d, 20.0, height - 26.0, view.bearing_deg, bool(view.crs))
    note = f"Scale 1:{scale} on A4"
    if exaggeration > 1.0:
        note += f"; across the axis x{exaggeration:g}"
    _scale_bar(d, gx1, 8.0, sx, 0.22 * plot_w, note)
    caption = (
        f"Plan in the trench frame: stations increase to the right; the axis bears "
        f"{view.bearing_deg:.1f}° from grid "
        f"{'north' if view.crs else '+Y (local coordinates)'}. "
        f"Section A–A at {format_station(view.section.station)}, viewed up-station."
    )
    if exaggeration > 1.0:
        caption += f" Across the axis the plan is exaggerated x{exaggeration:g} for legibility."
    return d, caption


def _plan_station_step(length: float, pt_per_m: float) -> tuple[float, int]:
    for step in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0):
        decimals = 0 if step >= 1 else 1
        label = format_station(length, decimals)
        if step * pt_per_m >= _width(label, 6.5) + 8 and length / step <= 12:
            return step, decimals
    return 1000.0, 0


def _plan_pipe(
    d: Drawing, p: PipeView, px: Callable[[float], float], py: Callable[[float], float]
) -> None:
    """Pipe outline (a band, or a circle when it is seen end-on) and its dashed axis."""
    a = np.array([p.s0, p.o0])
    b = np.array([p.s1, p.o1])
    v = b - a
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        d.add(
            Circle(
                px(p.s_mid),
                py(p.o_mid),
                max(p.radius * (py(1.0) - py(0.0)), 1.0),
                fillColor=_PIPE_FILL,
                strokeColor=_PIPE_EDGE,
                strokeWidth=0.6,
            )
        )
        return
    t = v / n
    nrm = np.array([-t[1], t[0]]) * p.radius
    ring = [a + nrm, b + nrm, b - nrm, a - nrm]
    pts: list[float] = []
    for q in ring:
        pts += [px(float(q[0])), py(float(q[1]))]
    d.add(Polygon(pts, fillColor=_PIPE_FILL, strokeColor=_PIPE_EDGE, strokeWidth=0.6))
    _line(d, px(p.s0), py(p.o0), px(p.s1), py(p.o1), _PIPE_EDGE, 0.35, [3, 1.5])


def _north_arrow(d: Drawing, x: float, y: float, bearing_deg: float, georef: bool) -> None:
    """Arrow towards grid north (or local +Y) in the trench-aligned drawing."""
    ang = math.radians(bearing_deg)  # drawing angle of north, counter-clockwise from +x
    ux, uy = math.cos(ang), math.sin(ang)
    px_, py_ = -uy, ux
    size = 10.0
    tip = (x + ux * size, y + uy * size)
    tail = (x - ux * size * 0.7, y - uy * size * 0.7)
    d.add(
        Polygon(
            [tip[0], tip[1], tail[0] + px_ * 4, tail[1] + py_ * 4, x, y],
            fillColor=_INK,
            strokeColor=_INK,
            strokeWidth=0.4,
        )
    )
    d.add(
        Polygon(
            [tip[0], tip[1], x, y, tail[0] - px_ * 4, tail[1] - py_ * 4],
            fillColor=colors.white,
            strokeColor=_INK,
            strokeWidth=0.4,
        )
    )
    label = "N" if georef else "+Y"
    half = 0.5 * _width(label, 7.5, _FB)
    lx = min(max(x + ux * 17, half + 1.0), float(d.width) - half - 1.0)  # stay on the page
    _text(d, lx, y + uy * 17 - 3, label, 7.5, "middle", _FB, _INK)


# ---------------------------------------------------------------------------
# Text boxes (for label placement, :func:`trenchtwin.asbuilt.place_pipe_label`)
# ---------------------------------------------------------------------------

#: Ascent and descent of the built-in Helvetica faces, as fractions of the font size.
_ASCENT, _DESCENT = 0.718, 0.207


def _text_box(
    x: float,
    y: float,
    s: str,
    size: float,
    anchor: str = "start",
    font: str = _F,
    angle: float = 0.0,
) -> Box:
    """Box of the String that :func:`_text` draws with the same arguments."""
    w = _width(s, size, font)
    u0 = {"start": 0.0, "middle": -0.5 * w, "end": -w}[anchor]
    corners = [(u, v) for u in (u0, u0 + w) for v in (-_DESCENT * size, _ASCENT * size)]
    c, s_ = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    xs = [x + u * c - v * s_ for u, v in corners]
    ys = [y + u * s_ + v * c for u, v in corners]
    return min(xs), min(ys), max(xs), max(ys)


# ---------------------------------------------------------------------------
# Cross-section
# ---------------------------------------------------------------------------

#: Height (pt) of the section drawing itself (soil, trench, pipes) at most.
_SECTION_PLOT_MAX_H = 300.0
#: Height (pt) of the whole figure at most: a long legend grows the drawing up to this
#: height; pipes beyond it are summarised in one line that points to the Utilities table.
_SECTION_MAX_H = 480.0
_LEGEND_ROW = 23.0


def _section_scale(need: float, wall: float, span_y: float, plot_w: float, gap: float) -> int:
    """Largest standard drawing of the section that fits the plot.

    ``need`` is the half width (m) that must be drawn (walls with some soil, and the cut
    pipes), ``wall`` the half width of the trench (m): the depth dimension and its value
    (about 44 pt) stand right of the wall and may reach into the ``gap`` before the legend.
    """
    for n in STANDARD_SCALES + _FALLBACK_SCALES:
        k = _ppm(n)
        if (
            2.0 * need * k <= plot_w
            and wall * k + 44.0 <= 0.5 * plot_w + gap
            and span_y * k <= _SECTION_PLOT_MAX_H
        ):
            return n
    return _FALLBACK_SCALES[-1]


def _section(view: TrenchView, width: float) -> tuple[Drawing, str]:
    sec = view.section
    wt2, wb2, depth = 0.5 * view.width_top, 0.5 * view.width_bottom, sec.depth
    wall = max(wt2, wb2)
    cut = [p for p in view.pipes if p.spans_station(sec.station)]
    at = {id(p): p.at_station(sec.station) for p in cut}
    cut.sort(key=lambda p: -at[id(p)][0])  # left to right in the drawing
    deepest = max([depth] + [sec.ground_z - (at[id(p)][1] - p.radius) for p in cut])
    y_top, y_bot = 0.35, -(deepest + max(0.25, 0.15 * deepest))

    legend_w, left, gap = 150.0, 46.0, 30.0
    top, bottom = 34.0, 30.0
    plot_w = width - legend_w - left - gap
    # Soil beside the trench: at least 0.15 m to read the ground line, up to 0.3-0.6 m when
    # the drawing has room for it (soil must not push the drawing to a smaller scale).
    need = max([wall + 0.15] + [abs(at[id(p)][0]) + p.radius + 0.2 for p in cut])
    want = max(need, wall + min(max(0.3 * view.width_top, 0.3), 0.6))
    scale = _section_scale(need, wall, y_top - y_bot, plot_w, gap)
    k = _ppm(scale)
    reach = min(want, max(need, 0.5 * plot_w / k))
    plot_h = (y_top - y_bot) * k

    # Legend: the cut pipes in drawing order, then the others. It grows the figure up to
    # _SECTION_MAX_H; what does not fit is counted in a last line.
    cut_ids = {id(p) for p in cut}
    entries = cut + [p for p in view.pipes if id(p) not in cut_ids]
    head_h = 13.0 + (11.0 if sec.measured else 0.0) + 16.0
    height = top + plot_h + bottom
    legend_need = top + head_h + _LEGEND_ROW * len(entries) - 10.0
    if legend_need > height:
        height = min(legend_need, max(height, _SECTION_MAX_H))
    rows = int((height - top - head_h + 10.0 + 1e-6) // _LEGEND_ROW)
    shown = entries if rows >= len(entries) else entries[: max(rows - 1, 0)]
    bottom = height - top - plot_h  # extra height goes below the drawing, beside the legend
    d = Drawing(width, height)
    x0 = left + 0.5 * plot_w  # x of the axis
    yg = bottom + (-y_bot) * k  # y of the ground on the axis

    def X(x: float) -> float:
        return x0 + x * k

    def Y(y: float) -> float:
        return yg + y * k

    # Soil with the trench cut out (fitted profile), then the scanned points.
    xl, xr = X(-reach), X(reach)
    yb = Y(y_bot)
    ground_line = [xl, Y(0), X(-wt2), Y(0), X(-wb2), Y(-depth), X(wb2), Y(-depth), X(wt2), Y(0)]
    ground_line += [xr, Y(0)]
    d.add(Polygon([xl, yb, *ground_line, xr, yb], fillColor=_SOIL, strokeColor=None))
    d.add(PolyLine(ground_line, strokeColor=_SOIL_EDGE, strokeWidth=0.9, strokeLineJoin=1))
    label_size = 6.5  # pipe ids and cover values
    clear = Clearance(pad=0.185 * label_size)  # 1.2 pt of white around a label
    clear.add_polyline(list(zip(ground_line[::2], ground_line[1::2], strict=True)))
    # Scanned points on top of the fitted line, so the fit can be judged against the data.
    pts = sec.points
    if len(pts):
        keep = (np.abs(pts[:, 0]) <= reach) & (pts[:, 1] >= y_bot) & (pts[:, 1] <= y_top)
        for x, y in pts[keep]:
            d.add(Circle(X(float(x)), Y(float(y)), 0.6, fillColor=_POINTS, strokeColor=None))

    # Pipes cut by the section (true size): a circle, or the band of a pipe that lies in
    # the section plane. ``anchors`` are the circles its label is placed around.
    shapes: list[tuple[PipeView, float, float, float, list[Disc]]] = []
    for p in cut:
        o, z = at[id(p)]
        cx, cy = X(-o), Y(z - sec.ground_z)
        r = max(p.radius * k, 1.2)
        if abs(p.s1 - p.s0) < p.radius:  # lies in the section plane: draw its band
            xa, xb = sorted((X(-p.o0), X(-p.o1)))
            d.add(
                Rect(
                    xa - r,
                    cy - r,
                    xb - xa + 2 * r,
                    2 * r,
                    rx=r,
                    ry=r,
                    fillColor=_PIPE_FILL,
                    strokeColor=_PIPE_EDGE,
                    strokeWidth=0.8,
                )
            )
            clear.boxes.append((xa - r, cy - r, xb + r, cy + r))
            anchors = [(xb, cy, r), (xa, cy, r)]
        else:
            d.add(Circle(cx, cy, r, fillColor=_PIPE_FILL, strokeColor=_PIPE_EDGE, strokeWidth=0.8))
            clear.discs.append((cx, cy, r))
            anchors = [(cx, cy, r)]
        _line(d, cx - 1.8, cy, cx + 1.8, cy, _PIPE_EDGE, 0.4)
        _line(d, cx, cy - 1.8, cx, cy + 1.8, _PIPE_EDGE, 0.4)
        shapes.append((p, cx, cy, r, anchors))

    # Width (top), bottom width (when different) and depth (right of the trench).
    yw = Y(0) + 16
    for x in (X(-wt2), X(wt2)):
        _line(d, x, Y(0) + 1.5, x, yw + 2.5, _INK3, 0.35, [1.5, 1.5])
        clear.segments.append((x, Y(0) + 1.5, x, yw + 2.5))
    clear.boxes.append(_dim_h(d, X(-wt2), X(wt2), yw, _num(view.width_top, 2, "m")))
    clear.segments.append((X(-wt2), yw, X(wt2), yw))
    if abs(wt2 - wb2) > 0.0025 and depth > 0:
        yw2 = Y(-depth) - 10
        label = _num(view.width_bottom, 2, "m")
        clear.boxes.append(_dim_h(d, X(-wb2), X(wb2), yw2, label, below=True))
        clear.segments.append((X(-wb2), yw2, X(wb2), yw2))
    if depth > 0:
        xd = X(wall) + 16
        _line(d, X(wt2) + 1.5, Y(0), xd + 2.5, Y(0), _INK3, 0.35, [1.5, 1.5])
        _line(d, X(wb2) + 1.5, Y(-depth), xd + 2.5, Y(-depth), _INK3, 0.35, [1.5, 1.5])
        clear.segments += [
            (X(wt2) + 1.5, Y(0), xd + 2.5, Y(0)),
            (X(wb2) + 1.5, Y(-depth), xd + 2.5, Y(-depth)),
            (xd, Y(-depth), xd, Y(0)),
        ]
        clear.boxes.append(_dim_v(d, xd, Y(-depth), Y(0), _num(depth, 2, "m"), left=False))

    # Cover of each cut pipe, dimensioned at the cut: from the crown up to the fitted ground
    # on the axis, labelled with the length it spans (not the analysis cover). Its value
    # stands left of the line, else right of it; a dimension that would cross another pipe
    # or another value is left out (the legend gives every cover).
    for p, cx, cy, r, _ in shapes:
        crown = cy + r
        if Y(0) - crown <= 8:
            continue
        if not clear.segment_is_free((cx, crown + clear.pad + 0.1, cx, Y(0))):
            continue
        label = _num(sec.cover_of(p), 2, "m")
        thickness = (_ASCENT + _DESCENT) * label_size  # the value is written along the line
        box = cover_value_box(
            cx, crown, Y(0), _width(label, label_size, _FB), thickness, 1.15, clear
        )
        if box is None:
            continue
        _line(d, cx, crown, cx, Y(0), _INK2, 0.45)
        _arrow(d, cx, crown, 0, -1, 3.0)
        _arrow(d, cx, Y(0), 0, 1, 3.0)
        # Rotated 90 degrees: the baseline runs up the box, the descent on its right side.
        tx, ty = box[2] - _DESCENT * label_size, 0.5 * (box[1] + box[3])
        _text(d, tx, ty, label, label_size, "middle", _FB, _INK, angle=90)
        clear.boxes.append(box)
        clear.segments.append((cx, crown, cx, Y(0)))

    # Elevation marks on the left: ground and floor on the axis (world elevations).
    zoff = float(view.offset[2])
    for yy, label in (
        (Y(0), f"GL {sec.ground_z + zoff:.3f}"),
        (Y(-depth), f"FL {sec.floor_z + zoff:.3f}"),
    ):
        tx = xl - 3
        d.add(
            Polygon([tx, yy, tx - 3, yy + 4.5, tx + 3, yy + 4.5], fillColor=_INK, strokeColor=None)
        )
        _text(d, tx - 5, yy + 1, label, 6.5, "end", _F, _INK)

    # Pipe labels, last: each at the nearest spot clear of everything drawn so far, inside
    # the trench for a pipe in the trench, with a leader line when it had to move away (out
    # of a bundle of pipes, across them).
    trench = [(X(-wt2), Y(0)), (X(-wb2), Y(-depth)), (X(wb2), Y(-depth)), (X(wt2), Y(0))]

    def in_drawing(box: Box) -> bool:
        return xl <= box[0] and box[2] <= xr and yb <= box[1] and box[3] <= Y(y_top)

    def in_trench(box: Box) -> bool:
        return in_drawing(box) and inside_convex(trench, box, clear.pad)

    h = (_ASCENT + _DESCENT) * label_size
    for p, cx, cy, _, anchors in shapes:
        box, leader = place_pipe_label(
            _width(p.id, label_size, _FB),
            h,
            anchors,
            clear,
            unit=label_size,
            in_drawing=in_drawing,
            in_trench=in_trench if inside_convex(trench, (cx, cy, cx, cy)) else None,
        )
        if leader is not None:
            _line(d, *leader, _INK3, 0.4)
        x0, y0 = box[0], box[1] + _DESCENT * label_size
        _text(d, x0, y0, p.id, label_size, "start", _FB, _PIPE_EDGE)

    _scale_bar(d, xl, yb - 21.0, k, 0.4 * (xr - xl), f"Scale 1:{scale} on A4")

    # Legend.
    lx, ly = width - legend_w + 6, height - top + 4
    _text(d, lx, ly, f"Section A–A  {format_station(sec.station)}", 8, "start", _FB, _INK)
    ly -= 13
    if sec.measured:
        d.add(Circle(lx + 3, ly + 2.4, 1.2, fillColor=_POINTS, strokeColor=None))
        _text(d, lx + 10, ly, f"scanned points ({len(sec.points):,})", 6.8, "start", _F, _INK2)
        ly -= 11
    _line(d, lx, ly + 2.4, lx + 7, ly + 2.4, _SOIL_EDGE, 1.2)
    _text(d, lx + 10, ly, "fitted trench profile", 6.8, "start", _F, _INK2)
    ly -= 16
    for p in shown:
        is_cut = id(p) in cut_ids
        d.add(
            Circle(
                lx + 3.5,
                ly + 2.4,
                3.2,
                fillColor=_PIPE_FILL if is_cut else colors.white,
                strokeColor=_PIPE_EDGE,
                strokeWidth=0.7,
            )
        )
        _text(d, lx + 11, ly, f"{p.id}  Ø{p.diameter_mm:.0f} mm", 7.2, "start", _FB, _INK)
        if is_cut:
            o, _ = at[id(p)]
            detail = f"cover {_num(sec.cover_of(p), 2, 'm')}  offset {_num(o, 2, 'm', signed=True)}"
        else:
            detail = f"not in this section ({format_station(p.s_mid)})"
        _text(d, lx + 11, ly - 9, detail, 6.5, "start", _F, _INK2)
        ly -= _LEGEND_ROW
    if len(shown) < len(entries):
        more = len(entries) - len(shown)
        _text(d, lx, ly, f"+ {more} more: see the Utilities table", 6.8, "start", _FI, _INK2)
    caption = (
        "Section perpendicular to the axis, looking towards increasing stations; left of the "
        "axis is drawn on the left. Width and depth are the fitted values. Cover is dimensioned "
        "at the cut, from the fitted ground on the axis to the pipe crown; the utilities table "
        "gives cover below the fitted ground directly above each pipe's axis point."
    )
    return d, caption


# ---------------------------------------------------------------------------
# Longitudinal profile
# ---------------------------------------------------------------------------


def _segments(x: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a polyline at NaNs."""
    ok = np.isfinite(x) & np.isfinite(y)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return out
    breaks = np.flatnonzero(np.diff(idx) > 1)
    for chunk in np.split(idx, breaks + 1):
        if len(chunk) >= 2:
            out.append((x[chunk], y[chunk]))
    return out


def _profile(view: TrenchView, width: float) -> tuple[Drawing, str] | None:
    s = view.profile_s
    zg, zf = view.profile_ground, view.profile_floor
    ok_g = np.isfinite(s) & np.isfinite(zg)
    ok_f = np.isfinite(s) & np.isfinite(zf)
    if ok_g.sum() < 2 and ok_f.sum() < 2:
        return None
    zoff = float(view.offset[2])
    zs = np.concatenate([zg[ok_g], zf[ok_f]]) + zoff
    z_lo, z_hi = float(np.min(zs)), float(np.max(zs))
    for p in view.pipes:
        z_lo = min(z_lo, min(p.z0, p.z1) - p.radius + zoff)
    span_z = max(z_hi - z_lo, 0.5)
    z_lo -= 0.12 * span_z
    z_hi += 0.12 * span_z
    s_ok = s[np.isfinite(s)]
    s_lo = min(0.0, float(np.min(s_ok)))
    s_hi = max(view.length, float(np.max(s_ok)))

    left, right, top, bottom = 52.0, 14.0, 16.0, 20.0
    plot_w = width - left - right
    plot_h = 120.0
    kx = plot_w / max(s_hi - s_lo, 1e-6)
    ky = plot_h / (z_hi - z_lo)
    exaggeration = ky / kx
    d = Drawing(width, top + plot_h + bottom)

    def X(v: float | np.ndarray) -> Any:
        return left + (np.asarray(v) - s_lo) * kx

    def Y(v: float | np.ndarray) -> Any:
        return bottom + (np.asarray(v) - z_lo) * ky

    d.add(Rect(left, bottom, plot_w, plot_h, fillColor=None, strokeColor=_RULE, strokeWidth=0.5))
    step = _nice((z_hi - z_lo) / 4)
    z = math.ceil(z_lo / step) * step
    while z <= z_hi + 1e-9:
        _line(d, left, float(Y(z)), left + plot_w, float(Y(z)), _RULE, 0.3)
        _text(d, left - 4, float(Y(z)) - 2.3, f"{z:.2f}", 6.3, "end", _F, _INK2)
        z += step
    sstep, decimals = _plan_station_step(s_hi - s_lo, kx)
    for st in np.arange(0.0, s_hi + 1e-6, sstep):
        _line(d, float(X(st)), bottom, float(X(st)), bottom - 2.5, _INK2, 0.4)
        _text(
            d,
            float(X(st)),
            bottom - 10,
            format_station(float(st), decimals),
            6.3,
            "middle",
            _F,
            _INK2,
        )

    # Excavated band between ground and floor where both are known.
    both = ok_g & ok_f
    for xs, _ in _segments(np.where(both, s, np.nan), np.where(both, zg, np.nan)):
        sel = np.isin(s, xs)
        top_pts = np.column_stack([X(s[sel]), Y(zg[sel] + zoff)])
        bot_pts = np.column_stack([X(s[sel]), Y(zf[sel] + zoff)])[::-1]
        ring = np.vstack([top_pts, bot_pts]).ravel().tolist()
        d.add(Polygon(ring, fillColor=_FILL, strokeColor=None))
    for xs, ys in _segments(s, zg + zoff):
        d.add(
            PolyLine(
                np.column_stack([X(xs), Y(ys)]).ravel().tolist(),
                strokeColor=_SOIL_EDGE,
                strokeWidth=1.1,
            )
        )
    for xs, ys in _segments(s, zf + zoff):
        d.add(
            PolyLine(
                np.column_stack([X(xs), Y(ys)]).ravel().tolist(),
                strokeColor=_ACCENT,
                strokeWidth=1.1,
            )
        )
    for p in view.pipes:
        if p.is_longitudinal:
            for sign in (1.0, -1.0):
                _line(
                    d,
                    float(X(p.s0)),
                    float(Y(p.z0 + sign * p.radius + zoff)),
                    float(X(p.s1)),
                    float(Y(p.z1 + sign * p.radius + zoff)),
                    _PIPE_EDGE,
                    0.6,
                    [3, 1.5],
                )
        else:
            # A crossing pipe cut by the profile plane: an ellipse, because the vertical
            # scale is exaggerated (true size in both directions, not a magnified circle).
            d.add(
                Ellipse(
                    float(X(p.s_mid)),
                    float(Y(p.z_mid + zoff)),
                    max(p.radius * kx, 1.0),
                    max(p.radius * ky, 1.0),
                    fillColor=_PIPE_FILL,
                    strokeColor=_PIPE_EDGE,
                    strokeWidth=0.6,
                )
            )
    xa = float(X(view.section.station))
    _line(d, xa, bottom, xa, bottom + plot_h, _CUT, 0.6, [8, 2, 1.5, 2])
    _text(d, xa + 2.5, bottom + plot_h - 8, "A–A", 6.5, "start", _FB, _CUT)

    # Legend above the frame, clear of the data and of the section mark.
    lx, ly = left, bottom + plot_h + 5
    for colour, label in ((_SOIL_EDGE, "ground on axis"), (_ACCENT, "trench floor")):
        _line(d, lx, ly + 2.4, lx + 12, ly + 2.4, colour, 1.1)
        _text(d, lx + 16, ly, label, 6.5, "start", _F, _INK2)
        lx += 22 + _width(label, 6.5)
    if any(p.is_longitudinal for p in view.pipes):
        _line(d, lx, ly + 2.4, lx + 12, ly + 2.4, _PIPE_EDGE, 0.6, [3, 1.5])
        label = "pipe crown / invert"
        _text(d, lx + 16, ly, label, 6.5, "start", _F, _INK2)
        lx += 22 + _width(label, 6.5)
    if any(not p.is_longitudinal for p in view.pipes):
        d.add(
            Circle(
                lx + 6, ly + 2.4, 3.0, fillColor=_PIPE_FILL, strokeColor=_PIPE_EDGE, strokeWidth=0.6
            )
        )
        _text(d, lx + 16, ly, "crossing pipe", 6.5, "start", _F, _INK2)
    caption = (
        f"Longitudinal profile along the axis (elevations in metres, vertical exaggeration "
        f"x{exaggeration:.0f})."
        if exaggeration >= 1.5
        else "Longitudinal profile along the axis (elevations in metres)."
    )
    return d, caption


# ---------------------------------------------------------------------------
# Tables and text blocks
# ---------------------------------------------------------------------------


def _styles() -> dict[str, ParagraphStyle]:
    def st(name: str, **kw: Any) -> ParagraphStyle:
        base: dict[str, Any] = {"fontName": _F, "fontSize": 8.5, "leading": 11, "textColor": _INK}
        base.update(kw)
        return ParagraphStyle(name, **base)

    return {
        "eyebrow": st("eyebrow", fontName=_FB, fontSize=7.5, leading=10, textColor=_ACCENT),
        "title": st("title", fontName=_FB, fontSize=21, leading=25),
        "meta": st("meta", fontSize=8, leading=11, textColor=_INK2),
        "h2": st("h2", fontName=_FB, fontSize=11.5, leading=14, spaceBefore=12, spaceAfter=5),
        "body": st("body"),
        "caption": st("caption", fontName=_F, fontSize=7, leading=9.5, textColor=_INK2),
        "cell": st("cell", fontSize=7.8, leading=10),
        "cell_b": st("cell_b", fontName=_FB, fontSize=7.8, leading=10),
        "cell_m": st("cell_m", fontSize=7, leading=9, textColor=_INK2),
        "cell_r": st("cell_r", fontSize=7.8, leading=10, alignment=2),
        "head": st("head", fontName=_FB, fontSize=6.8, leading=8.5, textColor=_INK2),
        "head_r": st(
            "head_r", fontName=_FB, fontSize=6.8, leading=8.5, textColor=_INK2, alignment=2
        ),
        "kpi_v": st("kpi_v", fontName=_FB, fontSize=15, leading=18),
        "kpi_l": st("kpi_l", fontSize=7, leading=9, textColor=_INK2),
        "note": st("note", fontSize=7.6, leading=10.5, textColor=_INK2, spaceAfter=4),
    }


class _Pill(Flowable):
    """Rounded status badge."""

    def __init__(self, status: Status, size: float = 7.0, pad: float = 5.0) -> None:
        super().__init__()
        self.status = status
        self.size = size
        self.pad = pad
        self.label = status.value.upper()
        self.width = _width(self.label, size, _FB) + 2 * pad
        self.height = size + 5.0

    def wrap(self, avail_w: float, avail_h: float) -> tuple[float, float]:
        return self.width, self.height

    def draw(self) -> None:
        c = self.canv
        c.setFillColor(_STATUS_FILL[self.status])
        c.setStrokeColor(_STATUS_INK[self.status])
        c.setLineWidth(0.6)
        c.roundRect(0, 0, self.width, self.height, self.height / 2, stroke=1, fill=1)
        c.setFillColor(_STATUS_INK[self.status])
        c.setFont(_FB, self.size)
        c.drawCentredString(self.width / 2, self.height / 2 - self.size * 0.35, self.label)


def _table(
    data: list[list[Any]],
    widths: Sequence[float],
    extra: Sequence[tuple[Any, ...]] = (),
    header: bool = True,
) -> Table:
    t = Table(data, colWidths=list(widths), repeatRows=1 if header else 0)
    cmds: list[tuple[Any, ...]] = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, _RULE),
    ]
    if header:
        cmds += [("LINEBELOW", (0, 0), (-1, 0), 0.7, _INK), ("VALIGN", (0, 0), (-1, 0), "BOTTOM")]
    t.setStyle(TableStyle(cmds + list(extra)))
    return t


#: Title sizes tried on the first page, largest first, and the lines it may take.
_TITLE_SIZES = (21.0, 17.0, 14.0)
_TITLE_LINES = 2
#: Width of the title column beside the verdict (the table's cell padding taken off).
_TITLE_WIDTH = _W - 42 * mm - 6.0


def _fit_title(title: str, width: float) -> tuple[str, float, bool]:
    """The title as the first page prints it: the largest size of :data:`_TITLE_SIZES` at
    which it takes at most :data:`_TITLE_LINES` lines of ``width``; at the smallest size a
    longer title is cut at a word and ends in an ellipsis. Returns the text (WinAnsi-safe),
    the font size and whether it was shortened (the document properties keep it whole)."""
    text = _safe(title)

    def fits_at(candidate: str, size: float) -> bool:
        # simpleSplit never breaks a word, but the paragraph does: a word wider than the
        # column would take more lines than counted here.
        lines = simpleSplit(candidate, _FB, size, width)
        return len(lines) <= _TITLE_LINES and all(
            stringWidth(line, _FB, size) <= width for line in lines
        )

    for size in _TITLE_SIZES:
        if fits_at(text, size):
            return text, size, False
    size = _TITLE_SIZES[-1]

    def fits(candidate: str) -> bool:
        return fits_at(candidate + "…", size)

    words = text.split(" ")
    lo, hi = 0, len(words)  # the longest prefix of whole words that fits with the ellipsis
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(" ".join(words[:mid]) + " "):
            lo = mid
        else:
            hi = mid - 1
    if lo:
        return " ".join(words[:lo]) + " …", size, True
    lo, hi = 0, len(text)  # a first word longer than the lines: cut inside it
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if fits(text[:mid]) else (lo, mid - 1)
    return text[:lo] + "…", size, True


def _title_block(
    analysis: Analysis, title: str, generated: str, st: dict[str, ParagraphStyle]
) -> list[Any]:
    counts = {s: sum(q.status is s for q in analysis.qa) for s in Status}
    status = analysis.status
    verdict = Table(
        [
            [_Pill(status, size=9, pad=8)],
            [
                Paragraph(
                    _esc(
                        f"{counts[Status.PASS]} pass · {counts[Status.WARN]} warn · "
                        f"{counts[Status.FAIL]} fail"
                    ),
                    ParagraphStyle("v", parent=st["meta"], alignment=1),
                )
            ],
        ],
        colWidths=[40 * mm],
    )
    verdict.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 0), (-1, -1), _STATUS_FILL[status]),
                ("ROUNDEDCORNERS", [6, 6, 6, 6]),
                ("TOPPADDING", (0, 0), (-1, 0), 9),
                ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
            ]
        )
    )
    shown, size, _ = _fit_title(title, _TITLE_WIDTH)
    c = analysis.cloud
    meta = (
        f"Generated {generated} · TrenchTwin {analysis.version} · "
        f"{c.n_points:,} points · {c.crs or 'local coordinates'}"
    )
    head = Table(
        [
            [
                [
                    Paragraph("TRENCHTWIN · AS-BUILT REPORT", st["eyebrow"]),
                    Spacer(1, 3),
                    Paragraph(
                        escape(shown),
                        ParagraphStyle("t", parent=st["title"], fontSize=size, leading=size * 1.2),
                    ),
                    Spacer(1, 2),
                    Paragraph(_esc(meta), st["meta"]),
                ],
                verdict,
            ]
        ],
        colWidths=[_W - 42 * mm, 42 * mm],
    )
    head.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("RIGHTPADDING", (-1, 0), (-1, 0), 0),
                ("ALIGN", (1, 0), (1, 0), "RIGHT"),
            ]
        )
    )
    return [head, Spacer(1, 10)]


def _kpis(analysis: Analysis, st: dict[str, ParagraphStyle]) -> Table:
    g = analysis.geometry
    tiles = [
        ("Length", _num(g.length, 2, "m")),
        ("Width top / bottom", f"{_num(g.width_top, 2)} / {_num(g.width_bottom, 2)} m"),
        ("Mean depth", _num(g.depth_mean, 2, "m")),
        ("Excavated volume", _num(g.volume, 2, "m³")),
        ("Utilities", str(len(analysis.utilities))),
    ]
    cells = [[Paragraph(_esc(v), st["kpi_v"]), Paragraph(_esc(k), st["kpi_l"])] for k, v in tiles]
    # Each tile is as wide as its value or label needs (so no value ever wraps), and the
    # spare width is shared equally.
    pad = 2 * 9.0 + 2.0
    need = [
        max(
            _width(v, st["kpi_v"].fontSize, st["kpi_v"].fontName),
            _width(k, st["kpi_l"].fontSize, st["kpi_l"].fontName),
        )
        + pad
        for k, v in tiles
    ]
    spare = max(_W - sum(need), 0.0) / len(tiles)
    widths = [n + spare for n in need]
    widths = [w * _W / sum(widths) for w in widths]
    t = Table([cells], colWidths=widths)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _FILL),
                ("ROUNDEDCORNERS", [6, 6, 6, 6]),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.5, colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    return t


def _measurements(analysis: Analysis, view: TrenchView, st: dict[str, ParagraphStyle]) -> Table:
    g, c = analysis.geometry, analysis.cloud
    rows = [
        ("Length along axis", _num(g.length, 3, "m"), "Points in cloud", f"{c.n_points:,}"),
        ("Top width", _num(g.width_top, 3, "m"), "Points used", f"{c.n_used:,}"),
        (
            "Bottom width",
            _num(g.width_bottom, 3, "m"),
            "Scan density (plan)",
            _num(c.density_pts_m2, 0, "pts/m²"),
        ),
        (
            "Mean depth",
            _num(g.depth_mean, 3, "m"),
            "Floor elevation (median)",
            _num(view.floor_z + float(view.offset[2]), 3, "m"),
        ),
        (
            "Depth min / max",
            f"{g.depth_min:.3f} / {g.depth_max:.3f} m",
            "Axis bearing",
            f"{view.bearing_deg:.1f}°",
        ),
        (
            "Excavated volume",
            _num(g.volume, 2, "m³"),
            "Floor coverage",
            _num(g.floor_coverage * 100, 0, "%"),
        ),
        (
            "Floor slope",
            _num(g.floor_slope_pct, 2, "%", signed=True),
            "Floor roughness (RMS)",
            _num(g.floor_roughness * 1000, 1, "mm"),
        ),
        (
            "Wall angle left / right",
            f"{g.wall_angle_left_deg:.1f}° / {g.wall_angle_right_deg:.1f}°",
            "Ground elevation (mid-length)",
            _num(view.ground_z + float(view.offset[2]), 3, "m"),
        ),
    ]
    data = [
        [Paragraph(_esc(a), st["cell_m"]), Paragraph(_esc(b), st["cell_b"]),
         Paragraph(_esc(k), st["cell_m"]), Paragraph(_esc(v), st["cell_b"])]
        for a, b, k, v in rows
    ]  # fmt: skip
    return _table(data, [0.24 * _W, 0.26 * _W, 0.24 * _W, 0.26 * _W], header=False)


def _utilities(view: TrenchView, analysis: Analysis, st: dict[str, ParagraphStyle]) -> Any:
    if not analysis.utilities:
        return Paragraph("No utilities were detected in this trench.", st["body"])
    heads = ["ID", "Ø (mm)", "Station", "Offset (m)", "Cover (m)", "Crossing"]
    heads += ["Visible (m)", "Fit RMS (mm)", "Confidence"]
    data: list[list[Any]] = [
        [Paragraph(_esc(h), st["head" if i == 0 else "head_r"]) for i, h in enumerate(heads)]
    ]
    by_id = {p.id: p for p in view.pipes}
    for u in analysis.utilities:
        p = by_id[u.id]
        data.append(
            [
                Paragraph(_esc(u.id), st["cell_b"]),
                Paragraph(_num(u.diameter_mm, 0), st["cell_r"]),
                Paragraph(_esc(format_station(u.station)), st["cell_r"]),
                Paragraph(_esc(_num(p.o_mid, 2, signed=True)), st["cell_r"]),
                Paragraph(_num(u.cover, 2), st["cell_r"]),
                Paragraph(_esc(f"{u.crossing_angle_deg:.0f}°"), st["cell_r"]),
                Paragraph(_num(u.visible_length, 2), st["cell_r"]),
                Paragraph(_num(u.rmse * 1000, 1), st["cell_r"]),
                Paragraph(_num(u.confidence * 100, 0, "%"), st["cell_r"]),
            ]
        )
    w = [0.07, 0.09, 0.13, 0.11, 0.1, 0.11, 0.11, 0.14, 0.14]
    return _table(data, [f * _W for f in w])


def _parts(view: TrenchView, analysis: Analysis, st: dict[str, ParagraphStyle]) -> Any:
    """Utility parts: boxes around points the network is sure are utility and no pipe explains."""
    heads = ["ID", "Station", "Offset (m)", "Cover (m)", "L × W × H (m)", "Points"]
    data: list[list[Any]] = [
        [Paragraph(_esc(h), st["head" if i == 0 else "head_r"]) for i, h in enumerate(heads)]
    ]
    for q in analysis.utility_parts:
        offset = float((np.asarray(q.center)[:2] - view.origin_xy) @ view.v)  # as the pipes'
        data.append(
            [
                Paragraph(_esc(q.id), st["cell_b"]),
                Paragraph(_esc(format_station(q.station)), st["cell_r"]),
                Paragraph(_esc(_num(offset, 2, signed=True)), st["cell_r"]),
                Paragraph(_num(q.cover, 2), st["cell_r"]),
                Paragraph(_esc(" × ".join(f"{v:.2f}" for v in q.size)), st["cell_r"]),
                Paragraph(_esc(f"{q.points:,}"), st["cell_r"]),
            ]
        )
    w = [0.1, 0.16, 0.15, 0.14, 0.27, 0.18]
    return _table(data, [f * _W for f in w])


def _qa(analysis: Analysis, st: dict[str, ParagraphStyle]) -> Any:
    if not analysis.qa:
        return Paragraph("No QA checks were run.", st["body"])
    heads = ["Status", "Check", "Value", "Limit", "Finding"]
    data: list[list[Any]] = [[Paragraph(h, st["head"]) for h in heads]]
    data[0][2] = Paragraph("Value", st["head_r"])
    checks: list[QACheck] = sorted(analysis.qa, key=lambda q: _STATUS_ORDER[q.status])
    for q in checks:
        value = _qa_value(q.value, q.unit)
        data.append(
            [
                _Pill(q.status),
                [Paragraph(_esc(q.title), st["cell_b"]), Paragraph(_esc(q.id), st["cell_m"])],
                Paragraph(_esc(value), st["cell_r"]),
                Paragraph(_esc(_qa_limit(q.limit, q.value, q.unit)), st["cell"]),
                Paragraph(_esc(q.message), st["cell"]),
            ]
        )
    w = [0.1, 0.27, 0.11, 0.17, 0.35]
    return _table(data, [f * _W for f in w])


def _coordinates(
    analysis: Analysis, georef: Georeference | None, st: dict[str, ParagraphStyle]
) -> Table:
    c = analysis.cloud
    rows = [
        ("Coordinate reference", c.crs or "Local scan coordinates (not georeferenced)"),
        ("Units", "metres; elevations in the cloud's vertical datum"),
        ("Local offset (x, y, z)", ", ".join(f"{v:,.3f}" for v in c.offset)),
        ("Bounds min (x, y, z)", ", ".join(f"{v:,.3f}" for v in c.bounds_min)),
        ("Bounds max (x, y, z)", ", ".join(f"{v:,.3f}" for v in c.bounds_max)),
    ]
    if georef is not None and analysis.georef is None:
        # A bare transform (no control-point fit to report): what it does and its RMSE.
        rows += [
            ("Georeference", "similarity transform from control points"),
            ("Rotation about z", f"{georef.rotation_deg:.4f}°"),
            ("Scale", f"{georef.scale:.6f}"),
            ("Translation (x, y, z)", ", ".join(f"{v:,.3f}" for v in georef.translation)),
            (
                "Control-point RMSE",
                _num(georef.rmse_m * 1000, 1, "mm")
                if georef.rmse_m is not None
                else "not estimated",
            ),
        ]
        if georef.crs and georef.crs != c.crs:
            rows.append(("Georeference CRS", georef.crs))
    data = [[Paragraph(_esc(k), st["cell_m"]), Paragraph(_esc(v), st["cell"])] for k, v in rows]
    return _table(data, [0.3 * _W, 0.7 * _W], header=False)


def _georeferencing(fit: GeorefFit, st: dict[str, ParagraphStyle]) -> list[Any]:
    """The control-point fit the scan went through: the transform and how well the points
    support it (:meth:`GeorefFit.summary_rows`), one row per control point with its
    residual and leave-one-out check (:meth:`GeorefFit.residual_rows`, points that are not
    "ok" tinted). The same rows as the HTML report and the CLI; the fit's warnings are among
    the analysis warnings (:func:`trenchtwin.georef.attach_georef` copies them there)."""
    status = min(
        (q.status for q in fit.qa_checks()), key=_STATUS_ORDER.__getitem__, default=Status.PASS
    )
    summary = [
        [Paragraph(_esc(k), st["cell_m"]), Paragraph(_esc(v), st["cell"])]
        for k, v in fit.summary_rows()
    ]
    cols = fit.RESIDUAL_COLUMNS
    last = len(cols) - 1
    data: list[list[Any]] = [
        [Paragraph(_esc(h), st["head" if i in (0, last) else "head_r"]) for i, h in enumerate(cols)]
    ]
    tint: list[tuple[Any, ...]] = []
    for r, row in enumerate(fit.residual_rows(), start=1):
        data.append(
            [Paragraph(_esc(row[0]), st["cell_b"])]
            + [Paragraph(_esc(cell), st["cell_r"]) for cell in row[1:last]]
            + [Paragraph(_esc(row[last]), st["cell"])]
        )
        if row[last] != "ok":
            tint.append(("BACKGROUND", (0, r), (-1, r), _STATUS_FILL[Status.WARN]))
    w = [0.2, 0.1, 0.1, 0.1, 0.13, 0.11, 0.26]
    out: list[Any] = [
        Table(
            [[Paragraph("Georeferencing", st["h2"]), _Pill(status)]],
            colWidths=[_W - 30 * mm, 30 * mm],
            style=TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                    *((f"{side}PADDING", (0, 0), (-1, -1), 0) for side in ("LEFT", "RIGHT")),
                ]
            ),
        ),
        _table(summary, [0.3 * _W, 0.7 * _W], header=False),
        Spacer(1, 8),
        _table(data, [f * _W for f in w], extra=tint),
        Spacer(1, 3),
        Paragraph(
            _esc(
                "Residual = map position minus transformed scan position. Check = horizontal "
                "residual of the point when the transform is fitted without it (leave-one-out)."
            ),
            st["caption"],
        ),
    ]
    return out


def _notes(analysis: Analysis, title: str) -> list[str]:
    notes = [
        "The title has characters that the report's built-in font (Western European) cannot "
        "show; they are printed as '?'. The full title is in the document properties of this "
        "PDF."
    ] if _unshowable(title) else []  # fmt: skip
    if _fit_title(title, _TITLE_WIDTH)[2]:
        notes.append(
            "The title is shortened on the first page and in the page headers; the full title "
            "is in the document properties of this PDF."
        )
    return [
        *notes,
        "All values are computed by TrenchTwin from the point cloud alone; no design data or "
        "manual picks are used.",
        "Top and bottom width are wall-to-wall distances at ground and floor level. Depth is the "
        "fitted ground surface minus the trench floor on the axis; min and max depth are the wall "
        "heights, rim to floor. Volume is the gross excavated "
        "volume below the original ground surface; utilities are not subtracted. Cover (tables "
        "and QA) is the fitted ground surface directly above the utility's fitted axis point "
        "minus the crown (top of pipe) there. The cross-section dimensions cover at its "
        "station, from the ground on the trench axis.",
        "Accuracy has been validated against synthetic scenes with exact ground truth only "
        "(docs/BENCHMARK.md); validation against surveyed field trenches is pending. "
        "Treat the figures as a measured record, not as a certified survey.",
    ]


# ---------------------------------------------------------------------------
# Page chrome
# ---------------------------------------------------------------------------


class _Canvas(canvas.Canvas):
    """Canvas that writes the running header and 'Page x of y' once the count is known."""

    header_title = ""
    footer_text = ""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._pages: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._pages.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._pages)
        for state in self._pages:
            self.__dict__.update(state)
            self._chrome(total)
            super().showPage()
        super().save()

    def _chrome(self, total: int) -> None:
        self.saveState()
        self.setFont(_FB, 7)
        self.setFillColor(_ACCENT)
        self.drawString(_MX, _PAGE_H - 11 * mm, "TrenchTwin")
        self.setFont(_F, 7)
        self.setFillColor(_INK2)
        self.drawString(
            _MX + _width("TrenchTwin", 7, _FB) + 4, _PAGE_H - 11 * mm, "As-built report"
        )
        header = _safe(self.header_title)
        if len(header) > 90:
            header = header[:89].rstrip() + "…"
        self.drawRightString(_PAGE_W - _MX, _PAGE_H - 11 * mm, header)
        self.setStrokeColor(_RULE)
        self.setLineWidth(0.5)
        self.line(_MX, _PAGE_H - 12.5 * mm, _PAGE_W - _MX, _PAGE_H - 12.5 * mm)
        self.line(_MX, 12.5 * mm, _PAGE_W - _MX, 12.5 * mm)
        self.drawString(_MX, 8.5 * mm, _safe(self.footer_text))
        self.drawRightString(_PAGE_W - _MX, 8.5 * mm, f"Page {self._pageNumber} of {total}")
        self.restoreState()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def _figure(title: str, drawing: Drawing, caption: str, st: dict[str, ParagraphStyle]) -> Any:
    return KeepTogether(
        [
            Paragraph(_esc(title), st["h2"]),
            drawing,
            Spacer(1, 3),
            Paragraph(_esc(caption), st["caption"]),
        ]
    )


def render_pdf(
    analysis: Analysis,
    *,
    title: str | None = None,
    georef: Georeference | None = None,
    generated_at: _dt.datetime | None = None,
) -> bytes:
    """Return the as-built report as PDF bytes (A4 portrait).

    Args:
        analysis: the analysis to report.
        title: document title (default ``"As-built report"``).
        georef: a bare georeference transform used for the scan, shown with its RMSE when
            the analysis carries no control-point fit. A fit the analysis carries
            (:attr:`Analysis.georef <trenchtwin.model.Analysis.georef>`) is reported in
            full: transform, residuals per control point, leave-one-out checks, warnings.
        generated_at: timestamp printed in the report. When given, the PDF is also
            byte-for-byte reproducible (reportlab's invariant mode).
    """
    doc_title = title or "As-built report"
    stamp = generated_at or _dt.datetime.now(_dt.UTC)
    generated = stamp.strftime("%Y-%m-%d %H:%M") + (
        " UTC" if stamp.utcoffset() == _dt.timedelta(0) else ""
    )
    view = build_view(analysis)
    st = _styles()

    # Page 1 is a self-contained summary (verdict, key figures, plan, profile, measurements);
    # the tall cross-section and the tables follow.
    story: list[Any] = []
    story += _title_block(analysis, doc_title, generated, st)
    story.append(_kpis(analysis, st))
    plan, plan_caption = _plan(view, _W)
    story.append(_figure("Plan", plan, plan_caption, st))
    profile = _profile(view, _W)
    if profile is not None:
        story.append(_figure("Longitudinal profile", profile[0], profile[1], st))
    story.append(
        KeepTogether([Paragraph("Measurements", st["h2"]), _measurements(analysis, view, st)])
    )
    section, section_caption = _section(view, _W)
    story.append(
        _figure(
            f"Cross-section A–A at {format_station(view.section.station)}",
            section,
            section_caption,
            st,
        )
    )
    story += [
        CondPageBreak(40 * mm),
        Paragraph("Utilities", st["h2"]),
        _utilities(view, analysis, st),
    ]
    if analysis.utility_parts:
        story += [
            CondPageBreak(40 * mm),
            Paragraph("Utility parts", st["h2"]),
            Paragraph(
                "Boxes around points the segmentation network is sure are utility and that no "
                "fitted pipe explains: fittings, valve bodies, structures or pipe stretches no "
                "cylinder fits.",
                st["body"],
            ),
            _parts(view, analysis, st),
        ]
    story += [CondPageBreak(40 * mm), Paragraph("Quality assurance", st["h2"]), _qa(analysis, st)]
    if analysis.warnings:
        story.append(Paragraph("Warnings", st["h2"]))
        story += [Paragraph(_esc(f"• {w}"), st["body"]) for w in analysis.warnings]
    coords = _coordinates(analysis, georef, st)
    notes = [Paragraph(_esc(n), st["note"]) for n in _notes(analysis, doc_title)]
    story.append(KeepTogether([Paragraph("Coordinate reference", st["h2"]), coords]))
    if analysis.georef is not None:
        story.append(KeepTogether(_georeferencing(analysis.georef, st)))
    story.append(KeepTogether([Paragraph("Method and limits", st["h2"]), *notes]))

    buf = io.BytesIO()
    doc = BaseDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=_MX,
        rightMargin=_MX,
        topMargin=_MT,
        bottomMargin=_MB,
        title=doc_title,  # the metadata is Unicode (UTF-16): the title in full
        author="TrenchTwin",
        subject="Trench as-built report: geometry, utilities, QA",
        creator=f"TrenchTwin {analysis.version}",
        invariant=1 if generated_at is not None else 0,
    )
    no_pad = {f"{side}Padding": 0 for side in ("left", "right", "top", "bottom")}
    frame = Frame(_MX, _MB, _W, _PAGE_H - _MT - _MB, id="body", **no_pad)
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame])])

    class _DocCanvas(_Canvas):
        header_title = doc_title
        footer_text = (
            f"Generated {generated} · TrenchTwin {analysis.version} · measured from a "
            "point cloud; accuracy validated on synthetic scenes only"
        )

    doc.build(story, canvasmaker=_DocCanvas)
    return buf.getvalue()
