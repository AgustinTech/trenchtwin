"""As-built DXF drawing (AutoCAD R2018, metres, world coordinates) via ezdxf.

Modelspace holds a 2-D plan of the trench at elevation 0 (top edge, floor
edge, axis with stations, pipes, section cut line, dimensions, labels and a
north arrow), the cross-section A-A as a block reference beside the plan, a
title block with the measurements and the QA result, and the true 3-D geometry
(top edge, invert line, pipe axes at their measured elevations) on separate
``TT_3D_*`` layers, so the file serves both drafting and 3-D/BIM use.
"""

from __future__ import annotations

import io
import itertools
import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

import ezdxf
import numpy as np
import numpy.typing as npt
from ezdxf import bbox, disassemble, path, zoom
from ezdxf.document import Drawing
from ezdxf.entities import DXFEntity, MText, Text
from ezdxf.enums import TextEntityAlignment
from ezdxf.layouts import BaseLayout
from ezdxf.math import BoundingBox, Vec3
from ezdxf.tools.text import plain_text, unified_alignment

from trenchtwin.asbuilt import (
    Box,
    Clearance,
    Disc,
    PipeView,
    SectionView,
    Segment,
    TrenchView,
    build_view,
    cover_value_box,
    format_station,
    inside_convex,
    place_pipe_label,
    station_marks,
)
from trenchtwin.model import Analysis, FloatArray, Status, UtilityPart

__all__ = ["DXF_LAYERS", "SECTION_BLOCK", "section_text_height", "station_step", "to_dxf"]

#: Layer name -> (ACI colour, linetype, lineweight in 1/100 mm, description).
DXF_LAYERS: dict[str, tuple[int, str, int, str]] = {
    "TT_TRENCH_TOP": (7, "Continuous", 50, "Trench top edge (plan)"),
    "TT_TRENCH_FLOOR": (8, "DASHED", 25, "Trench floor edge (plan, hidden)"),
    "TT_AXIS": (1, "CENTER", 18, "Trench axis"),
    "TT_STATIONS": (7, "Continuous", 18, "Station ticks and labels"),
    "TT_PIPE": (5, "Continuous", 35, "Pipe outlines (plan and section)"),
    "TT_PIPE_AXIS": (5, "CENTER", 18, "Pipe axes (plan)"),
    "TT_PIPE_HATCH": (5, "Continuous", 13, "Pipes cut by the section"),
    "TT_PARTS": (4, "Continuous", 25, "Utility part footprints (plan)"),
    "TT_SECTION": (7, "Continuous", 50, "Cross-section profile"),
    "TT_SECTION_POINTS": (8, "Continuous", 13, "Scanned points in the section slice"),
    "TT_SECTION_MARK": (1, "DASHDOT", 35, "Section cut line in plan"),
    "TT_DIMENSIONS": (3, "Continuous", 18, "Dimensions"),
    "TT_TEXT": (7, "Continuous", 18, "Labels"),
    "TT_TITLE": (7, "Continuous", 25, "Title block and north arrow"),
    "TT_3D_TRENCH": (6, "Continuous", 18, "3-D top edge and invert line, true elevations"),
    "TT_3D_PIPES": (5, "Continuous", 18, "3-D pipe axes, true elevations"),
    "TT_3D_PARTS": (4, "Continuous", 18, "3-D utility part boxes, true elevations"),
}
SECTION_BLOCK = "TT_SECTION_A"
_DIMSTYLE = "TT"
_MAX_QA_LINES = 12
#: Title block rows: characters per row, and rows for the list of utilities at most (the
#: section block lists every utility).
_TITLE_ROW_CHARS = 110
_MAX_UTILITY_LINES = 6
_STATUS_ORDER = {Status.FAIL: 0, Status.WARN: 1, Status.PASS: 2}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _clean(text: object, limit: int = 160) -> str:
    """Single-line printable TEXT content (no control characters)."""
    out = re.sub(r"[\x00-\x1f\x7f]", " ", str(text))
    out = " ".join(out.split())
    # A cut never ends in the middle of an escape (see _literal): "^." would be a control code.
    return out if len(out) <= limit else out[: limit - 3].rstrip("%^") + "..."


def _literal(text: object) -> str:
    """``text`` as it must be written into a DXF TEXT to be shown as is.

    CAD programs read ``%%`` codes (``%%u`` underline, ``%%c`` diameter...) and caret
    notation (``^J``) in TEXT content. Names and messages from outside the drawing code
    (the title, utility ids, QA messages) go through here: a ``%`` next to another ``%``
    becomes ``%%%`` (a literal percent sign) and ``^`` becomes ``^ `` (a literal caret).
    """
    out = re.sub(r"%(?=%)|(?<=%)%", "%%%", str(text))
    return out.replace("^", "^ ")


def _readable_deg(dx: float, dy: float) -> float:
    """Rotation (degrees) along (dx, dy) that never reads upside down."""
    ang = math.degrees(math.atan2(dy, dx))
    if ang > 90.0 + 1e-9:
        ang -= 180.0
    elif ang <= -90.0 + 1e-9:
        ang += 180.0
    return ang


def _xy(p: FloatArray) -> tuple[float, float]:
    return float(p[0]), float(p[1])


#: Shown for a value that is not a finite number (a degenerate measurement).
_NO_VALUE = "\u2014"


def _fmt(value: float, decimals: int = 2, unit: str = "") -> str:
    """``1.20 m``; a value that is not finite is :data:`_NO_VALUE` (never ``nan`` or ``inf``)."""
    v = float(value)
    if not math.isfinite(v):
        return _NO_VALUE
    if round(v, decimals) == 0:
        v = 0.0  # no "-0.00"
    return f"{v:.{decimals}f} {unit}" if unit else f"{v:.{decimals}f}"


def _signed(value: float, decimals: int = 2) -> str:
    """``+0.25`` / ``-0.28``; a value that rounds to zero is ``0.00`` (never ``-0.00``)."""
    if not math.isfinite(value):
        return _NO_VALUE
    if round(value, decimals) == 0:
        return f"{0.0:.{decimals}f}"
    return f"{value:+.{decimals}f}"


def _text_length(text: str, height: float) -> float:
    """Generous estimate of the rendered length of single-line ``text`` (sans-serif font)."""
    return 0.68 * height * len(text)


#: Upper estimate of the advance width of a character, as a fraction of the text height,
#: for keeping labels clear and for the drawing extents. TEXT uses the Standard style
#: ("txt"): each CAD program draws it with its own font, from a stroke font close to
#: monospace to a sans-serif TrueType (Arial digits: 0.78). One cap height per character,
#: ezdxf's own monospace measure, covers them all.
_CHAR_WIDTH_MAX = 1.0


def _text_corners(entity: Text | MText) -> list[Vec3]:
    """Corners of a TEXT or MTEXT entity, estimated without font files (generously)."""
    if isinstance(entity, MText):
        lines = [str(t) for t in entity.plain_text(split=True)]
        cap = float(entity.dxf.char_height)
        spacing = float(entity.dxf.get("line_spacing_factor", 1.0))
        height = cap * (1.0 + (len(lines) - 1) * 5.0 / 3.0 * spacing)
        descender = 0.0
        insert = Vec3(entity.dxf.insert)
        angle = math.radians(entity.get_rotation())
    else:
        lines = [plain_text(entity.dxf.text)]
        cap = height = float(entity.dxf.height)
        descender = 0.3 * cap
        _, p1, _ = entity.get_placement()
        insert = Vec3(entity.ocs().to_wcs(Vec3(p1)))
        angle = math.radians(float(entity.dxf.rotation))
    width = max((_CHAR_WIDTH_MAX * cap * len(t) for t in lines), default=0.0)
    if width <= 0.0:
        return []
    halign, valign = unified_alignment(entity)
    x0 = -0.5 * width * halign  # left, center, right
    y0 = {
        0: -descender,  # baseline
        1: 0.0,  # bottom
        3: -height - descender,  # top
    }.get(valign, -0.5 * height - descender)  # middle
    c, s = math.cos(angle), math.sin(angle)
    return [
        insert + Vec3(x * c - y * s, x * s + y * c, 0.0)
        for x in (x0, x0 + width)
        for y in (y0, y0 + height + descender)
    ]


def _extents(entities: Iterable[DXFEntity], cache: bbox.Cache | None = None) -> BoundingBox:
    """Bounding box of ``entities``, blocks and dimensions included, with text estimated.

    ``ezdxf.bbox`` measures TEXT and MTEXT with the fonts installed on the host: it loads
    (or first builds) a font cache, logs a warning for every text where there are no fonts
    (the python:3.12-slim image) and makes the layout (where the section block and the
    title block go) and the header extents depend on the host. Text is estimated here
    instead (:data:`_CHAR_WIDTH_MAX`), so the drawing is the same everywhere.
    """
    box = BoundingBox()
    rest: list[DXFEntity] = []
    for entity in disassemble.recursive_decompose(entities):
        if isinstance(entity, Text | MText):  # Text covers ATTRIB and ATTDEF
            box.extend(_text_corners(entity))
        else:
            rest.append(entity)
    other = bbox.extents(rest, cache=cache)
    if other.has_data:
        box.extend([other.extmin, other.extmax])
    return box


def _upright(
    p1: FloatArray, p2: FloatArray, distance: float
) -> tuple[FloatArray, FloatArray, float]:
    """Order the points of an aligned dimension so that its text never reads upside down.

    ezdxf writes the text along p1 -> p2 and puts the dimension line ``distance`` to the
    left of that direction; swapping the points and the sign keeps the same line.
    """
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    if dx < -1e-9 or (abs(dx) <= 1e-9 and dy < 0):
        return p2, p1, -distance
    return p1, p2, distance


class _Sheet:
    """Thin wrapper that tags every entity with a layer and keeps text sizes in one place."""

    def __init__(self, layout: BaseLayout, th: float) -> None:
        self.layout = layout
        self.th = th

    def text(
        self,
        text: str,
        xy: tuple[float, float],
        *,
        layer: str = "TT_TEXT",
        height: float | None = None,
        rotation: float = 0.0,
        align: TextEntityAlignment = TextEntityAlignment.LEFT,
    ) -> None:
        entity = self.layout.add_text(
            _clean(text),
            height=height or self.th,
            rotation=rotation,
            dxfattribs={"layer": layer},
        )
        entity.set_placement(xy, align=align)

    def line(self, a: Sequence[float], b: Sequence[float], layer: str) -> None:
        self.layout.add_line(tuple(a), tuple(b), dxfattribs={"layer": layer})

    def poly(self, pts: Iterable[Sequence[float]], layer: str, *, close: bool = False) -> None:
        self.layout.add_lwpolyline(
            [(float(p[0]), float(p[1])) for p in pts],
            format="xy",
            close=close,
            dxfattribs={"layer": layer},
        )


def _dim_override(th: float) -> dict[str, Any]:
    return {"dimtxt": th, "dimasz": 0.8 * th, "dimexe": 0.6 * th, "dimexo": 0.4 * th}


def _setup_document(th: float) -> Drawing:
    doc = ezdxf.new("R2018", setup=True, units=6)  # 6 = metres
    doc.header["$MEASUREMENT"] = 1  # metric
    doc.header["$LUNITS"] = 2  # decimal
    doc.header["$LUPREC"] = 3
    # setup=True linetype patterns are ~5 units long; scale them to the drawing.
    doc.header["$LTSCALE"] = round(4.0 * th / 5.08, 4)
    for name, (color, linetype, lineweight, description) in DXF_LAYERS.items():
        layer = doc.layers.add(name, color=color, linetype=linetype, lineweight=lineweight)
        layer.description = description
        if name.startswith("TT_3D_"):
            layer.off()  # coincides with the plan in top view; switch on for 3-D use
    style = doc.dimstyles.duplicate_entry("EZDXF", _DIMSTYLE)
    style.dxf.dimlfac = 1.0  # EZDXF measures metres in centimetres; we label metres
    style.dxf.dimdec = 2
    style.dxf.dimzin = 0  # keep trailing zeros: 1.20 m, not 1.2 m
    style.dxf.dimtad = 1  # text above the dimension line
    style.dxf.dimblk = ""  # closed filled arrows
    style.dxf.dimtxt = th
    style.dxf.dimasz = 0.8 * th
    style.dxf.dimgap = 0.25 * th
    style.dxf.dimexe = 0.6 * th
    style.dxf.dimexo = 0.4 * th
    style.dxf.dimtxsty = "OpenSans"
    return doc


def _capsule(a: FloatArray, b: FloatArray, r: float) -> list[tuple[float, float, float]] | None:
    """Closed outline (x, y, bulge) of a 2-D capsule around segment a-b; None if a == b."""
    d = b - a
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return None
    d /= n
    nrm = np.array([-d[1], d[0]]) * r
    # Clockwise ring: straight top, semicircle round b, straight bottom, semicircle round a.
    return [
        (*_xy(a + nrm), 0.0),
        (*_xy(b + nrm), -1.0),
        (*_xy(b - nrm), 0.0),
        (*_xy(a - nrm), -1.0),
    ]


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def _plan(
    sheet: _Sheet, view: TrenchView, outline: FloatArray, parts: Sequence[UtilityPart] = ()
) -> None:
    th, L = sheet.th, view.length
    wt2, wb2 = 0.5 * view.width_top, 0.5 * view.width_bottom

    def w(s: float, o: float) -> tuple[float, float]:
        return _xy(view.world_xy(s, o))

    def rect(half: float) -> list[tuple[float, float]]:
        return [w(0.0, -half), w(L, -half), w(L, half), w(0.0, half)]

    # The top edge is the analysis outline itself (same polygon as the GeoJSON).
    ring = outline[:, :2] if outline.ndim == 2 and len(outline) >= 4 else None
    if ring is not None and np.isfinite(ring).all():
        if np.allclose(ring[0], ring[-1]):
            ring = ring[:-1]
        sheet.poly(ring + view.offset[:2], "TT_TRENCH_TOP", close=True)
    else:
        sheet.poly(rect(wt2), "TT_TRENCH_TOP", close=True)
    if abs(wt2 - wb2) > 0.0025:
        sheet.poly(rect(wb2), "TT_TRENCH_FLOOR", close=True)
    sheet.line(w(-2.0 * th, 0.0), w(L + 2.0 * th, 0.0), "TT_AXIS")

    # Stations: ticks on the axis, labels along the axis on the right (-v) side.
    rot = _readable_deg(float(view.u[0]), float(view.u[1]))
    step, decimals = station_step(L, 0.8 * th)
    label_o = -(view.half_lateral + 1.8 * th)
    sa = view.section.station
    marks = station_marks(L, step, decimals, lambda text: _text_length(text, 0.8 * th), 0.5 * th)
    for s, label in marks:
        sheet.line(w(s, -0.6 * th), w(s, 0.6 * th), "TT_STATIONS")
        if label is None or abs(s - sa) < 0.5 * _text_length(label, 0.8 * th) + 0.3 * th:
            continue  # no room, or the section cut line would run through it (A-A names it)
        sheet.text(
            label,
            w(s, label_o),
            layer="TT_STATIONS",
            height=0.8 * th,
            rotation=rot,
            align=TextEntityAlignment.MIDDLE_CENTER,
        )

    for p in view.pipes:
        _plan_pipe(sheet, view, p)
    for part in parts:  # drawn before the pipe labels, which keep clear of them
        sheet.poly(part.corners[:4, :2] + view.offset[:2], "TT_PARTS", close=True)

    # Section cut line A-A with its letters outside the trench.
    # The letters sit beyond the station labels (-v) and the length dimension (+v).
    hl = view.half_lateral
    sheet.line(w(sa, -(hl + 3.3 * th)), w(sa, hl + 4.9 * th), "TT_SECTION_MARK")
    for o in (-(hl + 4.3 * th), hl + 5.8 * th):
        sheet.text(
            "A",
            w(sa, o),
            layer="TT_SECTION_MARK",
            height=1.4 * th,
            rotation=rot,
            align=TextEntityAlignment.MIDDLE_CENTER,
        )

    # Dimensions: length along the left (+v) side, top width before station 0.
    lo, _ = view.station_range
    if L > 1e-3:
        _aligned_dim(
            sheet,
            view.world_xy(0.0, wt2),
            view.world_xy(L, wt2),
            view.half_lateral - wt2 + 3.0 * th,
            keep_clear_of=view.world_xy(sa, wt2),
        )
    if wt2 > 1e-3:
        _aligned_dim(
            sheet,
            view.world_xy(0.0, -wt2),
            view.world_xy(0.0, wt2),
            (0.0 - lo) + 3.0 * th,
        )

    # Pipe labels last, each clear of everything drawn so far (labels placed before it too).
    _plan_pipe_labels(sheet, view)


def _aligned_dim(
    sheet: _Sheet,
    p1: FloatArray,
    p2: FloatArray,
    distance: float,
    *,
    keep_clear_of: FloatArray | None = None,
) -> None:
    """Aligned dimension of p1-p2, its line ``distance`` to the left of p1 -> p2.

    The text always reads upright. When it does not fit between the arrows it is written
    beyond the ``p2`` end (callers pass the end with free space as p2). With
    ``keep_clear_of`` (a point on the measured line, e.g. where the section cut crosses
    it) the text is moved along the dimension line so that the cut line does not run
    through it.
    """
    th = sheet.th
    p2_arr = np.asarray(p2, float)
    a, b, dist = _upright(np.asarray(p1, float), p2_arr, distance)
    swapped = a is p2_arr
    dim = sheet.layout.add_aligned_dim(
        p1=_xy(a),
        p2=_xy(b),
        distance=dist,
        text="<> m",
        dimstyle=_DIMSTYLE,
        override=_dim_override(th),
        dxfattribs={"layer": "TT_DIMENSIONS"},
    )
    length = float(np.linalg.norm(b - a))
    if length > 1e-9:
        d = (b - a) / length
        text_len = _text_length(f"{length:.2f} m", th)
        half = 0.5 * text_len + 0.5 * th
        t_new: float | None = None
        if text_len + 2.0 * 0.8 * th > length:
            # No room between the arrows: write it beyond the p2 end, as drafters do.
            beyond = 0.5 * text_len + 0.8 * th
            t_new = -beyond if swapped else length + beyond
        elif keep_clear_of is not None:
            t_cut = float((np.asarray(keep_clear_of, float) - a) @ d)
            if abs(t_cut - 0.5 * length) < half:
                fits = [t for t in (t_cut - half, t_cut + half) if half <= t <= length - half]
                if fits:
                    t_new = min(fits, key=lambda t: abs(t - 0.5 * length))
        if t_new is not None:
            left = np.array([-d[1], d[0]])
            # Where ezdxf would put it (above the line: dimtad=1), shifted along the line.
            at = a + d * t_new + left * (dist + 0.25 * th + 0.5 * th)
            dim.set_location(_xy(at), leader=False)
    dim.render()


def station_step(length: float, text_height: float) -> tuple[float, int]:
    """Station label spacing and decimals so that ``0+000`` labels never touch.

    A label is about ``0.7 * height`` per character (the CAD fonts are wider
    than that only for capitals); one and a half label widths are kept free.
    """
    for step in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
        decimals = 0 if step >= 1 else 1
        chars = 5 + (decimals + 1 if decimals else 0)
        if step >= 1.5 * 0.7 * text_height * chars and length / step <= 10:
            return step, decimals
    return 100.0, 0


def _plan_pipe(sheet: _Sheet, view: TrenchView, p: PipeView) -> None:
    """Pipe outline (a band, or a circle when it is seen end-on) and its axis."""
    a = view.world_xy(p.s0, p.o0)
    b = view.world_xy(p.s1, p.o1)
    sheet.line(_xy(a), _xy(b), "TT_PIPE_AXIS")
    ring = _capsule(a, b, p.radius)
    if ring is None:
        sheet.layout.add_circle(_xy(a), p.radius, dxfattribs={"layer": "TT_PIPE"})
    else:
        sheet.layout.add_lwpolyline(ring, format="xyb", close=True, dxfattribs={"layer": "TT_PIPE"})


def plan_pipe_label(p: PipeView) -> str:
    """Plan label of a pipe: id, diameter and cover (``%%c`` is CAD's diameter sign)."""
    return _clean(
        f"{_literal(p.id)} %%c{_fmt(p.diameter_mm, 0, 'mm')} cover {_fmt(p.cover, 2, 'm')}"
    )


def _segments_meet_boxes(segs: FloatArray, boxes: FloatArray) -> npt.NDArray[np.bool_]:
    """(N, M) whether segment i meets box j (Liang-Barsky clipping, vectorised).

    ``segs`` is (N, 4) as x0, y0, x1, y1; ``boxes`` is (M, 4) as x0, y0, x1, y1.
    """
    x0, y0 = segs[:, 0, None], segs[:, 1, None]
    dx, dy = segs[:, 2, None] - x0, segs[:, 3, None] - y0
    bx0, by0, bx1, by1 = (boxes[None, :, k] for k in range(4))
    p = np.stack(np.broadcast_arrays(-dx, dx, -dy, dy))  # (4, N, M)
    q = np.stack(np.broadcast_arrays(x0 - bx0, bx1 - x0, y0 - by0, by1 - y0))
    parallel = p == 0.0
    t = q / np.where(parallel, 1.0, p)
    t0 = np.max(np.where(p < 0.0, t, 0.0), axis=0)
    t1 = np.min(np.where(p > 0.0, t, 1.0), axis=0)
    return np.asarray(~np.any(parallel & (q < 0.0), axis=0) & (t0 <= t1))


def _point_to_segment(px: Any, py: Any, x0: Any, y0: Any, x1: Any, y1: Any) -> FloatArray:
    """Distance from points to segments, elementwise with numpy broadcasting."""
    dx, dy = x1 - x0, y1 - y0
    n2 = dx * dx + dy * dy
    t = np.clip(((px - x0) * dx + (py - y0) * dy) / np.where(n2 > 0.0, n2, 1.0), 0.0, 1.0)
    return np.asarray(np.hypot(x0 + t * dx - px, y0 + t * dy - py), dtype=np.float64)


def _segment_to_segments(seg: Segment, segs: FloatArray) -> FloatArray:
    """Distance from one segment to each of the (M, 4) segments (0 where they cross)."""
    ax0, ay0, ax1, ay1 = seg
    bx0, by0, bx1, by1 = segs.T

    def side(px: Any, py: Any, qx: Any, qy: Any, rx: Any, ry: Any) -> Any:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    cross = (side(ax0, ay0, ax1, ay1, bx0, by0) * side(ax0, ay0, ax1, ay1, bx1, by1) < 0.0) & (
        side(bx0, by0, bx1, by1, ax0, ay0) * side(bx0, by0, bx1, by1, ax1, ay1) < 0.0
    )
    dist = np.min(
        np.stack(
            [
                _point_to_segment(ax0, ay0, bx0, by0, bx1, by1),
                _point_to_segment(ax1, ay1, bx0, by0, bx1, by1),
                _point_to_segment(bx0, by0, ax0, ay0, ax1, ay1),
                _point_to_segment(bx1, by1, ax0, ay0, ax1, ay1),
            ]
        ),
        axis=0,
    )
    return np.asarray(np.where(cross, 0.0, dist), dtype=np.float64)


class _PlanClearance:
    """What a plan label must keep clear of, in the trench frame (station, offset): the text
    of the plan (stations, section letters, dimension values, labels placed so far), its
    lines (trench edges, axis, ticks, cut line, dimension lines, leaders) and the pipe
    bodies (capsules around their axes). Every test keeps ``pad`` of white space around a
    label. The tests are vectorised: a long trench has hundreds of segments, a crowded one
    a thousand candidate spots.
    """

    def __init__(self, pad: float, pipes: Sequence[PipeView]) -> None:
        self.pad = pad
        self.boxes = np.zeros((0, 4))
        #: Boxes only labels keep clear of (a leader may cross them): the row of stations.
        self.bands = np.zeros((0, 4))
        self.segments = np.zeros((0, 4))
        #: Pipe axes (M, 4) and radii (M,).
        self.axes = np.array([(p.s0, p.o0, p.s1, p.o1) for p in pipes], dtype=np.float64)
        self.axes = self.axes.reshape(-1, 4)
        self.radii = np.array([p.radius for p in pipes], dtype=np.float64)

    def add_box(self, box: Box) -> None:
        self.boxes = np.vstack([self.boxes, box])

    def add_segments(self, segs: FloatArray) -> None:
        self.segments = np.vstack([self.segments, np.asarray(segs, dtype=np.float64)])

    def free(self, boxes: FloatArray) -> npt.NDArray[np.bool_]:
        """(K,) whether each of the (K, 4) ``boxes`` (with the pad) meets no text, no line
        and no pipe body."""
        b = np.asarray(boxes, dtype=np.float64) + np.array([-1.0, -1.0, 1.0, 1.0]) * self.pad
        o = np.vstack([self.boxes, self.bands])
        hit = np.any(
            (o[:, None, 0] < b[None, :, 2])
            & (b[None, :, 0] < o[:, None, 2])
            & (o[:, None, 1] < b[None, :, 3])
            & (b[None, :, 1] < o[:, None, 3]),
            axis=0,
        )
        if len(self.segments):
            hit |= _segments_meet_boxes(self.segments, b).any(axis=0)
        if len(self.axes):
            hit |= (self._box_to_axes(b) < self.radii[:, None]).any(axis=0)
        return np.asarray(~hit)

    def _box_to_axes(self, b: FloatArray) -> FloatArray:
        """(M, K) distance from each pipe axis to each box (0 where they meet)."""
        x0, y0, x1, y1 = (self.axes[:, k, None] for k in range(4))
        bx0, by0, bx1, by1 = (b[None, :, k] for k in range(4))
        ends = [
            np.hypot(
                np.maximum(np.maximum(bx0 - ex, ex - bx1), 0.0),
                np.maximum(np.maximum(by0 - ey, ey - by1), 0.0),
            )
            for ex, ey in ((x0, y0), (x1, y1))
        ]
        corners = [
            _point_to_segment(cx, cy, x0, y0, x1, y1) for cx in (bx0, bx1) for cy in (by0, by1)
        ]
        meet = _segments_meet_boxes(self.axes, b)
        return np.asarray(
            np.where(meet, 0.0, np.min(np.stack(ends + corners), axis=0)), dtype=np.float64
        )

    def leaders_clear_of_text(self, segs: FloatArray) -> npt.NDArray[np.bool_]:
        """(N,) whether each of the (N, 4) leader lines crosses no text (lines it may)."""
        if not len(self.boxes):
            return np.ones(len(segs), dtype=bool)
        return np.asarray(~_segments_meet_boxes(segs, self.boxes).any(axis=1))

    def leader_clear_of_pipes(self, seg: Segment, own: int) -> bool:
        """Whether a leader keeps clear of every pipe but its own (index ``own``)."""
        if len(self.axes) < 2:
            return True
        clearance = _segment_to_segments(seg, self.axes) - self.radii - self.pad
        clearance[own] = np.inf
        return bool((clearance >= 0.0).all())


def _plan_clearance(
    layout: BaseLayout, view: TrenchView, pad: float, chord: float
) -> _PlanClearance:
    """Everything drawn in ``layout`` so far as a :class:`_PlanClearance` in the trench frame:
    text as boxes (estimated like the drawing extents), the row of station labels as a band
    no label may enter, every other entity (dimensions decomposed) as its outline flattened
    to segments of at most ``chord`` deviation, and the pipes as their exact bodies (their
    outlines are left out: a leader starts on one)."""
    clear = _PlanClearance(pad, view.pipes)
    origin = view.offset[:2] + view.origin_xy

    def frame(xy: FloatArray) -> FloatArray:
        rel = np.asarray(xy, dtype=np.float64)[:, :2] - origin
        return np.c_[rel @ view.u, rel @ view.v]

    segs: list[FloatArray] = []
    stations: list[FloatArray] = []
    for entity in disassemble.recursive_decompose(layout):
        if entity.dxf.get("layer") in ("TT_PIPE", "TT_PIPE_AXIS"):
            continue
        if isinstance(entity, Text | MText):
            corners = _text_corners(entity)
            if corners:
                so = frame(np.array([(c.x, c.y) for c in corners]))
                clear.add_box((*so.min(axis=0), *so.max(axis=0)))
                if entity.dxf.get("layer") == "TT_STATIONS":
                    stations.append(so[:, 1])
            continue
        try:
            outline = path.make_path(entity)
        except TypeError:  # POINT and other entities without an outline
            continue
        pts = np.array([(v.x, v.y) for v in outline.flattening(chord)], dtype=np.float64)
        if len(pts) >= 2:
            so = frame(pts)
            segs.append(np.c_[so[:-1], so[1:]])
    if segs:
        clear.add_segments(np.vstack(segs))
    if stations:
        # A label in the row of station labels (between two of them) would read as one.
        o = np.concatenate(stations)
        clear.bands = np.array([(-np.inf, float(np.min(o)), np.inf, float(np.max(o)))])
    return clear


#: Station parameters along a longitudinal pipe tried for its label, in order.
_PLAN_LABEL_T = (0.25, 0.75, 0.5, 0.125, 0.875, 0.375, 0.625)
#: Gaps between a pipe and a label beside it, in label text heights.
_PLAN_LABEL_GAPS = (0.45, 1.0)
#: Rows of labels outside the trench on each side at most, and spots tested at a time.
_PLAN_MAX_ROWS = 8
_PLAN_BATCH = 96


def _plan_label_spots(
    view: TrenchView, p: PipeView, w: float, below: float, above: float, rows: int, h: float
) -> Iterable[tuple[float, float, tuple[float, float] | None]]:
    """Candidate centres (station, offset) of the label of ``p`` in order of preference, each
    with the point of the pipe its leader starts from (None: beside the pipe, no leader).

    First beside the pipe (a longitudinal pipe: either side, at its quarter points, then
    further along; a transverse pipe: up- or down-station of it, at several offsets), then
    in rows outside the trench, on the pipe's own side first (a leader across the trench
    would be hard to follow), tied to it by a leader.
    """
    ds, do = p.s1 - p.s0, p.o1 - p.o0
    own = 1.0 if p.o_mid >= 0.0 else -1.0
    half = {1.0: below, -1.0: above}  # from the centre to the box edge facing the pipe
    sa = view.section.station
    if p.is_longitudinal:
        cos_a = max(abs(ds) / max(math.hypot(ds, do), 1e-9), 0.5)
        r_o = p.radius / cos_a  # half thickness of the band across the trench
        ts = sorted(_PLAN_LABEL_T[:2], key=lambda t: -abs(p.s0 + t * ds - sa))
        ts += list(_PLAN_LABEL_T[2:])
        pts = [(p.s0 + t * ds, p.o0 + t * do) for t in ts]
        for gap in _PLAN_LABEL_GAPS:
            for s, o in pts:
                for side in (own, -own):
                    yield s, o + side * (r_o + gap * h + half[side]), None
        for side in (own, -own):
            for k in range(rows):
                co = side * (view.half_lateral + (0.6 + 1.7 * k) * h + half[side])
                for shift in _shifts(w, h):
                    for s, o in pts:
                        yield s + shift, co, (s, o + side * r_o)
        return
    sin_a = max(abs(do) / max(math.hypot(ds, do), 1e-9), 0.5)
    r_s = p.radius / sin_a  # half thickness of the band along the trench
    lo_o, hi_o = min(p.o0, p.o1), max(p.o0, p.o1)

    def s_at(o: float) -> float:
        return p.s_mid if abs(do) < 1e-9 else p.s0 + (o - p.o0) * ds / do

    wt = view.width_top
    offsets = [min(max(f * wt, lo_o), hi_o) for f in (0.25, -0.25, 0.375, -0.375, 0.125, -0.125)]
    for gap in _PLAN_LABEL_GAPS:
        for o in offsets:
            for side in (1.0, -1.0):  # up-station first
                yield s_at(o) + side * (r_s + gap * h + 0.5 * w), o, None
    for side in (1.0, -1.0):
        o_end = hi_o if side > 0 else lo_o
        for k in range(rows):
            co = side * (view.half_lateral + (0.6 + 1.7 * k) * h + half[side])
            for shift in _shifts(w, h):
                yield s_at(o_end) + shift, co, (s_at(o_end), o_end + side * p.radius)


def _shifts(w: float, h: float) -> list[float]:
    """Along-trench shifts of a label outside the trench from the point it labels: none
    first, then by half a label and more either way (its leader then runs at a slant
    around what is in the way)."""
    step = 0.5 * w + h
    return [0.0] + [sign * k * step for k in (1, 2, 3, 4) for sign in (1.0, -1.0)]


def _plan_pipe_labels(sheet: _Sheet, view: TrenchView) -> None:
    """Label every pipe in the plan, clear of everything drawn and of each other.

    Labels are written along the trench axis (like the stations), beside their pipe when
    there is room, else outside the trench with a leader line to the pipe. Text is
    measured at one cap height per character (:data:`_CHAR_WIDTH_MAX`), so it stays clear
    with any CAD font. Should no spot be free, the label goes beyond everything on the
    pipe's side.
    """
    if not view.pipes:
        return
    h = 0.8 * sheet.th
    clear = _plan_clearance(sheet.layout, view, pad=0.25 * h, chord=0.05 * h)
    rot = _readable_deg(float(view.u[0]), float(view.u[1]))
    up = math.cos(math.radians(rot)) * view.u[0] + math.sin(math.radians(rot)) * view.u[1] > 0
    # Box of a MIDDLE_CENTER text around its anchor across the trench: TEXT descends 0.3 h
    # below its baseline; written down-station, the text's "down" is the frame's +offset.
    below, above = (0.8 * h, 0.5 * h) if up else (0.5 * h, 0.8 * h)
    rows = min(len(view.pipes) + 2, _PLAN_MAX_ROWS)
    for i, p in enumerate(view.pipes):
        text = plan_pipe_label(p)
        w = _CHAR_WIDTH_MAX * h * len(plain_text(text))  # as written: plan_pipe_label is clean
        placed: tuple[Box, Segment | None] | None = None
        # Beside the pipe in order of preference, else the shortest leader first.
        boxes: list[Box] = []
        leaders: list[Segment | None] = []
        for cs, co, start in _plan_label_spots(view, p, w, below, above, rows, h):
            box = (cs - 0.5 * w, co - below, cs + 0.5 * w, co + above)
            boxes.append(box)
            if start is None:
                leaders.append(None)
            else:  # the leader ends on the near edge of the label
                end = (min(max(start[0], box[0]), box[2]), min(max(start[1], box[1]), box[3]))
                leaders.append((*start, *end))
        order = sorted(
            range(len(boxes)),
            key=lambda k: 0.0 if (ld := leaders[k]) is None else math.dist(ld[:2], ld[2:]),
        )
        # A leader crosses neither text nor other pipes; failing that it may cross pipes
        # (out of a bundle), and last of all text. Spots are tested in batches, in order.
        free: list[int] = []  # spots whose leader crosses no text
        for n in range(0, len(order), _PLAN_BATCH):
            batch = order[n : n + _PLAN_BATCH]
            ok = clear.free(np.array([boxes[k] for k in batch]))
            segs = np.array([leaders[k] or (0.0, 0.0, 0.0, 0.0) for k in batch])
            ok &= clear.leaders_clear_of_text(segs) | np.array([leaders[k] is None for k in batch])
            for k in itertools.compress(batch, ok):
                free.append(k)
                ld = leaders[k]
                if ld is None or clear.leader_clear_of_pipes(ld, i):
                    placed = boxes[k], ld
                    break
            if placed is not None:
                break
        if placed is None and free:  # out of a bundle: the leader crosses other pipes
            placed = boxes[free[0]], leaders[free[0]]
        if placed is None:  # a free spot whose leader crosses text, rather than none
            for n in range(0, len(order), _PLAN_BATCH):
                batch = order[n : n + _PLAN_BATCH]
                ok = clear.free(np.array([boxes[k] for k in batch]))
                if ok.any():
                    k = next(itertools.compress(batch, ok))
                    placed = boxes[k], leaders[k]
                    break
        if placed is None:
            # Beyond everything drawn on the pipe's side.
            side = 1.0 if p.o_mid >= 0.0 else -1.0
            reach = max(
                np.abs(clear.boxes[:, 1::2]).max(initial=0.0),
                np.abs(clear.segments[:, 1::2]).max(initial=0.0),
                view.half_lateral,
            )
            co = side * (reach + h + (below if side > 0 else above))
            box = (p.s_mid - 0.5 * w, co - below, p.s_mid + 0.5 * w, co + above)
            edge = co - side * (below if side > 0 else above)
            placed = box, (p.s_mid, p.o_mid + side * p.radius, p.s_mid, edge)
        label_box, leader = placed
        clear.add_box(label_box)
        if leader is not None:
            clear.add_segments(np.array([leader]))
            sheet.line(
                _xy(view.world_xy(leader[0], leader[1])),
                _xy(view.world_xy(leader[2], leader[3])),
                "TT_TEXT",
            )
        sheet.text(
            text,
            _xy(view.world_xy(0.5 * (label_box[0] + label_box[2]), label_box[1] + below)),
            height=h,
            rotation=rot,
            align=TextEntityAlignment.MIDDLE_CENTER,
        )


def _north_arrow(sheet: _Sheet, at: tuple[float, float], georeferenced: bool) -> None:
    th = sheet.th
    x, y = at
    size = 3.0 * th
    sheet.poly(
        [
            (x - 0.4 * size, y - 0.5 * size),
            (x, y + 0.5 * size),
            (x + 0.4 * size, y - 0.5 * size),
            (x, y - 0.2 * size),
        ],
        "TT_TITLE",
        close=True,
    )
    sheet.layout.add_solid(
        [(x, y + 0.5 * size), (x + 0.4 * size, y - 0.5 * size), (x, y - 0.2 * size)],
        dxfattribs={"layer": "TT_TITLE"},
    )
    sheet.text(
        "N" if georeferenced else "+Y",
        (x, y + 0.5 * size + 0.4 * th),
        layer="TT_TITLE",
        height=1.2 * th,
        align=TextEntityAlignment.BOTTOM_CENTER,
    )


# ---------------------------------------------------------------------------
# Cross-section block
# ---------------------------------------------------------------------------


def section_text_height(view: TrenchView, plan_height: float) -> float:
    """Text height of the section block: sized to the section, never above the plan's.

    The section is drawn 1:1 like the plan (so it measures true in CAD), but it is far
    smaller than a long plan; text sized for the plan would bury it.
    """
    wt2 = 0.5 * view.width_top
    x_reach = max(wt2, view.half_lateral) + max(0.6, 0.6 * view.width_top)
    extent = max(2.0 * x_reach, view.section.depth + 1.0)
    return float(min(plan_height, max(0.045 * extent, 0.02)))


def _section_block(doc: Drawing, view: TrenchView, th: float) -> None:
    """Block in section coordinates: x = -offset (looking up-station), y = z - ground on axis.

    ``th`` is the section's own text height (:func:`section_text_height`). Pipe ids and
    cover values are placed like the PDF's (:func:`trenchtwin.asbuilt.place_pipe_label`):
    each clear of the pipes, the profile, the dimensions and the other labels, the ids
    inside the trench whenever there is room.
    """
    blk = doc.blocks.new(name=SECTION_BLOCK)
    sheet = _Sheet(blk, th)
    sec: SectionView = view.section
    wt2, wb2, d = 0.5 * view.width_top, 0.5 * view.width_bottom, sec.depth
    wall = max(wt2, wb2)
    ext = max(0.6, 0.6 * view.width_top)
    x_reach = max(wt2, view.half_lateral) + ext
    cut = [p for p in view.pipes if p.spans_station(sec.station)]
    cut.sort(key=lambda p: -p.at_station(sec.station)[0])  # left to right
    deepest = max([d] + [sec.ground_z - (p.at_station(sec.station)[1] - p.radius) for p in cut])

    profile = [(-x_reach, 0.0), (-wt2, 0.0), (-wb2, -d), (wb2, -d), (wt2, 0.0), (x_reach, 0.0)]
    sheet.poly(profile, "TT_SECTION")
    keep = np.abs(sec.points[:, 0]) <= x_reach if len(sec.points) else np.zeros(0, bool)
    for x, y in sec.points[keep]:
        blk.add_point((float(x), float(y)), dxfattribs={"layer": "TT_SECTION_POINTS"})

    label_h = 0.75 * th  # pipe ids and cover values
    clear = Clearance(pad=0.185 * label_h)
    clear.add_polyline(profile)
    shapes = [(p, *_section_pipe(sheet, sec, p, clear)) for p in cut]

    # Width (top), bottom width (when different) and depth (right of the trench). Their
    # lines and values (estimated generously) are kept clear by the labels.
    over = _dim_override(th)
    if wt2 > 1e-3:
        yd = 2.5 * th
        blk.add_linear_dim(
            base=(0.0, yd),
            p1=(-wt2, 0.0),
            p2=(wt2, 0.0),
            text="<> m",
            dimstyle=_DIMSTYLE,
            override=over,
            dxfattribs={"layer": "TT_DIMENSIONS"},
        ).render()
        half = 0.5 * _CHAR_WIDTH_MAX * th * len(f"{view.width_top:.2f} m")
        clear.boxes.append((-half, yd, half, yd + 1.6 * th))
        clear.segments += [(-wt2, yd, wt2, yd), (-wt2, 0.0, -wt2, yd), (wt2, 0.0, wt2, yd)]
    if wb2 > 1e-3 and abs(wt2 - wb2) > 0.0025 and d > 1e-3:
        yd = -d - 2.5 * th
        blk.add_linear_dim(
            base=(0.0, yd),
            p1=(-wb2, -d),
            p2=(wb2, -d),
            text="<> m",
            dimstyle=_DIMSTYLE,
            override=over,
            dxfattribs={"layer": "TT_DIMENSIONS"},
        ).render()
        half = 0.5 * _CHAR_WIDTH_MAX * th * len(f"{view.width_bottom:.2f} m")
        clear.boxes.append((-half, yd, half, yd + 1.6 * th))
        clear.segments += [(-wb2, yd, wb2, yd), (-wb2, -d, -wb2, yd), (wb2, -d, wb2, yd)]
    if d > 1e-3:
        xd = wall + 3.0 * th
        blk.add_linear_dim(
            base=(xd, -0.5 * d),
            p1=(wt2, 0.0),
            p2=(wb2, -d),
            angle=90,
            text="<> m",
            dimstyle=_DIMSTYLE,
            override=over,
            dxfattribs={"layer": "TT_DIMENSIONS"},
        ).render()
        half = 0.5 * _CHAR_WIDTH_MAX * th * len(f"{d:.2f} m")
        clear.boxes.append((xd - 1.6 * th, -0.5 * d - half, xd, -0.5 * d + half))
        clear.segments += [(xd, -d, xd, 0.0), (wt2, 0.0, xd, 0.0), (wb2, -d, xd, -d)]

    # Cover of each cut pipe at the cut: crown up to the ground on the axis. Measured text:
    # the value is the length drawn (sec.cover_of(p)), so it measures true in CAD; the
    # block's notes say how this differs from the analysis cover. A dimension that would
    # run through another pipe or a value is left out (the notes list every cover).
    for _, cx, cy, r, _ in shapes:
        crown = cy + r
        if crown >= -1e-3 or not clear.segment_is_free((cx, crown + 1.01 * clear.pad, cx, 0.0)):
            continue
        length = _CHAR_WIDTH_MAX * label_h * len(f"{-crown:.2f} m")
        box = cover_value_box(cx, crown, 0.0, length, 1.3 * label_h, 0.3 * label_h, clear)
        if box is None:
            continue
        dim = blk.add_linear_dim(
            base=(cx, 0.5 * crown),
            p1=(cx, crown),
            p2=(cx, 0.0),
            angle=90,
            text="<> m",
            dimstyle=_DIMSTYLE,
            # The dimension line runs through both measured points: no extension lines.
            override={**_dim_override(label_h), "dimse1": 1, "dimse2": 1},
            dxfattribs={"layer": "TT_DIMENSIONS"},
        )
        dim.set_location((0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])), leader=False)
        dim.render()
        clear.boxes.append(box)
        clear.segments.append((cx, crown, cx, 0.0))

    # Pipe ids, last: inside the trench when there is room, else beside it; a leader line
    # ties an id that had to move away to its pipe.
    trench = [(-wt2, 0.0), (-wb2, -d), (wb2, -d), (wt2, 0.0)]
    y_low = -deepest - 2.0 * th

    def in_drawing(box: Box) -> bool:
        return -x_reach <= box[0] and box[2] <= x_reach and y_low <= box[1] and box[3] <= 0.0

    def in_trench(box: Box) -> bool:
        return inside_convex(trench, box, clear.pad)

    for p, cx, cy, _, anchors in shapes:
        text = _literal(p.id)
        box, leader = place_pipe_label(
            _CHAR_WIDTH_MAX * label_h * len(plain_text(text)),
            1.3 * label_h,  # cap height and descender
            anchors,
            clear,
            unit=label_h,
            in_drawing=in_drawing,
            in_trench=in_trench if inside_convex(trench, (cx, cy, cx, cy)) else None,
        )
        if leader is not None:
            sheet.line(leader[:2], leader[2:], "TT_TEXT")
        sheet.text(text, (box[0], box[1] + 0.3 * label_h), height=label_h)

    title_y = 2.5 * th + 2.5 * th
    sheet.text(
        f"SECTION A-A  station {format_station(sec.station)}",
        (-x_reach, title_y + 1.6 * th),
        height=1.3 * th,
    )
    sheet.text(
        "Looking in the direction of increasing station"
        + ("; dots: scanned points" if sec.measured else ""),
        (-x_reach, title_y),
        height=0.75 * th,
    )
    y = min(-max(d, 0.0) - 5.0 * th, y_low - 1.5 * th)  # below the pipes and dimensions
    gz = sec.ground_z
    sheet.text(
        f"Ground {_fmt(gz + float(view.offset[2]), 3)}  "
        f"floor {_fmt(sec.floor_z + float(view.offset[2]), 3)}  depth {_fmt(d, 2, 'm')}",
        (-x_reach, y),
        height=0.75 * th,
    )
    if view.pipes:
        y -= 1.3 * th
        sheet.text(
            "Cover at A-A: ground on the axis to pipe crown",
            (-x_reach, y),
            height=0.75 * th,
        )
    for p in view.pipes:
        y -= 1.3 * th
        if p.spans_station(sec.station):
            o, _ = p.at_station(sec.station)
            detail = f"cover {_fmt(sec.cover_of(p), 2, 'm')}  (offset {_signed(o)} m, cut by A-A)"
        else:
            detail = f"(at {format_station(p.s_mid)}, not cut by A-A)"
        sheet.text(
            f"{_literal(p.id)}  %%c{_fmt(p.diameter_mm, 0, 'mm')}  {detail}",
            (-x_reach, y),
            height=0.75 * th,
        )


def _section_pipe(
    sheet: _Sheet, sec: SectionView, p: PipeView, clear: Clearance
) -> tuple[float, float, float, list[Disc]]:
    """A pipe cut by the section: hatched circle, or a hatched band when it lies in the plane.

    A pipe crossing the section obliquely is drawn with its true radius at the cut
    point; one lying in the section plane (perpendicular crossing) as the band it
    projects to. The shape is added to ``clear``. Returns the centre of the cut, the
    radius and the circles its label is placed around.
    """
    blk = sheet.layout
    o, z = p.at_station(sec.station)
    centre = np.array([-o, z - sec.ground_z])
    cx, cy = float(centre[0]), float(centre[1])
    ring = None
    if abs(p.s1 - p.s0) < p.radius:  # lies in the section plane
        a = np.array([-p.o0, p.z0 - sec.ground_z])
        b = np.array([-p.o1, p.z1 - sec.ground_z])
        ring = _capsule(a, b, p.radius)
    hatch = blk.add_hatch(color=256, dxfattribs={"layer": "TT_PIPE_HATCH"})
    hatch.set_pattern_fill("ANSI31", scale=max(p.radius / 3.0, 0.004) / 3.175)
    if ring is None:
        blk.add_circle((cx, cy), p.radius, dxfattribs={"layer": "TT_PIPE"})
        hatch.paths.add_edge_path().add_arc((cx, cy), p.radius, 0.0, 360.0)
        clear.discs.append((cx, cy, p.radius))
        return cx, cy, p.radius, [(cx, cy, p.radius)]
    blk.add_lwpolyline(ring, format="xyb", close=True, dxfattribs={"layer": "TT_PIPE"})
    hatch.paths.add_polyline_path(ring, is_closed=True)
    ends = sorted([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
    xs, ys = [q[0] for q in ends], [q[1] for q in ends]
    r = p.radius
    clear.boxes.append((min(xs) - r, min(ys) - r, max(xs) + r, max(ys) + r))
    return cx, cy, r, [(ends[1][0], ends[1][1], r), (ends[0][0], ends[0][1], r)]


# ---------------------------------------------------------------------------
# 3-D layers and title block
# ---------------------------------------------------------------------------


def _three_d(msp: BaseLayout, analysis: Analysis, view: TrenchView) -> None:
    off = view.offset
    outline = np.asarray(analysis.geometry.outline, dtype=np.float64)
    outline = outline[np.isfinite(outline).all(axis=1)] if outline.ndim == 2 else outline
    if outline.ndim == 2 and len(outline) >= 3:
        pts = outline + off
        closed = bool(np.allclose(pts[0], pts[-1]))
        msp.add_polyline3d(
            [tuple(map(float, q)) for q in (pts[:-1] if closed else pts)],
            close=True,
            dxfattribs={"layer": "TT_3D_TRENCH"},
        )
    cl = np.asarray(analysis.geometry.centerline, dtype=np.float64)
    if cl.ndim == 2 and len(cl) >= 2:
        cl = cl[np.isfinite(cl).all(axis=1)] + off
        if len(cl) >= 2:
            msp.add_polyline3d(
                [tuple(map(float, q)) for q in cl], dxfattribs={"layer": "TT_3D_TRENCH"}
            )
    for p in view.pipes:
        a = np.r_[view.world_xy(p.s0, p.o0), p.z0 + off[2]]
        b = np.r_[view.world_xy(p.s1, p.o1), p.z1 + off[2]]
        msp.add_line(
            tuple(map(float, a)), tuple(map(float, b)), dxfattribs={"layer": "TT_3D_PIPES"}
        )
    for part in analysis.utility_parts:
        c = [tuple(map(float, q)) for q in part.corners + off]
        for ring in (c[:4], c[4:]):
            msp.add_polyline3d(ring, close=True, dxfattribs={"layer": "TT_3D_PARTS"})
        for k in range(4):
            msp.add_line(c[k], c[k + 4], dxfattribs={"layer": "TT_3D_PARTS"})


def _wrap_items(prefix: str, items: list[str]) -> list[str]:
    """``prefix`` and the ``items`` joined by "; ", wrapped into title block rows.

    Rows hold up to :data:`_TITLE_ROW_CHARS` characters (an item is never split); beyond
    :data:`_MAX_UTILITY_LINES` rows the rest is counted.
    """
    rows: list[tuple[str, int]] = []  # text, number of items so far
    row = prefix
    for i, item in enumerate(items):
        text = item + (";" if i < len(items) - 1 else "")
        if row.strip() != prefix.strip() and len(row) + len(text) > _TITLE_ROW_CHARS:
            rows.append((row.rstrip(), i))
            row = ""
        row += text + " "
    rows.append((row.rstrip(), len(items)))
    if len(rows) > _MAX_UTILITY_LINES:
        rows = rows[: _MAX_UTILITY_LINES - 1]
        rows.append((f"... {len(items) - rows[-1][1]} more: see section A-A", len(items)))
    return [text for text, _ in rows]


#: First title-block line when the footprint QA check fails: outline and widths are estimates.
FOOTPRINT_NOTE = "APPROXIMATE FOOTPRINT - REVIEW BEFORE USE"


def _title_lines(analysis: Analysis, view: TrenchView, title: str | None) -> list[str]:
    g = analysis.geometry
    zoff = float(view.offset[2])
    crs = analysis.cloud.crs
    coords = (
        f"World coordinates {crs}, metres; elevations in the cloud's vertical datum"
        if crs
        else "Local scan coordinates, metres (not georeferenced)"
    )
    lines = [
        f"Trench: length {_fmt(g.length, 2, 'm')} | top width {_fmt(g.width_top, 2, 'm')} | "
        f"bottom width {_fmt(g.width_bottom, 2, 'm')}",
        # Mean depth is on the trench axis (ground on the axis minus the floor); min and max
        # are the wall heights, rim to floor.
        f"Depth: mean on axis {_fmt(g.depth_mean, 2, 'm')} (walls min {_fmt(g.depth_min)}, "
        f"max {_fmt(g.depth_max)}) | excavated volume {_fmt(g.volume, 2, 'm³')} | "
        f"floor slope {_signed(g.floor_slope_pct)} %",
    ]
    ps, pg, pf = view.profile_s, view.profile_ground, view.profile_floor
    ok = np.isfinite(ps) & np.isfinite(pg) & np.isfinite(pf)
    if ok.any():
        i0, i1 = np.flatnonzero(ok)[[0, -1]]
        lines.append(
            f"Elevations: {format_station(float(ps[i0]))} ground {_fmt(pg[i0] + zoff, 3)} / "
            f"floor {_fmt(pf[i0] + zoff, 3)} | {format_station(float(ps[i1]))} ground "
            f"{_fmt(pg[i1] + zoff, 3)} / floor {_fmt(pf[i1] + zoff, 3)}"
        )
    if analysis.utilities:
        lines += _wrap_items(
            "Utilities: ",
            [
                f"{_literal(u.id)} %%c{_fmt(u.diameter_mm, 0, 'mm')} at "
                f"{format_station(u.station)}, cover {_fmt(u.cover, 2, 'm')}"
                for u in analysis.utilities
            ],
        )
        lines.append(
            "Cover = fitted ground above the pipe axis point minus pipe crown "
            "(section A-A dimensions the cover at the cut)"
        )
    else:
        lines.append("Utilities: none detected")
    if analysis.utility_parts:
        lines.append(
            f"Utility parts: {len(analysis.utility_parts)} on layer TT_PARTS (boxes around points "
            "the network is sure are utility and no pipe explains; listed in the reports)"
        )
    counts = {s: sum(q.status is s for q in analysis.qa) for s in Status}
    lines.append(
        f"QA {analysis.status.value.upper()}: {counts[Status.PASS]} pass, "
        f"{counts[Status.WARN]} warn, {counts[Status.FAIL]} fail"
    )
    issues = sorted(
        (q for q in analysis.qa if q.status is not Status.PASS),
        key=lambda q: _STATUS_ORDER[q.status],
    )
    for q in issues[:_MAX_QA_LINES]:
        lines.append(f"   [{q.status.value.upper()}] {_literal(q.id)}: {_literal(q.message)}")
    if len(issues) > _MAX_QA_LINES:
        lines.append(f"   ... {len(issues) - _MAX_QA_LINES} more")
    lines.append(coords)
    fit = analysis.georef
    if fit is not None:
        rms = f"RMS {_fmt(1000.0 * fit.rms_horizontal_m, 1, 'mm')} horizontal" + (
            f", {_fmt(1000.0 * fit.rms_vertical_m, 1, 'mm')} vertical"
            if fit.rms_vertical_m is not None
            else ", heights not georeferenced"
        )
        outliers = f" | outliers: {_literal(', '.join(fit.outliers))}" if fit.outliers else ""
        lines.append(
            f"Georeferenced from {fit.n_used} of {len(fit.control_points)} control points, "
            f"{rms}{outliers}"
        )
    lines += [
        f"Bearing of axis {view.bearing_deg:.1f} deg (clockwise from grid +Y) | "
        f"{analysis.cloud.n_points:,} points | TrenchTwin {analysis.version}",
        "True 3-D geometry on layers TT_3D_* (off by default).",
        "Measured from a point cloud; accuracy validated on synthetic scenes only.",
    ]
    head = "TRENCHTWIN AS-BUILT" + (f" - {_literal(title)}" if title else "")
    if any(q.id == "geometry.footprint" and q.status is Status.FAIL for q in analysis.qa):
        lines.insert(0, FOOTPRINT_NOTE)
    return [head, *lines]


def _title_block(sheet: _Sheet, lines: list[str], top_left: tuple[float, float]) -> None:
    th = sheet.th
    x, y = top_left
    pad = 0.8 * th
    cursor = y - pad - 1.4 * th
    sheet.text(lines[0], (x + pad, cursor), layer="TT_TITLE", height=1.4 * th)
    cursor -= 1.2 * th
    for line in lines[1:]:
        cursor -= 1.6 * th
        sheet.text(line, (x + pad, cursor), layer="TT_TITLE")
    longest = max(len(s) for s in lines)
    width = max(longest * 0.68 * th + 2 * pad, 30 * th)
    bottom = cursor - pad
    sheet.poly([(x, y), (x + width, y), (x + width, bottom), (x, bottom)], "TT_TITLE", close=True)
    sheet.line(
        (x, y - pad - 1.4 * th - 0.8 * th), (x + width, y - pad - 1.4 * th - 0.8 * th), "TT_TITLE"
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def to_dxf(analysis: Analysis, *, title: str | None = None) -> str:
    """Return the as-built drawing as DXF R2018 text (UTF-8 content, metres, world XY).

    Layers are listed in :data:`DXF_LAYERS`. The plan lies at elevation 0; true
    elevations are on the ``TT_3D_*`` layers and in the title block. The section
    block :data:`SECTION_BLOCK` is inserted at 1:1 to the right of the plan.
    """
    view = build_view(analysis)
    lo, hi = view.station_range
    extent = max(hi - lo, 2.0 * view.half_lateral, 1.0)
    th = float(np.clip(0.012 * extent, 0.05, 0.5))

    doc = _setup_document(th)
    doc.header.custom_vars.append("Generator", f"TrenchTwin {analysis.version}")
    doc.header.custom_vars.append("CRS", analysis.cloud.crs or "local")
    doc.header.custom_vars.append("QA", analysis.status.value)
    msp = doc.modelspace()
    sheet = _Sheet(msp, th)

    outline = np.asarray(analysis.geometry.outline, dtype=np.float64)
    _plan(sheet, view, outline, analysis.utility_parts)
    boxes = bbox.Cache()  # entities do not change once drawn: measure each one once
    plan_box = _extents(msp, cache=boxes)
    _section_block(doc, view, section_text_height(view, th))
    blk_box = _extents(doc.blocks.get(SECTION_BLOCK))
    margin = 6.0 * th
    if plan_box.has_data and blk_box.has_data:
        insert = (
            plan_box.extmax.x + margin - blk_box.extmin.x,
            0.5 * (plan_box.extmin.y + plan_box.extmax.y)
            - 0.5 * (blk_box.extmin.y + blk_box.extmax.y),
        )
        msp.add_blockref(SECTION_BLOCK, insert, dxfattribs={"layer": "TT_SECTION"})
        _north_arrow(
            sheet,
            (plan_box.extmin.x - 4.0 * th, plan_box.extmax.y - 2.0 * th),
            georeferenced=bool(analysis.cloud.crs),
        )
        _title_block(
            sheet,
            _title_lines(analysis, view, title),
            (plan_box.extmin.x, plan_box.extmin.y - margin),
        )
    _three_d(msp, analysis, view)
    # Drawing extents in the header (CAD tools and viewers read them before regenerating),
    # and the initial view zoomed to them. ezdxf copies the modelspace layout's extents
    # into $EXTMIN/$EXTMAX when it writes, so they are set there.
    extents = _extents(msp, cache=boxes)
    if extents.has_data:
        msp.dxf.extmin = extents.extmin
        msp.dxf.extmax = extents.extmax
        zoom.center(msp, extents.center, extents.size * 1.05)

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue()
