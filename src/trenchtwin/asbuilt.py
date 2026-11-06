"""Trench-aligned plan and section geometry shared by the as-built drawings.

The DXF drawing and the PDF report draw the same things: the trench in plan,
the pipes, a cross-section and a longitudinal profile. :func:`build_view`
derives everything they need from an :class:`~trenchtwin.model.Analysis` once,
in a frame aligned with the trench, so both outputs agree by construction and
work for any trench heading. Both also place the labels of a cross-section the
same way (:func:`place_pipe_label`, :func:`cover_value_box`): each at the
nearest spot clear of pipes, lines and other text.

Conventions
-----------
* ``station`` (``s``) runs along the trench axis from the start of the
  centerline (station 0) to ``length``.
* ``offset`` (``o``) is the signed lateral distance from the axis, positive to
  the *left* when walking in the direction of increasing stations (``+v`` of
  :class:`~trenchtwin.model.TrenchFrame`).
* Section views look in the direction of increasing stations, so a point with
  offset ``o`` is drawn at ``x = -o`` (left of the axis appears on the left).
* Elevations are local ``z`` unless a name says ``world``.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from trenchtwin.model import Analysis, CrossSection, FloatArray, Utility

__all__ = [
    "LABEL_DIRECTIONS",
    "LABEL_GAPS",
    "Box",
    "Clearance",
    "Disc",
    "PipeView",
    "SectionView",
    "Segment",
    "TrenchView",
    "box_hits_disc",
    "boxes_overlap",
    "build_view",
    "cover_value_box",
    "format_station",
    "inside_convex",
    "nice_step",
    "place_label",
    "place_pipe_label",
    "segment_hits_box",
    "segment_hits_disc",
    "station_marks",
]

_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class PipeView:
    """One detected utility expressed in the trench frame."""

    id: str
    radius: float
    cover: float
    confidence: float
    crossing_angle_deg: float
    #: Visible axis segment in the trench frame: station, offset, local z.
    s0: float
    s1: float
    o0: float
    o1: float
    z0: float
    z1: float
    #: Axis point (the fitted point of the cylinder) in the trench frame.
    s_mid: float
    o_mid: float
    z_mid: float

    @property
    def diameter_mm(self) -> float:
        return 2000.0 * self.radius

    @property
    def is_longitudinal(self) -> bool:
        """True when the pipe runs along the trench (crossing angle below 45 deg)."""
        return self.crossing_angle_deg < 45.0

    def spans_station(self, station: float) -> bool:
        """Whether the visible pipe body reaches ``station``."""
        lo, hi = min(self.s0, self.s1), max(self.s0, self.s1)
        return lo - self.radius <= station <= hi + self.radius

    def at_station(self, station: float) -> tuple[float, float]:
        """Offset and z of the axis where it meets the section plane at ``station``.

        The parameter is clamped to the visible segment; a pipe lying in the
        section plane (perpendicular crossing) returns its axis point.
        """
        ds = self.s1 - self.s0
        if abs(ds) < 1e-6:
            return self.o_mid, self.z_mid
        t = min(max((station - self.s0) / ds, 0.0), 1.0)
        return self.o0 + t * (self.o1 - self.o0), self.z0 + t * (self.z1 - self.z0)


@dataclass(frozen=True, slots=True)
class SectionView:
    """A cross-section through the trench at one station."""

    station: float
    #: Ground and floor elevation on the axis at this station (local z).
    ground_z: float
    floor_z: float
    #: (M, 2) measured points as (x = -offset, y = z - ground_z), subsampled.
    points: FloatArray
    #: Whether the points come from the scan (False for a synthesised section).
    measured: bool

    @property
    def depth(self) -> float:
        return max(self.ground_z - self.floor_z, 0.0)

    def cover_of(self, pipe: PipeView) -> float:
        """Cover of ``pipe`` in this section: the ground on the axis at this station minus
        the pipe crown where the pipe meets the section plane.

        This is the length a cover dimension spans in the drawn section. It differs from
        :attr:`Utility.cover <trenchtwin.model.Utility.cover>` (ground level at the trench
        centre minus the crown at the fitted axis point) by the ground and pipe slopes
        between the two places.
        """
        _, z = pipe.at_station(self.station)
        return self.ground_z - (z + pipe.radius)


@dataclass(frozen=True, slots=True)
class TrenchView:
    """Everything the drawings need, in a trench-aligned frame."""

    #: Local XY of station 0 on the trench axis.
    origin_xy: FloatArray
    #: Unit plan direction of increasing stations, and its left normal.
    u: FloatArray
    v: FloatArray
    #: World offset of the analysis (world = local + offset).
    offset: FloatArray
    crs: str | None
    length: float
    width_top: float
    width_bottom: float
    depth_mean: float
    #: Ground and floor reference elevations at mid-length (local z).
    ground_z: float
    floor_z: float
    pipes: list[PipeView]
    section: SectionView
    #: Longitudinal profile: stations and local elevations (NaN where unknown).
    profile_s: FloatArray
    profile_ground: FloatArray
    profile_floor: FloatArray

    @property
    def bearing_deg(self) -> float:
        """Grid bearing of the trench axis: degrees clockwise from +Y, in [0, 360)."""
        return math.degrees(math.atan2(self.u[0], self.u[1])) % 360.0

    @property
    def half_lateral(self) -> float:
        """Largest lateral distance from the axis that a plan drawing must show."""
        ext = [0.5 * self.width_top, 0.5 * self.width_bottom]
        for p in self.pipes:
            ext += [abs(p.o0) + p.radius, abs(p.o1) + p.radius]
        return max(max(ext), 0.05)

    @property
    def station_range(self) -> tuple[float, float]:
        """Smallest and largest station a plan drawing must show (trench and pipes)."""
        lo, hi = 0.0, self.length
        for p in self.pipes:
            lo = min(lo, p.s0 - p.radius, p.s1 - p.radius)
            hi = max(hi, p.s0 + p.radius, p.s1 + p.radius)
        return lo, hi

    def plan_xy(self, s: FloatArray | float, o: FloatArray | float) -> FloatArray:
        """Trench frame (station, offset) to *local* XY; broadcasts to shape (..., 2)."""
        s_arr = np.asarray(s, dtype=np.float64)[..., None]
        o_arr = np.asarray(o, dtype=np.float64)[..., None]
        return np.asarray(self.origin_xy + s_arr * self.u + o_arr * self.v, dtype=np.float64)

    def world_xy(self, s: FloatArray | float, o: FloatArray | float) -> FloatArray:
        """Trench frame (station, offset) to *world* XY."""
        return self.plan_xy(s, o) + self.offset[:2]

    def to_frame(self, local_xy: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Local XY (..., 2) to (station, offset)."""
        rel = np.asarray(local_xy, dtype=np.float64)[..., :2] - self.origin_xy
        return rel @ self.u, rel @ self.v


def nice_step(span: float, max_steps: int) -> float:
    """Smallest 1/2/5 x 10^k step that divides ``span`` into at most ``max_steps`` parts."""
    if not math.isfinite(span) or span <= 0 or max_steps < 1:
        return 1.0
    raw = span / max_steps
    exp = math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 5.0, 10.0):
        step = mult * 10.0**exp
        if step >= raw - 1e-12:
            return step
    return 10.0 ** (exp + 1)  # pragma: no cover - the loop always returns


def station_marks(
    length: float,
    step: float,
    decimals: int,
    text_length: Callable[[str], float],
    gap: float,
) -> list[tuple[float, str | None]]:
    """Station ticks of a plan and their labels (``None``: tick only).

    Ticks every ``step`` from station 0, labelled with ``decimals``. When the trench does not
    end on a tick (to the centimetre) the end station gets a tick and an exact label (two
    decimals); a regular label too close to it gives way (``gap`` is the free space kept
    between two labels, ``text_length`` the drawn length of a label, both in the units of
    ``length``). Station 0 keeps its label: a trench too short for both drops the end label.
    """
    if not (math.isfinite(length) and length >= 0 and step > 0):
        return []
    n = math.floor(length / step + 1e-9)
    marks: list[tuple[float, str | None]] = [
        (float(i * step), format_station(float(i * step), decimals)) for i in range(n + 1)
    ]
    last = marks[-1][0]
    if round(length - last, 2) > 0:
        end = format_station(length, 2)
        last_label = marks[-1][1] or ""
        if length - last >= 0.5 * (text_length(end) + text_length(last_label)) + gap:
            marks.append((length, end))
        elif len(marks) > 1:
            marks[-1] = (last, None)
            marks.append((length, end))
        else:
            marks.append((length, None))
    return marks


def format_station(s: float, decimals: int = 2) -> str:
    """Chainage notation ``km+metres``: 12.5 -> ``0+012.50``; negative gets a sign; a station
    that is not a finite number is an em dash."""
    if not math.isfinite(s):
        return "\u2014"
    sign = "-" if s < 0 else ""
    a = abs(round(s, decimals))
    km = int(a // 1000)
    m = a - 1000 * km
    width = 3 + (decimals + 1 if decimals > 0 else 0)
    return f"{sign}{km}+{m:0{width}.{decimals}f}"


def _finite_rows(arr: FloatArray, width: int) -> FloatArray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < width or len(a) == 0:
        return np.empty((0, width))
    a = a[:, :width]
    return np.asarray(a[np.isfinite(a).all(axis=1)], dtype=np.float64)


def _axis(analysis: Analysis) -> tuple[FloatArray, FloatArray]:
    """Plan direction of the trench axis and the local XY of station 0."""
    u3 = np.asarray(analysis.frame.u, dtype=np.float64)
    u = u3[:2]
    if not np.isfinite(u).all() or np.linalg.norm(u) < 1e-6:
        u = np.array([1.0, 0.0])
    u = u / np.linalg.norm(u)
    origin = np.asarray(analysis.frame.origin, dtype=np.float64)[:2]
    # Station 0 is where the centerline (else the outline) starts along +u, placed on the
    # axis line through the frame origin. Independent of where the frame origin sits.
    pts = _finite_rows(analysis.geometry.centerline, 2)
    if len(pts) == 0:
        pts = _finite_rows(analysis.geometry.outline, 2)
    s_min = float(np.min((pts - origin) @ u)) if len(pts) else 0.0
    return u, origin + s_min * u


def _pipe_view(
    u_obj: Utility, view_u: FloatArray, view_v: FloatArray, start: FloatArray
) -> PipeView:
    d = np.asarray(u_obj.direction, dtype=np.float64)
    n = float(np.linalg.norm(d))
    d = d / n if n > _EPS else np.array([view_u[0], view_u[1], 0.0])
    # Orient the axis with increasing stations (or towards +offset when perpendicular).
    along = float(d[:2] @ view_u)
    if along < -1e-9 or (abs(along) <= 1e-9 and float(d[:2] @ view_v) < 0):
        d = -d
    half = 0.5 * max(float(u_obj.visible_length), 0.0)
    p = np.asarray(u_obj.axis_point, dtype=np.float64)
    a, b = p - d * half, p + d * half

    def frame(q: FloatArray) -> tuple[float, float, float]:
        rel = q[:2] - start
        return float(rel @ view_u), float(rel @ view_v), float(q[2])

    s0, o0, z0 = frame(a)
    s1, o1, z1 = frame(b)
    sm, om, zm = frame(p)
    return PipeView(
        id=u_obj.id,
        radius=float(u_obj.radius),
        cover=float(u_obj.cover),
        confidence=float(u_obj.confidence),
        crossing_angle_deg=float(u_obj.crossing_angle_deg),
        s0=s0,
        s1=s1,
        o0=o0,
        o1=o1,
        z0=z0,
        z1=z1,
        s_mid=sm,
        o_mid=om,
        z_mid=zm,
    )


def _pick_section(
    sections: list[CrossSection], pipes: list[PipeView], length: float
) -> CrossSection | None:
    """The section that cuts the most pipes; ties go to the one nearest mid-length."""
    if not sections:
        return None

    def score(sec: CrossSection) -> tuple[int, float]:
        cut = sum(p.spans_station(sec.station) for p in pipes)
        return -cut, abs(sec.station - 0.5 * length)

    return min(sections, key=score)


def _subsample(points: FloatArray, max_points: int) -> FloatArray:
    if len(points) <= max_points:
        return points
    idx = np.linspace(0, len(points) - 1, max_points).round().astype(np.intp)
    return points[idx]


def build_view(analysis: Analysis, *, max_section_points: int = 1500) -> TrenchView:
    """Derive the trench-aligned drawing geometry of ``analysis``.

    Pure function of the analysis: no randomness, so drawings are reproducible.
    """
    g = analysis.geometry
    u, start = _axis(analysis)
    v = np.array([-u[1], u[0]])
    length = float(g.length) if math.isfinite(g.length) and g.length > 0 else 0.0

    mid_xy = start + 0.5 * length * u
    try:
        ground_ref = float(g.ground_plane.z_at(mid_xy[0], mid_xy[1]))
    except ValueError:
        ground_ref = float(analysis.frame.origin[2])
    floor_vals = np.asarray(g.profile.floor_z, dtype=np.float64)
    floor_vals = floor_vals[np.isfinite(floor_vals)]
    depth_mean = float(g.depth_mean) if math.isfinite(g.depth_mean) else 0.0
    floor_ref = float(np.median(floor_vals)) if len(floor_vals) else ground_ref - depth_mean

    pipes = [_pipe_view(p, u, v, start) for p in analysis.utilities]

    sec = _pick_section(list(g.sections), pipes, length)
    if sec is not None and np.isfinite([sec.ground_z, sec.floor_z, sec.station]).all():
        pts = _finite_rows(sec.points, 2)
        rel = np.column_stack([-pts[:, 0], pts[:, 1] - sec.ground_z]) if len(pts) else pts
        section = SectionView(
            station=float(sec.station),
            ground_z=float(sec.ground_z),
            floor_z=float(sec.floor_z),
            points=_subsample(rel, max_section_points),
            measured=len(rel) > 0,
        )
    else:
        section = SectionView(
            station=0.5 * length,
            ground_z=ground_ref,
            floor_z=ground_ref - depth_mean,
            points=np.empty((0, 2)),
            measured=False,
        )

    prof = g.profile
    return TrenchView(
        origin_xy=start,
        u=u,
        v=v,
        offset=np.asarray(analysis.cloud.offset, dtype=np.float64),
        crs=analysis.cloud.crs,
        length=length,
        width_top=max(float(g.width_top), 0.0) if math.isfinite(g.width_top) else 0.0,
        width_bottom=max(float(g.width_bottom), 0.0) if math.isfinite(g.width_bottom) else 0.0,
        depth_mean=depth_mean,
        ground_z=ground_ref,
        floor_z=floor_ref,
        pipes=pipes,
        section=section,
        profile_s=np.asarray(prof.stations, dtype=np.float64),
        profile_ground=np.asarray(prof.ground_z, dtype=np.float64),
        profile_floor=np.asarray(prof.floor_z, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Label placement, shared by the PDF and DXF sections (any length unit)
# ---------------------------------------------------------------------------

#: An axis-aligned box: x0, y0, x1, y1.
Box = tuple[float, float, float, float]
#: A line segment: x0, y0, x1, y1.
Segment = tuple[float, float, float, float]
#: A circle: centre x, centre y, radius.
Disc = tuple[float, float, float]


def boxes_overlap(a: Box, b: Box) -> bool:
    """Whether two boxes share interior points."""
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def box_hits_disc(box: Box, disc: Disc) -> bool:
    """Whether a box reaches into a circle."""
    cx, cy, r = disc
    nx, ny = min(max(cx, box[0]), box[2]), min(max(cy, box[1]), box[3])
    return math.hypot(nx - cx, ny - cy) < r


def segment_hits_box(seg: Segment, box: Box) -> bool:
    """Whether a segment meets a box (Liang-Barsky clipping)."""
    x0, y0, x1, y1 = seg
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - box[0]), (dx, box[2] - x0), (-dy, y0 - box[1]), (dy, box[3] - y0)):
        if p == 0.0:
            if q < 0.0:
                return False
            continue
        t = q / p
        if p < 0.0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


def segment_hits_disc(seg: Segment, disc: Disc) -> bool:
    """Whether a segment passes through a circle."""
    x0, y0, x1, y1 = seg
    cx, cy, r = disc
    dx, dy = x1 - x0, y1 - y0
    n2 = dx * dx + dy * dy
    t = 0.0 if n2 == 0.0 else min(max(((cx - x0) * dx + (cy - y0) * dy) / n2, 0.0), 1.0)
    return math.hypot(x0 + t * dx - cx, y0 + t * dy - cy) < r


def inside_convex(poly: list[tuple[float, float]], box: Box, pad: float = 0.0) -> bool:
    """Whether ``box``, grown by ``pad``, lies inside the counter-clockwise convex ``poly``."""
    corners = [(x, y) for x in (box[0] - pad, box[2] + pad) for y in (box[1] - pad, box[3] + pad)]
    for (ax, ay), (bx, by) in zip(poly, [*poly[1:], poly[0]], strict=True):
        for x, y in corners:
            if (bx - ax) * (y - ay) - (by - ay) * (x - ax) < 0.0:
                return False
    return True


class Clearance:
    """What a label must keep clear of in a drawing: text boxes, circles and line segments.

    Every test keeps ``pad`` of white space around the label.
    """

    def __init__(self, pad: float) -> None:
        self.pad = pad
        self.boxes: list[Box] = []
        self.discs: list[Disc] = []
        self.segments: list[Segment] = []

    def add_polyline(self, pts: list[tuple[float, float]]) -> None:
        """Add the segments of an open polyline."""
        for (x0, y0), (x1, y1) in itertools.pairwise(pts):
            self.segments.append((x0, y0, x1, y1))

    def box_is_free(self, box: Box) -> bool:
        """Whether ``box`` (with the pad) meets no box, circle or segment."""
        p = self.pad
        b = (box[0] - p, box[1] - p, box[2] + p, box[3] + p)
        return not (
            any(boxes_overlap(b, o) for o in self.boxes)
            or any(box_hits_disc(b, c) for c in self.discs)
            or any(segment_hits_box(s, b) for s in self.segments)
        )

    def segment_is_free(self, seg: Segment, *, may_cross_discs: bool = False) -> bool:
        """A leader or a dimension line: it may cross lines, but no text and (unless
        ``may_cross_discs``) no circle."""
        if any(segment_hits_box(seg, o) for o in self.boxes):
            return False
        if may_cross_discs:
            return True
        return not any(segment_hits_disc(seg, (cx, cy, r + self.pad)) for cx, cy, r in self.discs)


#: Directions tried around a shape, in order of preference: right, upper right, upper
#: left, left, above, lower right, lower left, below.
LABEL_DIRECTIONS = ((1, 0), (1, 1), (-1, 1), (-1, 0), (0, 1), (1, -1), (-1, -1), (0, -1))
#: Distances from the shape tried in turn, nearest first, in label text heights. A label
#: farther away than the second one is tied to its shape by a leader line.
LABEL_GAPS = (0.3, 0.7, 1.25, 2.0, 2.9, 4.2, 5.7, 7.7)


def place_label(
    w: float,
    h: float,
    anchors: list[Disc],
    clear: Clearance,
    accept: Callable[[Box], bool],
    *,
    unit: float,
    gaps: tuple[float, ...] = LABEL_GAPS,
    leader_may_cross_discs: bool = False,
) -> tuple[Box, Segment | None] | None:
    """The nearest free ``w`` x ``h`` box beside one of the circles ``anchors``.

    ``gaps`` are the distances tried, in multiples of ``unit`` (the label's text height).
    Returns the box and the leader line from the shape to it (None when the label sits
    right beside the shape, within the second of :data:`LABEL_GAPS`), or None when no
    candidate is free and ``accept``-ed. The leader never crosses text, and crosses other
    circles only with ``leader_may_cross_discs`` (the way out of a bundle of pipes).
    """
    for g in gaps:
        gap = g * unit
        for cx, cy, r in anchors:
            for dx, dy in LABEL_DIRECTIONS:
                n = math.hypot(dx, dy)
                ux, uy = dx / n, dy / n
                px, py = cx + (r + gap) * ux, cy + (r + gap) * uy
                x0, y0 = px - 0.5 * w * (1 - dx), py - 0.5 * h * (1 - dy)
                box = (x0, y0, x0 + w, y0 + h)
                if not accept(box) or not clear.box_is_free(box):
                    continue
                if g <= LABEL_GAPS[1]:
                    return box, None
                start = r + 1.01 * clear.pad  # a leader starts on its shape, not inside it
                leader = (cx + start * ux, cy + start * uy, px, py)
                if clear.segment_is_free(leader, may_cross_discs=leader_may_cross_discs):
                    return box, (cx + r * ux, cy + r * uy, px, py)
    return None


def place_pipe_label(
    w: float,
    h: float,
    anchors: list[Disc],
    clear: Clearance,
    *,
    unit: float,
    in_drawing: Callable[[Box], bool],
    in_trench: Callable[[Box], bool] | None,
) -> tuple[Box, Segment | None]:
    """Where a pipe's label goes in a cross-section, and its leader line (if any).

    The nearest free spot wins; at the same distance, a spot inside the trench
    (``in_trench``, for a pipe in the trench) comes before one elsewhere in the drawing
    (``in_drawing``). Failing all, a leader may cross other pipes (out of a bundle). The
    chosen box and leader are added to ``clear``. Should no spot be free at all, the label
    goes right beside its pipe.
    """
    accepts = [in_drawing] if in_trench is None else [in_trench, in_drawing]
    attempts = [(g, accept, False) for g in LABEL_GAPS for accept in accepts]
    attempts += [(g, in_drawing, True) for g in LABEL_GAPS if g > LABEL_GAPS[1]]
    for g, accept, cross in attempts:
        placed = place_label(
            w, h, anchors, clear, accept, unit=unit, gaps=(g,), leader_may_cross_discs=cross
        )
        if placed is not None:
            break
    else:
        cx, cy, r = anchors[0]
        x0 = cx + r + LABEL_GAPS[0] * unit
        placed = ((x0, cy - 0.5 * h, x0 + w, cy + 0.5 * h), None)
    box, leader = placed
    clear.boxes.append(box)
    if leader is not None:
        clear.segments.append(leader)
    return box, leader


def cover_value_box(
    x: float, crown: float, ground: float, length: float, thickness: float, gap: float,
    clear: Clearance,
) -> Box | None:  # fmt: skip
    """Box of the value of a vertical cover dimension from ``crown`` up to ``ground`` at
    ``x``: written along the line, ``gap`` beside it; left of it, else right, at mid-height,
    else a third or two thirds up. None when every spot is taken."""
    for side, t in ((-1, 0.5), (1, 0.5), (-1, 0.3), (1, 0.3), (-1, 0.7), (1, 0.7)):
        y = crown + t * (ground - crown)
        x0 = x - gap - thickness if side < 0 else x + gap
        box = (x0, y - 0.5 * length, x0 + thickness, y + 0.5 * length)
        if clear.box_is_free(box):
            return box
    return None
