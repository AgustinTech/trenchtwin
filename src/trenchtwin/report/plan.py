"""Plan view: the trench seen from above, rotated so that stations run left to right.

Plan coordinates ``(s, t)`` are metres in the horizontal plane: ``s`` along the
trench axis (station direction) and ``t`` to its left. On screen ``s`` maps to
+x and ``t`` to −y. That is a pure rotation of the local XY plane, so shapes,
angles and the north arrow stay true.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trenchtwin.model import Analysis, FloatArray, TrenchFrame, Utility
from trenchtwin.report.derive import finite_rows, station_extent
from trenchtwin.report.formatting import format_number, format_station, tick_decimals
from trenchtwin.report.layout import (
    CANVASES,
    CHART_FONT_SIZE,
    WIDE,
    Canvas,
    chart_figure,
    empty_state,
    legend,
    note,
    section_block,
)
from trenchtwin.report.svg import (
    el,
    nice_floor,
    nice_ticks,
    num,
    path_data,
    simplify,
    svg_root,
    text,
    text_width,
)

#: Screen tolerance (user units) for polyline simplification: invisible at 1:1.
_TOLERANCE = 0.3
#: Smallest on-screen distance between two drawn cross-section markers.
_MIN_MARK_SPACING = 6.0
#: Radius of the marker drawn for utilities too small to see at true size.
_MIN_UTILITY_RADIUS = 2.75


@dataclass(frozen=True, slots=True)
class PlanFrame:
    """Rotation of local XY into plan coordinates ``(s, t)``."""

    #: Local XY of station 0.
    origin: FloatArray
    #: Unit horizontal direction of the trench axis ``u``.
    along: FloatArray
    #: Plan distance per metre of station (``|u_xy|``; 1 for a level axis).
    station_factor: float

    @classmethod
    def from_frame(cls, frame: TrenchFrame) -> PlanFrame:
        origin = np.nan_to_num(np.asarray(frame.origin, dtype=np.float64)[:2])
        u_xy = np.asarray(frame.u, dtype=np.float64)[:2]
        norm = float(np.hypot(u_xy[0], u_xy[1])) if np.all(np.isfinite(u_xy)) else 0.0
        if norm < 1e-9:
            return cls(origin, np.array([1.0, 0.0]), 1.0)
        return cls(origin, u_xy / norm, min(norm, 1.0))

    @property
    def across(self) -> FloatArray:
        """Unit horizontal direction to the left of the axis (+t)."""
        return np.array([-self.along[1], self.along[0]])

    def project(self, xy: FloatArray) -> FloatArray:
        """(N, ≥2) local XY → (N, 2) plan ``(s, t)``."""
        rel = np.asarray(xy, dtype=np.float64)[:, :2] - self.origin
        return np.column_stack([rel @ self.along, rel @ self.across])

    def rotate(self, direction_xy: FloatArray) -> FloatArray:
        """Horizontal direction in local XY → plan components."""
        return np.array([direction_xy @ self.along, direction_xy @ self.across])

    @property
    def bearing_deg(self) -> float:
        """Azimuth of the trench axis, clockwise from grid north (local +Y), 0–360°."""
        return math.degrees(math.atan2(self.along[0], self.along[1])) % 360.0

    @property
    def north_rotation_deg(self) -> float:
        """Clockwise screen rotation that turns an upward arrow towards grid north."""
        return math.degrees(math.atan2(self.along[1], self.along[0]))


@dataclass(frozen=True, slots=True)
class PlanUtility:
    """Plan footprint of a utility: a band of true diameter along its visible length.

    For an inclined axis the end caps project to half ellipses with semi-axis
    ``r·|d_z|`` along the axis; a vertical utility projects to a circle.
    """

    label: str
    #: Plan position of the axis point, m.
    center: FloatArray
    #: Unit plan direction of the axis; zero for a vertical utility.
    axis: FloatArray
    #: Half the plan length of the visible part, m.
    half_length: float
    radius: float
    #: Plan semi-axis of the end caps along the axis, m.
    cap: float

    @property
    def vertical(self) -> bool:
        return not np.any(self.axis)

    @property
    def extension(self) -> float:
        """Length of the dashed continuation drawn beyond each visible end, m."""
        return 0.0 if self.vertical else max(self.half_length, 0.5)

    def extent(self) -> FloatArray:
        """(4, 2) plan points bounding the footprint and its continuation."""
        signs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        if self.vertical:
            return self.center + signs * self.radius
        reach = self.half_length + max(self.extension, self.cap)
        normal = np.array([-self.axis[1], self.axis[0]])
        return (
            self.center
            + signs[:, :1] * reach * self.axis[None, :]
            + signs[:, 1:] * self.radius * normal[None, :]
        )

    @classmethod
    def from_utility(cls, utility: Utility, frame: PlanFrame) -> PlanUtility | None:
        """Plan footprint, or ``None`` when position, direction or radius is unusable."""
        center = np.asarray(utility.axis_point, dtype=np.float64).reshape(-1)
        direction = np.asarray(utility.direction, dtype=np.float64).reshape(-1)
        radius = float(utility.radius)
        if center.size < 2 or not np.all(np.isfinite(center[:2])):
            return None
        if not math.isfinite(radius) or radius <= 0 or direction.size != 3:
            return None
        norm = float(np.linalg.norm(direction))
        if not math.isfinite(norm) or norm < 1e-12:
            return None
        unit = direction / norm
        horizontal = float(np.hypot(unit[0], unit[1]))
        length = float(utility.visible_length)
        length = length if math.isfinite(length) and length > 0 else 0.0
        axis = frame.rotate(unit[:2] / horizontal) if horizontal > 1e-6 else np.zeros(2)
        return cls(
            label=utility.id,
            center=frame.project(center[None, :2])[0],
            axis=axis,
            half_length=0.5 * length * horizontal,
            radius=radius,
            cap=radius * abs(float(unit[2])),
        )


@dataclass(frozen=True, slots=True)
class PlanData:
    """Everything the plan view draws, in plan metres."""

    frame: PlanFrame
    outline: FloatArray
    #: Centerline sorted by ``s``.
    centerline: FloatArray
    #: (n, 3) sorted by ``s``: plan ``s``, centre ``t`` and half width of each section marker.
    section_marks: FloatArray
    utilities: list[PlanUtility]
    #: Station range for the chainage labels.
    stations: tuple[float, float] | None
    #: ``(s_min, s_max, t_min, t_max)`` of everything drawn.
    bounds: tuple[float, float, float, float]
    georeferenced: bool


def _section_marks(analysis: Analysis, frame: PlanFrame, centerline: FloatArray) -> FloatArray:
    geometry = analysis.geometry
    sections = [s for s in geometry.sections if math.isfinite(s.station)]
    if not sections:
        return np.empty((0, 3))
    fallback = geometry.width_top if math.isfinite(geometry.width_top) else 0.0
    widths = np.array([s.top_width for s in sections], dtype=np.float64)
    widths = np.where(np.isfinite(widths), widths, fallback)
    s = np.array([section.station for section in sections], dtype=np.float64)
    s *= frame.station_factor
    t = np.interp(s, centerline[:, 0], centerline[:, 1]) if len(centerline) else np.zeros_like(s)
    marks = np.column_stack([s, t, np.maximum(widths, 0.0) / 2])
    return marks[np.argsort(marks[:, 0], kind="stable")]


def plan_data(analysis: Analysis) -> PlanData | None:
    """Collect the plan geometry; ``None`` when there is nothing to draw."""
    frame = PlanFrame.from_frame(analysis.frame)
    outline = frame.project(finite_rows(analysis.geometry.outline, 2))
    centerline = frame.project(finite_rows(analysis.geometry.centerline, 2))
    centerline = centerline[np.argsort(centerline[:, 0], kind="stable")]
    marks = _section_marks(analysis, frame, centerline)
    utilities = [
        footprint
        for utility in analysis.utilities
        if (footprint := PlanUtility.from_utility(utility, frame)) is not None
    ]
    reach = np.column_stack([np.zeros(len(marks)), marks[:, 2]])
    parts = [outline, centerline, marks[:, :2] - reach, marks[:, :2] + reach]
    parts.extend(footprint.extent() for footprint in utilities)
    everything = np.vstack(parts)
    everything = everything[np.all(np.isfinite(everything), axis=1)]
    if not len(everything):
        return None
    stations = station_extent(analysis)
    if stations is not None:
        # Keep every chainage tick inside the drawing.
        ends_s = np.array(stations) * frame.station_factor
        ends_t = (
            np.interp(ends_s, centerline[:, 0], centerline[:, 1])
            if len(centerline)
            else np.zeros(2)
        )
        everything = np.vstack([everything, np.column_stack([ends_s, ends_t])])
    lo, hi = everything.min(axis=0), everything.max(axis=0)
    crs = analysis.cloud.crs
    return PlanData(
        frame=frame,
        outline=outline,
        centerline=centerline,
        section_marks=marks,
        utilities=sorted(utilities, key=lambda footprint: float(footprint.center[0])),
        stations=stations,
        bounds=(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])),
        georeferenced=bool(crs and crs.strip()),
    )


# --------------------------------------------------------------------------- drawing


@dataclass(frozen=True, slots=True)
class _Placement:
    """Screen placement of the plan for one canvas (uniform scale, y down)."""

    scale: float
    x0: float
    s0: float
    y_mid: float
    t_mid: float

    def x(self, s: float) -> float:
        return self.x0 + (s - self.s0) * self.scale

    def y(self, t: float) -> float:
        return self.y_mid - (t - self.t_mid) * self.scale

    def points(self, plan: FloatArray) -> FloatArray:
        return np.column_stack(
            [
                self.x0 + (plan[:, 0] - self.s0) * self.scale,
                self.y_mid - (plan[:, 1] - self.t_mid) * self.scale,
            ]
        )


def _footprint(footprint: PlanUtility, place: _Placement) -> str:
    """Footprint path: straight sides joined by elliptical end caps (true size)."""
    center = place.points(footprint.center[None, :])[0]
    radius = footprint.radius * place.scale
    if footprint.vertical:
        return el("circle", cx=float(center[0]), cy=float(center[1]), r=radius, class_="utility")
    axis = np.array([footprint.axis[0], -footprint.axis[1]])
    normal = np.array([axis[1], -axis[0]])
    half = footprint.half_length * place.scale
    corners = [
        center - axis * half + normal * radius,
        center + axis * half + normal * radius,
        center + axis * half - normal * radius,
        center - axis * half - normal * radius,
    ]
    p1, p2, p3, p4 = (f"{num(p[0])},{num(p[1])}" for p in corners)
    angle = math.degrees(math.atan2(axis[1], axis[0]))
    arc = f"A{num(footprint.cap * place.scale)} {num(radius)} {num(angle)} 0 1"
    return el("path", d=f"M{p1}L{p2}{arc} {p3}L{p4}{arc} {p1}Z", class_="utility")


def _continuation(footprint: PlanUtility, place: _Placement) -> str:
    """Dashed axis beyond the visible part: the utility continues under ground."""
    if footprint.vertical:
        return ""
    reach = footprint.half_length + footprint.extension
    ends = footprint.center + np.outer([-reach, reach], footprint.axis)
    return el("path", d=path_data(place.points(ends)), class_="utility-axis")


def _reach_above(footprint: PlanUtility, scale: float) -> float:
    """Screen distance from the centre up to where the drawn utility meets its vertical.

    The footprint and its dashed continuation form a band of half width ``r``
    around the axis; the vertical through the centre leaves that band after
    ``min(r / |a_x|, L / |a_y|)``, with ``a`` the axis on screen and ``L`` the
    drawn half length.
    """
    radius = footprint.radius * scale
    if footprint.vertical:
        return radius
    a_x, a_y = abs(float(footprint.axis[0])), abs(float(footprint.axis[1]))
    length = (footprint.half_length + footprint.extension) * scale
    across = radius / a_x if a_x > 1e-12 else math.inf
    along = length / a_y if a_y > 1e-12 else math.inf
    return min(across, along)


def _utility_layer(data: PlanData, place: _Placement, label_y: float) -> str:
    """Footprints at true size (with a minimum marker) and non-overlapping id labels."""
    shapes: list[str] = []
    labels: list[str] = []
    last_right = -math.inf
    for footprint in data.utilities:
        cx, cy = (float(v) for v in place.points(footprint.center[None, :])[0])
        shapes.append(_continuation(footprint, place))
        shapes.append(_footprint(footprint, place))
        tiny = (
            2 * max(footprint.half_length, footprint.radius) * place.scale < 2 * _MIN_UTILITY_RADIUS
        )
        if tiny:
            shapes.append(el("circle", cx=cx, cy=cy, r=_MIN_UTILITY_RADIUS, class_="utility"))
        half_width = text_width(footprint.label, CHART_FONT_SIZE) / 2
        if cx - half_width < last_right + 6:
            continue
        last_right = cx + half_width
        labels.append(text(cx, label_y, footprint.label, cls="label-utility"))
        reach = max(_reach_above(footprint, place.scale), _MIN_UTILITY_RADIUS if tiny else 0.0)
        top = cy - reach
        if top - (label_y + 4) > 3:
            labels.append(
                el("path", d=f"M{num(cx)},{num(label_y + 4)}V{num(top - 2)}", class_="leader")
            )
    return el("g", *shapes, class_="utilities") + el("g", *labels)


def _section_mark_layer(data: PlanData, place: _Placement) -> str:
    """Hairlines across the trench at the cross-section stations, thinned to stay apart."""
    marks = data.section_marks
    if not len(marks):
        return ""
    xs = place.x0 + (marks[:, 0] - place.s0) * place.scale
    if len(xs) > 1:
        spacing = float(np.median(np.diff(xs)))
        stride = math.ceil(_MIN_MARK_SPACING / spacing) if spacing > 0 else len(xs)
        keep = np.arange(0, len(xs), max(stride, 1))
        marks, xs = marks[keep], xs[keep]
    tops = place.y_mid - (marks[:, 1] + marks[:, 2] - place.t_mid) * place.scale - 3
    bottoms = place.y_mid - (marks[:, 1] - marks[:, 2] - place.t_mid) * place.scale + 3
    d = "".join(f"M{num(x)},{num(a)}V{num(b)}" for x, a, b in zip(xs, tops, bottoms, strict=True))
    return el("path", d=d, class_="section-mark")


def _chainage_layer(data: PlanData, place: _Placement, canvas: Canvas, y: float) -> str:
    """Round-station ticks and labels (``0+005``) on one baseline below the trench."""
    if data.stations is None:
        return ""
    first, last = data.stations
    factor = data.frame.station_factor
    span_px = (last - first) * factor * place.scale
    values = nice_ticks(first, last, max(2, int(span_px // canvas.label_spacing) + 1))
    decimals = tick_decimals(values, max_decimals=2)
    parts: list[str] = []
    for station in values:
        x = place.x(station * factor)
        label = format_station(station, decimals)
        half = text_width(label, CHART_FONT_SIZE) / 2
        label_x = min(max(x, half + 2), canvas.width - half - 2)
        parts.append(el("path", d=f"M{num(x)},{num(y)}v5", class_="tick"))
        parts.append(text(label_x, y + 17, label, cls="label-station"))
    return el("g", *parts)


def _scale_bar(right: float, y: float, scale: float, max_px: float) -> tuple[str, float]:
    """Two-segment scale bar of a round length (1-2-5 rule) ending at ``right``.

    Returns the markup and the bar's left edge.
    """
    length = nice_floor(max_px / scale)
    width = length * scale
    x = right - width
    caption = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    markup = el(
        "g",
        el("rect", x=x, y=y, width=width, height=4, class_="scalebar-track"),
        el("rect", x=x, y=y, width=width / 2, height=4, class_="scalebar-fill"),
        text(x, y - 6, "0", cls="label-scale", anchor="start"),
        text(right, y - 6, caption, cls="label-scale", anchor="end"),
        class_="scalebar",
    )
    return markup, x


def _compass(cx: float, cy: float, rotation: float) -> str:
    """Compass: a needle rotated to grid north and an upright "N" beyond its tip."""
    theta = math.radians(rotation)
    return el(
        "g",
        el("circle", cx=cx, cy=cy, r=12, class_="compass-ring"),
        el(
            "g",
            el("path", d="M0,-9.5L3.4,0H-3.4Z", class_="compass-north"),
            el("path", d="M0,9.5L3.4,0H-3.4Z", class_="compass-south"),
            transform=f"translate({num(cx)} {num(cy)}) rotate({num(rotation, 2)})",
        ),
        text(cx + 19 * math.sin(theta), cy - 19 * math.cos(theta) + 3.8, "N", cls="label-north"),
        class_="compass",
    )


def _orientation(data: PlanData, canvas: Canvas, y: float, scale: float, pad_x: float) -> str:
    """Scale bar and compass, grouped at the right below the chainage."""
    cx = canvas.width - pad_x - 14
    bar, bar_left = _scale_bar(cx - 34, y + 2, scale, 200.0 if canvas is WIDE else 130.0)
    parts = [bar, _compass(cx, y, data.frame.north_rotation_deg)]
    if not data.georeferenced:
        parts.append(text(bar_left - 18, y + 6, "Grid north", cls="label-scale", anchor="end"))
    return "".join(parts)


def plan_svg(data: PlanData, canvas: Canvas, uid: str) -> str:
    """Render the plan for one canvas: auto-fitted, uniform scale, padded."""
    wide = canvas is WIDE
    pad_x = 28.0 if wide else 20.0
    s_lo, s_hi, t_lo, t_hi = data.bounds
    span_s, span_t = max(s_hi - s_lo, 0.5), max(t_hi - t_lo, 0.1)
    inner_w = canvas.width - 2 * pad_x
    scale = min(inner_w / span_s, (280.0 if wide else 190.0) / span_t)
    band_h = max(span_t * scale, 32.0)
    label_y = 20.0
    band_top = label_y + 12.0 if data.utilities else 14.0
    place = _Placement(
        scale=scale,
        x0=pad_x + (inner_w - span_s * scale) / 2,
        s0=(s_lo + s_hi - span_s) / 2,
        y_mid=band_top + band_h / 2,
        t_mid=(t_lo + t_hi) / 2,
    )
    chain_y = band_top + band_h + 8
    chrome_y = chain_y + 54
    height = chrome_y + 30

    layers = []
    if len(data.outline) >= 3:
        ring = simplify(place.points(data.outline), _TOLERANCE)
        layers.append(el("path", d=path_data(ring, closed=True), class_="outline"))
    layers.append(_section_mark_layer(data, place))
    if len(data.centerline) >= 2:
        line = simplify(place.points(data.centerline), _TOLERANCE)
        layers.append(el("path", d=path_data(line), class_="centerline"))
    layers.append(_utility_layer(data, place, label_y))
    layers.append(_chainage_layer(data, place, canvas, chain_y))
    layers.append(_orientation(data, canvas, chrome_y, scale, pad_x))
    description = (
        "Trench outline seen from above, rotated so that stations increase from left to right. "
        f"Axis bearing {format_number(data.frame.bearing_deg, 1)} degrees from grid north. "
        f"{len(data.utilities)} utilities drawn at true diameter."
    )
    return svg_root(
        uid, canvas.width, height, "Plan view", description, "".join(layers), cls="plan"
    )


def plan_section(analysis: Analysis) -> str:
    """Plan view section, or an empty state when there is no plan geometry."""
    lead = "The excavation from above, rotated so that stations run from left to right."
    data = plan_data(analysis)
    if data is None:
        return section_block("plan", "Plan view", lead, empty_state("No plan geometry available."))
    keys = [("outline", "Trench top edge"), ("centerline", "Floor centerline")]
    if len(data.section_marks):
        keys.append(("section", "Cross-section"))
    if data.utilities:
        keys.append(("utility", "Utility at true diameter"))
    bearing = format_number(data.frame.bearing_deg, 1)
    caption = legend(keys) + note(
        f"Trench axis bearing {bearing}° from grid north."
        if data.georeferenced
        else f"No coordinate system: north is the +Y axis of the scan (grid north). "
        f"Trench axis bearing {bearing}°."
    )
    variants = {canvas.name: plan_svg(data, canvas, f"plan-{canvas.name}") for canvas in CANVASES}
    return section_block(
        "plan", "Plan view", lead, chart_figure(variants, caption, cls="chart-plan")
    )
