"""Longitudinal profile: ground and floor elevation along the trench axis.

Elevations are world values (local z + offset z). The vertical scale is a round
multiple of the horizontal one (vertical exaggeration), chosen per chart variant
so the plot has a readable height. Utilities are circles whose vertical extent
is true to that scale, so crown and invert elevations read correctly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trenchtwin.model import Analysis, FloatArray
from trenchtwin.report.derive import elevation_offset, finite_values
from trenchtwin.report.formatting import (
    esc,
    format_number,
    format_quantity,
    format_station,
    tick_decimals,
)
from trenchtwin.report.layout import (
    CANVASES,
    CHART_FONT_SIZE,
    WIDE,
    Canvas,
    chart_figure,
    empty_state,
    legend,
    section_block,
)
from trenchtwin.report.svg import (
    LinearScale,
    decimate,
    el,
    finite_runs,
    line_path,
    nice_ticks,
    num,
    path_data,
    simplify,
    svg_root,
    text,
    text_width,
)

#: Smallest on-screen radius of a utility marker.
_MIN_UTILITY_RADIUS = 2.5
#: Narrowest gap (user units) that gets a "No data" label.
_GAP_LABEL_WIDTH = 52.0


@dataclass(frozen=True, slots=True)
class ProfileUtility:
    """A utility as seen in the profile: a circle at its station and axis elevation."""

    label: str
    station: float
    elevation: float
    radius: float


@dataclass(frozen=True, slots=True)
class ProfileData:
    """Profile series in world elevations, sorted by station; NaN marks missing data."""

    stations: FloatArray
    ground: FloatArray
    floor: FloatArray
    utilities: list[ProfileUtility]
    #: Station intervals without floor data.
    gaps: list[tuple[float, float]]
    station_range: tuple[float, float]
    elevation_range: tuple[float, float]
    #: Fraction of profile samples with floor data.
    floor_coverage: float


def _gaps(stations: FloatArray, floor: FloatArray) -> list[tuple[float, float]]:
    """Station intervals without floor data, bridged to the neighbouring samples."""
    last = len(stations) - 1
    return [
        (float(stations[max(start - 1, 0)]), float(stations[min(stop, last)]))
        for start, stop in finite_runs(~np.isfinite(floor))
    ]


def _profile_utilities(analysis: Analysis, dz: float) -> list[ProfileUtility]:
    found = []
    for utility in analysis.utilities:
        axis = np.asarray(utility.axis_point, dtype=np.float64).reshape(-1)
        values = (utility.station, utility.radius, float(axis[2]) if axis.size == 3 else math.nan)
        if all(math.isfinite(v) for v in values) and utility.radius > 0:
            found.append(
                ProfileUtility(utility.id, utility.station, float(axis[2]) + dz, utility.radius)
            )
    return sorted(found, key=lambda u: u.station)


def profile_data(analysis: Analysis) -> ProfileData | None:
    """Collect the profile series; ``None`` when there is nothing to plot."""
    profile = analysis.geometry.profile
    dz = elevation_offset(analysis)
    columns = [
        np.asarray(values, dtype=np.float64).reshape(-1)
        for values in (profile.stations, profile.ground_z, profile.floor_z)
    ]
    n = min(len(column) for column in columns)
    stations, ground, floor = (column[:n] for column in columns)
    valid = np.isfinite(stations)
    order = np.argsort(stations[valid], kind="stable")
    stations, ground, floor = (column[valid][order] for column in (stations, ground, floor))
    ground, floor = ground + dz, floor + dz

    utilities = _profile_utilities(analysis, dz)
    elevations = np.concatenate(
        [
            finite_values(ground),
            finite_values(floor),
            [u.elevation + u.radius for u in utilities],
            [u.elevation - u.radius for u in utilities],
        ]
    )
    station_values = np.concatenate([stations, [u.station for u in utilities]])
    if not elevations.size or not station_values.size:
        return None
    s_lo, s_hi = float(np.min(station_values)), float(np.max(station_values))
    if s_hi - s_lo < 1.0:
        s_lo, s_hi = (s_lo + s_hi) / 2 - 0.5, (s_lo + s_hi) / 2 + 0.5
    z_lo, z_hi = float(np.min(elevations)), float(np.max(elevations))
    pad = max(0.08 * (z_hi - z_lo), 0.1)
    coverage = analysis.geometry.floor_coverage
    if not math.isfinite(coverage):
        coverage = float(np.isfinite(floor).mean()) if len(floor) else 0.0
    return ProfileData(
        stations=stations,
        ground=ground,
        floor=floor,
        utilities=utilities,
        gaps=_gaps(stations, floor) if len(stations) else [],
        station_range=(s_lo, s_hi),
        elevation_range=(z_lo - pad, z_hi + pad),
        floor_coverage=min(max(coverage, 0.0), 1.0),
    )


# --------------------------------------------------------------------------- drawing


@dataclass(frozen=True, slots=True)
class _Axes:
    """Plot area, scales and elevation ticks of one rendering."""

    x: LinearScale
    y: LinearScale
    left: float
    top: float
    width: float
    height: float
    exaggeration: float
    z_ticks: list[float]
    z_decimals: int

    @property
    def bottom(self) -> float:
        return self.top + self.height

    @property
    def right(self) -> float:
        return self.left + self.width


def round_exaggeration(raw: float) -> float:
    """Largest round exaggeration (1, 2, 2.5 or 5 × 10^k) not above ``raw``; at least 1."""
    if not math.isfinite(raw) or raw <= 1:
        return 1.0
    exponent = math.floor(math.log10(raw))
    for mantissa in (5.0, 2.5, 2.0, 1.0):
        candidate = mantissa * 10.0**exponent
        if candidate <= raw * (1 + 1e-9):
            return candidate
    return 10.0**exponent  # pragma: no cover - the mantissa 1 always qualifies


def _axes(data: ProfileData, canvas: Canvas) -> _Axes:
    """Fit the plot: margins, horizontal scale and a round vertical exaggeration."""
    wide = canvas is WIDE
    target_h = 200.0 if wide else 170.0
    max_z_ticks = 6 if wide else 5
    s_lo, s_hi = data.station_range
    z_lo, z_hi = data.elevation_range
    z_ticks = nice_ticks(z_lo, z_hi, max_z_ticks)
    z_decimals = tick_decimals(z_ticks)
    label_w = max(text_width(format_number(z, z_decimals), CHART_FONT_SIZE) for z in z_ticks)
    left, right, top = label_w + 14.0, (16.0 if wide else 12.0), 26.0
    plot_w = canvas.width - left - right
    sx = plot_w / (s_hi - s_lo)
    natural_h = (z_hi - z_lo) * sx
    if natural_h > target_h:
        sx, exaggeration = target_h / (z_hi - z_lo), 1.0
    else:
        exaggeration = round_exaggeration(target_h / natural_h)
    width = (s_hi - s_lo) * sx
    height = (z_hi - z_lo) * sx * exaggeration
    x0 = left + (plot_w - width) / 2
    return _Axes(
        x=LinearScale((s_lo, s_hi), (x0, x0 + width)),
        y=LinearScale((z_lo, z_hi), (top + height, top)),
        left=x0,
        top=top,
        width=width,
        height=height,
        exaggeration=exaggeration,
        z_ticks=z_ticks,
        z_decimals=z_decimals,
    )


def _grid(axes: _Axes) -> str:
    """Horizontal gridlines with elevation labels and the unit."""
    parts = []
    for z in axes.z_ticks:
        y = axes.y(z)
        parts.append(el("path", d=f"M{num(axes.left)},{num(y)}H{num(axes.right)}", class_="grid"))
        label = format_number(z, axes.z_decimals)
        parts.append(text(axes.left - 8, y + 3.8, label, cls="label-axis", anchor="end"))
    parts.append(text(axes.left - 8, 12, "m", cls="label-unit", anchor="end"))
    return el("g", *parts)


def _station_axis(axes: _Axes, data: ProfileData, canvas: Canvas) -> str:
    """Baseline with round-station ticks and chainage labels."""
    s_lo, s_hi = data.station_range
    max_labels = max(2, int(axes.width // canvas.label_spacing) + 1)
    stations = nice_ticks(s_lo, s_hi, max_labels)
    decimals = tick_decimals(stations, max_decimals=2)
    parts = [el("path", d=f"M{num(axes.left)},{num(axes.bottom)}H{num(axes.right)}", class_="axis")]
    for station in stations:
        x = axes.x(station)
        label = format_station(station, decimals)
        half = text_width(label, CHART_FONT_SIZE) / 2
        label_x = min(max(x, half + 2), canvas.width - half - 2)
        parts.append(el("path", d=f"M{num(x)},{num(axes.bottom)}v4", class_="tick"))
        parts.append(text(label_x, axes.bottom + 18, label, cls="label-station"))
    return el("g", *parts)


def _gap_layer(axes: _Axes, data: ProfileData) -> str:
    """Light bands over station intervals without floor data."""
    parts = []
    for start, stop in data.gaps:
        x0, x1 = axes.x(start), axes.x(stop)
        if x1 - x0 < 0.5:
            continue
        parts.append(el("rect", x=x0, y=axes.top, width=x1 - x0, height=axes.height, class_="gap"))
        if x1 - x0 >= _GAP_LABEL_WIDTH:
            label_y = axes.top + axes.height / 2 + 3.5
            parts.append(text((x0 + x1) / 2, label_y, "No data", cls="label-gap"))
    return el("g", *parts) if parts else ""


def _excavation(axes: _Axes, data: ProfileData) -> str:
    """Shaded band between ground and floor wherever both are known."""
    xs = axes.x(data.stations)
    shapes = []
    for start, stop in finite_runs(np.isfinite(data.ground) & np.isfinite(data.floor)):
        if stop - start < 2:
            continue
        edges = [
            simplify(decimate(np.column_stack([xs[start:stop], axes.y(z[start:stop])])), 0.3)
            for z in (data.ground, data.floor)
        ]
        shapes.append(path_data(np.vstack([edges[0], edges[1][::-1]]), closed=True))
    return el("path", d="".join(shapes), class_="excavation") if shapes else ""


def _utility_layer(axes: _Axes, data: ProfileData) -> str:
    """Utility circles (true vertical size, minimum marker) and non-overlapping labels."""
    shapes, labels = [], []
    last_right = -math.inf
    scale_y = abs(axes.y.factor)
    for utility in data.utilities:
        cx, cy = axes.x(utility.station), axes.y(utility.elevation)
        radius = max(utility.radius * scale_y, _MIN_UTILITY_RADIUS)
        shapes.append(el("circle", cx=cx, cy=cy, r=radius, class_="utility"))
        half = text_width(utility.label, CHART_FONT_SIZE) / 2
        if cx - half < last_right + 6:
            continue
        last_right = cx + half
        labels.append(text(cx, max(cy - radius - 6, 12.0), utility.label, cls="label-utility"))
    return el("g", *shapes, class_="utilities") + el("g", *labels)


def profile_svg(data: ProfileData, canvas: Canvas, uid: str) -> tuple[str, float]:
    """Render the profile for one canvas; returns the SVG and its vertical exaggeration."""
    axes = _axes(data, canvas)
    xs = axes.x(data.stations)
    layers = [
        _grid(axes),
        _gap_layer(axes, data),
        _excavation(axes, data),
        el("path", d=line_path(xs, axes.y(data.ground)), class_="ground"),
        el("path", d=line_path(xs, axes.y(data.floor)), class_="floor"),
        _utility_layer(axes, data),
        _station_axis(axes, data, canvas),
    ]
    s_lo, s_hi = data.station_range
    z_lo, z_hi = data.elevation_range
    description = (
        f"Ground and floor elevation from station {format_station(s_lo)} to "
        f"{format_station(s_hi)}, between {format_number(z_lo, 2)} and "
        f"{format_number(z_hi, 2)} m, vertical exaggeration {axes.exaggeration:g} times, "
        f"with {len(data.utilities)} utilities."
    )
    svg = svg_root(
        uid,
        canvas.width,
        axes.bottom + 30,
        "Longitudinal profile",
        description,
        "".join(layers),
        cls="profile",
    )
    return svg, axes.exaggeration


def _exaggeration_note(by_canvas: dict[str, float]) -> str:
    """Caption sentence; differing values per variant are shown with their own chart."""

    def sentence(value: float) -> str:
        return (
            f"Vertical exaggeration {value:g}×." if value != 1 else "True scale (no exaggeration)."
        )

    values = set(by_canvas.values())
    if len(values) == 1:
        return esc(sentence(values.pop()))
    return "".join(
        f'<span class="only-{name}">{esc(sentence(value))}</span>'
        for name, value in by_canvas.items()
    )


def profile_section(analysis: Analysis) -> str:
    """Longitudinal profile section, or an empty state without profile data."""
    lead = "Ground and floor elevation along the trench axis."
    data = profile_data(analysis)
    if data is None:
        body = empty_state("No profile data available.")
        return section_block("profile", "Longitudinal profile", lead, body)
    rendered = {c.name: profile_svg(data, c, f"profile-{c.name}") for c in CANVASES}
    keys = [("ground", "Ground"), ("floor", "Floor"), ("excavation", "Excavation")]
    if data.utilities:
        keys.append(("utility", "Utility"))
    if data.gaps:
        keys.append(("gap", "No floor data"))
    coverage = format_quantity(100 * data.floor_coverage, "%", 0)
    caption = legend(keys) + (
        f'<p class="note">Elevations in metres. '
        f"{_exaggeration_note({name: ve for name, (_, ve) in rendered.items()})} "
        f"Floor found at {esc(coverage)} of stations.</p>"
    )
    variants = {name: svg for name, (svg, _) in rendered.items()}
    figure = chart_figure(variants, caption, cls="chart-profile")
    return section_block("profile", "Longitudinal profile", lead, figure)
