"""Edge-case analyses for the report tests (built from or alongside ``sample_analysis``).

The builders are plain functions so scripts can reuse them; the fixtures wrap them.
German cases use ETRS89 / UTM zone 32N (EPSG:25832).
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from trenchtwin.model import (
    Analysis,
    CloudSummary,
    CrossSection,
    Label,
    LongProfile,
    Plane,
    QACheck,
    Status,
    TrenchFrame,
    TrenchGeometry,
    Utility,
)

UTM32N = "EPSG:25832"
#: A plausible origin near Munich in UTM 32N, with a realistic elevation.
MUNICH_OFFSET = np.array([691_000.0, 5_334_000.0, 0.0])

DIN_CHECKS: list[tuple[str, str, Status, float | None, str, str, str]] = [
    (
        "width.din_en_1610",
        "Trench width at the sole (DIN EN 1610, DN 300: OD + 0.70 m)",
        Status.FAIL,
        0.92,
        "≥ 1.00 m",
        "m",
        "Bottom width is 8 cm below the DIN EN 1610 minimum between 0+004 and 0+009.",
    ),
    (
        "safety.din_4124",
        "Unsupported vertical walls deeper than 1.25 m (DIN 4124)",
        Status.FAIL,
        1.52,
        "≤ 1.25 m without shoring",
        "m",
        "Walls are near vertical and deeper than 1.25 m: install shoring or batter the walls "
        "to 45° before anyone enters the trench.",
    ),
    (
        "floor.coverage",
        "Floor coverage",
        Status.WARN,
        86.0,
        "≥ 90 %",
        "%",
        "No floor data between 0+011 and 0+014 (standing water).",
    ),
]


def with_status_checks(analysis: Analysis, checks: list[QACheck]) -> Analysis:
    """Copy of ``analysis`` with ``checks`` prepended to its QA list."""
    result = copy.deepcopy(analysis)
    result.qa = [*checks, *result.qa]
    return result


def make_gaps_fail(base: Analysis) -> Analysis:
    """No utilities, NaN gaps in profile and sections, failing DIN checks, UTM 32N."""
    analysis = copy.deepcopy(base)
    analysis.utilities = []
    analysis.qa = [QACheck(*row) for row in DIN_CHECKS] + [
        check for check in analysis.qa if not check.id.startswith("utility.")
    ]
    profile = analysis.geometry.profile
    stations = profile.stations
    floor_gap = (stations > 11.0) & (stations < 14.0)
    both_gap = (stations > 16.5) & (stations < 17.5)
    profile.floor_z[floor_gap | both_gap] = np.nan
    profile.depth[floor_gap | both_gap] = np.nan
    profile.ground_z[both_gap] = np.nan
    profile.floor_z[stations < 9] -= 0.04 * np.sin(stations[stations < 9])
    analysis.geometry.floor_coverage = float(np.isfinite(profile.floor_z).mean())
    for section in analysis.geometry.sections:
        if 11.0 < section.station < 14.0:
            section.floor_z = math.nan
            section.depth = math.nan
            section.bottom_width = math.nan
            section.points = section.points[section.points[:, 1] > -1.2]
    analysis.cloud.crs = UTM32N
    analysis.cloud.offset = MUNICH_OFFSET + np.array([0.0, 0.0, 512.0])
    analysis.cloud.bounds_min = analysis.cloud.bounds_min - np.array([440000.0, 4470000.0, 100.0])
    analysis.cloud.bounds_min += analysis.cloud.offset
    analysis.cloud.bounds_max = analysis.cloud.bounds_max - np.array([440000.0, 4470000.0, 100.0])
    analysis.cloud.bounds_max += analysis.cloud.offset
    analysis.warnings = [
        "Floor not detected between stations 0+011 and 0+014 (standing water?).",
        "Ground surface missing around station 0+017.",
    ]
    analysis.timings_ms = {"load": 41.2, "segment": 230.5, "geometry": 88.0, "total": 512.9}
    return analysis


def _section_points(half: float, depth: float, rng: np.random.Generator) -> np.ndarray:
    left = np.c_[np.linspace(-1.4, -half, 8), np.zeros(8)]
    wall_l = np.c_[np.full(10, -half), np.linspace(0, -depth, 10)]
    floor = np.c_[np.linspace(-half, half, 10), np.full(10, -depth)]
    wall_r = np.c_[np.full(10, half), np.linspace(-depth, 0, 10)]
    right = np.c_[np.linspace(half, 1.4, 8), np.zeros(8)]
    points = np.vstack([left, wall_l, floor, wall_r, right])
    return points + rng.normal(0.0, 0.01, points.shape)


def make_long_trench(length: float = 5000.0, seed: int = 7) -> Analysis:
    """A 5 km trench on a 35° bearing in UTM 32N with 36 utilities and 45 QA checks."""
    rng = np.random.default_rng(seed)
    bearing = math.radians(35.0)
    u = np.array([math.sin(bearing), math.cos(bearing), 0.0])
    v = np.array([-u[1], u[0], 0.0])
    stations = np.arange(0.0, length + 1e-9, 0.25)
    k = len(stations)
    ground = 3.0 * np.sin(stations / 700.0) + 0.6 * np.sin(stations / 61.0)
    depth = 1.45 + 0.25 * np.sin(stations / 230.0) + rng.normal(0.0, 0.01, k)
    floor = ground - depth
    width = 0.9 + 0.08 * np.sin(stations / 97.0)
    lateral = 0.4 * np.sin(stations / 380.0)
    floor_gap = (stations > 1200) & (stations < 1290)
    both_gap = (stations > 3100) & (stations < 3160)
    floor_p, ground_p, depth_p = floor.copy(), ground.copy(), depth.copy()
    floor_p[floor_gap | both_gap] = np.nan
    depth_p[floor_gap | both_gap] = np.nan
    ground_p[both_gap] = np.nan
    origin = np.array([0.0, 0.0, ground[0]])
    axis_xy = stations[:, None] * u[None, :] + lateral[:, None] * v[None, :]
    centerline = np.c_[axis_xy[:, :2], floor]
    every = slice(None, None, 4)
    left = axis_xy[every] + (width[every] / 2)[:, None] * v[None, :]
    right = axis_xy[every] - (width[every] / 2)[:, None] * v[None, :]
    outline = np.vstack([left, right[::-1], left[:1]])
    outline[:, 2] = np.r_[ground[every], ground[every][::-1], ground[:1]]
    sections = []
    for s in np.arange(0.0, length + 1e-9, 1.0):
        # Slice points are (offset across the frame axis, local z): follow the
        # centerline's lateral drift and the terrain.
        points = _section_points(0.45, 1.45, rng)
        points[:, 0] += 0.4 * math.sin(s / 380.0)
        ground_s = float(np.interp(s, stations, ground))
        points[:, 1] += ground_s
        sections.append(
            CrossSection(
                station=float(s),
                points=points,
                ground_z=ground_s,
                floor_z=ground_s - 1.45,
                top_width=0.92,
                bottom_width=0.88,
                depth=1.45,
            )
        )
    kinds = ["water", "gas", "telecom", "power", "sewer", "district heating"]
    utilities = []
    for index, s in enumerate(np.sort(rng.uniform(20, length - 20, 36))):
        angle = math.radians(rng.uniform(40, 90))
        direction = math.cos(angle) * u + math.sin(angle) * v
        radius = float(rng.choice([0.04, 0.0625, 0.1, 0.15, 0.25, 0.4]))
        ground_s = float(np.interp(s, stations, ground))
        axis_point = s * u + float(np.interp(s, stations, lateral)) * v
        axis_point[2] = ground_s - rng.uniform(0.5, 1.2) - radius
        utilities.append(
            Utility(
                id=f"U{index + 1}",
                kind=str(rng.choice(kinds)),
                axis_point=axis_point,
                direction=direction,
                radius=radius,
                cover=float(ground_s - axis_point[2] - radius),
                station=float(s),
                crossing_angle_deg=math.degrees(angle),
                visible_length=0.95,
                inliers=int(rng.integers(80, 900)),
                rmse=0.004,
                confidence=float(rng.uniform(0.55, 0.99)),
            )
        )
    qa = [QACheck(*row) for row in DIN_CHECKS]
    statuses = [Status.PASS] * 30 + [Status.WARN] * 8 + [Status.FAIL] * 4
    for index, status in enumerate(statuses):
        qa.append(
            QACheck(
                id=f"section.{index:03d}.width",
                title=f"Width at station {index * 117:,} m (DIN EN 1610 working space)",
                status=status,
                value=0.85 + 0.01 * index,
                limit="≥ 0.90 m",
                unit="m",
                message="OK" if status is Status.PASS else "Working space narrower than required.",
            )
        )
    profile = LongProfile(
        stations=stations,
        ground_z=ground_p,
        floor_z=floor_p,
        depth=depth_p,
        width_top=width,
        width_bottom=width - 0.04,
    )
    geometry = TrenchGeometry(
        length=length,
        width_top=0.92,
        width_bottom=0.88,
        depth_mean=float(np.nanmean(depth_p)),
        depth_min=float(np.nanmin(depth_p)),
        depth_max=float(np.nanmax(depth_p)),
        volume=float(length * 0.9 * 1.45),
        floor_slope_pct=-0.06,
        floor_roughness=0.021,
        wall_angle_left_deg=84.2,
        wall_angle_right_deg=86.9,
        floor_coverage=float(np.isfinite(floor_p).mean()),
        ground_plane=Plane(normal=np.array([0.0, 0.0, 1.0]), d=0.0),
        centerline=centerline,
        outline=outline,
        profile=profile,
        sections=sections,
    )
    offset = MUNICH_OFFSET + np.array([0.0, 0.0, 508.0])
    world = np.c_[axis_xy[:, :2], ground] + offset
    n = 41_250_118
    return Analysis(
        version="0.2.0",
        cloud=CloudSummary(
            n_points=n,
            n_used=6_120_544,
            bounds_min=world.min(axis=0) - np.array([2.0, 2.0, 2.0]),
            bounds_max=world.max(axis=0) + np.array([2.0, 2.0, 0.5]),
            offset=offset,
            crs=UTM32N,
            density_pts_m2=1830.0,
            spacing_m=0.012,
        ),
        frame=TrenchFrame(origin=origin, u=u, v=v, w=np.array([0.0, 0.0, 1.0])),
        geometry=geometry,
        utilities=utilities,
        qa=qa,
        labels=np.full(16, Label.GROUND, dtype=np.uint8),
        warnings=["Floor not detected between stations 1+200 and 1+290 (standing water)."],
        timings_ms={"load": 8210.0, "segment": 22841.0, "utilities": 9120.4, "total": 61234.0},
    )


def make_single_section(base: Analysis) -> Analysis:
    """One section, local coordinates without CRS, axis rotated to the north-west, all pass."""
    analysis = copy.deepcopy(base)
    angle = math.radians(140.0)
    u = np.array([math.cos(angle), math.sin(angle), 0.0])
    rotation = np.array([[u[0], -u[1], 0.0], [u[1], u[0], 0.0], [0.0, 0.0, 1.0]])
    analysis.frame = TrenchFrame(
        origin=np.zeros(3), u=u, v=rotation @ np.array([0.0, 1.0, 0.0]), w=np.array([0, 0, 1.0])
    )
    geometry = analysis.geometry
    geometry.outline = geometry.outline @ rotation.T
    geometry.centerline = geometry.centerline @ rotation.T
    geometry.sections = [geometry.sections[10]]
    for utility in analysis.utilities:
        utility.axis_point = rotation @ utility.axis_point
        utility.direction = rotation @ utility.direction
    analysis.qa = [check for check in analysis.qa if check.status is Status.PASS]
    analysis.cloud.crs = None
    analysis.cloud.offset = np.zeros(3)
    analysis.cloud.bounds_min = np.array([-15.2, -1.1, -1.5])
    analysis.cloud.bounds_max = np.array([1.1, 13.4, 0.0])
    return analysis


def make_degenerate(base: Analysis) -> Analysis:
    """Nothing usable: no sections, utilities, profile, outline or checks; NaN figures."""
    analysis = copy.deepcopy(base)
    nan = math.nan
    analysis.geometry = TrenchGeometry(
        length=nan,
        width_top=nan,
        width_bottom=nan,
        depth_mean=nan,
        depth_min=nan,
        depth_max=nan,
        volume=nan,
        floor_slope_pct=nan,
        floor_roughness=nan,
        wall_angle_left_deg=nan,
        wall_angle_right_deg=nan,
        floor_coverage=0.0,
        ground_plane=Plane(normal=np.array([0.0, 0.0, 1.0]), d=0.0),
        centerline=np.empty((0, 3)),
        outline=np.empty((0, 3)),
        profile=LongProfile(*(np.empty(0) for _ in range(6))),
        sections=[],
    )
    analysis.utilities = []
    analysis.qa = []
    analysis.cloud = CloudSummary(
        n_points=0,
        n_used=0,
        bounds_min=np.full(3, nan),
        bounds_max=np.full(3, nan),
        offset=np.zeros(3),
        crs=None,
        density_pts_m2=nan,
        spacing_m=nan,
    )
    analysis.warnings = ["No trench found in the point cloud."]
    analysis.timings_ms = {}
    return analysis


HOSTILE = "<script>alert(1)</script>"


def make_hostile(base: Analysis) -> Analysis:
    """Markup in every data-derived string."""
    analysis = copy.deepcopy(base)
    analysis.version = '0.2.0"><script>alert(2)</script>'
    analysis.cloud.crs = "<svg onload=alert(3)>"
    analysis.warnings = ["<img src=x onerror=alert(4)>"]
    analysis.timings_ms = {"<b>load</b>": 12.0}
    first = analysis.utilities[0]
    first.id = "<img src=x onerror=alert(5)>"
    first.kind = "<i>gas</i>"
    analysis.qa.append(
        QACheck(
            id='x"><script>alert(6)</script>',
            title="<u>title</u>",
            status=Status.FAIL,
            value=1.0,
            limit="<b>limit</b>",
            unit="<i>m</i>",
            message="<a href='https://evil.example'>click</a>",
        )
    )
    return analysis


@pytest.fixture
def gaps_fail_analysis(sample_analysis: Analysis) -> Analysis:
    return make_gaps_fail(sample_analysis)


@pytest.fixture(scope="session")
def long_analysis() -> Analysis:
    return make_long_trench()


@pytest.fixture
def single_section_analysis(sample_analysis: Analysis) -> Analysis:
    return make_single_section(sample_analysis)


@pytest.fixture
def degenerate_analysis(sample_analysis: Analysis) -> Analysis:
    return make_degenerate(sample_analysis)


@pytest.fixture
def hostile_analysis(sample_analysis: Analysis) -> Analysis:
    return make_hostile(sample_analysis)
