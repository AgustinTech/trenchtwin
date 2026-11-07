"""Unit tests for the chart geometry: plan rotation, north arrow, profile and sections."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from trenchtwin.model import Analysis, CrossSection, TrenchFrame, Utility
from trenchtwin.report.cross_sections import (
    _MAX_ASPECT,
    _MIN_ASPECT,
    MAX_PANELS,
    _extent,
    pick_sections,
)
from trenchtwin.report.plan import PlanFrame, PlanUtility, plan_data
from trenchtwin.report.profile import profile_data, round_exaggeration


def _frame(bearing_deg: float) -> TrenchFrame:
    bearing = math.radians(bearing_deg)
    return TrenchFrame.from_axis(np.zeros(3), np.array([math.sin(bearing), math.cos(bearing)]))


@pytest.mark.parametrize(
    ("bearing", "rotation"),
    [(90.0, 0.0), (0.0, 90.0), (180.0, -90.0), (270.0, 180.0), (35.0, 55.0), (310.0, 140.0)],
)
def test_bearing_and_north_arrow(bearing: float, rotation: float) -> None:
    frame = PlanFrame.from_frame(_frame(bearing))
    assert frame.bearing_deg == pytest.approx(bearing % 360, abs=1e-9)
    assert (frame.north_rotation_deg - rotation + 180) % 360 - 180 == pytest.approx(0, abs=1e-9)
    # The arrow, rotated clockwise on screen (y down), must point at local +Y.
    theta = math.radians(frame.north_rotation_deg)
    screen = np.array([math.sin(theta), -math.cos(theta)])
    north_plan = frame.rotate(np.array([0.0, 1.0]))
    np.testing.assert_allclose(screen, [north_plan[0], -north_plan[1]], atol=1e-12)


def test_plan_projection_is_a_rotation_that_runs_left_to_right() -> None:
    raw = TrenchFrame.from_axis(np.array([10.0, 5.0, 0.0]), np.array([1.0, 1.0]))
    frame = PlanFrame.from_frame(raw)
    points = np.array([[10.0, 5.0], [10.0 + math.sqrt(0.5), 5.0 + math.sqrt(0.5)], [9.0, 6.0]])
    plan = frame.project(points)
    np.testing.assert_allclose(plan[0], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(plan[1], [1.0, 0.0], atol=1e-12)
    assert plan[2, 1] > 0  # left of the axis is +t (up on screen)
    np.testing.assert_allclose(
        np.linalg.norm(plan[2] - plan[0]), np.linalg.norm(points[2] - points[0])
    )


def test_degenerate_frame_falls_back_to_east() -> None:
    frame = TrenchFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.zeros(3), np.zeros(3))
    plan = PlanFrame.from_frame(frame)
    np.testing.assert_array_equal(plan.along, [1.0, 0.0])


def _utility(direction: np.ndarray, *, radius: float = 0.15, length: float = 1.2) -> Utility:
    return Utility(
        id="U1",
        kind="pipe",
        axis_point=np.array([6.0, 0.0, -1.1]),
        direction=direction,
        radius=radius,
        cover=0.95,
        station=6.0,
        crossing_angle_deg=90.0,
        visible_length=length,
        inliers=100,
        rmse=0.004,
        confidence=0.9,
    )


def test_utility_footprint_has_true_size() -> None:
    frame = PlanFrame.from_frame(_frame(90.0))
    crossing = PlanUtility.from_utility(_utility(np.array([0.0, 1.0, 0.0])), frame)
    assert crossing is not None
    np.testing.assert_allclose(crossing.center, [6.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(np.abs(crossing.axis), [0.0, 1.0], atol=1e-12)
    assert crossing.half_length == pytest.approx(0.6)
    assert crossing.cap == pytest.approx(0.0)
    extent = crossing.extent()
    assert np.ptp(extent[:, 0]) == pytest.approx(0.3)
    assert np.ptp(extent[:, 1]) == pytest.approx(2 * (0.6 + crossing.extension))

    inclined = PlanUtility.from_utility(_utility(np.array([0.0, 0.8, 0.6])), frame)
    assert inclined is not None
    assert inclined.half_length == pytest.approx(0.6 * 0.8)
    assert inclined.cap == pytest.approx(0.15 * 0.6)

    vertical = PlanUtility.from_utility(_utility(np.array([0.0, 0.0, 1.0])), frame)
    assert vertical is not None
    assert vertical.vertical
    assert np.ptp(vertical.extent()[:, 0]) == pytest.approx(0.3)


@pytest.mark.parametrize(
    "utility",
    [
        _utility(np.array([0.0, 1.0, 0.0]), radius=0.0),
        _utility(np.array([0.0, 1.0, 0.0]), radius=math.nan),
        _utility(np.zeros(3)),
    ],
)
def test_unusable_utilities_are_skipped(utility: Utility) -> None:
    assert PlanUtility.from_utility(utility, PlanFrame.from_frame(_frame(90.0))) is None


def test_plan_bounds_cover_trench_and_utilities(sample_analysis: Analysis) -> None:
    data = plan_data(sample_analysis)
    assert data is not None
    s_lo, s_hi, t_lo, t_hi = data.bounds
    assert s_lo == pytest.approx(0.0)
    assert s_hi == pytest.approx(20.0)
    assert t_lo <= -1.2
    assert t_hi >= 1.2
    assert len(data.section_marks) == 21
    assert data.georeferenced


def test_plan_without_geometry_is_none(degenerate_analysis: Analysis) -> None:
    assert plan_data(degenerate_analysis) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.5, 1.0), (1.0, 1.0), (1.9, 1.0), (2.0, 2.0), (3.8, 2.5), (4.9, 2.5), (7.0, 5.0)],
)
def test_round_exaggeration(raw: float, expected: float) -> None:
    assert round_exaggeration(raw) == expected


def test_round_exaggeration_large_and_invalid() -> None:
    assert round_exaggeration(723.0) == 500.0
    assert round_exaggeration(math.nan) == 1.0


def test_profile_uses_world_elevations_and_finds_gaps(gaps_fail_analysis: Analysis) -> None:
    data = profile_data(gaps_fail_analysis)
    assert data is not None
    assert np.nanmax(data.ground) == pytest.approx(512.0)
    assert np.nanmin(data.floor) == pytest.approx(510.46, abs=0.01)
    assert len(data.gaps) == 2
    first, second = data.gaps
    assert first[0] <= 11.0 < 14.0 <= first[1]
    assert second[0] <= 16.5 < 17.5 <= second[1]
    assert 0.8 < data.floor_coverage < 0.9


def test_profile_tolerates_mismatched_and_empty_series(sample_analysis: Analysis) -> None:
    analysis = copy.deepcopy(sample_analysis)
    analysis.geometry.profile.floor_z = analysis.geometry.profile.floor_z[:10]
    data = profile_data(analysis)
    assert data is not None
    assert len(data.stations) == 10
    analysis.geometry.profile.stations = np.empty(0)
    analysis.utilities = []
    assert profile_data(analysis) is None


def _sections(stations: list[float]) -> list[CrossSection]:
    return [CrossSection(s, np.zeros((0, 2)), 0.0, -1.5, 1.2, 1.2, 1.5) for s in stations]


def test_pick_sections_samples_evenly() -> None:
    sections = _sections([float(s) for s in range(100, -1, -1)] + [math.nan])
    picked = pick_sections(sections)
    stations = [s.station for s in picked]
    assert len(picked) == MAX_PANELS
    assert stations == sorted(stations)
    assert stations[0] == 0.0
    assert stations[-1] == 100.0
    gaps = np.diff(stations)
    assert gaps.max() - gaps.min() <= 1.0
    assert [s.station for s in pick_sections(_sections([3.0, 1.0]))] == [1.0, 3.0]
    assert pick_sections([]) == []


@pytest.mark.parametrize(
    "sizes",
    [
        [(0.6, 1.5)],
        [(0.3, 4.0)],  # deep and narrow: more ground is shown
        [(2.5, 0.4)],  # wide and shallow: more air is shown
        [(math.nan, math.nan)],
    ],
)
def test_panel_extent_keeps_a_calm_aspect(sizes: list[tuple[float, float]]) -> None:
    extent = _extent(sizes)
    aspect = (extent.above + extent.below) / (2 * extent.half_width)
    assert _MIN_ASPECT - 1e-9 <= aspect <= _MAX_ASPECT + 1e-9
    half, depth = sizes[0]
    if math.isfinite(half):
        assert extent.half_width > half
        assert extent.below > depth
