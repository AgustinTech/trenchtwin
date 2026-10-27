"""Tests for trenchtwin.qa. Scenes are built by hand (no synthetic generator)."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from trenchtwin.models import Pipe, PointCloud, QAIssue, QAReport, Trench
from trenchtwin.qa import QARules, run_qa

LENGTH = 10.0
WIDTH = 1.0
DEPTH = 1.6
R = 0.055  # DN110 -> 110 mm outer diameter


# --------------------------------------------------------------------------------------
# Scene builders: local frame has the trench along +x, left = +y; then yaw + translation.
# --------------------------------------------------------------------------------------

def _rot(yaw_deg: float) -> np.ndarray:
    a = np.radians(yaw_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _to_global(local: np.ndarray, yaw_deg: float, origin: tuple[float, float, float]) -> np.ndarray:
    return np.asarray(local, dtype=float) @ _rot(yaw_deg).T + np.asarray(origin)


def make_trench(
    depth: float = DEPTH,
    width: float = WIDTH,
    length: float = LENGTH,
    ground_z: float = 0.0,
    slope_pct: float = 0.0,
    yaw_deg: float = 0.0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    n_points: int = 11,
    n_mask: int = 0,
    set_depth: bool = True,
) -> Trench:
    floor_z = ground_z - depth
    s = np.linspace(-length / 2, length / 2, n_points)
    local = np.column_stack([s, np.zeros_like(s), floor_z + slope_pct / 100.0 * s])
    return Trench(
        ground_z=ground_z,
        floor_z=floor_z,
        width=width,
        length=length,
        centre_line=_to_global(local, yaw_deg, origin),
        mask=np.ones(n_mask, dtype=bool),
        depth=depth if set_depth else 0.0,
    )


def make_pipe(
    offset: float = 0.0,
    z: float = -DEPTH + R,
    radius: float = R,
    length: float = LENGTH,
    dz: float = 0.0,
    x_centre: float = 0.0,
    yaw_deg: float = 0.0,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Pipe:
    local = np.array(
        [[x_centre - length / 2, offset, z], [x_centre + length / 2, offset, z + dz]]
    )
    start, end = _to_global(local, yaw_deg, origin)
    direction = (end - start) / np.linalg.norm(end - start)
    return Pipe(
        axis_point=start.copy(), direction=direction, radius=radius, start=start, end=end
    )


def pipe_at_cover(cover: float, ground_z: float = 0.0, radius: float = R, **kw) -> Pipe:
    """Pipe whose top lies `cover` below the ground."""
    return make_pipe(z=ground_z - cover - radius, radius=radius, **kw)


def codes(report: QAReport) -> list[str]:
    return [i.code for i in report.issues]


def only(report: QAReport, code: str) -> QAIssue:
    found = [i for i in report.issues if i.code == code]
    assert len(found) == 1, f"expected exactly one {code}, got {codes(report)}"
    return found[0]


def cloud_with(n_total: int, n_inside: int, seed: int = 0) -> tuple[PointCloud, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-1.0, 1.0, size=(n_total, 3))
    mask = np.zeros(n_total, dtype=bool)
    mask[:n_inside] = True
    return PointCloud(points=pts), mask


# --------------------------------------------------------------------------------------
# Rules model
# --------------------------------------------------------------------------------------

def test_rules_defaults_match_contract():
    r = QARules()
    assert r.min_cover_m == 0.6
    assert r.min_pipe_separation_m == 0.1
    assert r.min_depth_m == 0.3
    assert r.max_floor_slope_pct == 2.0
    assert r.min_point_density_pts_m2 == 200.0
    assert r.min_width_over_pipe_m == 0.1


def test_rules_reject_negative_and_unknown_fields():
    with pytest.raises(ValidationError):
        QARules(min_cover_m=-0.1)
    with pytest.raises(ValidationError):
        QARules(min_cover=0.5)  # typo must not be silently ignored


# --------------------------------------------------------------------------------------
# Clean scene
# --------------------------------------------------------------------------------------

def test_clean_scene_passes_without_issues():
    trench = make_trench(n_mask=3000)
    cloud, _ = cloud_with(3000, 3000)
    pipes = [pipe_at_cover(0.9, offset=-0.2), pipe_at_cover(0.9, offset=0.2)]
    report = run_qa(trench, pipes, cloud=cloud)
    assert report.passed is True
    assert report.issues == []


def test_run_qa_returns_qareport_with_default_rules():
    report = run_qa(make_trench(), [pipe_at_cover(1.0)])
    assert isinstance(report, QAReport)
    assert report.passed is True


# --------------------------------------------------------------------------------------
# MIN_COVER
# --------------------------------------------------------------------------------------

def test_min_cover_fails_with_exact_message():
    report = run_qa(make_trench(), [pipe_at_cover(0.45)])
    issue = only(report, "MIN_COVER")
    assert issue.severity == "error"
    assert issue.message == "Pipe 1 (110 mm): cover 0.450 m is below the minimum 0.600 m"
    assert issue.value == pytest.approx(0.45)
    assert issue.limit == 0.6
    assert report.passed is False


def test_min_cover_passes_above_limit():
    report = run_qa(make_trench(), [pipe_at_cover(0.75)])
    assert "MIN_COVER" not in codes(report)
    assert report.passed is True


def test_min_cover_exactly_at_limit_passes():
    report = run_qa(make_trench(), [pipe_at_cover(0.6)])
    assert "MIN_COVER" not in codes(report)


def test_min_cover_just_below_limit_fails():
    report = run_qa(make_trench(), [pipe_at_cover(0.59)])
    issue = only(report, "MIN_COVER")
    assert issue.value == pytest.approx(0.59)


def test_min_cover_uses_custom_limit():
    pipe = pipe_at_cover(0.45)
    assert "MIN_COVER" not in codes(run_qa(make_trench(), [pipe], QARules(min_cover_m=0.4)))
    issue = only(run_qa(make_trench(), [pipe], QARules(min_cover_m=0.8)), "MIN_COVER")
    assert issue.message == "Pipe 1 (110 mm): cover 0.450 m is below the minimum 0.800 m"
    assert issue.limit == 0.8


def test_min_cover_only_flags_the_shallow_pipe_and_numbers_it():
    pipes = [pipe_at_cover(1.0, offset=-0.25), pipe_at_cover(0.3, offset=0.25, radius=0.08)]
    issue = only(run_qa(make_trench(), pipes), "MIN_COVER")
    assert issue.message == "Pipe 2 (160 mm): cover 0.300 m is below the minimum 0.600 m"


def test_min_cover_is_measured_from_ground_z_not_zero():
    trench = make_trench(ground_z=12.0)
    shallow = pipe_at_cover(0.45, ground_z=12.0)
    deep = pipe_at_cover(0.9, ground_z=12.0)
    assert only(run_qa(trench, [shallow]), "MIN_COVER").value == pytest.approx(0.45)
    assert "MIN_COVER" not in codes(run_qa(trench, [deep]))


def test_min_cover_uses_highest_point_of_an_inclined_pipe():
    # Axis rises 0.3 m along the run: the high end has 0.5 m cover, the low end 0.8 m.
    pipe = make_pipe(z=-0.8 - R, dz=0.3)
    issue = only(run_qa(make_trench(), [pipe]), "MIN_COVER")
    assert issue.value == pytest.approx(0.5)
    assert issue.message == "Pipe 1 (110 mm): cover 0.500 m is below the minimum 0.600 m"


def test_non_finite_pipe_height_is_flagged_not_silently_passed():
    pipe = make_pipe()
    pipe.start = np.array([pipe.start[0], pipe.start[1], np.nan])
    issue = only(run_qa(make_trench(), [pipe]), "MIN_COVER")
    assert issue.severity == "error"
    assert "nan" in issue.message


# --------------------------------------------------------------------------------------
# PIPE_SEPARATION
# --------------------------------------------------------------------------------------

def test_pipe_separation_fails_with_exact_message():
    # Axes 0.20 m apart, radii 0.055 each: surface gap 0.09 m < 0.10 m.
    pipes = [pipe_at_cover(1.0, offset=-0.1), pipe_at_cover(1.0, offset=0.1)]
    report = run_qa(make_trench(), pipes)
    issue = only(report, "PIPE_SEPARATION")
    assert issue.severity == "error"
    assert issue.message == (
        "Pipes 1 (110 mm) and 2 (110 mm): surface gap 0.090 m is below the minimum 0.100 m"
    )
    assert issue.value == pytest.approx(0.09)
    assert issue.limit == 0.1
    assert report.passed is False


def test_pipe_separation_passes_with_wide_gap():
    pipes = [pipe_at_cover(1.0, offset=-0.2), pipe_at_cover(1.0, offset=0.2)]
    assert "PIPE_SEPARATION" not in codes(run_qa(make_trench(), pipes))


def test_pipe_separation_exactly_at_limit_passes():
    pipes = [pipe_at_cover(1.0, offset=0.0), pipe_at_cover(1.0, offset=2 * R + 0.1)]
    assert "PIPE_SEPARATION" not in codes(run_qa(make_trench(), pipes))


def test_pipe_separation_reports_overlapping_pipes_as_negative_gap():
    pipes = [pipe_at_cover(1.0, offset=0.0), pipe_at_cover(1.0, offset=0.05)]
    issue = only(run_qa(make_trench(), pipes), "PIPE_SEPARATION")
    assert issue.value == pytest.approx(0.05 - 2 * R)
    assert issue.message == (
        "Pipes 1 (110 mm) and 2 (110 mm): surface gap -0.060 m is below the minimum 0.100 m"
    )


def test_pipe_separation_is_three_dimensional_for_stacked_pipes():
    # Same offset, one above the other: centre distance 0.30 m, gap 0.19 m -> fine.
    z0 = -DEPTH + R
    stacked = [make_pipe(z=z0), make_pipe(z=z0 + 0.30)]
    assert "PIPE_SEPARATION" not in codes(run_qa(make_trench(), stacked))
    # Diagonal neighbours: dx=0.12, dz=0.12 -> centre distance 0.1697, gap 0.0597 m.
    diagonal = [make_pipe(offset=0.0, z=z0), make_pipe(offset=0.12, z=z0 + 0.12)]
    issue = only(run_qa(make_trench(), diagonal), "PIPE_SEPARATION")
    assert issue.value == pytest.approx(np.hypot(0.12, 0.12) - 2 * R)


def test_pipe_separation_checks_each_pair_once():
    # Gaps: (1,2) 0.09 m bad, (2,3) 0.30 m fine, (1,3) 0.39 m fine.
    pipes = [
        pipe_at_cover(1.0, offset=-0.4),
        pipe_at_cover(1.0, offset=-0.2),
        pipe_at_cover(1.0, offset=0.1),
    ]
    issue = only(run_qa(make_trench(), pipes), "PIPE_SEPARATION")
    assert issue.message.startswith("Pipes 1 (110 mm) and 2 (110 mm)")
    assert issue.value == pytest.approx(0.2 - 2 * R)


def test_pipe_separation_ignores_end_to_end_segments_of_one_run():
    first = make_pipe(length=4.0, x_centre=-2.0, z=-1.0)
    second = make_pipe(length=4.0, x_centre=2.0, z=-1.0)  # touches `first` at x = 0
    assert "PIPE_SEPARATION" not in codes(run_qa(make_trench(), [first, second]))


def test_pipe_separation_flags_side_by_side_pieces_with_axial_overlap():
    first = make_pipe(length=6.0, x_centre=-2.0, offset=-0.05, z=-1.0)
    second = make_pipe(length=6.0, x_centre=2.0, offset=0.05, z=-1.0)  # overlap x in [-1, 1]
    issue = only(run_qa(make_trench(), [first, second]), "PIPE_SEPARATION")
    assert issue.value == pytest.approx(0.10 - 2 * R)


def test_pipe_separation_uses_custom_limit():
    pipes = [pipe_at_cover(1.0, offset=-0.1), pipe_at_cover(1.0, offset=0.1)]
    assert "PIPE_SEPARATION" not in codes(
        run_qa(make_trench(), pipes, QARules(min_pipe_separation_m=0.05))
    )
    issue = only(
        run_qa(make_trench(), pipes, QARules(min_pipe_separation_m=0.15)), "PIPE_SEPARATION"
    )
    assert issue.message.endswith("surface gap 0.090 m is below the minimum 0.150 m")


# --------------------------------------------------------------------------------------
# MIN_DEPTH
# --------------------------------------------------------------------------------------

def test_min_depth_fails_with_exact_message():
    report = run_qa(make_trench(depth=0.2), [pipe_at_cover(1.0, offset=0.0)])
    issue = only(report, "MIN_DEPTH")
    assert issue.severity == "error"
    assert issue.message == "Trench: depth 0.200 m is below the minimum 0.300 m"
    assert issue.value == pytest.approx(0.2)
    assert issue.limit == 0.3
    assert report.passed is False


def test_min_depth_passes_for_deep_trench():
    assert "MIN_DEPTH" not in codes(run_qa(make_trench(depth=1.2), [pipe_at_cover(0.7)]))


def test_min_depth_exactly_at_limit_passes():
    report = run_qa(make_trench(depth=0.3), [], QARules())
    assert "MIN_DEPTH" not in codes(report)


def test_min_depth_falls_back_to_ground_minus_floor_when_depth_unset():
    shallow = make_trench(depth=0.2, set_depth=False)
    assert shallow.depth == 0.0
    issue = only(run_qa(shallow, []), "MIN_DEPTH")
    assert issue.value == pytest.approx(0.2)
    deep = make_trench(depth=1.0, set_depth=False)
    assert "MIN_DEPTH" not in codes(run_qa(deep, []))


def test_min_depth_uses_custom_limit():
    issue = only(run_qa(make_trench(depth=0.9), [], QARules(min_depth_m=1.0)), "MIN_DEPTH")
    assert issue.message == "Trench: depth 0.900 m is below the minimum 1.000 m"


# --------------------------------------------------------------------------------------
# FLOOR_SLOPE
# --------------------------------------------------------------------------------------

def test_floor_slope_fails_with_exact_message():
    report = run_qa(make_trench(slope_pct=3.0), [pipe_at_cover(1.0)])
    issue = only(report, "FLOOR_SLOPE")
    assert issue.severity == "warning"
    assert issue.message == "Trench: floor slope 3.000 % exceeds the maximum 2.000 %"
    assert issue.value == pytest.approx(3.0)
    assert issue.limit == 2.0
    assert report.passed is True  # warnings do not fail the report


def test_floor_slope_is_absolute_so_downhill_also_fails():
    issue = only(run_qa(make_trench(slope_pct=-3.5), [pipe_at_cover(1.0)]), "FLOOR_SLOPE")
    assert issue.value == pytest.approx(3.5)


def test_floor_slope_passes_when_gentle_or_flat():
    for slope in (0.0, 1.0, -1.5, 2.0):
        report = run_qa(make_trench(slope_pct=slope), [pipe_at_cover(1.0)])
        assert "FLOOR_SLOPE" not in codes(report), slope


@pytest.mark.parametrize("yaw", [0.0, 37.0, 90.0, 123.0, 180.0, -75.0])
def test_floor_slope_does_not_depend_on_trench_yaw(yaw):
    origin = (100.0, -40.0, 0.0)
    trench = make_trench(slope_pct=3.0, yaw_deg=yaw, origin=origin)
    issue = only(run_qa(trench, [pipe_at_cover(1.0, yaw_deg=yaw, origin=origin)]), "FLOOR_SLOPE")
    assert issue.value == pytest.approx(3.0, abs=1e-6)


def test_floor_slope_is_a_fit_so_one_noisy_point_does_not_dominate():
    trench = make_trench(slope_pct=1.0, n_points=41)
    trench.centre_line[20, 2] += 0.02  # 2 cm bump in the middle of the line
    assert "FLOOR_SLOPE" not in codes(run_qa(trench, [pipe_at_cover(1.0)]))


def test_floor_slope_skipped_for_single_point_centre_line():
    trench = make_trench(n_points=1)
    assert "FLOOR_SLOPE" not in codes(run_qa(trench, [pipe_at_cover(1.0)]))


def test_floor_slope_uses_custom_limit():
    trench = make_trench(slope_pct=3.0)
    assert "FLOOR_SLOPE" not in codes(
        run_qa(trench, [pipe_at_cover(1.0)], QARules(max_floor_slope_pct=5.0))
    )
    issue = only(
        run_qa(trench, [pipe_at_cover(1.0)], QARules(max_floor_slope_pct=1.0)), "FLOOR_SLOPE"
    )
    assert issue.message == "Trench: floor slope 3.000 % exceeds the maximum 1.000 %"


# --------------------------------------------------------------------------------------
# LOW_DENSITY
# --------------------------------------------------------------------------------------

def test_low_density_fails_with_exact_message():
    # Plan area 10 m x 1 m = 10 m2; 1000 points -> 100 pts/m2.
    cloud, mask = cloud_with(1000, 1000)
    trench = make_trench()
    trench.mask = mask
    report = run_qa(trench, [pipe_at_cover(1.0)], cloud=cloud)
    issue = only(report, "LOW_DENSITY")
    assert issue.severity == "warning"
    assert issue.message == (
        "Trench: point density 100.0 pts/m2 is below the minimum 200.0 pts/m2"
    )
    assert issue.value == pytest.approx(100.0)
    assert issue.limit == 200.0
    assert report.passed is True


def test_low_density_passes_when_dense_enough():
    cloud, mask = cloud_with(3000, 3000)
    trench = make_trench()
    trench.mask = mask
    assert "LOW_DENSITY" not in codes(run_qa(trench, [pipe_at_cover(1.0)], cloud=cloud))


def test_low_density_exactly_at_limit_passes():
    cloud, mask = cloud_with(2000, 2000)  # 200 pts/m2
    trench = make_trench()
    trench.mask = mask
    assert "LOW_DENSITY" not in codes(run_qa(trench, [pipe_at_cover(1.0)], cloud=cloud))


def test_low_density_counts_only_points_inside_the_trench():
    # 5000 points in the cloud but only 1500 inside the trench -> 150 pts/m2.
    cloud, mask = cloud_with(5000, 1500)
    trench = make_trench()
    trench.mask = mask
    issue = only(run_qa(trench, [pipe_at_cover(1.0)], cloud=cloud), "LOW_DENSITY")
    assert issue.value == pytest.approx(150.0)
    assert "150.0 pts/m2" in issue.message


def test_low_density_skipped_without_cloud():
    trench = make_trench()
    assert "LOW_DENSITY" not in codes(run_qa(trench, [pipe_at_cover(1.0)]))


def test_low_density_with_empty_mask_is_zero_density():
    cloud, mask = cloud_with(500, 0)
    trench = make_trench()
    trench.mask = mask
    issue = only(run_qa(trench, [pipe_at_cover(1.0)], cloud=cloud), "LOW_DENSITY")
    assert issue.value == 0.0
    assert issue.message == "Trench: point density 0.0 pts/m2 is below the minimum 200.0 pts/m2"


def test_low_density_uses_custom_limit():
    cloud, mask = cloud_with(1000, 1000)
    trench = make_trench()
    trench.mask = mask
    assert "LOW_DENSITY" not in codes(
        run_qa(trench, [pipe_at_cover(1.0)], QARules(min_point_density_pts_m2=50.0), cloud)
    )
    issue = only(
        run_qa(trench, [pipe_at_cover(1.0)], QARules(min_point_density_pts_m2=500.0), cloud),
        "LOW_DENSITY",
    )
    assert issue.message.endswith("100.0 pts/m2 is below the minimum 500.0 pts/m2")


def test_mask_cloud_length_mismatch_raises_value_error():
    cloud, _ = cloud_with(100, 100)
    trench = make_trench(n_mask=99)
    with pytest.raises(ValueError, match="mask"):
        run_qa(trench, [pipe_at_cover(1.0)], cloud=cloud)


# --------------------------------------------------------------------------------------
# NO_PIPES
# --------------------------------------------------------------------------------------

def test_no_pipes_reported_with_exact_message():
    report = run_qa(make_trench(), [])
    issue = only(report, "NO_PIPES")
    assert issue.severity == "warning"
    assert issue.message == (
        "No pipes detected: 0 found, at least 1 expected; "
        "cover, separation and clearance checks were skipped"
    )
    assert issue.value == 0.0
    assert issue.limit == 1.0
    assert report.passed is True
    assert codes(report) == ["NO_PIPES"]


def test_no_pipes_absent_when_a_pipe_exists():
    assert "NO_PIPES" not in codes(run_qa(make_trench(), [pipe_at_cover(1.0)]))


# --------------------------------------------------------------------------------------
# CLEARANCE
# --------------------------------------------------------------------------------------

def test_clearance_fails_on_left_side_with_exact_message():
    # Half width 0.5, pipe at +0.40 (left) with r = 0.055 -> 0.5 - 0.455 = 0.045 m left.
    report = run_qa(make_trench(), [pipe_at_cover(1.0, offset=0.40)])
    issue = only(report, "CLEARANCE")
    assert issue.severity == "warning"
    assert issue.message == (
        "Left side: clear width 0.045 m beside the outermost pipe (pipe 1) "
        "is below the minimum 0.100 m"
    )
    assert issue.value == pytest.approx(0.045)
    assert issue.limit == 0.1
    assert report.passed is True


def test_clearance_fails_on_right_side_with_exact_message():
    report = run_qa(make_trench(), [pipe_at_cover(1.0, offset=-0.42)])
    issue = only(report, "CLEARANCE")
    assert issue.message == (
        "Right side: clear width 0.025 m beside the outermost pipe (pipe 1) "
        "is below the minimum 0.100 m"
    )
    assert issue.value == pytest.approx(0.025)


def test_clearance_passes_for_centred_pipe():
    report = run_qa(make_trench(), [pipe_at_cover(1.0, offset=0.0)])
    assert "CLEARANCE" not in codes(report)


def test_clearance_exactly_at_limit_passes():
    offset = 0.5 - R - 0.1  # clear width on the left is exactly 0.1 m
    assert "CLEARANCE" not in codes(run_qa(make_trench(), [pipe_at_cover(1.0, offset=offset)]))


def test_clearance_flags_both_sides_for_a_pipe_wider_than_the_trench_allows():
    trench = make_trench(width=0.2)  # the 110 mm pipe leaves 0.045 m each side
    issues = [i for i in run_qa(trench, [pipe_at_cover(1.0)]).issues if i.code == "CLEARANCE"]
    assert [i.message.split(" side")[0] for i in issues] == ["Left", "Right"]
    assert all(i.value == pytest.approx(0.045) for i in issues)


def test_clearance_uses_outermost_pipe_on_each_side():
    pipes = [
        pipe_at_cover(1.0, offset=-0.42),   # outermost on the right: 0.025 m clear
        pipe_at_cover(1.0, offset=0.0),
        pipe_at_cover(1.0, offset=0.30),    # outermost on the left: 0.145 m clear -> fine
    ]
    issue = only(run_qa(make_trench(), pipes), "CLEARANCE")
    assert issue.message.startswith("Right side:")
    assert "(pipe 1)" in issue.message
    assert issue.value == pytest.approx(0.025)


def test_clearance_considers_a_pipe_that_drifts_laterally_along_the_run():
    # Local frame: pipe starts at lateral 0 and ends at lateral 0.40 (left).
    pipe = make_pipe(z=-1.0)
    pipe.end = pipe.end + np.array([0.0, 0.40, 0.0])
    issue = only(run_qa(make_trench(), [pipe]), "CLEARANCE")
    assert issue.message.startswith("Left side:")
    assert issue.value == pytest.approx(0.045)


def test_clearance_uses_custom_limit():
    pipe = pipe_at_cover(1.0, offset=0.30)  # 0.145 m clear on the left
    assert "CLEARANCE" not in codes(run_qa(make_trench(), [pipe]))
    issue = only(run_qa(make_trench(), [pipe], QARules(min_width_over_pipe_m=0.2)), "CLEARANCE")
    assert issue.message == (
        "Left side: clear width 0.145 m beside the outermost pipe (pipe 1) "
        "is below the minimum 0.200 m"
    )


def test_clearance_measures_from_the_centre_line_not_the_origin():
    origin = (250.0, -80.0, 0.0)
    trench = make_trench(origin=origin)
    centred = pipe_at_cover(1.0, offset=0.0, origin=origin)
    off = pipe_at_cover(1.0, offset=0.40, origin=origin)
    assert "CLEARANCE" not in codes(run_qa(trench, [centred]))
    assert only(run_qa(trench, [off]), "CLEARANCE").value == pytest.approx(0.045)


@pytest.mark.parametrize("yaw", [0.0, 29.0, 90.0, 133.0, 180.0, -110.0, 271.0])
def test_clearance_and_separation_do_not_depend_on_trench_yaw(yaw):
    origin = (12.0, 34.0, 0.0)
    trench = make_trench(yaw_deg=yaw, origin=origin)
    pipes = [
        pipe_at_cover(1.0, offset=0.3, yaw_deg=yaw, origin=origin),
        pipe_at_cover(1.0, offset=0.4, yaw_deg=yaw, origin=origin),
    ]
    report = run_qa(trench, pipes)
    assert sorted(codes(report)) == ["CLEARANCE", "PIPE_SEPARATION"]
    left = only(report, "CLEARANCE")
    assert left.message == (
        "Left side: clear width 0.045 m beside the outermost pipe (pipe 2) "
        "is below the minimum 0.100 m"
    )
    assert only(report, "PIPE_SEPARATION").value == pytest.approx(0.1 - 2 * R)


def test_clearance_falls_back_to_pipe_direction_for_single_point_centre_line():
    trench = make_trench(n_points=1)
    trench.centre_line = np.array([[0.0, 0.0, -DEPTH]])
    issue = only(run_qa(trench, [pipe_at_cover(1.0, offset=0.40)]), "CLEARANCE")
    assert issue.message.startswith("Left side:")


def test_clearance_skipped_when_trench_has_no_centre_line():
    trench = make_trench()
    trench.centre_line = np.zeros((0, 3))
    assert "CLEARANCE" not in codes(run_qa(trench, [pipe_at_cover(1.0, offset=0.4)]))


# --------------------------------------------------------------------------------------
# Report semantics
# --------------------------------------------------------------------------------------

def test_passed_is_false_if_and_only_if_an_error_exists():
    warn_only = run_qa(make_trench(slope_pct=3.0), [pipe_at_cover(1.0, offset=0.4)])
    assert {i.severity for i in warn_only.issues} == {"warning"}
    assert warn_only.passed is True

    with_error = run_qa(make_trench(slope_pct=3.0), [pipe_at_cover(0.2)])
    assert any(i.severity == "error" for i in with_error.issues)
    assert with_error.passed is False


def test_issues_are_sorted_errors_first_and_cover_every_code():
    cloud, mask = cloud_with(1000, 1000)
    trench = make_trench(depth=0.2, slope_pct=3.0)
    trench.mask = mask
    pipes = [pipe_at_cover(0.0, offset=0.38), pipe_at_cover(0.0, offset=0.46)]
    report = run_qa(trench, pipes, cloud=cloud)
    assert report.passed is False
    severities = [i.severity for i in report.issues]
    assert severities == sorted(severities, key=lambda s: {"error": 0, "warning": 1}[s])
    assert set(codes(report)) == {
        "MIN_COVER", "PIPE_SEPARATION", "MIN_DEPTH", "FLOOR_SLOPE", "LOW_DENSITY", "CLEARANCE",
    }
    # NO_PIPES is mutually exclusive with the pipe checks.
    assert "NO_PIPES" not in codes(report)


def test_every_issue_carries_value_and_limit_and_states_them_in_the_message():
    cloud, mask = cloud_with(1000, 1000)
    trench = make_trench(depth=0.2, slope_pct=3.0)
    trench.mask = mask
    pipes = [pipe_at_cover(0.0, offset=0.38), pipe_at_cover(0.0, offset=0.46)]
    for issue in run_qa(trench, pipes, cloud=cloud).issues:
        assert issue.value is not None and issue.limit is not None
        assert issue.message
        assert issue.severity in {"info", "warning", "error"}


def test_run_qa_is_deterministic_and_does_not_mutate_inputs():
    trench = make_trench(slope_pct=3.0, depth=0.25)
    pipes = [pipe_at_cover(0.4, offset=0.4), pipe_at_cover(0.4, offset=0.5)]
    before = (trench.centre_line.copy(), [p.start.copy() for p in pipes])
    first = run_qa(trench, pipes)
    second = run_qa(trench, pipes)
    assert first == second
    assert np.array_equal(trench.centre_line, before[0])
    assert all(np.array_equal(p.start, s) for p, s in zip(pipes, before[1], strict=True))
