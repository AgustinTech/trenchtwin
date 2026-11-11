"""Regressions for trench geometry, design-target QA and per-point labels.

Each test names the defect it guards against; the scenes come from the project's synthetic
generator (exact ground truth), with realistic noise and outliers.
"""

import numpy as np
import pytest

from scene_builder import shaped_trench
from trenchtwin.config import AnalysisConfig, QAConfig
from trenchtwin.core import analyze
from trenchtwin.model import Label, Status
from trenchtwin.synthetic import (
    LABEL_FLOOR,
    LABEL_GROUND,
    LABEL_PIPE_BASE,
    LABEL_WALL,
    default_scene,
    generate_trench,
    generate_trench_labeled,
)

DN110, DN160 = 0.055, 0.080


@pytest.mark.parametrize(
    ("width", "radius"), [(0.40, DN110), (0.50, DN110), (0.60, DN160), (0.80, DN160)]
)
def test_narrow_trench_with_centred_pipe_has_depth_and_volume(width, radius):
    """Regression: a trench <= 0.8 m wide with a pipe in the middle reported depth 0 and
    volume 0 (one line fitted through both walls; floor band capped at 0.4 x width, so no
    station had floor data)."""
    depth = 1.1
    cloud, truth = generate_trench(
        length=5.0,
        width=width,
        depth=depth,
        pipes=[{"radius": radius, "offset": 0.0, "z": -depth + radius}],
        density=1200.0,
        noise_std=0.005,
        yaw_deg=58.0,
        seed=21,
    )
    geom = analyze(cloud).geometry
    assert geom.depth_mean == pytest.approx(depth, abs=0.01)
    assert geom.width_bottom == pytest.approx(width, abs=0.01)
    # excavated volume: the prism below the ground (the pipe was laid in it afterwards)
    assert geom.volume == pytest.approx(width * 5.0 * depth, rel=0.02)
    assert truth["length"] == 5.0


@pytest.mark.parametrize("width", [0.25, 0.30])
def test_very_narrow_trench_width_does_not_collapse(width):
    """Regression: at 0.30 m the width came out 0.11 m (the +-0.30 m wall search window
    swallowed the opposite wall)."""
    cloud, _ = generate_trench(
        length=4.0, width=width, depth=0.9, pipes=[], density=1500.0, yaw_deg=12.0, seed=5
    )
    geom = analyze(cloud).geometry
    assert geom.width_bottom == pytest.approx(width, abs=0.01)
    assert geom.width_top == pytest.approx(width, abs=0.015)
    assert geom.depth_mean == pytest.approx(0.9, abs=0.01)


def test_wide_trench_is_measured():
    cloud, truth = generate_trench(
        length=6.0, width=3.0, depth=1.6, density=400.0, yaw_deg=-71.0, seed=8
    )
    geom = analyze(cloud).geometry
    assert geom.width_bottom == pytest.approx(3.0, abs=0.015)
    assert geom.depth_mean == pytest.approx(1.6, abs=0.01)
    assert geom.volume == pytest.approx(truth["volume_m3"], rel=0.02)


def test_classified_cloud_does_not_call_a_clean_scan_noise():
    """Regression: every point dropped by the voxel filter was labelled NOISE (21 % of a
    clean scan); labels are now assigned from the fitted model at full resolution."""
    cloud, truth_labels, _ = generate_trench_labeled(
        length=5.0,
        width=1.0,
        depth=1.3,
        pipes=[{"radius": DN160, "offset": 0.15, "z": -1.3 + DN160}],
        density=2500.0,
        outlier_fraction=0.0,
        yaw_deg=33.0,
        seed=9,
    )
    labels = analyze(cloud).labels
    assert np.mean(labels == Label.NOISE) < 0.005
    expected = {
        LABEL_GROUND: Label.GROUND,
        LABEL_WALL: Label.WALL,
        LABEL_FLOOR: Label.FLOOR,
        LABEL_PIPE_BASE: Label.UTILITY,
    }
    for synth, label in expected.items():
        recall = np.mean(labels[truth_labels == synth] == label)
        assert recall > 0.9, (label.name, recall)


def test_sections_report_the_trench_width_not_the_scan_extent():
    """Regression: cross-section top widths were ~7 m for a 1.2 m trench (extreme points of the
    slice, ground included)."""
    cloud, _ = generate_trench(length=6.0, width=1.2, depth=1.4, density=800.0, seed=3)
    sections = analyze(cloud).geometry.sections
    assert sections
    top = np.array([s.top_width for s in sections])
    bottom = np.array([s.bottom_width for s in sections])
    depth = np.array([s.depth for s in sections])
    assert np.median(np.abs(top - 1.2)) < 0.01
    assert np.median(np.abs(bottom - 1.2)) < 0.01
    assert np.median(np.abs(depth - 1.4)) < 0.01


def test_max_depth_on_a_tilted_ground_is_not_under_reported():
    """Regression: on 8 degree ground the maximum depth was a percentile of the station depths
    and came out up to 5.5 cm short; it is now read at the rim of the opening."""
    cloud, truth = generate_trench(
        length=6.0, width=0.9, depth=1.2, tilt_deg=8.0, density=1000.0, yaw_deg=25.0, seed=14
    )
    geom = analyze(cloud).geometry
    assert geom.depth_max == pytest.approx(truth["max_depth_m"], abs=0.015)
    assert geom.depth_max > geom.depth_mean + 0.1


def _qa(result, check_id):
    return next(c for c in result.qa if c.id == check_id)


def test_design_width_and_slope_are_checked():
    """Regression: design_width / design_slope_pct were accepted but never checked."""
    cloud, _ = generate_trench(length=6.0, width=1.0, depth=1.2, density=600.0, seed=2)
    ok = analyze(
        cloud,
        AnalysisConfig(qa=QAConfig(design_width=1.0, design_slope_pct=0.0)),
    )
    assert _qa(ok, "width.design").status == Status.PASS
    assert _qa(ok, "floor.slope_design").status == Status.PASS
    bad = analyze(
        cloud,
        AnalysisConfig(
            qa=QAConfig(
                design_width=1.2,
                width_tolerance=0.05,
                design_slope_pct=1.0,
                slope_tolerance_pct=0.2,
            )
        ),
    )
    width = _qa(bad, "width.design")
    assert width.status == Status.FAIL
    assert width.value == pytest.approx(1.0, abs=0.01)
    assert _qa(bad, "floor.slope_design").status == Status.FAIL
    plain = analyze(cloud)
    assert not any(c.id in ("width.design", "floor.slope_design") for c in plain.qa)


def test_large_pipe_beside_the_wall_of_a_shallow_trench_does_not_tilt_the_wall():
    """Regression: a DN200 9 cm from the wall of a 0.61 m deep trench filled the lower part of
    the wall band; the wall line tilted to 70 deg, the bottom width came out 16 cm short and
    the pipe was masked out."""
    depth, width = 0.61, 1.08
    cloud, _ = generate_trench(
        length=6.4,
        width=width,
        depth=depth,
        pipes=[{"radius": 0.1, "offset": -0.348, "z": -depth + 0.1}],
        density=970.0,
        noise_std=0.013,
        yaw_deg=162.0,
        seed=9,
    )
    result = analyze(cloud)
    geom = result.geometry
    assert geom.width_bottom == pytest.approx(width, abs=0.01)
    assert min(geom.wall_angle_left_deg, geom.wall_angle_right_deg) > 88.0
    assert len(result.utilities) == 1
    assert result.utilities[0].diameter_mm == pytest.approx(200.0, abs=8.0)


def test_floor_mostly_covered_by_pipes_is_still_the_floor():
    """Regression: two DN110 side by side cover two thirds of a 0.44 m wide, 2.9 m deep floor;
    the floor level was taken on the pipes (depth 6 cm short) and no pipe was found."""
    depth = 2.93
    cloud, _ = generate_trench(
        length=6.0,
        width=0.44,
        depth=depth,
        pipes=[
            {"radius": DN110, "offset": -0.099, "z": -depth + DN110},
            {"radius": DN110, "offset": 0.072, "z": -depth + DN110},
        ],
        density=2280.0,
        noise_std=0.0084,
        yaw_deg=-121.0,
        seed=30,
    )
    result = analyze(cloud)
    assert result.geometry.depth_mean == pytest.approx(depth, abs=0.01)
    diameters = sorted(u.diameter_mm for u in result.utilities)
    assert diameters == pytest.approx([110.0, 110.0], abs=6.0)


@pytest.mark.parametrize("design", [1.5, -1.5])
def test_design_fall_verdict_does_not_depend_on_the_scan_heading(design):
    """Regression: the design slope was compared signed along +u, whose direction follows the
    detector's axis; the same trench (falling 1.5 %) at 89 deg passed and at 91 deg failed.
    The fall is compared by magnitude and its lower end is named in the message."""
    statuses, messages = set(), set()
    for yaw in (0.0, 89.0, 91.0, 180.0, 271.0):
        cloud, truth = shaped_trench(
            length=6.0, width=0.8, depth=1.2, floor_slope=0.015, density=900.0, yaw_deg=yaw, seed=6
        )
        cfg = AnalysisConfig(qa=QAConfig(design_slope_pct=design, slope_tolerance_pct=0.2))
        result = analyze(cloud, cfg)
        check = _qa(result, "floor.slope_design")
        assert check.value == pytest.approx(truth["floor_slope_pct"], abs=0.05)
        statuses.add(check.status)
        messages.add(check.message.startswith("OK (lowest at station"))
    assert statuses == {Status.PASS}
    assert messages == {True}
    cloud, _ = shaped_trench(length=6.0, width=0.8, depth=1.2, floor_slope=0.015, seed=6)
    wrong = analyze(cloud, AnalysisConfig(qa=QAConfig(design_slope_pct=0.5)))
    assert _qa(wrong, "floor.slope_design").status == Status.FAIL


_ON_FLOOR = "Something not identified as a pipe lies on the floor"


@pytest.mark.parametrize(
    ("width", "depth", "pipes", "noise"),
    [
        # three 40 mm ducts at 12 mm noise: their crowns merge with the floor layer
        (0.32, 0.72, [(0.02, -0.08), (0.02, 0.0), (0.02, 0.08)], 0.012),
        # DN110 + DN50 at 10 mm noise in a 0.30 m cable trench (the DN50 is not resolved)
        (0.30, 0.80, [(DN110, -0.06), (0.025, 0.09)], 0.010),
    ],
)
def test_narrow_trench_floor_under_undetected_ducts(width, depth, pipes, noise):
    """Regression: with small ducts the detector cannot resolve at this noise, the floor level
    climbed onto their crowns (the two layers merge without a dip): depth 2.6 cm short, no
    warning. The level is re-measured from below when a dense layer lies under it, and an
    upward-thickened floor layer is reported."""
    cloud, _ = generate_trench(
        length=5.0,
        width=width,
        depth=depth,
        pipes=[{"radius": r, "offset": o, "z": -depth + r} for r, o in pipes],
        density=1600.0,
        noise_std=noise,
        yaw_deg=40.0,
        seed=0,
    )
    result = analyze(cloud)
    assert result.geometry.depth_mean == pytest.approx(depth, abs=0.007)
    assert len(result.utilities) < len(pipes)
    assert any(w.startswith(_ON_FLOOR) for w in result.warnings)


@pytest.mark.parametrize("scene", ["empty_narrow", "demo"])
def test_clear_floor_is_not_reported_as_covered(scene):
    if scene == "empty_narrow":
        cloud, _ = generate_trench(
            length=5.0, width=0.32, depth=0.9, pipes=[], density=1500.0, noise_std=0.012, seed=1
        )
    else:
        cloud, _ = default_scene()
    result = analyze(cloud)
    assert not any(w.startswith(_ON_FLOOR) for w in result.warnings)


_AMBIGUOUS = "The excavation is about as wide at the top"


def test_pit_as_wide_as_long_is_flagged_as_ambiguous():
    """Regression: a 2.7 m long pit whose battered side opens it to 3.2 m at the top was
    measured along its width (length and width swapped, 0.5 m width error) without a notice;
    the base did the same. No axis can be told apart there, so the result is flagged."""
    cloud, _ = shaped_trench(
        length=2.7, width=2.2, depth=2.5, batter_r_deg=22.0, density=900.0, yaw_deg=10.0, seed=3
    )
    result = analyze(cloud)
    assert any(w.startswith(_AMBIGUOUS) for w in result.warnings)


def test_ordinary_trench_axis_is_not_flagged():
    cloud, _ = default_scene()
    assert not any(w.startswith(_AMBIGUOUS) for w in analyze(cloud).warnings)
