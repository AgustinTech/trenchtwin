"""Contract-level regressions for the integrated analysis pipeline."""

import numpy as np
import pytest

from trenchtwin.config import AnalysisConfig, QAConfig
from trenchtwin.core import analyze
from trenchtwin.model import Label, PointCloud, Status
from trenchtwin.synthetic import TILT_AZIMUTH_DEG, generate_trench, to_trench_frame


@pytest.mark.parametrize("yaw", [0.0, 91.0, 163.0])
def test_rotated_trench_is_measured_without_truth_input(yaw):
    cloud, truth = generate_trench(
        length=6.0,
        width=1.2,
        depth=1.4,
        yaw_deg=yaw,
        tilt_deg=3.0,
        density=800.0,
        noise_std=0.005,
        seed=31,
    )
    before = cloud.xyz.copy()
    result = analyze(cloud)
    assert result.geometry.length == pytest.approx(6.0, abs=0.05)
    assert result.geometry.width_bottom == pytest.approx(1.2, abs=0.04)
    assert result.geometry.depth_mean == pytest.approx(1.4, abs=0.04)
    assert result.geometry.volume == pytest.approx(6.0 * 1.2 * 1.4, rel=0.05)
    assert len(result.utilities) == 1
    pipe = result.utilities[0]
    assert pipe.diameter_mm == pytest.approx(110.0, abs=6.0)
    assert np.linalg.norm(pipe.axis_point - truth["pipes"][0]["axis_point"]) < 0.04
    assert result.labels.shape == (len(cloud),)
    assert result.labels.dtype == np.uint8
    assert set(np.unique(result.labels)) <= set(Label)
    assert np.count_nonzero(result.labels == Label.UTILITY) > 100
    np.testing.assert_array_equal(cloud.xyz, before)


def test_wall_line_widths_are_unbiased_and_tight():
    """Regression: width from fitted wall lines, not extreme-point ptp.

    The wall-line estimator must recover the true width within ~6 mm and keep
    width_top sane (the old ptp estimator picked up ground points outside the
    trench and reported top widths several times the trench width).
    """
    cloud, truth = generate_trench(
        length=5.0,
        width=1.0,
        depth=1.2,
        yaw_deg=37.0,
        tilt_deg=2.0,
        density=900.0,
        seed=77,
    )
    geom = analyze(cloud).geometry
    assert geom.width_bottom == pytest.approx(truth["width"], abs=0.007)
    assert geom.width_top == pytest.approx(truth["width"], abs=0.01)
    assert geom.depth_mean == pytest.approx(truth["depth"], abs=0.002)
    assert geom.volume == pytest.approx(truth["volume_m3"], rel=0.01)


def test_empty_trench_does_not_certify_utility_completeness():
    cloud, _ = generate_trench(length=5, pipes=[], density=500, seed=4)
    result = analyze(cloud)
    assert not result.utilities
    check = next(q for q in result.qa if q.id == "utilities.detected")
    assert check.status == Status.WARN


@pytest.mark.parametrize(
    ("radius", "yaw", "seed", "warned"),
    [(None, 0.0, 3, False), (80.0, 37.0, 8, False), (25.0, 0.0, 3, True), (-13.0, 37.0, 8, True)],
)
def test_curved_trench_warns_when_a_straight_axis_cannot_follow_both_walls(
    radius, yaw, seed, warned
):
    cloud, truth = generate_trench(
        length=9.0, width=1.0, depth=1.4, noise_std=0.006, yaw_deg=yaw, seed=seed, pipes=[]
    )
    if radius is not None:
        # Bend the sampled scene around an arc. Only the new points reach the analyser.
        u, v, _ = to_trench_frame(cloud.xyz, truth).T
        angle = u / radius
        du = (radius - v) * np.sin(angle) - u
        dv = radius - (radius - v) * np.cos(angle) - v
        cloud = PointCloud(cloud.xyz + du[:, None] * truth["axis"] + dv[:, None] * truth["lateral"])

    checks = {check.id: check.status for check in analyze(cloud).qa}
    assert checks.get("geometry.straight_axis") == (Status.WARN if warned else None)


@pytest.mark.parametrize("yaw", [0.0, 37.0])
def test_pipe_cover_uses_ground_directly_above_each_pipe(yaw):
    depth, radius, offset, tilt = 1.4, 0.055, 0.43, 8.0
    cloud, _ = generate_trench(
        length=6.0,
        width=1.3,
        depth=depth,
        yaw_deg=yaw,
        tilt_deg=tilt,
        density=1000.0,
        noise_std=0.004,
        seed=29,
        pipes=[
            {"radius": radius, "offset": side * offset, "z": -depth + radius} for side in (-1, 1)
        ],
    )
    result = analyze(cloud, AnalysisConfig(qa=QAConfig(min_utility_cover=1.28)))

    ground_rise = offset * np.tan(np.deg2rad(tilt)) * np.sin(np.deg2rad(TILT_AZIMUTH_DEG))
    nominal_cover = depth - 2 * radius
    utilities = sorted(result.utilities, key=lambda pipe: pipe.cover)
    assert [pipe.cover for pipe in utilities] == pytest.approx(
        [nominal_cover - ground_rise, nominal_cover + ground_rise], abs=0.005
    )
    checks = {check.id: check.status for check in result.qa}
    assert [checks[f"utility.{pipe.id}.cover"] for pipe in utilities] == [Status.FAIL, Status.PASS]


def test_world_offset_does_not_change_local_analysis():
    cloud, _ = generate_trench(length=5, density=500, seed=11)
    first = analyze(cloud)
    offset = np.array([500000.0, 5400000.0, 100.0])
    shifted = PointCloud(cloud.xyz.copy(), offset=offset, crs="EPSG:25832")
    second = analyze(shifted)
    np.testing.assert_allclose(first.geometry.centerline, second.geometry.centerline, atol=1e-9)
    np.testing.assert_allclose(second.cloud.bounds_min, first.cloud.bounds_min + offset)
    np.testing.assert_array_equal(first.labels, second.labels)


def test_invalid_cloud_is_rejected_with_domain_error():
    from trenchtwin.core import AnalysisError

    with pytest.raises(AnalysisError):
        analyze(PointCloud(np.empty((0, 3))))
    x, y = np.meshgrid(np.linspace(0, 5, 40), np.linspace(0, 5, 40))
    with pytest.raises(AnalysisError):
        analyze(PointCloud(np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]))


@pytest.mark.parametrize("change", [{"voxel_size": -1}, {"seed": "oops"}, {"section_interval": 0}])
def test_invalid_configuration_is_rejected(change):
    with pytest.raises(ValueError, match=r"voxel_size|seed|section_interval"):
        AnalysisConfig.from_dict(change)
