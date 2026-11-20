"""Contract-level regressions for the integrated analysis pipeline."""

import numpy as np
import pytest

from trenchtwin.config import AnalysisConfig, QAConfig
from trenchtwin.core import analyze
from trenchtwin.core._geometry import FloorModel, GroundModel, WallLine, classify
from trenchtwin.core._pipeline import _voxel_downsample
from trenchtwin.model import Label, PointCloud, Status
from trenchtwin.synthetic import (
    LABEL_FLOOR,
    LABEL_PIPE_BASE,
    LABEL_WALL,
    TILT_AZIMUTH_DEG,
    generate_trench,
    generate_trench_labeled,
    to_trench_frame,
)


@pytest.mark.parametrize("far_voxel", [2.0, 100_000.0])
def test_voxel_downsampling_preserves_first_indices_and_key_order(far_voxel):
    # A compact grid uses the lookup table. A widely spaced grid uses the stable sort.
    xyz = np.zeros((6, 3))
    xyz[:, 0] = [far_voxel + 0.8, 0.7, far_voxel + 0.1, 1.6, 0.0, 1.2]
    reps, inverse = _voxel_downsample(xyz, 1.0)
    np.testing.assert_array_equal(reps, [1, 3, 0])
    # every point maps to the representative of its own voxel
    np.testing.assert_array_equal(reps[inverse], [0, 1, 0, 3, 1, 3])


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
    assert all(check.id != "geometry.footprint" for check in result.qa)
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


def _with_cover(cloud: PointCloud, truth: dict, share: float, seed: int) -> PointCloud:
    """The scan plus a surface on the ground plane over ``share`` of the trench opening's
    length (a ceiling, lid or plate), scanned as densely as the rest."""
    rng = np.random.default_rng(seed)
    n = int(1500 * share * truth["length"] * truth["width"])
    u = rng.uniform(-truth["length"] / 2, (share - 0.5) * truth["length"], n)
    v = rng.uniform(-truth["width"] / 2, truth["width"] / 2, n)
    lid = truth["centre"] + np.outer(u, truth["axis"]) + np.outer(v, truth["lateral"])
    normal = truth["ground_normal"]
    lid[:, 2] -= (lid - truth["centre"]) @ normal / normal[2]
    return PointCloud(xyz=np.vstack([cloud.xyz, lid + rng.normal(0.0, 0.003, lid.shape)]))


@pytest.mark.parametrize("seed", [0, 1])
def test_a_trench_under_a_lid_is_not_searched_for_pipes(seed):
    # A room scanned indoors passed for a 2.5 m deep trench (its ceiling for the ground) and two
    # pipes were fitted to things on its floor: what is seen under a lid is no open trench.
    cloud, truth = generate_trench(
        length=5.0, width=1.0, depth=1.5, density=1500, tilt_deg=2.0, yaw_deg=30.0, seed=seed
    )
    result = analyze(_with_cover(cloud, truth, 1.0, seed))
    checks = {check.id: check for check in result.qa}
    assert result.utilities == []
    assert result.pipe_fitting_skipped
    assert checks["geometry.open_top"].status == Status.FAIL


def test_a_plate_over_a_quarter_of_the_opening_does_not_stop_the_pipe_search():
    cloud, truth = generate_trench(
        length=5.0, width=1.0, depth=1.5, density=1500, tilt_deg=2.0, yaw_deg=30.0, seed=2
    )
    result = analyze(_with_cover(cloud, truth, 0.25, 2))
    assert [pipe.diameter_mm for pipe in result.utilities] == pytest.approx([110], abs=5)
    assert "geometry.open_top" not in {check.id for check in result.qa}


def test_straight_pipe_labels_stop_at_the_observed_run():
    cloud, reference, truth = generate_trench_labeled(
        length=6.0, density=1800, yaw_deg=42, noise_std=0.003, seed=31
    )
    station = (cloud.xyz - truth["centre"]) @ truth["axis"]
    pipe_points = reference == LABEL_PIPE_BASE
    keep = ~pipe_points | (np.abs(station) < 1.25)

    result = analyze(PointCloud(xyz=cloud.xyz[keep]))

    assert len(result.utilities) == 1
    assert result.utilities[0].visible_length == pytest.approx(2.5, abs=0.1)
    utility_points = result.labels == Label.UTILITY
    assert not utility_points[np.abs(station[keep]) > 1.4].any()
    assert utility_points[pipe_points[keep]].mean() > 0.85


def test_the_floor_beside_a_pipe_lying_on_it_is_floor_not_pipe():
    """Regression: on the OpenTrench3D development captures 24 % of the false utility points
    were floor beside pipes lying on it or sunk into it, within the pipe's surface layer. A
    photogrammetric scan sees the floor right up to the pipe from oblique views (the project's
    generator hides everything below a pipe's outline, so its scenes never hold that floor)."""
    rng = np.random.default_rng(6)
    r, n_floor, n_pipe = 0.1, 8000, 4000
    floor_pts = np.column_stack(
        [rng.uniform(-2, 2, n_floor), rng.uniform(-0.5, 0.5, n_floor), np.zeros(n_floor)]
    )
    t, phi = rng.uniform(-2, 2, n_pipe), rng.uniform(-0.8 * np.pi, 0.8 * np.pi, n_pipe)
    pipe_pts = np.column_stack([t, r * np.sin(phi), r + r * np.cos(phi)])  # all but the underside
    suv = np.vstack([floor_pts, pipe_pts]) + rng.normal(0.0, 0.003, (n_floor + n_pipe, 3))
    floor = FloorModel(
        u=np.array([-2.0, 2.0]),
        h=np.zeros(2),
        measured=np.ones(2, dtype=bool),
        sigma=0.003,
        fallback=False,
        covered=np.zeros(2, dtype=bool),
    )
    labels = classify(
        suv,
        GroundModel(h0=1.2, gu=0.0, gv=0.0, sigma=0.005),
        WallLine(a=0.5, b=0.0, sigma=0.005, n=900),
        WallLine(a=-0.5, b=0.0, sigma=0.005, n=900),
        floor,
        4.0,
        [(np.array([0.0, 0.0, r]), np.array([1.0, 0.0, 0.0]), r)],
        [2.0],
        [0.0125],
    )
    assert not (labels[:n_floor] == Label.UTILITY).any()
    above_floor = suv[n_floor:, 2] > floor.band
    assert np.mean(labels[n_floor:][above_floor] == Label.UTILITY) > 0.97


def test_straight_pipe_fit_rejects_rough_earth_berm():
    cloud, truth = generate_trench(
        length=6.0,
        width=1.2,
        depth=1.4,
        yaw_deg=38,
        density=1800,
        noise_std=0.028,
        seed=2,
        pipes=[],
    )
    rng = np.random.default_rng(505)
    station = rng.uniform(-2.7, 2.7, 3000)
    lateral = rng.uniform(-0.30, 0.30, len(station))
    offset = 0.08 * np.sin(2.4 * station)
    height = 0.40 * np.exp(-(((lateral - offset) / 0.20) ** 2)) + 0.10 * np.sin(3.7 * station)
    height += rng.normal(0, 0.028, len(station))
    berm = truth["centre"] + np.outer(station, truth["axis"]) + np.outer(lateral, truth["lateral"])
    berm[:, 2] += height - truth["depth"]

    result = analyze(PointCloud(xyz=np.vstack([cloud.xyz, berm])))

    assert not result.pipe_fitting_skipped
    assert not result.utilities
    assert Label.UTILITY not in result.labels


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


def _elbow_cloud(yaw: float, *, has_pipes: bool = False) -> PointCloud:
    rng = np.random.default_rng(4)
    xy = rng.uniform([-4, -2], [2, 4], (32_000, 2))
    x, y = xy.T
    across = (x >= -3) & (x <= 0.5) & (np.abs(y) <= 0.5)
    along = (np.abs(x) <= 0.5) & (y > 0.5) & (y <= 3)
    surfaces = np.column_stack((xy, np.where(across | along, -1.2, 0.0)))

    outline = np.array([[-3, -0.5], [0.5, -0.5], [0.5, 3], [-0.5, 3], [-0.5, 0.5], [-3, 0.5]])
    walls = []
    for start, end in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        n = int(1000 * np.linalg.norm(end - start))
        wall_xy = start + rng.random((n, 1)) * (end - start)
        walls.append(np.column_stack((wall_xy, rng.uniform(-1.2, 0, n))))
    xyz = np.vstack((surfaces, *walls))
    if has_pipes:
        count, radius = 2000, 0.07
        theta = rng.uniform(0.0, np.pi, count)
        first = np.column_stack(
            (
                rng.uniform(-2.8, -0.4, count),
                -0.14 + radius * np.cos(theta),
                -1.2 + radius + radius * np.sin(theta),
            )
        )
        second_y = rng.uniform(0.6, 2.85, count)
        theta = rng.uniform(0.0, np.pi, count)
        second = np.column_stack(
            (0.02 + radius * np.cos(theta), second_y, -1.2 + radius + radius * np.sin(theta))
        )
        xyz = np.vstack((xyz, first, second))
    xyz += rng.normal(0, 0.006, xyz.shape)
    angle = np.deg2rad(yaw)
    c, s = np.cos(angle), np.sin(angle)
    xyz[:, :2] = xyz[:, :2] @ np.array([[c, s], [-s, c]]) + [14, 7]
    return PointCloud(xyz[rng.permutation(len(xyz))])


@pytest.mark.parametrize("yaw", [0.0, 38.0, 91.0])
def test_elbow_without_pipes_does_not_export_wall_cylinders(yaw):
    result = analyze(_elbow_cloud(yaw))
    checks = {check.id: check for check in result.qa}
    assert result.utilities == []
    assert Label.UTILITY not in result.labels
    assert checks["geometry.footprint"].status == Status.FAIL
    assert checks["utilities.detected"].value is None


@pytest.mark.parametrize("yaw", [38.0, 91.0])
def test_elbow_recovers_separate_supported_pipe_runs(yaw):
    result = analyze(_elbow_cloud(yaw, has_pipes=True))
    assert [pipe.diameter_mm for pipe in result.utilities] == pytest.approx([140, 140], abs=8)
    first, second = result.utilities
    assert abs(first.direction @ second.direction) < 0.15
    checks = {check.id: check.status for check in result.qa}
    assert checks["geometry.footprint"] == Status.FAIL
    assert checks["utilities.partial"] == Status.WARN
    assert not result.pipe_fitting_skipped


@pytest.mark.parametrize(
    ("drop", "at", "has_pipe", "seed", "yaw", "density"),
    [
        (0.25, 0.6, True, 1, 0, 3000),
        (0.25, 0.6, False, 4, 37, 1200),
        (0.45, -0.6, True, 2, 37, 1500),
        (0.45, 0.6, False, 0, 0, 1200),
    ],
)
def test_stepped_floor_recovers_both_levels(drop, at, has_pipe, seed, yaw, density):
    cloud, labels, truth = generate_trench_labeled(
        length=6,
        width=1,
        depth=1.2,
        pipes=None if has_pipe else [],
        seed=seed,
        yaw_deg=yaw,
        density=density,
        noise_std=0.006,
    )
    u, v, z = to_trench_frame(cloud.xyz, truth).T
    points = cloud.xyz.copy()
    lower = (u > at) & ((labels == LABEL_FLOOR) | (labels == LABEL_WALL))
    points[lower, 2] += drop * z[lower] / 1.2  # Stretch the walls down to the lower floor.
    rng = np.random.default_rng(seed + 100)
    n = int(drop * density)
    face = truth["centre"] + (
        rng.normal(at, 0.006, (n, 1)) * truth["axis"]
        + rng.uniform(-0.5, 0.5, (n, 1)) * truth["lateral"]
    )
    face[:, 2] += rng.uniform(-1.2 - drop, -1.2, n)

    result = analyze(PointCloud(np.vstack((points, face))))
    geom = result.geometry
    assert geom.floor_coverage >= 0.84
    assert geom.depth_mean == pytest.approx(1.2 + drop * (3 - at) / 6, abs=0.02)
    for section in geom.sections:
        xy = result.frame.origin + (section.station - geom.length / 2) * result.frame.u
        station_u = (xy - truth["centre"]) @ truth["axis"]
        if abs(station_u - at) > 0.3:
            assert section.depth == pytest.approx(1.2 + (drop if station_u > at else 0), abs=0.02)

    measured = result.labels[: len(u)]
    interior = (
        (labels == LABEL_FLOOR) & (measured != Label.NOISE) & (np.abs(v) < 0.4) & (np.abs(u) < 2.75)
    )
    for side in (u < at - 0.32, u > at + 0.32):
        assert np.mean(measured[interior & side] == Label.FLOOR) >= 0.85
    assert [pipe.diameter_mm for pipe in result.utilities] == (
        [pytest.approx(110, abs=6)] if has_pipe else []
    )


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
