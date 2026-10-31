"""Up-axis and unit detection (trenchtwin.io._orient) and how load_scan reports it."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from trenchtwin.io import Y_UP_TO_Z_UP, Scan, load_scan, write_cloud
from trenchtwin.io._orient import (
    MIN_POINTS,
    SNAP_DEG,
    UnitsEstimate,
    UpEstimate,
    axis_vector,
    estimate_units,
    estimate_up,
    rotation_to_z,
    scan_statistics,
    sign_cues,
)
from trenchtwin.model import FloatArray, PointCloud
from trenchtwin.synthetic import generate_trench, generate_trench_labeled

AXES = ["x", "y", "z", "-x", "-y", "-z"]


def _as_file(world: FloatArray, up: str) -> FloatArray:
    """Coordinates of a file whose up axis is ``up`` holding the z-up ``world``."""
    return world @ rotation_to_z(axis_vector(up))


@pytest.fixture(scope="module")
def trench() -> FloatArray:
    cloud, _ = generate_trench(length=5.0, width=0.8, depth=1.1, density=700.0, seed=3)
    return cloud.world


def _angle_deg(a: FloatArray, b: FloatArray) -> float:
    return math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))


class TestRotation:
    @pytest.mark.parametrize("axis", AXES)
    def test_axes_map_to_z_exactly_with_proper_rotations(self, axis) -> None:
        r = rotation_to_z(axis_vector(axis))
        np.testing.assert_array_equal(r @ axis_vector(axis), [0.0, 0.0, 1.0])
        assert set(np.unique(r)) <= {-1.0, 0.0, 1.0}  # a signed permutation: exact
        assert np.linalg.det(r) == 1.0
        np.testing.assert_array_equal(r @ r.T, np.eye(3))

    def test_y_is_the_arkit_rotation(self) -> None:
        np.testing.assert_array_equal(rotation_to_z(axis_vector("y")), Y_UP_TO_Z_UP)

    @pytest.mark.parametrize("seed", range(5))
    def test_any_direction(self, seed) -> None:
        up = np.random.default_rng(seed).normal(size=3)
        up /= np.linalg.norm(up)
        r = rotation_to_z(up)
        np.testing.assert_allclose(r @ up, [0.0, 0.0, 1.0], atol=1e-12)
        assert np.linalg.det(r) == pytest.approx(1.0)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)


class TestEstimateUp:
    @pytest.mark.parametrize("axis", AXES)
    def test_every_axis_and_sign(self, trench, axis) -> None:
        estimate = estimate_up(_as_file(trench, axis), convention="y")
        expected = axis if axis.startswith("-") else "+" + axis
        assert (estimate.label, estimate.method) == (expected, "geometry")
        assert estimate.confidence >= 0.8
        np.testing.assert_array_equal(estimate.up, axis_vector(axis))

    def test_deterministic(self, trench) -> None:
        file_xyz = _as_file(trench, "-y")
        a, b = estimate_up(file_xyz), estimate_up(file_xyz)
        assert np.array_equal(a.up, b.up)
        assert (a.method, a.confidence, a.sign_evidence) == (
            b.method,
            b.confidence,
            b.sign_evidence,
        )

    def test_sloping_ground_snaps_to_the_axis(self) -> None:
        # Phone apps align y with gravity: an 8° street slope must not tilt the result.
        cloud, _ = generate_trench(length=5.0, density=700.0, tilt_deg=8.0, seed=4)
        estimate = estimate_up(_as_file(cloud.world, "y"), convention="y")
        assert estimate.label == "+y"
        assert np.count_nonzero(estimate.up) == 1

    @pytest.mark.parametrize("seed", [0, 1])
    def test_unaligned_scan_uses_the_ground_normal(self, trench, seed) -> None:
        # Tilted 25–35° away from every axis: up becomes the ground normal.
        angle = 25.0 + 10.0 * seed
        rotation = Rotation.from_rotvec(np.radians(angle) * np.array([1.0, 1.0, 0]) / math.sqrt(2))
        file_xyz = trench @ rotation.as_matrix().T
        true_up = rotation.as_matrix() @ np.array([0.0, 0.0, 1.0])
        estimate = estimate_up(file_xyz)
        assert estimate.method == "geometry"
        assert _angle_deg(estimate.up, true_up) < 1.0
        assert "ground normal" in estimate.label
        assert min(_angle_deg(estimate.up, axis_vector(a)) for a in AXES) > SNAP_DEG

    def test_too_few_points_fall_back_to_the_convention(self, trench) -> None:
        estimate = estimate_up(trench[: MIN_POINTS - 1], convention="y")
        assert (estimate.label, estimate.method, estimate.confidence) == ("+y", "convention", 0.0)

    def test_shapeless_cloud_falls_back_to_the_convention(self) -> None:
        blob = np.random.default_rng(0).uniform(-2.0, 2.0, size=(20_000, 3))
        estimate = estimate_up(blob, convention="z")
        assert (estimate.label, estimate.method, estimate.confidence) == ("+z", "convention", 0.0)

    def test_flat_ground_alone_has_an_axis_but_no_sign(self) -> None:
        # Without a trench nothing tells up from down: the positive axis, with 0 confidence.
        rng = np.random.default_rng(1)
        ground = np.column_stack([rng.uniform(0, 6, 30_000), rng.uniform(0, 4, 30_000)])
        world = np.column_stack([ground, rng.normal(0, 0.003, len(ground))])
        estimate = estimate_up(_as_file(world, "-y"), convention="z")
        assert (estimate.label, estimate.method, estimate.confidence) == ("+y", "axis", 0.0)
        assert estimate.axis_evidence > 0.9  # the axis is clear; only its sign is a guess
        assert estimate.sign_evidence == 0.0

    @pytest.mark.parametrize(
        ("name", "params"),
        [
            # Phone scans rarely hold much ground: the floor is then the largest flat level.
            ("ground rim 0.3 m", {"length": 8.0, "width": 1.0, "depth": 1.3, "ground_extent": 0.3}),
            ("no ground at all", {"length": 8.0, "width": 1.0, "depth": 1.3, "ground_extent": 0.0}),
            (
                "house-connection pit",
                {"length": 1.6, "width": 1.5, "depth": 1.2, "ground_extent": 0.8},
            ),
            ("deep and narrow", {"length": 8.0, "width": 0.5, "depth": 1.8, "ground_extent": 0.6}),
        ],
    )
    @pytest.mark.parametrize("axis", ["y", "-y", "z", "-z"])
    def test_sign_without_much_ground(self, name, params, axis) -> None:
        cloud, _ = generate_trench(density=1200.0, seed=9, **params)
        world = cloud.world - np.round(cloud.world.mean(axis=0), 1)
        estimate = estimate_up(_as_file(world, axis), convention="y")
        assert (estimate.method, estimate.label) == ("geometry", _label(axis)), name
        assert estimate.confidence >= 0.8, name

    def test_spoil_heap_does_not_flip_the_scan(self) -> None:
        # A steep heap four times the excavated volume, beside a narrow trench: its crest
        # weakens the evidence (cells straddling it look level), but never turns the scan.
        world = _trench_with_heap(height=1.5, base=4.0)
        for axis in ("y", "-y"):
            estimate = estimate_up(_as_file(world, axis), convention="y")
            np.testing.assert_array_equal(estimate.up, axis_vector(axis))
            assert estimate.method in ("geometry", "axis")

    def test_van_beside_the_trench_is_ambiguous_and_says_so(self) -> None:
        # A parked van (flat roof 2 m x 5 m, 2 m high, hiding the ground below) looks like a
        # trench floor seen from below: upside down, the scene looks the same. The positive
        # axis, which apps write, is kept; whatever is chosen comes with a low confidence.
        cloud, _, truth = generate_trench_labeled(
            length=8.0, width=1.0, depth=1.3, ground_extent=4.0, density=900.0, seed=12
        )
        centre, axis, lateral = (np.asarray(truth[k]) for k in ("centre", "axis", "lateral"))
        rel = cloud.world - centre
        under = (np.abs(rel @ lateral - 2.5) < 1.0) & (np.abs(rel @ axis) < 2.5)
        rng = np.random.default_rng(4)
        s, t = rng.uniform(-2.5, 2.5, 9000), rng.uniform(-1.0, 1.0, 9000)
        roof = centre + s[:, None] * axis + (2.5 + t)[:, None] * lateral
        roof[:, 2] = truth["ground_z"] + 2.0
        world = np.vstack([cloud.world[~under], roof])
        upright = estimate_up(_as_file(world, "y"), convention="y")
        assert upright.label == "+y"
        for file_axis in ("y", "-y"):
            estimate = estimate_up(_as_file(world, file_axis), convention="y")
            assert estimate.confidence < 0.5  # Scan.warnings asks for an explicit up axis
            # Without the van the same scan is unambiguous.
            clean = estimate_up(_as_file(cloud.world, file_axis), convention="y")
            assert (clean.label, clean.method) == (_label(file_axis), "geometry")
            assert clean.confidence >= 0.8

    def test_sign_cues_count_valleys_and_ridges(self, trench) -> None:
        centred = trench - np.median(trench, axis=0)
        up = sign_cues(centred, np.array([0.0, 0.0, 1.0]), 0.1)
        down = sign_cues(centred, np.array([0.0, 0.0, -1.0]), 0.1)
        # The floor (0.8 m x 5 m = 400 cells of 10 cm, minus edges) is a valley seen from
        # above and a ridge seen from below; nothing else in the scene is either.
        assert up.valleys > 200
        assert up.ridges < 0.02 * up.valleys
        assert (down.valleys, down.ridges) == (up.ridges, up.valleys)
        assert up.combined() == pytest.approx(-down.combined())
        assert up.combined() > 0.95


def _label(axis: str) -> str:
    return axis if axis.startswith("-") else "+" + axis


def _trench_with_heap(height: float, base: float) -> FloatArray:
    """A narrow trench with a triangular spoil heap 2.6 m to its side (no ground under it)."""
    cloud, _, truth = generate_trench_labeled(
        length=8.0, width=0.6, depth=1.2, ground_extent=4.0, density=800.0, seed=11
    )
    rng = np.random.default_rng(0)
    centre, axis, lateral = (np.asarray(truth[k]) for k in ("centre", "axis", "lateral"))
    n = int(800 * 8.0 * 2 * math.hypot(base / 2, height))
    s, t = rng.uniform(-4.0, 4.0, n), rng.uniform(-base / 2, base / 2, n)
    heap = centre + s[:, None] * axis + (2.6 + t)[:, None] * lateral
    heap[:, 2] = truth["ground_z"] + height * (1 - np.abs(t) / (base / 2))
    world = cloud.world
    covered = np.abs((world - centre) @ lateral - 2.6) < base / 2
    return np.vstack([world[~covered], heap])


class TestEstimateUnits:
    @pytest.mark.parametrize(("unit", "factor"), [("m", 1.0), ("cm", 100.0), ("mm", 1000.0)])
    def test_trench_in_each_unit(self, trench, unit, factor) -> None:
        estimate = estimate_units(trench * factor)
        assert (estimate.unit, estimate.method, estimate.confidence) == (unit, "geometry", 1.0)
        assert estimate.scale == {"m": 1.0, "cm": 0.01, "mm": 0.001}[unit]

    def test_statistics(self, trench) -> None:
        spacing, extent = scan_statistics(trench)
        # Random surface samples at 700 pts/m²: mean nearest-neighbour distance 0.5/√700 = 1.9 cm.
        assert spacing == pytest.approx(0.5 / math.sqrt(700.0), rel=0.35)
        assert 10.0 < extent < 11.0  # 5 m trench + 3 m of ground at each end, 1st–99th pct
        # Clouds above 200 000 points are subsampled; the spacing is corrected for density.
        dense, _ = generate_trench(length=5.0, width=0.8, depth=1.1, density=5000.0, seed=3)
        assert len(dense) > 200_000
        assert scan_statistics(dense.world)[0] == pytest.approx(0.5 / math.sqrt(5000.0), rel=0.35)

    def test_metres_win_when_plausible(self) -> None:
        # A small, very dense metre scan (2 mm spacing, 1.2 m) also fits cm in theory.
        rng = np.random.default_rng(2)
        xy = rng.uniform(0, 1.2, size=(200_000, 2))
        dense = np.column_stack([xy, np.zeros(len(xy))])
        assert estimate_units(dense).unit == "m"

    def test_no_plausible_unit_means_metres_with_zero_confidence(self) -> None:
        rng = np.random.default_rng(3)
        absurd = rng.uniform(0, 5e7, size=(5000, 3))  # 50 000 km, any unit
        assert estimate_units(absurd) == UnitsEstimate(
            "m", "convention", 0.0, *scan_statistics(absurd)
        )
        assert estimate_units(absurd[: MIN_POINTS - 1]) == UnitsEstimate("m", "convention", 0.0)


class TestScanReport:
    def test_describe_and_dict(self, trench, tmp_path) -> None:
        path = tmp_path / "scan.ply"
        write_cloud(PointCloud(_as_file(trench, "y") * 1000.0), path)
        scan = load_scan(path)
        assert scan.describe().startswith("up +y (detected, confidence ")
        assert "; units mm (detected, confidence 1.00)" in scan.describe()
        summary = scan.to_dict()
        assert summary["up_axis"] == "+y"
        assert summary["up_vector"] == [0.0, 1.0, 0.0]
        assert (summary["units"], summary["units_method"]) == ("mm", "geometry")
        assert summary["warnings"] == []

    @pytest.mark.parametrize(
        ("up", "units", "needle"),
        [
            (UpEstimate(axis_vector("y"), "convention", 0.0), None, "did not show which way"),
            (UpEstimate(axis_vector("y"), "axis", 0.0), None, "set the up axis to -y"),
            (UpEstimate(axis_vector("y"), "geometry", 0.3), None, "low confidence (0.30)"),
            (UpEstimate(np.array([0.0, 0.6, 0.8]), "geometry", 0.9), None, "not aligned"),
            (None, UnitsEstimate("m", "convention", 0.0), "fit none of m, cm or mm"),
            (None, UnitsEstimate("cm", "geometry", 0.7), "read as centimetres"),
        ],
    )
    def test_warnings_name_the_doubtful_choice(self, up, units, needle) -> None:
        scan = Scan(
            PointCloud(np.zeros((1, 3))),
            up or UpEstimate(axis_vector("z"), "geometry", 0.95),
            units or UnitsEstimate("m", "geometry", 1.0),
        )
        assert len(scan.warnings) == 1
        assert needle in scan.warnings[0]

    @pytest.mark.parametrize("method", ["explicit", "crs"])
    def test_given_choices_never_warn(self, method) -> None:
        scan = Scan(
            PointCloud(np.zeros((1, 3))),
            UpEstimate(axis_vector("-x"), method, 1.0),
            UnitsEstimate("mm", method, 1.0),
        )
        assert scan.warnings == []
