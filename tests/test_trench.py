"""Tests for trench detection: synthetic scenes with known ground truth, any yaw/tilt/offset."""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from trenchtwin.models import PointCloud, Trench
from trenchtwin.synthetic import (
    LABEL_FLOOR,
    LABEL_GROUND,
    LABEL_PIPE_BASE,
    LABEL_WALL,
    default_scene,
    generate_trench,
    generate_trench_labeled,
)
from trenchtwin.trench import detect_trench

YAWS = (0.0, 37.0, 90.0, 163.0)
TILTS = (0.0, 3.0)
NOISES = (0.003, 0.01)
# (width, depth, length): narrow/shallow, default, wide/deep, shallow-and-wide.
GEOMETRIES = ((0.6, 1.0, 8.0), (1.0, 1.6, 12.0), (1.5, 2.2, 10.0), (0.8, 0.5, 8.0))
UTM_OFFSET = np.array([500_000.0, 5_400_000.0, 0.0])
NO_OFFSET = np.zeros(3)


@cache
def _scene(width, depth, length, noise, tilt, yaw, seed=3):
    cloud, truth = generate_trench(
        length=length,
        width=width,
        depth=depth,
        noise_std=noise,
        tilt_deg=tilt,
        yaw_deg=yaw,
        density=1000.0,
        seed=seed,
    )
    return cloud, truth


def _depth_tol(noise: float) -> float:
    return 0.02 if noise <= 0.003 else 0.04


def _axis_of(trench: Trench) -> np.ndarray:
    """Unit direction (x, y) of the centre line, start to end."""
    d = trench.centre_line[-1, :2] - trench.centre_line[0, :2]
    return d / np.linalg.norm(d)


def _check_trench(trench: Trench, truth: dict, noise: float, offset=NO_OFFSET) -> None:
    assert abs(trench.depth - truth["depth"]) < _depth_tol(noise)
    assert abs((trench.ground_z - trench.floor_z) - trench.depth) < 1e-9
    assert abs(trench.width - truth["width"]) < 0.04
    assert abs(trench.length - truth["length"]) < 0.3
    assert abs(trench.ground_z - offset[2] - truth["ground_z"]) < 0.03
    assert abs(trench.floor_z - offset[2] - truth["floor_z"]) < _depth_tol(noise)


def _check_centre_line(trench: Trench, truth: dict, offset=NO_OFFSET) -> None:
    cl = trench.centre_line
    assert cl.ndim == 2 and cl.shape[1] == 3 and len(cl) >= 2
    # Orientation: parallel to the true axis (sign is a convention), within half a degree.
    assert abs(_axis_of(trench) @ truth["axis"][:2]) > np.cos(np.radians(0.5))
    rel = cl - offset - truth["centre"]
    assert np.abs(rel[:, :2] @ truth["lateral"][:2]).max() < 0.03  # on the true centre line
    along = rel[:, :2] @ truth["axis"][:2]
    half = truth["length"] / 2
    assert abs(along.min() + half) < 0.3 and abs(along.max() - half) < 0.3
    assert np.abs(cl[:, 2] - offset[2] - truth["floor_z"]).max() < 0.03  # at floor level
    assert np.diff(np.sort(along)).max() < 0.25  # densely sampled


# --------------------------------------------------------------------------------------
# Accuracy over the scene grid
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("width,depth,length", GEOMETRIES)
@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("yaw", YAWS)
def test_measurements_match_truth(yaw, tilt, noise, width, depth, length):
    cloud, truth = _scene(width, depth, length, noise, tilt, yaw)
    trench = detect_trench(cloud)
    _check_trench(trench, truth, noise)
    _check_centre_line(trench, truth)


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("tilt", TILTS)
@pytest.mark.parametrize("yaw", YAWS)
def test_mask_selects_floor_and_pipes_not_ground(yaw, tilt, noise):
    cloud, labels, _ = generate_trench_labeled(
        length=8.0,
        width=1.0,
        depth=1.5,
        noise_std=noise,
        tilt_deg=tilt,
        yaw_deg=yaw,
        density=1000.0,
        seed=4,
    )
    trench = detect_trench(cloud)
    mask = trench.mask
    assert mask.shape == (len(cloud),) and mask.dtype == bool
    inside = (labels == LABEL_FLOOR) | (labels >= LABEL_PIPE_BASE)
    assert mask[inside].mean() > 0.9  # the floor strip next to the walls is inset
    assert mask[labels == LABEL_GROUND].sum() == 0
    assert mask[labels == LABEL_WALL].mean() < 0.01
    assert (~inside[mask]).mean() < 0.01  # almost nothing but floor and pipes in the mask


def test_default_scene_two_pipes_tilted():
    cloud, truth = default_scene()
    trench = detect_trench(cloud)
    _check_trench(trench, truth, 0.003)
    _check_centre_line(trench, truth)
    assert trench.mask.sum() > 0.5 * ((truth["width"] - 0.1) * truth["length"] * 1000.0)


# --------------------------------------------------------------------------------------
# Coordinates far from the origin
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("z_offset", (0.0, 430.0))
@pytest.mark.parametrize("yaw,tilt,noise", [(37.0, 3.0, 0.01), (163.0, 0.0, 0.003)])
def test_utm_like_offset_loses_no_precision(yaw, tilt, noise, z_offset):
    cloud, truth = _scene(1.0, 1.6, 12.0, noise, tilt, yaw)
    offset = UTM_OFFSET + [0.0, 0.0, z_offset]
    far = PointCloud(points=cloud.points + offset)
    assert far.points.dtype == np.float64
    base = detect_trench(cloud)
    shifted = detect_trench(far)
    _check_trench(shifted, truth, noise, offset)
    _check_centre_line(shifted, truth, offset)
    # Same answer as the un-shifted cloud, to far better than the accuracy tolerances.
    assert shifted.width == pytest.approx(base.width, abs=1e-6)
    assert shifted.length == pytest.approx(base.length, abs=1e-6)
    assert shifted.depth == pytest.approx(base.depth, abs=1e-6)
    assert shifted.ground_z - offset[2] == pytest.approx(base.ground_z, abs=1e-6)
    assert shifted.floor_z - offset[2] == pytest.approx(base.floor_z, abs=1e-6)
    np.testing.assert_allclose(shifted.centre_line - offset, base.centre_line, atol=1e-6)
    assert np.array_equal(shifted.mask, base.mask)


def test_cloud_recentred_on_centroid():
    cloud, truth = _scene(1.0, 1.6, 12.0, 0.01, 3.0, 37.0)
    shift = cloud.points.mean(axis=0)
    trench = detect_trench(PointCloud(points=cloud.points - shift))
    _check_trench(trench, truth, 0.01, offset=-shift)
    _check_centre_line(trench, truth, offset=-shift)


def test_float32_input_is_accepted():
    cloud, truth = _scene(1.0, 1.6, 12.0, 0.003, 0.0, 37.0)
    local = cloud.points - cloud.points.mean(axis=0)
    trench = detect_trench(PointCloud(points=local.astype(np.float32)))
    assert abs(trench.depth - truth["depth"]) < 0.02
    assert abs(trench.width - truth["width"]) < 0.04


# --------------------------------------------------------------------------------------
# Failure modes and API behaviour
# --------------------------------------------------------------------------------------
def _flat_plane(noise: float, tilt: float = 0.03, n: int = 40_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(-6, 6, n), rng.uniform(-6, 6, n)
    z = tilt * x + 0.5 * tilt * y + rng.normal(0.0, noise, n)
    out = np.column_stack(
        [rng.uniform(-6, 6, 80), rng.uniform(-6, 6, 80), rng.uniform(-2.0, 1.0, 80)]
    )  # sparse outliers, as in the synthetic scenes
    return np.vstack([np.column_stack([x, y, z]), out])


@pytest.mark.parametrize("noise", (0.0, 0.003, 0.01))
@pytest.mark.parametrize("offset", (NO_OFFSET, UTM_OFFSET))
def test_flat_plane_raises_value_error(noise, offset):
    with pytest.raises(ValueError):
        detect_trench(PointCloud(points=_flat_plane(noise) + offset))


def test_raised_mound_is_not_a_trench():
    pts = _flat_plane(0.003)
    pts[:, 2] += 0.5 * np.exp(-(pts[:, 0] ** 2 + pts[:, 1] ** 2) / 4.0)
    with pytest.raises(ValueError):
        detect_trench(PointCloud(points=pts))


def test_degenerate_input_raises_value_error():
    with pytest.raises(ValueError):
        detect_trench(PointCloud(points=np.zeros((0, 3))))
    with pytest.raises(ValueError):
        detect_trench(PointCloud(points=np.random.default_rng(0).normal(size=(50, 3))))
    with pytest.raises(ValueError):
        detect_trench(PointCloud(points=np.zeros((1000, 2))))
    cloud, _ = _scene(1.0, 1.6, 12.0, 0.003, 0.0, 0.0)
    with pytest.raises(ValueError):
        detect_trench(cloud, ground_percentile=120.0)


def test_non_finite_points_are_ignored():
    cloud, truth = _scene(1.0, 1.6, 12.0, 0.003, 3.0, 37.0)
    pts = cloud.points.copy()
    bad = np.arange(0, len(pts), 997)
    pts[bad[::2], 0] = np.nan
    pts[bad[1::2], 2] = np.inf
    trench = detect_trench(PointCloud(points=pts))
    _check_trench(trench, truth, 0.003)
    assert trench.mask.shape == (len(pts),)
    assert not trench.mask[bad].any()


def test_deterministic_and_input_untouched():
    cloud, _ = _scene(1.0, 1.6, 12.0, 0.01, 3.0, 163.0)
    before = cloud.points.copy()
    a = detect_trench(cloud, seed=7)
    b = detect_trench(cloud, seed=7)
    assert np.array_equal(cloud.points, before)
    assert (a.width, a.length, a.depth, a.ground_z, a.floor_z) == (
        b.width,
        b.length,
        b.depth,
        b.ground_z,
        b.floor_z,
    )
    assert np.array_equal(a.mask, b.mask) and np.array_equal(a.centre_line, b.centre_line)


@pytest.mark.parametrize("percentile", (0.0, 20.0, 60.0, 80.0))
def test_ground_percentile_is_not_critical(percentile):
    cloud, truth = _scene(1.0, 1.6, 12.0, 0.01, 3.0, 37.0)
    trench = detect_trench(cloud, ground_percentile=percentile)
    _check_trench(trench, truth, 0.01)


def test_large_trench_relative_to_ground_margin():
    # Deep trench with little ground around it: the floor must not be taken for the ground.
    cloud, truth = generate_trench(
        length=12.0,
        width=1.5,
        depth=3.0,
        ground_extent=0.5,
        yaw_deg=60.0,
        tilt_deg=2.0,
        density=600.0,
        seed=1,
    )
    trench = detect_trench(cloud)
    _check_trench(trench, truth, 0.003)


def test_trench_without_pipes():
    cloud, truth = generate_trench(
        length=6.0,
        width=1.0,
        depth=1.2,
        pipes=[],
        yaw_deg=120.0,
        tilt_deg=3.0,
        noise_std=0.01,
        density=800.0,
        seed=2,
    )
    trench = detect_trench(cloud)
    _check_trench(trench, truth, 0.01)
    _check_centre_line(trench, truth)
