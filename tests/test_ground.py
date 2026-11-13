"""Ground surface: a plane plus a smooth field, for tilted, curved and stepped ground."""

from __future__ import annotations

import math
from collections.abc import Callable
from unittest import mock

import numpy as np
import pytest

from scene_builder import shaped_trench
from trenchtwin.config import AnalysisConfig
from trenchtwin.core import analyze
from trenchtwin.core._geometry import GroundModel
from trenchtwin.core._ground import GroundSurface, envelope_ground, fit_ground
from trenchtwin.core._legacy import trench as trench_module
from trenchtwin.core._legacy.models import PointCloud as LegacyCloud
from trenchtwin.core._legacy.trench import _detect_trench, detect_trench
from trenchtwin.model import Plane, TrenchFrame

Ground = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _tilted(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 0.12 * x + 0.05 * y  # about 7 degrees


def _curved(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # a bowl along the trench and a fall across it: no plane fits it to centimetres
    return 0.25 * (y / 2.5) ** 2 + 0.15 * np.sin(1.2 * x)


def _stepped(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # one bank 0.5 m above the other, the step running down the middle of the trench
    return np.where(x < 0.0, 0.5, 0.0)


def _ground_points(
    ground: Ground, *, gap: float = 0.0, half: float = 2.5, noise: float = 0.004, seed: int = 0
) -> np.ndarray:
    """Noisy points of ``ground`` on a square, without the strip ``|x| < gap``."""
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-half, half, (int(1500 * (2 * half) ** 2), 2))
    xy = xy[np.abs(xy[:, 0]) >= gap]
    z = ground(xy[:, 0], xy[:, 1]) + rng.normal(0.0, noise, len(xy))
    return np.column_stack([xy, z])


def _trench_cloud(
    ground: Ground,
    *,
    width: float = 0.8,
    length: float = 3.0,
    depth: float = 1.0,
    half: float = 2.5,
    noise: float = 0.004,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """A box trench along ``y`` (``width`` across ``x``) cut into ``ground``; returns the points
    and the floor height (``depth`` below the ground at the centre)."""
    rng = np.random.default_rng(seed)
    floor_z = float(ground(np.zeros(1), np.zeros(1))[0]) - depth
    hw, hl = width / 2, length / 2
    g = rng.uniform(-half, half, (int(1500 * (2 * half) ** 2), 2))
    g = g[~((np.abs(g[:, 0]) < hw) & (np.abs(g[:, 1]) < hl))]
    parts = [np.column_stack([g, ground(g[:, 0], g[:, 1])])]
    f = rng.uniform([-hw, -hl], [hw, hl], (int(1500 * width * length), 2))
    parts.append(np.column_stack([f, np.full(len(f), floor_z)]))
    for side in (-1.0, 1.0):
        y = rng.uniform(-hl, hl, int(1500 * length * (depth + 0.5)))
        top = ground(np.full(len(y), side * hw), y)
        z = floor_z + rng.uniform(0.0, 1.0, len(y)) * (top - floor_z)
        parts.append(np.column_stack([np.full(len(y), side * hw), y, z]))
        x = rng.uniform(-hw, hw, int(1500 * width * (depth + 0.5)))
        top = ground(x, np.full(len(x), side * hl))
        z = floor_z + rng.uniform(0.0, 1.0, len(x)) * (top - floor_z)
        parts.append(np.column_stack([x, np.full(len(x), side * hl), z]))
    p = np.concatenate(parts)
    return p + rng.normal(0.0, noise, p.shape), floor_z


def test_a_surface_without_a_field_is_its_plane() -> None:
    s = GroundSurface(0.1, -0.2, 3.0)
    x, y = np.array([0.0, 1.0, -2.0]), np.array([0.0, 2.0, 0.5])
    assert s.is_plane
    np.testing.assert_allclose(s.z_at(x, y), 0.1 * x - 0.2 * y + 3.0)
    xyz = np.column_stack([x, y, np.array([2.0, 3.5, 1.0])])
    plane = Plane(normal=np.array([-0.1, 0.2, 1.0]), d=-3.0)
    np.testing.assert_allclose(s.depth(xyz), -plane.signed_distance(xyz), atol=1e-12)


def test_shifting_a_surface_moves_it_with_its_field() -> None:
    surface, _ = fit_ground(*_all(_ground_points(_curved)))
    assert not surface.is_plane
    offset = np.array([500_000.0, 5_400_000.0, 100.0])
    moved = surface.shifted(offset)
    x, y = np.array([-1.0, 0.3, 2.0]), np.array([0.5, -1.5, 1.0])
    np.testing.assert_allclose(
        moved.z_at(x + offset[0], y + offset[1]), surface.z_at(x, y) + offset[2], atol=1e-6
    )


def _all(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return p, np.ones(len(p), dtype=bool)


def test_tilted_ground_stays_a_plane() -> None:
    surface, sigma = fit_ground(*_all(_ground_points(_tilted)))
    assert surface.is_plane
    assert surface.a == pytest.approx(0.12, abs=1e-3)
    assert surface.b == pytest.approx(0.05, abs=1e-3)
    assert sigma == pytest.approx(0.004, rel=0.15)


def test_curved_ground_is_followed() -> None:
    p = _ground_points(_curved)
    surface, sigma = fit_ground(*_all(p))
    assert not surface.is_plane
    truth = _curved(p[:, 0], p[:, 1])
    err = np.abs(surface.z_at(p[:, 0], p[:, 1]) - truth)
    plane_err = np.abs(surface.plane_z(p[:, 0], p[:, 1]) - truth)
    assert float(np.percentile(plane_err, 95)) > 0.05  # one plane misses it
    assert float(np.percentile(err, 95)) < 0.01
    # the spread reported is the one about the plane: the relief is still told apart
    assert sigma > 0.02


def test_stepped_ground_is_followed_on_either_bank_of_a_gap() -> None:
    p = _ground_points(_stepped, gap=0.4)
    surface, _ = fit_ground(*_all(p))
    far = np.abs(p[:, 0]) > 0.8
    err = np.abs(surface.z_at(p[far, 0], p[far, 1]) - _stepped(p[far, 0], p[far, 1]))
    assert float(np.percentile(err, 95)) < 0.02
    over_gap = surface.z_at(np.zeros(5), np.linspace(-2.0, 2.0, 5))
    assert np.all((over_gap > 0.05) & (over_gap < 0.45))


@pytest.mark.parametrize("ground", [_tilted, _curved, _stepped])
def test_the_upper_envelope_bridges_the_trench(ground: Ground) -> None:
    p, floor_z = _trench_cloud(ground)
    surface, _ = envelope_ground(p)
    # over the trench the envelope keeps to the ground around it: the floor lies a trench
    # depth below, and no point of the ground is taken for deep
    y = np.linspace(-1.2, 1.2, 9)
    lid = surface.z_at(np.zeros_like(y), y)
    rims = np.minimum(ground(np.full_like(y, -0.4), y), ground(np.full_like(y, 0.4), y))
    assert np.all(lid > rims - 0.1)
    assert np.all(lid - floor_z > 0.9)
    # (the stepped ground jumps 0.5 m at x = 0 beyond the trench ends: a smooth field cannot
    # follow a vertical step within a cell, so that band is left out)
    outside = ((np.abs(p[:, 0]) > 0.6) | (np.abs(p[:, 1]) > 1.7)) & (np.abs(p[:, 0]) > 0.3)
    assert float(np.percentile(np.abs(surface.depth(p[outside])), 99)) < 0.06


def test_the_ground_does_not_depend_on_a_seed() -> None:
    p, _ = _trench_cloud(_stepped)
    first, sigma_first = envelope_ground(p)
    again, sigma_again = envelope_ground(p.copy())
    assert first.grid is not None
    assert again.grid is not None
    assert np.array_equal(first.grid, again.grid)
    assert sigma_first == sigma_again
    a = detect_trench(LegacyCloud(points=p))
    b = detect_trench(LegacyCloud(points=p.copy()))
    assert np.array_equal(a.mask, b.mask)
    assert a.ground_z == b.ground_z


@pytest.mark.parametrize("ground", [_tilted, _curved, _stepped])
def test_the_detector_measures_depth_against_the_local_ground(ground: Ground) -> None:
    p, floor_z = _trench_cloud(ground)
    trench = detect_trench(LegacyCloud(points=p))
    surface = trench.ground_surface
    assert surface is not None
    assert surface.is_plane == (ground is _tilted)
    # the ground beside both rims, along the trench
    y = np.linspace(-1.2, 1.2, 13)
    for x in (-0.6, 0.6):
        xs = np.full_like(y, x)
        assert np.max(np.abs(surface.z_at(xs, y) - ground(xs, y))) < 0.03
    assert trench.floor_z == pytest.approx(floor_z, abs=0.02)
    assert trench.width == pytest.approx(0.8, abs=0.04)


def test_the_ground_model_follows_the_surface_in_the_trench_frame() -> None:
    surface, _ = fit_ground(*_all(_ground_points(_curved)))
    axis = np.array([math.cos(0.4), math.sin(0.4)])
    frame = TrenchFrame.from_axis(np.array([0.2, -0.1, 0.05]), axis)
    gm = GroundModel.from_surface(surface, frame, 0.01)
    u, v = np.array([-1.0, 0.0, 1.5]), np.array([0.3, -0.4, 0.0])
    xyz = frame.from_frame(np.column_stack([u, v, np.zeros_like(u)]))
    np.testing.assert_allclose(gm.at(u, v), surface.z_at(xyz[:, 0], xyz[:, 1]) - 0.05, atol=1e-9)
    # the rim lies on the wall v = a + b h and on the ground
    a, b = np.array([0.4, 0.4, 0.4]), 0.2
    h = gm.rim_height(u, a, b)
    np.testing.assert_allclose(h, gm.at(u, a + b * h), atol=1e-4)
    # a planar surface gives the plane model, as before
    flat = GroundModel.from_surface(GroundSurface(0.1, 0.0, 0.0), frame, 0.01)
    assert flat.surface is None
    assert flat.at(0.0, 0.0) == pytest.approx(0.1 * 0.2 - 0.05)


def test_a_trench_lost_against_the_surface_is_found_against_the_plane() -> None:
    # a 15 cm deep trench in ground rising and falling by 30 cm: against the smooth surface
    # through the ground around it the opening comes out too shallow to be a trench; the
    # detection then falls back to the plane, as before the surface, instead of failing
    cloud, truth = shaped_trench(width=1.0, depth=0.15, ground_relief=0.3, length=4.0, seed=1)
    with pytest.raises(ValueError, match="no trench found"):
        _detect_trench(LegacyCloud(points=cloud.xyz), planar=False)
    trench = detect_trench(LegacyCloud(points=cloud.xyz))
    assert trench.ground_surface is not None
    assert trench.ground_surface.is_plane
    assert trench.depth == pytest.approx(truth["depth"], abs=0.03)
    an = analyze(cloud, AnalysisConfig())
    assert an.geometry.depth_max > 0.1


def test_a_pipe_across_a_small_pit_does_not_collapse_its_footprint() -> None:
    # a DN200 across the middle of a 0.8 m by 0.6 m pit, halfway down: at mid-height its flanks
    # look like two walls 0.2 m apart, and refining the footprint on them left a degenerate
    # one ("no trench found"); the depression's own footprint is kept instead
    rng = np.random.default_rng(0)
    p, floor_z = _trench_cloud(lambda x, y: np.zeros_like(x), width=0.8, length=0.6)
    x, t = rng.uniform(-0.4, 0.4, 6000), rng.uniform(0.0, math.pi, 6000)
    pipe = np.column_stack([x, 0.1 * np.cos(t), floor_z + 0.5 + 0.1 * np.sin(t)])
    cloud = np.concatenate([p, pipe + rng.normal(0.0, 0.004, pipe.shape)])
    trench = detect_trench(LegacyCloud(points=cloud))
    assert sorted([trench.width, trench.length]) == pytest.approx([0.6, 0.8], abs=0.1)


def test_a_plane_tilted_under_the_trench_by_the_ring_refit_is_not_kept() -> None:
    # an OpenTrench3D capture that ends beside one wall: the ground refit on the ring around the
    # trench saw that side only and came out tilted 48 degrees (a 0.78 x + 0.84 y), under the
    # floor at the trench centre, against the surface and against the plane ("no trench found:
    # the depression is too shallow"); the plane that found the depression is kept instead
    p, floor_z = _trench_cloud(lambda x, y: np.zeros_like(x))

    def tilted(points: np.ndarray, sel: np.ndarray, *, planar: bool) -> tuple[GroundSurface, float]:
        return GroundSurface(0.78, 0.84, -2.3), 0.05

    with mock.patch.object(trench_module, "fit_ground", tilted):
        trench = detect_trench(LegacyCloud(points=p))
    assert trench.floor_z == pytest.approx(floor_z, abs=0.02)
    assert trench.depth == pytest.approx(1.0, abs=0.03)
