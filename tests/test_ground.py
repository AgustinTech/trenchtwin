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
from trenchtwin.core._detection import trench as trench_module
from trenchtwin.core._detection.models import PointCloud as DetectionCloud
from trenchtwin.core._detection.models import Trench
from trenchtwin.core._detection.trench import _detect_trench, detect_trench
from trenchtwin.core._geometry import GroundModel
from trenchtwin.core._ground import GroundSurface, envelope_ground, fit_ground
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
    a = detect_trench(DetectionCloud(points=p))
    b = detect_trench(DetectionCloud(points=p.copy()))
    assert np.array_equal(a.mask, b.mask)
    assert a.ground_z == b.ground_z


@pytest.mark.parametrize("ground", [_tilted, _curved, _stepped])
def test_the_detector_measures_depth_against_the_local_ground(ground: Ground) -> None:
    p, floor_z = _trench_cloud(ground)
    trench = detect_trench(DetectionCloud(points=p))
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
        _detect_trench(DetectionCloud(points=cloud.xyz), planar=False)
    trench = detect_trench(DetectionCloud(points=cloud.xyz))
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
    trench = detect_trench(DetectionCloud(points=cloud))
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
        trench = detect_trench(DetectionCloud(points=p))
    assert trench.floor_z == pytest.approx(floor_z, abs=0.02)
    assert trench.depth == pytest.approx(1.0, abs=0.03)


def _box(
    rng: np.random.Generator, lo: tuple[float, float], hi: tuple[float, float], z: float
) -> np.ndarray:
    """Points on the horizontal rectangle ``lo``-``hi`` (x, y) at height ``z``."""
    xy = rng.uniform(lo, hi, (int(1500 * (hi[0] - lo[0]) * (hi[1] - lo[1])), 2))
    return np.column_stack([xy, np.full(len(xy), z)])


def _wall(
    rng: np.random.Generator,
    axis: int,
    at: float,
    span: tuple[float, float],
    z: tuple[float, float],
) -> np.ndarray:
    """Points on the vertical face where coordinate ``axis`` (0 = x, 1 = y) is ``at``, over
    ``span`` of the other coordinate and heights ``z``."""
    n = int(1500 * (span[1] - span[0]) * (z[1] - z[0]))
    face = np.column_stack([np.full(n, at), rng.uniform(*span, n), rng.uniform(*z, n)])
    return face[:, [0, 1, 2] if axis == 0 else [1, 0, 2]]


def _benched(
    *,
    width: float,
    length: float,
    depth: float,
    bench: tuple[float, float],
    left: float,
    right: float,
    ends: float,
    ends_over_bench: bool = True,
) -> np.ndarray:
    """A trench along y (``width`` across x, floor ``depth`` below the ground at z = 0) with a
    bench ``(width, height)`` along its left wall, framed closely: ``left`` m of ground beyond the
    bench, ``right`` m beyond the right rim and ``ends`` m beyond each end (over the bench too
    unless ``ends_over_bench`` is false)."""
    rng = np.random.default_rng(0)
    hw, hl = width / 2, length / 2
    xb, zb = -hw - bench[0], bench[1]  # the bench's outer edge, where the ground starts
    x_end = xb if ends_over_bench else -hw
    parts = [
        _box(rng, (-hw, -hl), (hw, hl), -depth),
        _box(rng, (xb, -hl), (-hw, hl), zb),
        _box(rng, (xb - left, -hl - ends), (xb, hl + ends), 0.0),
        _box(rng, (hw, -hl - ends), (hw + right, hl + ends), 0.0),
        _box(rng, (x_end, -hl - ends), (hw, -hl), 0.0),
        _box(rng, (x_end, hl), (hw, hl + ends), 0.0),
        _wall(rng, 0, hw, (-hl, hl), (-depth, 0.0)),
        _wall(rng, 0, -hw, (-hl, hl), (-depth, zb)),
        _wall(rng, 0, xb, (-hl, hl), (zb, 0.0)),
        _wall(rng, 1, -hl, (xb, hw), (-depth, 0.0)),
        _wall(rng, 1, hl, (xb, hw), (-depth, 0.0)),
    ]
    p = np.concatenate(parts)
    return p + rng.normal(0.0, 0.004, p.shape)


def _level(trench: Trench, xs: tuple[float, ...], ys: np.ndarray) -> float:
    """Largest height of the detected ground off z = 0 at ``xs`` x ``ys``."""
    assert trench.ground_surface is not None
    return max(
        float(np.max(np.abs(trench.ground_surface.z_at(np.full_like(ys, x), ys)))) for x in xs
    )


@pytest.mark.parametrize("pipes", [False, True])
def test_a_bench_and_a_narrow_rim_leave_the_ground_level(pipes: bool) -> None:
    # a heating trench 0.85 m deep, two DN300 side by side filling its floor, a bench along the
    # left wall, the ground scanned 1.3 m beyond it on the left and 0.2 m on the right
    p = _benched(
        width=1.2, length=6.0, depth=0.85, bench=(0.25, -0.5), left=1.3, right=0.2, ends=0.3
    )
    if pipes:
        rng = np.random.default_rng(2)
        n = int(1500 * 6.0 * math.pi * 0.15)  # the upper half of each pipe
        a, y = rng.uniform(0.0, math.pi, (2, n)), rng.uniform(-3.0, 3.0, (2, n))
        pipe = np.concatenate(
            [
                np.column_stack([x + 0.15 * np.cos(t), s, -0.7 + 0.15 * np.sin(t)])
                for x, t, s in zip((-0.25, 0.25), a, y, strict=True)
            ]
        )
        p = np.concatenate([p, pipe])
    trench = detect_trench(DetectionCloud(points=p))
    assert _level(trench, (-2.0, 0.0, 0.65), np.linspace(-2.5, 2.5, 11)) < 0.05
    assert trench.depth == pytest.approx(0.85, abs=0.05)


def test_a_scan_mostly_of_the_trench_floor_keeps_the_ground_at_its_rims() -> None:
    # a 3 m wide trench seen almost whole, 0.3 m of ground around it, its floor stepping from
    # 0.6 m to 1.1 m deep: the floor's cells outnumber the rim's and tilted the ground into it
    rng = np.random.default_rng(1)
    hw, hl, e = 1.5, 4.0, 0.3
    parts = [
        _box(rng, (-hw, -hl), (hw, 0.0), -0.6),
        _box(rng, (-hw, 0.0), (hw, hl), -1.1),
        _box(rng, (-hw - e, -hl - e), (-hw, hl + e), 0.0),
        _box(rng, (hw, -hl - e), (hw + e, hl + e), 0.0),
        _box(rng, (-hw, -hl - e), (hw, -hl), 0.0),
        _box(rng, (-hw, hl), (hw, hl + e), 0.0),
        _wall(rng, 1, 0.0, (-hw, hw), (-1.1, -0.6)),
        _wall(rng, 1, -hl, (-hw, hw), (-0.6, 0.0)),
        _wall(rng, 1, hl, (-hw, hw), (-1.1, 0.0)),
    ]
    for x in (-hw, hw):
        parts += [
            _wall(rng, 0, x, (-hl, 0.0), (-0.6, 0.0)),
            _wall(rng, 0, x, (0.0, hl), (-1.1, 0.0)),
        ]
    p = np.concatenate(parts)
    trench = detect_trench(DetectionCloud(points=p + rng.normal(0.0, 0.004, p.shape)))
    assert _level(trench, (-1.6, 0.0, 1.6), np.linspace(-3.5, 3.5, 15)) < 0.05


def test_a_bench_scanned_to_the_edge_of_a_small_pit_is_not_the_ground() -> None:
    # Water Area 1 Site 45: a 0.9 m by 2 m pit 1.75 m deep, a bench 1.1 m down along one side
    # seen to the edge of the scan, the ground 0.35 m beyond the other side and 0.4 m beyond the
    # ends: the bench tilted the ground down to it, and the pit came out 1.42 m deep
    p = _benched(
        width=0.9,
        length=2.0,
        depth=1.75,
        bench=(0.3, -1.1),
        left=0.0,
        right=0.35,
        ends=0.4,
        ends_over_bench=False,
    )
    trench = detect_trench(DetectionCloud(points=p))
    assert _level(trench, (-0.45, 0.0, 0.45), np.linspace(-0.9, 0.9, 7)) < 0.05
    assert trench.depth == pytest.approx(1.75, abs=0.05)


def test_a_wall_seen_along_a_short_stretch_does_not_turn_the_trench() -> None:
    # a trench along y whose left wall the scan missed but for a ladder leaning on it, 0.4 m
    # wide and at 30 degrees to the wall in plan: the ladder's line turned the trench 16 degrees
    rng = np.random.default_rng(3)
    hw, hl, depth = 0.6, 3.0, 1.0
    parts = [
        _box(rng, (-hw, -hl), (hw, hl), -depth),
        _box(rng, (-hw - 1.0, -hl - 1.0), (-hw, hl + 1.0), 0.0),
        _box(rng, (hw, -hl - 1.0), (hw + 1.0, hl + 1.0), 0.0),
        _box(rng, (-hw, -hl - 1.0), (hw, -hl), 0.0),
        _box(rng, (-hw, hl), (hw, hl + 1.0), 0.0),
        _wall(rng, 0, hw, (-hl, hl), (-depth, 0.0)),
        _wall(rng, 1, -hl, (-hw, hw), (-depth, 0.0)),
        _wall(rng, 1, hl, (-hw, hw), (-depth, 0.0)),
    ]
    s, a = rng.uniform(0.0, 0.4, 3000), math.radians(30.0)
    ladder = np.column_stack([-hw + 0.05 + s * math.sin(a), 1.0 + s * math.cos(a)])
    parts.append(np.column_stack([ladder, rng.uniform(-0.9, -0.1, 3000)]))
    p = np.concatenate(parts)
    trench = detect_trench(DetectionCloud(points=p + rng.normal(0.0, 0.004, p.shape)))
    line = np.asarray(trench.centre_line)
    run = line[-1, :2] - line[0, :2]
    assert abs(run[0]) / np.linalg.norm(run) < math.sin(math.radians(1.0))
    assert trench.width == pytest.approx(1.2, abs=0.1)
    assert trench.depth == pytest.approx(1.0, abs=0.03)


def test_a_ring_on_one_side_of_the_trench_does_not_tilt_the_ground_across_it() -> None:
    # Heating Area 1 Site 6 part 6: a trench 1.6 m wide and 1.1 m deep scanned with 0.45 m of
    # ground beyond one wall, its edge rounding off 0.2 m into the trench, and 0.1 m beyond the
    # other: the ring refit saw that one bank only, carried the slope of its edge across the
    # opening and set the ground 0.42 m under the far rim (0.86 m deep)
    rng = np.random.default_rng(4)
    hw, hl, depth, strip, edge, drop = 0.8, 4.0, 1.1, 0.45, 0.25, 0.2
    xy = rng.uniform((-hw - strip, -hl), (-hw, hl), (int(1500 * strip * 2 * hl), 2))
    z = -drop * np.clip((xy[:, 0] + hw + edge) / edge, 0.0, 1.0)
    parts = [
        _box(rng, (-hw, -hl), (hw, hl), -depth),
        np.column_stack([xy, z]),
        _box(rng, (hw, -hl), (hw + 0.1, hl), 0.0),
        _wall(rng, 0, -hw, (-hl, hl), (-depth, -drop)),
        _wall(rng, 0, hw, (-hl, hl), (-depth, 0.0)),
    ]
    p = np.concatenate(parts)
    trench = detect_trench(DetectionCloud(points=p + rng.normal(0.0, 0.004, p.shape)))
    assert _level(trench, (-0.9, 0.0, 0.9), np.linspace(-3.5, 3.5, 15)) < 0.05
    assert trench.depth == pytest.approx(depth, abs=0.05)
