"""Tests for pipe detection: synthetic trenches with known pipes, any yaw, tilt and offset."""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from trenchtwin.models import Pipe, PointCloud, Trench
from trenchtwin.pipes import detect_pipes
from trenchtwin.synthetic import (
    LABEL_PIPE_BASE,
    default_scene,
    generate_trench,
    generate_trench_labeled,
)
from trenchtwin.trench import detect_trench

DEPTH = 1.5
LENGTH = 6.0
UTM_OFFSET = np.array([500_000.0, 5_400_000.0, 430.0])

# Radii (m) of the pipes of one scene, left to right: 1, 2 and 3 pipes, 0.03 m to 0.15 m.
SCENES = [
    (0.03,),
    (0.055,),
    (0.10,),
    (0.15,),
    (0.055, 0.08),
    (0.03, 0.15),
    (0.15, 0.10),
    (0.055, 0.055),
    (0.03, 0.055, 0.08),
    (0.15, 0.03, 0.10),
    (0.08, 0.15, 0.055),
    (0.03, 0.03, 0.03),
]
# (yaw_deg, noise_std, tilt_deg, seed)
CONDITIONS = [
    (0.0, 0.003, 0.0, 11),
    (41.0, 0.003, 3.0, 12),
    (133.0, 0.008, 0.0, 13),
    (257.0, 0.008, 3.0, 14),
]


def _pipe_specs(radii, gap=0.12, lift=0.0):
    """Pipes lying side by side (``gap`` between surfaces) on the floor, raised by ``lift``.

    Returns ``(trench width, [{"radius", "offset", "z"}, ...])``.
    """
    total = sum(2.0 * r for r in radii) + gap * (len(radii) - 1)
    width = max(1.0, total + 0.4)
    x = -total / 2.0
    specs = []
    for r in radii:
        specs.append({"radius": r, "offset": x + r, "z": -DEPTH + r + lift})
        x += 2.0 * r + gap
    return width, specs


@cache
def _scene(radii, noise, yaw, tilt, seed, lift=0.0, gap=0.12):
    """``(cloud, truth, trench)`` of a trench with ``radii`` pipes. Cached: never mutate it."""
    width, specs = _pipe_specs(radii, gap, lift)
    cloud, truth = generate_trench(
        length=LENGTH,
        width=width,
        depth=DEPTH,
        pipes=specs,
        ground_extent=1.5,
        density=1000.0,
        noise_std=noise,
        tilt_deg=tilt,
        yaw_deg=yaw,
        seed=seed,
    )
    return cloud, truth, detect_trench(cloud)


def _lateral_of(pipes: list[Pipe]) -> np.ndarray:
    """Horizontal unit vector to the left of the (first) detected pipe direction."""
    d = pipes[0].direction
    lat = np.array([-d[1], d[0], 0.0])
    return lat / np.linalg.norm(lat)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two lines (sign of the direction is a convention)."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(a @ b))))))


def _check_pipes(pipes: list[Pipe], truth_pipes: list[dict], centre, noise: float) -> None:
    """Count, radius, position, direction and extent of ``pipes`` against ``truth_pipes``."""
    assert len(pipes) == len(truth_pipes)
    lat = _lateral_of(pipes)
    lateral = [float((p.axis_point - centre) @ lat) for p in pipes]
    assert lateral == sorted(lateral)  # sorted by lateral offset
    truth_sorted = sorted(truth_pipes, key=lambda t: float((t["axis_point"] - centre) @ lat))
    r_tol = 0.005 if noise <= 0.003 else 0.010
    for pipe, truth, s in zip(pipes, truth_sorted, lateral):
        assert abs(pipe.radius - truth["radius"]) < r_tol
        assert abs(s - float((truth["axis_point"] - centre) @ lat)) < 0.015  # lateral position
        offset = pipe.axis_point - truth["axis_point"]
        offset = offset - float(offset @ truth["direction"]) * truth["direction"]
        assert np.linalg.norm(offset) < 0.02  # lateral + height of the axis
        assert _angle_deg(pipe.direction, truth["direction"]) < 2.0
        # the axis end points are those of the trench (the pipes span it)
        for end in (pipe.start, pipe.end):
            assert (
                min(np.linalg.norm(end - truth["start"]), np.linalg.norm(end - truth["end"])) < 0.1
            )


# --------------------------------------------------------------------------------------
# Accuracy over the scene grid
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw,noise,tilt,seed", CONDITIONS)
@pytest.mark.parametrize("radii", SCENES, ids=lambda r: "+".join(f"{x:g}" for x in r))
def test_pipes_match_truth(radii, yaw, noise, tilt, seed):
    cloud, truth, trench = _scene(radii, noise, yaw, tilt, seed)
    pipes = detect_pipes(cloud, trench)
    _check_pipes(pipes, truth["pipes"], truth["centre"], noise)


def test_default_scene_two_pipes_tilted():
    cloud, truth = default_scene()
    trench = detect_trench(cloud)
    pipes = detect_pipes(cloud, trench)
    _check_pipes(pipes, truth["pipes"], truth["centre"], 0.003)
    assert sorted(round(p.radius, 2) for p in pipes) == [0.06, 0.08]  # DN110 and DN160


@pytest.mark.parametrize("radii", [(0.1,), (0.055, 0.08), (0.03, 0.15)])
@pytest.mark.parametrize("noise", [0.003, 0.008])
def test_pipes_raised_off_the_floor(radii, noise):
    cloud, truth, trench = _scene(radii, noise, 77.0, 2.0, 21, lift=0.25)
    pipes = detect_pipes(cloud, trench)
    _check_pipes(pipes, truth["pipes"], truth["centre"], noise)


def test_pipes_with_small_gaps():
    cloud, truth, trench = _scene((0.055, 0.08, 0.055), 0.003, 29.0, 0.0, 22, gap=0.05)
    pipes = detect_pipes(cloud, trench)
    _check_pipes(pipes, truth["pipes"], truth["centre"], 0.003)


@pytest.mark.parametrize("noise", [0.003, 0.008])
def test_long_trench_with_three_pipes(noise):
    width, specs = _pipe_specs((0.055, 0.1, 0.04), gap=0.15)
    cloud, truth = generate_trench(
        length=14.0,
        width=width,
        depth=DEPTH,
        pipes=specs,
        density=600.0,
        noise_std=noise,
        yaw_deg=205.0,
        tilt_deg=2.0,
        seed=23,
    )
    pipes = detect_pipes(cloud, detect_trench(cloud))
    _check_pipes(pipes, truth["pipes"], truth["centre"], noise)


# --------------------------------------------------------------------------------------
# No pipes
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "yaw,noise,tilt",
    [
        (0.0, 0.003, 0.0),
        (37.0, 0.003, 3.0),
        (120.0, 0.008, 0.0),
        (250.0, 0.008, 3.0),
        (80.0, 0.01, 0.0),
    ],
)
def test_trench_without_pipes_returns_empty_list(yaw, noise, tilt):
    cloud, _ = generate_trench(
        length=LENGTH,
        width=1.0,
        depth=DEPTH,
        pipes=[],
        ground_extent=1.5,
        density=1000.0,
        noise_std=noise,
        tilt_deg=tilt,
        yaw_deg=yaw,
        seed=5,
    )
    assert detect_pipes(cloud, detect_trench(cloud)) == []


# --------------------------------------------------------------------------------------
# Pipe objects
# --------------------------------------------------------------------------------------
def test_pipe_fields_are_consistent():
    cloud, truth, trench = _scene((0.03, 0.055, 0.08), 0.003, 41.0, 3.0, 12)
    pipes = detect_pipes(cloud, trench, min_inliers=300)
    assert len(pipes) == 3
    trench_length = np.linalg.norm(trench.centre_line[-1] - trench.centre_line[0])
    for p in pipes:
        assert isinstance(p, Pipe)
        for vec in (p.axis_point, p.direction, p.start, p.end):
            assert vec.shape == (3,) and np.isfinite(vec).all()
        assert np.linalg.norm(p.direction) == pytest.approx(1.0)
        assert np.allclose(p.axis_point, 0.5 * (p.start + p.end))  # the segment midpoint
        seg = p.end - p.start
        assert seg @ p.direction > 0.0  # start -> end along the direction
        assert np.linalg.norm(seg) == pytest.approx(truth["length"], abs=0.1)
        assert np.linalg.norm(seg) == pytest.approx(trench_length, abs=0.1)
        assert 0.0 < p.radius < 0.3
        assert p.n_inliers >= 300
        assert 0.0 < p.rms_error < 0.006  # noise 0.003: the points sit on the fitted surface
        assert p.start.dtype == np.float64
    # direction orientation follows the trench centre line (start -> end)
    for p in pipes:
        assert p.direction @ (trench.centre_line[-1] - trench.centre_line[0]) > 0.0


def test_pipes_lie_inside_the_trench():
    cloud, truth, trench = _scene((0.055, 0.08), 0.008, 133.0, 0.0, 13)
    pipes = detect_pipes(cloud, trench)
    lat = truth["lateral"]
    for p in pipes:
        s = float((p.axis_point - truth["centre"]) @ lat)
        assert abs(s) + p.radius <= truth["width"] / 2 + 0.02
        assert truth["floor_z"] - 0.02 < p.axis_point[2] - p.radius  # sits on / above the floor
        assert p.axis_point[2] + p.radius < truth["ground_z"]  # and below the ground


# --------------------------------------------------------------------------------------
# Frames and geometry: slope, misalignment, far from the origin
# --------------------------------------------------------------------------------------
def _rotate_about(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * cross @ cross


@pytest.mark.parametrize("slope_deg", [2.0, -3.0])
@pytest.mark.parametrize("noise", [0.003, 0.008])
def test_sloping_trench(slope_deg, noise):
    # The whole scene is pitched about the lateral axis: floor and pipes fall along the trench.
    cloud, truth, _ = _scene((0.055, 0.08), noise, 41.0, 0.0, 31)
    c, lat = truth["centre"], truth["lateral"]
    rot = _rotate_about(lat, np.radians(slope_deg))
    pitched = PointCloud(points=(cloud.points - c) @ rot.T + c)
    truth_pipes = [
        {
            "radius": t["radius"],
            "axis_point": rot @ (t["axis_point"] - c) + c,
            "direction": rot @ t["direction"],
            "start": rot @ (t["start"] - c) + c,
            "end": rot @ (t["end"] - c) + c,
        }
        for t in truth["pipes"]
    ]
    pipes = detect_pipes(pitched, detect_trench(pitched))
    _check_pipes(pipes, truth_pipes, c, noise)
    for p, t in zip(pipes, sorted(truth_pipes, key=lambda t: t["radius"])):
        assert abs(p.direction[2]) == pytest.approx(abs(np.sin(np.radians(slope_deg))), abs=0.01)
        assert _angle_deg(p.direction, t["direction"]) < 1.0


@pytest.mark.parametrize("shear", [0.004, -0.012])
def test_pipe_slightly_misaligned_with_the_trench(shear):
    # Pipe 0 drifts sideways by `shear` metres per metre of trench: the direction is fitted.
    cloud, labels, truth = generate_trench_labeled(
        length=8.0,
        width=1.2,
        depth=DEPTH,
        pipes=[
            {"radius": 0.055, "offset": -0.3, "z": -DEPTH + 0.055},
            {"radius": 0.08, "offset": 0.25, "z": -DEPTH + 0.08},
        ],
        ground_extent=1.5,
        density=1000.0,
        noise_std=0.003,
        yaw_deg=63.0,
        seed=32,
    )
    pts = cloud.points.copy()
    on_pipe = labels == LABEL_PIPE_BASE
    pts[on_pipe] += np.outer(
        shear * ((pts[on_pipe] - truth["centre"]) @ truth["axis"]), truth["lateral"]
    )
    pipes = detect_pipes(PointCloud(points=pts), detect_trench(PointCloud(points=pts)))
    assert len(pipes) == 2
    by_radius = sorted(pipes, key=lambda p: p.radius)
    small, big = by_radius
    assert small.radius == pytest.approx(0.055, abs=0.005)
    assert big.radius == pytest.approx(0.08, abs=0.005)
    drifting = truth["axis"] + shear * truth["lateral"]
    drifting = drifting / np.linalg.norm(drifting)
    assert _angle_deg(small.direction, drifting) < 0.3
    assert _angle_deg(small.direction, truth["axis"]) == pytest.approx(
        np.degrees(np.arctan(abs(shear))), abs=0.3
    )
    assert _angle_deg(big.direction, truth["axis"]) < 0.3


@pytest.mark.parametrize("noise,yaw", [(0.003, 163.0), (0.008, 37.0)])
def test_utm_like_offset_loses_no_precision(noise, yaw):
    cloud, truth, trench = _scene((0.055, 0.08), noise, yaw, 3.0, 41)
    far = PointCloud(points=cloud.points + UTM_OFFSET)
    base = detect_pipes(cloud, trench)
    shifted = detect_pipes(far, detect_trench(far))
    assert len(shifted) == len(base) == 2
    for a, b in zip(base, shifted):
        assert b.radius == pytest.approx(a.radius, abs=1e-4)
        np.testing.assert_allclose(b.axis_point - UTM_OFFSET, a.axis_point, atol=1e-4)
        np.testing.assert_allclose(b.start - UTM_OFFSET, a.start, atol=1e-4)
        np.testing.assert_allclose(b.end - UTM_OFFSET, a.end, atol=1e-4)
        np.testing.assert_allclose(b.direction, a.direction, atol=1e-6)
    _check_pipes(
        shifted,
        [
            {
                **t,
                "axis_point": t["axis_point"] + UTM_OFFSET,
                "start": t["start"] + UTM_OFFSET,
                "end": t["end"] + UTM_OFFSET,
            }
            for t in truth["pipes"]
        ],
        truth["centre"] + UTM_OFFSET,
        noise,
    )


# --------------------------------------------------------------------------------------
# Options
# --------------------------------------------------------------------------------------
def test_max_pipes_keeps_the_best_supported():
    cloud, _, trench = _scene((0.03, 0.15, 0.08), 0.003, 41.0, 0.0, 51)
    assert len(detect_pipes(cloud, trench)) == 3
    two = detect_pipes(cloud, trench, max_pipes=2)
    assert sorted(round(p.radius, 2) for p in two) == [0.08, 0.15]  # the most points first
    one = detect_pipes(cloud, trench, max_pipes=1)
    assert [round(p.radius, 2) for p in one] == [0.15]
    assert detect_pipes(cloud, trench, max_pipes=0) == []


def test_min_inliers_filters_small_pipes():
    cloud, _, trench = _scene((0.03, 0.15), 0.003, 41.0, 0.0, 52)
    both = detect_pipes(cloud, trench)
    counts = sorted(p.n_inliers for p in both)
    assert len(counts) == 2 and counts[0] < 700 < counts[1]
    only_big = detect_pipes(cloud, trench, min_inliers=1500)
    assert [round(p.radius, 2) for p in only_big] == [0.15]
    assert detect_pipes(cloud, trench, min_inliers=10**6) == []


@pytest.mark.parametrize(
    "radius_range,expected",
    [
        ((0.1, 0.3), [0.15]),  # the 0.055 pipe is below the range
        ((0.02, 0.1), [0.055]),  # the 0.15 pipe is above it
        ((0.02, 0.3), [0.055, 0.15]),
    ],
)
def test_radius_range_limits_the_pipes(radius_range, expected):
    cloud, _, trench = _scene((0.055, 0.15), 0.003, 41.0, 0.0, 53)
    pipes = detect_pipes(cloud, trench, radius_range=radius_range)
    assert [round(p.radius, 3) for p in pipes] == pytest.approx(expected, abs=0.005)


def test_deterministic_and_input_untouched():
    cloud, _, trench = _scene((0.03, 0.15, 0.08), 0.008, 133.0, 3.0, 54)
    points, mask, centre_line = cloud.points.copy(), trench.mask.copy(), trench.centre_line.copy()
    a = detect_pipes(cloud, trench, seed=7)
    b = detect_pipes(cloud, trench, seed=7)
    assert np.array_equal(cloud.points, points)
    assert np.array_equal(trench.mask, mask) and np.array_equal(trench.centre_line, centre_line)
    assert len(a) == len(b) == 3
    for p, q in zip(a, b):
        assert (p.radius, p.n_inliers, p.rms_error) == (q.radius, q.n_inliers, q.rms_error)
        assert np.array_equal(p.start, q.start) and np.array_equal(p.end, q.end)
    # another seed still finds the same pipes (to far better than the accuracy tolerances)
    c = detect_pipes(cloud, trench, seed=99)
    assert [round(p.radius, 2) for p in c] == [round(p.radius, 2) for p in a]


def test_non_finite_points_are_ignored():
    cloud, truth, trench = _scene((0.055, 0.08), 0.003, 41.0, 3.0, 55)
    pts = cloud.points.copy()
    inside = np.flatnonzero(trench.mask)
    bad = inside[::97]
    pts[bad[::2], 0] = np.nan
    pts[bad[1::2], 2] = np.inf
    pipes = detect_pipes(PointCloud(points=pts), trench)
    _check_pipes(pipes, truth["pipes"], truth["centre"], 0.003)


# --------------------------------------------------------------------------------------
# Degenerate input
# --------------------------------------------------------------------------------------
def test_empty_mask_gives_no_pipes():
    cloud, _, trench = _scene((0.055,), 0.003, 41.0, 0.0, 56)
    empty = Trench(
        ground_z=trench.ground_z,
        floor_z=trench.floor_z,
        width=trench.width,
        length=trench.length,
        centre_line=trench.centre_line,
        mask=np.zeros(len(cloud), dtype=bool),
        depth=trench.depth,
    )
    assert detect_pipes(cloud, empty) == []


def test_only_floor_points_give_no_pipes():
    cloud, _, trench = _scene((0.055,), 0.003, 41.0, 0.0, 56)
    floor = trench.mask & (cloud.points[:, 2] < trench.floor_z + 0.02)
    flat = Trench(
        ground_z=trench.ground_z,
        floor_z=trench.floor_z,
        width=trench.width,
        length=trench.length,
        centre_line=trench.centre_line,
        mask=floor,
        depth=trench.depth,
    )
    assert floor.sum() > 1000
    assert detect_pipes(cloud, flat) == []


def test_invalid_arguments_raise_value_error():
    cloud, _, trench = _scene((0.055,), 0.003, 41.0, 0.0, 56)
    with pytest.raises(ValueError):
        detect_pipes(cloud, trench, radius_range=(0.1, 0.05))
    with pytest.raises(ValueError):
        detect_pipes(cloud, trench, radius_range=(0.0, 0.3))
    with pytest.raises(ValueError):
        detect_pipes(cloud, trench, min_inliers=1)
    short_mask = Trench(
        ground_z=0.0,
        floor_z=-1.0,
        width=1.0,
        length=5.0,
        centre_line=trench.centre_line,
        mask=trench.mask[:-1],
    )
    with pytest.raises(ValueError):
        detect_pipes(cloud, short_mask)
    no_line = Trench(
        ground_z=0.0,
        floor_z=-1.0,
        width=1.0,
        length=5.0,
        centre_line=trench.centre_line[:1],
        mask=trench.mask,
    )
    with pytest.raises(ValueError):
        detect_pipes(cloud, no_line)
    with pytest.raises(ValueError):
        detect_pipes(PointCloud(points=np.zeros((10, 2))), trench)
