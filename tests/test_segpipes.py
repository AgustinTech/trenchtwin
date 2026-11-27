"""Pipes fitted to the learned segmentation's utility points."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise

import numpy as np

from trenchtwin.core._detection.models import Pipe as DetectedPipe
from trenchtwin.core._ground import GroundSurface
from trenchtwin.core._pipeline import _carried_on, _trimmed
from trenchtwin.core._segpipes import (
    _fit_groups,
    _long_chains,
    _near,
    _track,
    _tubes,
    segmented_pipes,
)
from trenchtwin.model import TrenchFrame, Utility


def _arc(centre_y: float, radius: float, length: float, seed: int) -> np.ndarray:
    """2 cm-spaced points on the upper 200° of a pipe along +x, 5 mm noise."""
    rng = np.random.default_rng(seed)
    n = int(length / 0.02) * int(np.radians(200) * radius / 0.02)
    x = rng.uniform(0, length, n)
    a = rng.uniform(np.radians(-10), np.radians(190), n)
    pts = np.column_stack([x, centre_y + radius * np.cos(a), 0.5 + radius * np.sin(a)])
    return pts + rng.normal(0, 0.005, pts.shape)


def test_a_marked_pipe_is_fitted_with_its_radius_and_run() -> None:
    pts = _arc(0.0, 0.08, 2.0, seed=1)
    (pipe,), _ = segmented_pipes(pts, [], 0.005, 40, (0.02, 0.8))
    assert abs(pipe.radius - 0.08) < 0.006
    assert abs(abs(pipe.direction[0]) - 1.0) < 1e-3
    assert np.linalg.norm(pipe.end - pipe.start) > 1.8


def test_a_thin_pipe_with_few_marked_voxels_is_fitted() -> None:
    pts = _arc(0.0, 0.025, 0.45, seed=11)  # 88 points
    (pipe,), _ = segmented_pipes(pts, [], 0.005, 40, (0.02, 0.8))
    assert abs(pipe.radius - 0.025) < 0.006
    assert np.linalg.norm(pipe.end - pipe.start) > 0.4


def test_marked_points_of_a_found_pipe_or_a_flat_patch_give_no_pipe() -> None:
    pts = _arc(0.0, 0.08, 2.0, seed=2)
    found = DetectedPipe(
        axis_point=np.array([1.0, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([2.0, 0.0, 0.5]),
    )
    assert segmented_pipes(pts, [found], 0.005, 40, (0.02, 0.8)) == ([], [])
    rng = np.random.default_rng(3)
    flat = np.column_stack(
        [rng.uniform(0, 2, 6000), rng.uniform(0, 1, 6000), rng.normal(0, 0.005, 6000)]
    )
    assert segmented_pipes(flat, [], 0.005, 40, (0.02, 0.8)) == ([], [])


def test_two_touching_pipes_are_both_fitted() -> None:
    pts = np.vstack([_arc(0.0, 0.08, 2.0, seed=4), _arc(0.17, 0.08, 2.0, seed=5)])
    pipes, _ = segmented_pipes(pts, [], 0.005, 40, (0.02, 0.8))
    assert len(pipes) == 2
    centres = sorted(float(p.axis_point[1]) for p in pipes)
    assert abs(centres[0]) < 0.02
    assert abs(centres[1] - 0.17) < 0.02


def test_three_pipes_side_by_side_are_all_fitted() -> None:
    pts = np.vstack([_arc(0.17 * i, 0.08, 2.0, seed=10 + i) for i in range(3)])
    pipes, _ = segmented_pipes(pts, [], 0.005, 40, (0.02, 0.8))
    centres = sorted(float(p.axis_point[1]) for p in pipes)
    assert len(centres) == 3
    np.testing.assert_allclose(centres, [0.0, 0.17, 0.34], atol=0.02)
    assert all(abs(p.radius - 0.08) < 0.01 for p in pipes)


def test_a_found_pipe_whose_surface_misses_the_marked_points_is_replaced() -> None:
    pts = _arc(0.0, 0.08, 2.0, seed=6)
    thin = DetectedPipe(  # the right axis and run, but too thin
        axis_point=np.array([1.0, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.05,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([2.0, 0.0, 0.5]),
    )
    (pipe,), replaced = segmented_pipes(pts, [thin], 0.005, 40, (0.02, 0.8))
    assert replaced == [0]
    assert abs(pipe.radius - 0.08) < 0.006


def test_a_pipe_that_continues_where_a_found_one_ends_is_kept_beside_it() -> None:
    pts = _arc(0.0, 0.08, 2.0, seed=7)
    stub = DetectedPipe(  # the first 0.5 m of the run
        axis_point=np.array([0.25, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([0.5, 0.0, 0.5]),
    )
    (pipe,), replaced = segmented_pipes(pts, [stub], 0.005, 40, (0.02, 0.8))
    assert replaced == []
    assert min(pipe.start[0], pipe.end[0]) > 0.45
    assert max(pipe.start[0], pipe.end[0]) > 1.9


def test_a_found_pipe_off_the_marked_surface_is_fitted_again() -> None:
    pts = _arc(0.0, 0.08, 2.0, seed=8)
    shifted = DetectedPipe(  # the right radius and run, 4 cm to the side
        axis_point=np.array([1.0, 0.04, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.04, 0.5]),
        end=np.array([2.0, 0.04, 0.5]),
    )
    (pipe,), replaced = segmented_pipes(pts, [shifted], 0.005, 40, (0.02, 0.8))
    assert replaced == [0]
    assert abs(pipe.axis_point[1]) < 0.01
    assert abs(pipe.radius - 0.08) < 0.006


def test_a_fit_that_loses_to_a_found_pipe_leaves_the_pipe_past_it_to_be_fitted() -> None:
    pts = _arc(0.0, 0.08, 3.0, seed=9)
    found = DetectedPipe(  # the first 2.4 m of the run, on the marked points
        axis_point=np.array([1.2, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([2.4, 0.0, 0.5]),
    )
    pool, alive, support = [found], [True], [-1]
    _fit_groups(pts, pts, 40, (0.02, 0.8), np.random.default_rng(0), pool, alive, support, None)
    kept = [p for p, a in zip(pool, alive, strict=True) if a]
    assert kept[0] is found
    (pipe,) = kept[1:]
    assert min(pipe.start[0], pipe.end[0]) > 2.3
    assert max(pipe.start[0], pipe.end[0]) > 2.9


def test_a_sagging_pipe_is_followed_piece_by_piece() -> None:
    pts = _arc(0.0, 0.08, 3.0, seed=12)
    pts[:, 2] -= 0.12 * (1.0 - ((pts[:, 0] - 1.5) / 1.5) ** 2)  # 12 cm lower at the middle
    chord = DetectedPipe(  # the straight pipe between its ends
        axis_point=np.array([1.5, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([3.0, 0.0, 0.5]),
    )
    pipes, replaced = segmented_pipes(pts, [chord], 0.005, 40, (0.02, 0.8))
    on = np.zeros(len(pts), dtype=bool)
    for pipe in pipes:
        on |= _near(pipe, pts, 0.02)
    assert replaced == [0]
    assert on.mean() > 0.9


def test_the_pieces_left_on_one_cylinder_are_reported_as_one_pipe() -> None:
    pts = _arc(0.0, 0.08, 3.0, seed=12)
    pts[pts[:, 0] > 2.5, 2] -= 0.03  # only the last half metre is fitted again, 3 cm lower
    chord = DetectedPipe(
        axis_point=np.array([1.5, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([3.0, 0.0, 0.5]),
    )
    pipes, replaced = segmented_pipes(pts, [chord], 0.005, 40, (0.02, 0.8))
    assert replaced == [0]
    assert len(pipes) == 2
    straight = min(pipes, key=lambda p: abs(p.start[2] - 0.5) + abs(p.end[2] - 0.5))
    np.testing.assert_allclose(sorted([straight.start[0], straight.end[0]]), [0.0, 2.5], atol=1e-9)
    on = np.zeros(len(pts), dtype=bool)
    for pipe in pipes:
        on |= _near(pipe, pts, 0.02)
    assert on.mean() > 0.99


def test_a_pipe_runs_on_over_its_marked_surface_but_not_over_a_flat_patch() -> None:
    found = DetectedPipe(  # the first 2 m of the run
        axis_point=np.array([1.0, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.08,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([2.0, 0.0, 0.5]),
    )
    pts = _arc(0.0, 0.08, 2.2, seed=13)
    (pipe,), replaced = segmented_pipes(pts, [found], 0.005, 40, (0.02, 0.8))
    assert replaced == [0]
    assert max(pipe.start[0], pipe.end[0]) > 2.15
    rng = np.random.default_rng(14)
    flat = np.column_stack(  # touching the pipe's top past its end
        [rng.uniform(2.0, 2.4, 2000), rng.uniform(-0.2, 0.2, 2000), rng.normal(0.58, 0.003, 2000)]
    )
    pts = np.vstack([_arc(0.0, 0.08, 2.0, seed=13), flat])
    assert segmented_pipes(pts, [found], 0.005, 40, (0.02, 0.8)) == ([], [])


def test_a_pipe_inside_a_found_fat_cylinder_is_fitted_from_the_points_left() -> None:
    pts = _arc(0.0, 0.05, 2.0, seed=15)
    fat = DetectedPipe(  # around the marked pipe, its surface far from every marked point
        axis_point=np.array([1.0, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=0.2,
        start=np.array([0.0, 0.0, 0.5]),
        end=np.array([2.0, 0.0, 0.5]),
    )
    (pipe,), replaced = segmented_pipes(pts, [fat], 0.005, 40, (0.02, 0.8))
    assert replaced == [0]
    assert abs(pipe.radius - 0.05) < 0.006


def _covered(pts: np.ndarray, pipes: list[DetectedPipe], tol: float = 0.03) -> float:
    """Share of ``pts`` within ``tol`` of the surface of one of ``pipes``, along its run."""
    hit = np.zeros(len(pts), dtype=bool)
    for pipe in pipes:
        hit |= _near(pipe, pts, tol)
    return float(hit.mean())


def _voxels(pts: np.ndarray) -> np.ndarray:
    """Centroids of ``pts`` in 2 cm voxels, as the fitter receives them."""
    keys = np.floor(pts / 0.02).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse)
    return np.column_stack([np.bincount(inverse, pts[:, j]) / counts for j in range(3)])


def _along_x(radius: float, start: float, end: float) -> DetectedPipe:
    return DetectedPipe(
        axis_point=np.array([(start + end) / 2, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=radius,
        start=np.array([start, 0.0, 0.5]),
        end=np.array([end, 0.0, 0.5]),
    )


def test_a_pipe_that_wanders_sideways_is_followed() -> None:
    pts = _arc(0.0, 0.08, 2.0, seed=21)
    pts[:, 1] += 0.04 * np.sin(2 * np.pi * pts[:, 0] / 0.6)
    pts = _voxels(pts)
    pipes, _ = segmented_pipes(pts, [], 0.005, 40, (0.02, 0.8))
    assert _covered(pts, pipes) > 0.95
    assert all(abs(pipe.radius - 0.08) < 0.012 for pipe in pipes)


def test_a_pipe_is_carried_on_over_the_marked_surface_past_its_end() -> None:
    ahead = _arc(0.0, 0.05, 0.6, seed=22)
    ahead[:, 0] += 1.0
    ahead[:, 1] += 0.015
    ahead = _voxels(ahead)
    pool, alive = [_along_x(0.05, 0.0, 1.0)], [True]
    _track(ahead, pool, alive)
    assert len(pool) > 1
    assert _covered(ahead, pool) > 0.9


def test_a_pipe_is_carried_on_up_to_the_next_pipe_and_not_into_it() -> None:
    ahead = _voxels(_arc(0.0, 0.05, 1.0, seed=27) + np.array([1.0, 0.0, 0.0]))
    pool, alive = [_along_x(0.05, 0.0, 1.0), _along_x(0.05, 1.3, 2.0)], [True, True]
    _track(ahead, pool, alive)
    assert len(pool) > 2
    assert max(float(np.max([p.start[0], p.end[0]])) for p in pool[2:]) <= 1.36
    gap = ahead[(ahead[:, 0] >= 1.0) & (ahead[:, 0] < 1.25)]
    assert _covered(gap, pool) > 0.9


def test_a_thin_curved_cable_is_traced_piece_by_piece() -> None:
    rng = np.random.default_rng(24)
    turn = rng.uniform(0.0, np.pi / 2, 900)
    around = rng.uniform(np.radians(-10), np.radians(190), 900)
    bend = 0.25 + 0.03 * np.cos(around)
    pts = np.column_stack([bend * np.cos(turn), bend * np.sin(turn), 0.03 * np.sin(around)])
    pts = _voxels(pts + rng.normal(0, 0.003, pts.shape))
    pipes, _ = segmented_pipes(pts, [], 0.005, 40, (0.02, 0.8))
    assert _covered(pts, pipes) > 0.95
    assert all(pipe.radius < 0.06 for pipe in pipes)


def test_a_compact_blob_is_no_pipe() -> None:
    blob = _voxels(np.random.default_rng(25).normal(0, 0.04, (800, 3)))
    assert segmented_pipes(blob, [], 0.005, 40, (0.02, 0.8)) == ([], [])


def test_no_tube_is_laid_on_a_pipe_already_there() -> None:
    rng = np.random.default_rng(26)
    n = 1500
    angle = rng.uniform(0, 2 * np.pi, n)
    strip = np.column_stack(
        [rng.uniform(0.2, 1.8, n), 0.03 * np.cos(angle), 0.5 + 0.20 + 0.03 * np.sin(angle)]
    )
    pool, alive = [_along_x(0.15, 0.0, 2.0)], [True]
    _tubes(_voxels(strip), pool, alive, (0.02, 0.8))
    assert len(pool) == 1


def _trim_along_x(prob_at: Callable[[np.ndarray], np.ndarray]) -> tuple[Utility, list[Utility]]:
    """A 2 m pipe along +x at height 0.5, 1 m under the ground, and what is left of it when the
    network gives its surface points ``prob_at(x)``."""
    radius = 0.08
    x, a = np.meshgrid(np.arange(0.005, 2.0, 0.01), np.arange(0, 2 * np.pi, 0.01 / radius))
    xyz = np.column_stack([x.ravel(), radius * np.cos(a.ravel()), 0.5 + radius * np.sin(a.ravel())])
    pipe = Utility(
        id="U1",
        kind="pipe",
        axis_point=np.array([1.0, 0.0, 0.5]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=radius,
        cover=0.42,
        station=1.0,
        crossing_angle_deg=0.0,
        visible_length=2.0,
        inliers=1000,
        rmse=0.002,
        confidence=0.9,
    )
    frame = TrenchFrame(
        origin=np.array([1.0, 0.0, 1.5]),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
        w=np.array([0.0, 0.0, 1.0]),
    )
    return pipe, _trimmed([pipe], xyz, prob_at(xyz[:, 0]), frame, 2.0, GroundSurface(0, 0, 1.5))


def test_a_stretch_of_a_pipe_the_network_does_not_back_is_cut_off() -> None:
    _, (left,) = _trim_along_x(lambda x: np.where(x < 1.4, 0.9, 0.1))
    assert abs(left.visible_length - 1.4) < 0.06
    assert abs(left.station - 0.7) < 0.04
    assert abs(float(left.axis_point[0]) - 0.7) < 0.04
    assert abs(left.cover - 0.92) < 1e-6
    assert abs(left.inliers - 700) < 40


def test_a_pipe_the_network_backs_stays_as_it_was() -> None:
    pipe, (left,) = _trim_along_x(lambda x: np.full_like(x, 0.9))
    assert left is pipe


def test_one_weak_piece_does_not_split_a_pipe() -> None:
    pipe, (left,) = _trim_along_x(lambda x: np.where((x >= 1.0) & (x < 1.05), 0.1, 0.9))
    assert left is pipe


def test_a_weak_stretch_in_the_middle_splits_a_pipe() -> None:
    _, pieces = _trim_along_x(lambda x: np.where((x >= 0.9) & (x < 1.1), 0.1, 0.9))
    assert len(pieces) == 2
    assert all(abs(p.visible_length - 0.9) < 0.06 for p in pieces)


def test_a_pipe_the_network_does_not_back_at_all_is_dropped() -> None:
    _, left = _trim_along_x(lambda x: np.full_like(x, 0.1))
    assert left == []


def _carry_along_x(
    runs: list[tuple[float, float]], prob_at: Callable[[np.ndarray], np.ndarray]
) -> tuple[list[Utility], list[Utility]]:
    """Pipes over ``runs`` (x from, x to) of one 2 m cylinder along +x, and what they become when
    the network gives the whole cylinder's surface points ``prob_at(x)``."""
    radius = 0.08
    x, a = np.meshgrid(np.arange(0.005, 2.0, 0.01), np.arange(0, 2 * np.pi, 0.01 / radius))
    xyz = np.column_stack([x.ravel(), radius * np.cos(a.ravel()), 0.5 + radius * np.sin(a.ravel())])
    pipes = [
        Utility(
            id=f"U{i}",
            kind="pipe",
            axis_point=np.array([(lo + hi) / 2, 0.0, 0.5]),
            direction=np.array([1.0, 0.0, 0.0]),
            radius=radius,
            cover=0.92,
            station=(lo + hi) / 2,
            crossing_angle_deg=0.0,
            visible_length=hi - lo,
            inliers=1000,
            rmse=0.002,
            confidence=0.9,
        )
        for i, (lo, hi) in enumerate(runs, start=1)
    ]
    frame = TrenchFrame(
        origin=np.array([1.0, 0.0, 1.5]),
        u=np.array([1.0, 0.0, 0.0]),
        v=np.array([0.0, 1.0, 0.0]),
        w=np.array([0.0, 0.0, 1.0]),
    )
    ground = GroundSurface(0, 0, 1.5)
    return pipes, _carried_on(pipes, xyz, prob_at(xyz[:, 0]), frame, 2.0, ground)


def _run_of(u: Utility) -> tuple[float, float]:
    x = float(u.axis_point[0])
    return x - u.visible_length / 2, x + u.visible_length / 2


def test_a_pipe_is_carried_on_while_the_network_backs_its_surface() -> None:
    _, (pipe,) = _carry_along_x([(0.5, 1.5)], lambda x: np.where(x < 1.7, 0.9, 0.1))
    lo, hi = _run_of(pipe)
    assert abs(lo - 0.2) < 0.03  # the 0.3 m limit
    assert abs(hi - 1.7) < 0.03  # where the network stops


def test_a_pipe_the_network_does_not_back_past_its_ends_stays_as_it_was() -> None:
    (before,), (after,) = _carry_along_x(
        [(0.5, 1.5)], lambda x: np.where((x >= 0.5) & (x <= 1.5), 0.9, 0.1)
    )
    assert after is before


def test_a_pipe_is_not_carried_over_another_pipe() -> None:
    _, (a, b) = _carry_along_x([(0.5, 1.0), (1.2, 1.7)], lambda x: np.full_like(x, 0.9))
    assert _run_of(a)[1] <= _run_of(b)[0] + 0.03


def _chain(corners: list[tuple[float, float]]) -> list[DetectedPipe]:
    """Thin tubes from each of ``corners`` (x, y) to the next, at height 0.5."""
    at = [np.array([x, y, 0.5]) for x, y in corners]
    return [
        DetectedPipe(
            axis_point=(a + b) / 2,
            direction=(b - a) / np.linalg.norm(b - a),
            radius=0.025,
            start=a,
            end=b,
        )
        for a, b in pairwise(at)
    ]


def test_tubes_zigzagging_over_a_patch_are_no_chain_but_a_bending_run_is() -> None:
    zigzag = _chain([(0.05 * i, 0.16 * (i % 2)) for i in range(7)])
    assert _long_chains(zigzag) == []
    bending = _chain([(0.0, 0.0), (0.15, 0.02), (0.29, 0.07), (0.41, 0.16)])
    assert len(_long_chains(bending)) == 3
