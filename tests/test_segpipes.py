"""Pipes fitted to the learned segmentation's utility points."""

from __future__ import annotations

import numpy as np

from trenchtwin.core._detection.models import Pipe as DetectedPipe
from trenchtwin.core._segpipes import _fit_groups, _near, segmented_pipes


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
