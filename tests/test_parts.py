"""Utility parts: boxes around the network's sure utility points that no pipe explains."""

from __future__ import annotations

import numpy as np

from trenchtwin.core._parts import Box, part_boxes


def _box_surface(centre, size, yaw_deg, step=0.01):
    """Points every ``step`` on the top and the four sides of a box (a scan sees no bottom)."""
    lx, ly, lz = size
    a = np.radians(yaw_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    xs, ys, zs = (np.arange(-s / 2, s / 2 + 1e-9, step) for s in size)
    faces = [np.array([[x, y, lz / 2] for x in xs for y in ys])]
    faces += [np.array([[x, sy * ly / 2, z] for x in xs for z in zs]) for sy in (-1, 1)]
    faces += [np.array([[sx * lx / 2, y, z] for y in ys for z in zs]) for sx in (-1, 1)]
    return np.vstack(faces) @ rot.T + np.asarray(centre)


def _within(box: Box, points, margin=0.0):
    centre, axes, size, _ = box
    return np.all(np.abs((np.atleast_2d(points) - centre) @ axes.T) <= size / 2 + margin, axis=1)


def _ground(rng, n=4000):
    """Unsure points of a ground patch away from the parts."""
    return np.column_stack([rng.uniform(2, 4, n), rng.uniform(2, 4, n), np.zeros(n)])


def test_a_box_of_sure_points_becomes_one_part_of_its_size() -> None:
    part = _box_surface((0.5, 0.2, -1.0), (0.4, 0.2, 0.15), 30.0)
    xyz = np.vstack([part, _ground(np.random.default_rng(0))])
    prob = np.r_[np.ones(len(part)), np.zeros(len(xyz) - len(part))]
    boxes = part_boxes(xyz, prob, np.zeros(len(xyz), dtype=bool))
    assert len(boxes) == 1
    centre, axes, size, n = boxes[0]
    np.testing.assert_allclose(centre, (0.5, 0.2, -1.0), atol=0.02)
    np.testing.assert_allclose(size, (0.4, 0.2, 0.15), atol=0.03)
    assert abs(axes[0] @ (np.cos(np.radians(30)), np.sin(np.radians(30)), 0)) > 0.99
    assert n == len(part)
    assert _within(boxes[0], part, 0.02).all()  # a voxel's points lie within 2 cm of it


def test_points_a_pipe_explains_make_no_part() -> None:
    part = _box_surface((0.5, 0.2, -1.0), (0.4, 0.2, 0.15), 0.0)
    assert part_boxes(part, np.ones(len(part)), np.ones(len(part), dtype=bool)) == []


def test_unsure_points_make_no_part() -> None:
    part = _box_surface((0.5, 0.2, -1.0), (0.4, 0.2, 0.15), 0.0)
    assert part_boxes(part, np.full(len(part), 0.89), np.zeros(len(part), dtype=bool)) == []


def test_an_l_shaped_group_is_split_and_its_empty_corner_left_out() -> None:
    arm = (0.6, 0.06, 0.06)
    xyz = np.vstack(
        [_box_surface((0.3, 0.0, -1.0), arm, 0.0), _box_surface((0.0, 0.3, -1.0), arm, 90.0)]
    )
    boxes = part_boxes(xyz, np.ones(len(xyz)), np.zeros(len(xyz), dtype=bool))
    assert len(boxes) >= 2
    corner = (0.35, 0.35, -1.0)  # inside the L's bounding box, far from both arms
    assert not any(_within(b, corner, 0.03)[0] for b in boxes)
    assert np.any([_within(b, xyz, 0.02) for b in boxes], axis=0).all()  # every point in a box


def test_sure_points_scattered_among_unsure_ones_make_no_part() -> None:
    patch = _box_surface((0.5, 0.2, -1.0), (0.6, 0.6, 0.02), 0.0, step=0.005)
    prob = np.zeros(len(patch))
    prob[::4] = 1.0  # a quarter of the patch's points are sure
    assert part_boxes(patch, prob, np.zeros(len(patch), dtype=bool)) == []


def test_groups_under_ten_voxels_make_no_part() -> None:
    xyz = np.array(
        [[0.02 * i + e, 0.02 * j + e, -1.0] for i in range(3) for j in range(3) for e in (0, 0.005)]
    )
    assert part_boxes(xyz, np.ones(len(xyz)), np.zeros(len(xyz), dtype=bool)) == []


def test_a_box_the_network_is_not_sure_enough_of_as_a_whole_makes_no_part() -> None:
    part = _box_surface((0.5, 0.2, -1.0), (0.4, 0.2, 0.15), 0.0)
    no = np.zeros(len(part), dtype=bool)
    assert part_boxes(part, np.full(len(part), 0.92), no) == []  # every point sure, median 0.92
    assert len(part_boxes(part, np.full(len(part), 0.96), no)) == 1
