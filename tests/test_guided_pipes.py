"""Checks for the experimental learned-hint cylinder search."""

import numpy as np
import pytest

from trenchtwin.core import analyze
from trenchtwin.core._guided import recover_guided_pipe
from trenchtwin.model import PointCloud
from trenchtwin.synthetic import LABEL_PIPE_BASE, generate_trench, generate_trench_labeled


@pytest.mark.parametrize("has_pipe", [True, False])
def test_guided_fit_needs_a_cylindrical_surface_even_with_positive_hints(has_pipe):
    cloud, reference, _ = generate_trench_labeled(
        length=3.0,
        depth=1.2,
        density=2400,
        yaw_deg=30,
        noise_std=0.002,
        seed=2,
        pipes=None if has_pipe else [],
    )
    # A deliberately broad proposal from the lowest part of the cloud, with no class input.
    height = cloud.xyz[:, 2]
    recovered = recover_guided_pipe(cloud.xyz, height < np.quantile(height, 0.05) + 0.25)

    if has_pipe:
        assert recovered is not None
        pipe, indices = recovered
        assert pipe.radius == pytest.approx(0.055, abs=0.005)
        assert len(indices) > 300
        assert np.mean(reference[indices] == LABEL_PIPE_BASE) > 0.95
    else:
        assert recovered is None


def test_guided_fit_recovers_a_pipe_across_the_trench_axis():
    trench, truth = generate_trench(length=4, width=2, depth=1.2, pipes=[], density=1800, seed=3)
    rng = np.random.default_rng(17)
    angle = np.deg2rad(60)
    station = rng.uniform(-0.95, 0.95, 2500)
    arc = rng.uniform(0, np.pi, len(station))
    radius = 0.08
    pipe_points = truth["centre"] + np.outer(station, [np.cos(angle), np.sin(angle), 0])
    pipe_points += np.outer(radius * np.cos(arc), [-np.sin(angle), np.cos(angle), 0])
    pipe_points[:, 2] += radius * (1 + np.sin(arc)) - truth["depth"]
    pipe_points += rng.normal(0, 0.0015, pipe_points.shape)
    cloud = PointCloud(xyz=np.vstack([trench.xyz, pipe_points]))

    # the standard analysis fits this crossing itself; the guided fit must recover it too
    (utility,) = analyze(cloud).utilities
    assert utility.radius == pytest.approx(radius, abs=0.003)
    assert utility.crossing_angle_deg == pytest.approx(60.0, abs=1.0)
    height = cloud.xyz[:, 2]
    recovered = recover_guided_pipe(cloud.xyz, height < np.quantile(height, 0.07) + 0.24)

    assert recovered is not None
    pipe, indices = recovered
    assert pipe.radius == pytest.approx(radius, abs=0.006)
    from_pipe = indices >= len(trench)
    assert from_pipe.mean() > 0.90
    assert np.count_nonzero(from_pipe) > 0.75 * len(pipe_points)


@pytest.mark.parametrize("elevation", [62, 90])
def test_guided_fit_recovers_steep_and_vertical_pipes(elevation):
    trench, truth = generate_trench(length=4, width=2, depth=1.8, pipes=[], density=1800, seed=3)
    rng = np.random.default_rng(17)
    yaw, pitch = np.deg2rad([37, elevation])
    axis = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
    lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    facing = np.cross(axis, lateral)
    station = rng.uniform(-0.72, 0.72, 2400)
    arc = rng.uniform(0, np.pi, len(station))
    radius = 0.08
    pipe_points = truth["centre"] - [0, 0, 1.0] + np.outer(station, axis)
    pipe_points += np.outer(radius * np.cos(arc), lateral)
    pipe_points += np.outer(radius * np.sin(arc), facing)
    pipe_points += rng.normal(0, 0.0015, pipe_points.shape)
    xyz = np.vstack([trench.xyz, pipe_points])
    x, _, z = xyz.T
    hints = (np.abs(x - np.median(x)) < 0.8) & (z < np.median(z) - 0.18)

    recovered = recover_guided_pipe(xyz, hints)

    assert recovered is not None
    pipe, indices = recovered
    assert pipe.radius == pytest.approx(radius, abs=0.006)
    recovered_elevation = np.rad2deg(np.arcsin(abs(pipe.direction[2])))
    assert recovered_elevation == pytest.approx(elevation, abs=3)
    from_pipe = indices >= len(trench)
    assert from_pipe.mean() > 0.95
    assert np.count_nonzero(from_pipe) > 0.75 * len(pipe_points)
