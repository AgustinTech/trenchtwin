"""Deterministic stress scenes outside the straight-trench benchmark grid.

These scenes deliberately alter the generated *observations*. Labels and the generator's truth
are used only to construct a perturbation and to score the result; neither reaches ``process``.
They are diagnostic synthetic cases, not substitutes for scans from a real sensor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trenchtwin.models import PointCloud
from trenchtwin.synthetic import (
    generate_trench_labeled,
    to_trench_frame,
)

LENGTH_M = 6.0
WIDTH_M = 1.2
DEPTH_M = 1.4
PIPE_RADIUS_M = 0.055
CURVE_AMPLITUDE_M = 0.8
ANGLE_DEG = 8.0
CASE_NAMES = ("baseline", "curved", "partial_occlusion", "clutter_noise", "angled_pipe")


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoid rule that runs on NumPy 1.x too (the NumPy 2 builtin is missing there)."""
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


@dataclass(frozen=True)
class StressScene:
    """A cloud and references used solely after inference to score a stress case."""

    cloud: PointCloud
    length_m: float
    width_m: float
    depth_m: float
    pipe_midpoint: np.ndarray | None
    pipe_direction: np.ndarray | None
    pipe_radius_m: float | None
    reference_centre: np.ndarray
    reference_axis: np.ndarray
    reference_lateral: np.ndarray


def _base(seed: int, *, with_pipe: bool, noise: float = 0.004, outliers: float = 0.002):
    pipes = (
        [{"radius": PIPE_RADIUS_M, "offset": 0.0, "z": -DEPTH_M + PIPE_RADIUS_M}]
        if with_pipe
        else []
    )
    return generate_trench_labeled(
        length=LENGTH_M,
        width=WIDTH_M,
        depth=DEPTH_M,
        pipes=pipes,
        density=900.0,
        noise_std=noise,
        outlier_fraction=outliers,
        yaw_deg=31.0,
        seed=seed,
    )


def _make_scene(cloud: PointCloud, truth: dict, *, length_m: float = LENGTH_M) -> StressScene:
    pipe = truth["pipes"][0] if truth["pipes"] else None
    return StressScene(
        cloud=cloud,
        length_m=length_m,
        width_m=WIDTH_M,
        depth_m=DEPTH_M,
        pipe_midpoint=np.asarray(pipe["axis_point"], dtype=float) if pipe else None,
        pipe_direction=np.asarray(pipe["direction"], dtype=float) if pipe else None,
        pipe_radius_m=float(pipe["radius"]) if pipe else None,
        reference_centre=np.asarray(truth["centre"], dtype=float),
        reference_axis=np.asarray(truth["axis"], dtype=float),
        reference_lateral=np.asarray(truth["lateral"], dtype=float),
    )


def make_scene(case: str, seed: int) -> StressScene:
    """Build one named scene; the pipeline receives only its ``cloud`` member.

    ``curved`` warps every surface onto a sinusoidal centre line using the local curve normal.
    ``partial_occlusion`` erases a 2 m by half-trench patch from all surfaces, including the pipe.
    ``clutter_noise`` combines 30 mm surface noise, 5% uniform outliers and a raised irregular
    rubble patch in the trench. ``angled_pipe`` creates a cylinder 8 degrees off the trench axis
    with its own floor visibility gap, instead of merely rotating an existing pipe's points.
    """
    if case not in CASE_NAMES:
        raise ValueError(f"unknown robustness case: {case}")
    if case == "baseline":
        cloud, _, truth = _base(seed, with_pipe=True)
        return _make_scene(cloud, truth)

    if case == "curved":
        cloud, _, truth = _base(seed, with_pipe=False)
        local = to_trench_frame(cloud.points, truth)
        u, v = local[:, 0], local[:, 1]
        bend = CURVE_AMPLITUDE_M * np.cos(math.pi * u / LENGTH_M)
        slope = -CURVE_AMPLITUDE_M * math.pi / LENGTH_M * np.sin(math.pi * u / LENGTH_M)
        norm = np.sqrt(1.0 + slope * slope)
        new_u = u - v * slope / norm
        new_v = bend + v / norm
        shifted = (
            truth["centre"]
            + new_u[:, None] * truth["axis"]
            + new_v[:, None] * truth["lateral"]
        )
        shifted[:, 2] = cloud.points[:, 2]
        sample_u = np.linspace(-LENGTH_M / 2, LENGTH_M / 2, 10001)
        true_slope = -CURVE_AMPLITUDE_M * math.pi / LENGTH_M * np.sin(
            math.pi * sample_u / LENGTH_M
        )
        arc_length = _trapezoid(np.sqrt(1.0 + true_slope**2), sample_u)
        return _make_scene(PointCloud(shifted), truth, length_m=arc_length)

    if case == "partial_occlusion":
        cloud, _, truth = _base(seed, with_pipe=True)
        local = to_trench_frame(cloud.points, truth)
        keep = ~((np.abs(local[:, 0]) < 1.0) & (local[:, 1] > 0.0))
        return _make_scene(PointCloud(cloud.points[keep]), truth)

    if case == "clutter_noise":
        cloud, _, truth = _base(seed, with_pipe=True, noise=0.03, outliers=0.05)
        rng = np.random.default_rng([seed, 9182])
        n = 2500
        u = rng.uniform(-1.3, 1.3, n)
        v = rng.uniform(0.12, 0.48, n)
        height = 0.18 + 0.15 * np.exp(-((u / 0.75) ** 2 + ((v - 0.3) / 0.14) ** 2))
        height += rng.normal(0.0, 0.025, n)
        debris = (
            truth["centre"]
            + u[:, None] * truth["axis"]
            + v[:, None] * truth["lateral"]
        )
        debris[:, 2] = truth["floor_z"] + height
        return _make_scene(PointCloud(np.vstack([cloud.points, debris])), truth)

    cloud, _, truth = _base(seed, with_pipe=False)
    rng = np.random.default_rng([seed, 731])
    angle = math.radians(ANGLE_DEG)
    direction = math.cos(angle) * truth["axis"] + math.sin(angle) * truth["lateral"]
    lateral = -math.sin(angle) * truth["axis"] + math.cos(angle) * truth["lateral"]
    local = to_trench_frame(cloud.points, truth)
    floor_visible = ~(
        (np.abs(local[:, 2] + DEPTH_M) < 0.03)
        & (np.abs(local[:, 1] - math.tan(angle) * local[:, 0]) < PIPE_RADIUS_M / math.cos(angle))
    )
    n = round(900.0 * math.pi * PIPE_RADIUS_M * LENGTH_M / math.cos(angle))
    s = rng.uniform(-LENGTH_M / (2 * math.cos(angle)), LENGTH_M / (2 * math.cos(angle)), n)
    phi = rng.uniform(0.0, math.pi, n)
    midpoint = truth["centre"].copy()
    midpoint[2] = truth["floor_z"] + PIPE_RADIUS_M
    cylinder = (
        midpoint
        + s[:, None] * direction
        + (PIPE_RADIUS_M * np.cos(phi))[:, None] * lateral
    )
    cylinder[:, 2] += PIPE_RADIUS_M * np.sin(phi)
    cylinder[:, 2] += rng.normal(0.0, 0.004, n)
    points = np.vstack([cloud.points[floor_visible], cylinder])
    order = rng.permutation(len(points))
    return StressScene(
        cloud=PointCloud(points[order]),
        length_m=LENGTH_M,
        width_m=WIDTH_M,
        depth_m=DEPTH_M,
        pipe_midpoint=midpoint,
        pipe_direction=direction,
        pipe_radius_m=PIPE_RADIUS_M,
        reference_centre=np.asarray(truth["centre"], dtype=float),
        reference_axis=np.asarray(truth["axis"], dtype=float),
        reference_lateral=np.asarray(truth["lateral"], dtype=float),
    )
