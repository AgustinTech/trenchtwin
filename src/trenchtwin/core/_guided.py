"""Experimental recovery of one geometrically supported pipe from segmentation hints."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ._bend import _upper_ground
from ._legacy.models import Pipe, PointCloud, Trench
from ._legacy.pipes import detect_pipes
from ._pipeline import _voxel_downsample

_VOXEL_M = 0.02
_VERIFY_BAND_M = 0.010
_LABEL_BAND_M = 0.006
_NORMAL_AGREEMENT = 0.90
_NEIGHBOURS = 12
_MAX_SAMPLE_POINTS = 200_000


def _propose_pipes(xyz: np.ndarray, hints: np.ndarray, seed: int) -> list[Pipe]:
    depth = -_upper_ground(xyz, seed).signed_distance(xyz)
    below = depth > 0.06
    proposed = xyz[below & hints]
    if len(proposed) < 40:
        return []

    excavation = xyz[below]
    centre = excavation[:, :2].mean(axis=0)
    xy = excavation[:, :2] - centre
    floor = float(np.quantile(excavation[:, 2], 0.015))
    rim = float(np.median(xyz[:, 2]))
    cloud = PointCloud(proposed)
    mask = np.ones(len(proposed), dtype=bool)
    pipes = []
    for angle in np.deg2rad(np.arange(0, 180, 10)):
        axis = np.array([np.cos(angle), np.sin(angle)])
        lateral = np.array([-axis[1], axis[0]])
        lo, hi = np.quantile(xy @ axis, (0.02, 0.98))
        if hi - lo < 0.55:
            continue
        width = float(np.ptp(xy @ lateral))
        line = np.column_stack((centre + np.linspace(lo, hi, 5)[:, None] * axis, np.full(5, floor)))
        trench = Trench(rim, floor, width, hi - lo, line, mask, rim - floor)
        pipes.extend(
            detect_pipes(
                cloud,
                trench,
                min_inliers=40,
                radius_range=(0.02, 0.22),
                max_pipes=3,
                seed=seed,
                strict_support=True,
            )
        )
    return pipes


def _pipe_coordinates(xyz: np.ndarray, pipe: Pipe) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = xyz - pipe.start
    along = delta @ pipe.direction
    offset = delta - along[:, None] * pipe.direction
    return along, offset, np.linalg.norm(offset, axis=1)


def _aligned_normals(normals: np.ndarray, offset: np.ndarray, radial: np.ndarray) -> np.ndarray:
    return np.abs(np.einsum("ij,ij->i", normals, offset)) >= _NORMAL_AGREEMENT * radial


def _surface_support(xyz: np.ndarray, normals: np.ndarray, pipe: Pipe) -> tuple[int, int]:
    length = np.linalg.norm(pipe.end - pipe.start)
    if length < 0.55:
        return 0, 0
    along, offset, radial = _pipe_coordinates(xyz, pipe)
    within = (along > 0) & (along < length)
    shell = np.flatnonzero(within & (np.abs(radial - pipe.radius) < _VERIFY_BAND_M))
    # A cylindrical surface should enclose little observed material.
    inside = np.count_nonzero(within & (radial < 0.70 * pipe.radius))
    if len(shell) < 40 or inside > 0.10 * len(shell):
        return 0, 0
    matches = _aligned_normals(normals[shell], offset[shell], radial[shell])
    if matches.mean() < 0.75:
        return 0, 0

    supported = shell[matches]
    dx, dy = pipe.direction[:2]
    lateral = np.array([-dy, dx, 0.0]) / np.hypot(dx, dy)
    up = np.cross(pipe.direction, lateral)
    angle = np.arctan2(offset[supported] @ up, offset[supported] @ lateral)
    # Each accepted station sees the crown and both flanks on the same cross-section.
    arcs, _, _ = np.histogram2d(
        along[supported], angle, bins=(np.linspace(0, length, 9), [-0.40, 0.80, 2.34, np.pi])
    )
    stations = int(np.count_nonzero(np.all(arcs >= 2, axis=1)))
    return stations, len(supported)


def recover_guided_pipe(
    xyz: NDArray[np.float64], hints: NDArray[np.bool_], *, seed: int = 0
) -> tuple[Pipe, NDArray[np.intp]] | None:
    """Propose from hints, then verify on an unmasked sample of the original cloud."""
    if hints.shape != (len(xyz),) or hints.dtype != np.bool_:
        raise ValueError("Expected one boolean hint per point in input order.")
    sample_idx = _voxel_downsample(xyz, _VOXEL_M, np.random.default_rng(seed))
    if not 100 <= len(sample_idx) <= _MAX_SAMPLE_POINTS:
        return None
    sample = xyz[sample_idx]
    try:
        proposals = _propose_pipes(sample, hints[sample_idx], seed)
    except (ValueError, np.linalg.LinAlgError):
        return None
    if not proposals:
        return None

    tree = cKDTree(sample)
    _, neighbours = tree.query(sample, k=_NEIGHBOURS, workers=4)
    local = sample[neighbours] - sample[:, None, :]
    local -= local.mean(axis=1, keepdims=True)
    normals = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))[1][:, :, 0]
    scores = [_surface_support(sample, normals, pipe) for pipe in proposals]
    best = max(range(len(scores)), key=scores.__getitem__)
    if scores[best][0] < 5:
        return None

    pipe = proposals[best]
    reach = pipe.radius + _LABEL_BAND_M
    lo = np.minimum(pipe.start, pipe.end) - reach
    hi = np.maximum(pipe.start, pipe.end) + reach
    indices = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    along, offset, radial = _pipe_coordinates(xyz[indices], pipe)
    length = np.linalg.norm(pipe.end - pipe.start)
    near = (along >= 0) & (along <= length) & (np.abs(radial - pipe.radius) < _LABEL_BAND_M)
    _, nearest = tree.query(xyz[indices[near]], workers=4)
    observed = _aligned_normals(normals[nearest], offset[near], radial[near])
    return pipe, indices[near][observed]
