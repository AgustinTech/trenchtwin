"""Experimental recovery of one geometrically supported pipe from segmentation hints."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ._bend import _upper_ground
from ._legacy.models import Pipe
from ._legacy.pipes import _refine_cylinder
from ._pipeline import _voxel_downsample

_VOXEL_M = 0.02
_VERIFY_BAND_M = 0.010
_LABEL_BAND_M = 0.006
_NORMAL_AGREEMENT = 0.90
_NEIGHBOURS = 12
_MAX_SAMPLE_POINTS = 200_000
_MAX_SEEDS = 240
_RADIUS_RANGE = (0.02, 0.22)
_MIN_LENGTH_M = 0.55


def _cross_section_basis(axis: np.ndarray) -> np.ndarray:
    side = np.cross(np.eye(3)[np.argmin(np.abs(axis))], axis)
    side /= np.linalg.norm(side)
    return np.column_stack((side, np.cross(axis, side)))


def _pipe_coordinates(
    xyz: np.ndarray, origin: np.ndarray, axis: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta = xyz - origin
    along = delta @ axis
    offset = delta - along[:, None] * axis
    return along, offset, np.linalg.norm(offset, axis=1)


def _aligned_normals(normals: np.ndarray, offset: np.ndarray, radial: np.ndarray) -> np.ndarray:
    return np.abs(np.einsum("ij,ij->i", normals, offset)) >= _NORMAL_AGREEMENT * radial


def _fit_seed(
    points: np.ndarray, normals: np.ndarray, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float] | None:
    # Cylinder normals span the cross-section plane. Their sign does not affect the axis.
    eigenvalues, vectors = np.linalg.eigh(normals.T @ normals / len(normals))
    if eigenvalues[0] > 0.065 or eigenvalues[1] < 0.055:
        return None
    axis = vectors[:, 0]
    basis = _cross_section_basis(axis)
    section = (points - origin) @ basis
    section_normals = normals @ basis
    tangents = section_normals[:, [1, 0]] * [-1, 1]
    target = np.einsum("ij,ij->i", tangents, section)
    centre = np.linalg.lstsq(tangents, target, rcond=None)[0]
    offset = section - centre
    radial = np.linalg.norm(offset, axis=1)
    radius = float(np.median(radial))
    if not _RADIUS_RANGE[0] <= radius <= _RADIUS_RANGE[1]:
        return None
    agrees = (np.abs(radial - radius) < 0.013) & _aligned_normals(section_normals, offset, radial)
    if np.count_nonzero(agrees) < max(18, 0.56 * len(points)):
        return None
    return origin + basis @ centre, axis, radius


def _surface_samples(
    xyz: np.ndarray,
    normals: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    radius: float,
    *,
    band: float,
    half_length: float,
) -> tuple[np.ndarray, np.ndarray]:
    along, offset, radial = _pipe_coordinates(xyz, origin, axis)
    near = (np.abs(along) < half_length) & (np.abs(radial - radius) < band)
    return near & _aligned_normals(normals, offset, radial), along


def _expand_seed(
    xyz: np.ndarray, normals: np.ndarray, origin: np.ndarray, axis: np.ndarray, radius: float
) -> Pipe | None:
    nearby = np.all(np.abs(xyz - origin) < 0.85, axis=1)
    local = xyz[nearby]
    inliers, along = _surface_samples(
        local, normals[nearby], origin, axis, radius, band=0.024, half_length=0.80
    )
    if np.count_nonzero(inliers) < 40:
        return None
    basis = _cross_section_basis(axis)
    section = (local[inliers] - origin) @ basis
    fit = _refine_cylinder(section, along[inliers], (0.0, 0.0, radius), 0.012, _RADIUS_RANGE)
    if fit is None:
        return None
    origin = origin + basis @ fit[:2]
    axis = axis + basis @ fit[3:]
    axis /= np.linalg.norm(axis)
    radius = float(fit[2])
    inliers, along = _surface_samples(
        xyz, normals, origin, axis, radius, band=_VERIFY_BAND_M, half_length=2.5
    )
    observed = np.sort(along[inliers])
    if len(observed) < 40:
        return None
    runs = np.split(observed, np.flatnonzero(np.diff(observed) > 0.13) + 1)
    run = min(runs, key=lambda stations: np.min(np.abs(stations)))
    if len(run) < 40 or np.ptp(run) < _MIN_LENGTH_M:
        return None
    start, end = np.quantile(run, (0.01, 0.99))
    return Pipe(
        origin + (start + end) / 2 * axis, axis, radius, origin + start * axis, origin + end * axis
    )


def _propose_pipes(
    xyz: np.ndarray, normals: np.ndarray, hints: np.ndarray, rng: np.random.Generator
) -> Iterator[Pipe]:
    proposed = xyz[hints]
    proposed_normals = normals[hints]
    candidates = _voxel_downsample(proposed, 0.10, rng)
    seeds = rng.choice(candidates, min(_MAX_SEEDS, len(candidates)), replace=False)
    distance, neighbours = cKDTree(proposed).query(proposed[seeds], k=64, workers=4)
    for seed, neighbourhood, distances in zip(seeds, neighbours, distance, strict=True):
        for count in (36, 64):
            local = neighbourhood[:count][distances[:count] < 0.32]
            if len(local) < 24:
                continue
            fit = _fit_seed(proposed[local], proposed_normals[local], proposed[seed])
            if fit is not None and (pipe := _expand_seed(xyz, normals, *fit)) is not None:
                yield pipe


def _plane_sum_squared(points: np.ndarray) -> float:
    centred = points - points.mean(axis=0)
    return max(0.0, float(np.linalg.eigvalsh(centred.T @ centred)[0]))


def _surface_support(xyz: np.ndarray, normals: np.ndarray, pipe: Pipe) -> tuple[int, int]:
    length = np.linalg.norm(pipe.end - pipe.start)
    if length < _MIN_LENGTH_M:
        return 0, 0
    along, offset, radial = _pipe_coordinates(xyz, pipe.start, pipe.direction)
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
    basis = _cross_section_basis(pipe.direction)
    section = offset[supported] @ basis
    angles = np.arctan2(section[:, 1], section[:, 0])
    phase = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
    angles = (angles - phase + np.pi) % (2 * np.pi) - np.pi
    stations = np.linspace(0, length, 9)
    arcs, _, _ = np.histogram2d(
        along[supported], angles, bins=(stations, [-1.95, -0.75, 0.75, 1.95])
    )
    seen = int(np.count_nonzero(np.all(arcs >= 2, axis=1)))
    if seen < 5:
        return 0, 0

    # At a floor-wall corner, neighbourhood normals can look rounded. Compare
    # both models on the same observed points and reject a substantially better corner fit.
    residual = radial[supported] - pipe.radius
    limit = 0.5 * float(residual @ residual)
    points = xyz[supported]
    for cut in (-0.25, 0.0, 0.25):
        side = angles < cut
        planar_error = _plane_sum_squared(points[side]) + _plane_sum_squared(points[~side])
        if planar_error < limit:
            return 0, 0
    return seen, len(supported)


def recover_guided_pipe(
    xyz: NDArray[np.float64], hints: NDArray[np.bool_], *, seed: int = 0
) -> tuple[Pipe, NDArray[np.intp]] | None:
    """Propose from hints, then verify on an unmasked sample of the original cloud."""
    if hints.shape != (len(xyz),) or hints.dtype != np.bool_:
        raise ValueError("Expected one boolean hint per point in input order.")
    if np.count_nonzero(hints) < 60:
        return None
    rng = np.random.default_rng(seed)
    sample_idx = _voxel_downsample(xyz, _VOXEL_M, rng)
    if not 100 <= len(sample_idx) <= _MAX_SAMPLE_POINTS:
        return None
    sample = xyz[sample_idx]
    try:
        below = _upper_ground(sample, seed).signed_distance(sample) < -0.06
    except (ValueError, np.linalg.LinAlgError):
        return None
    sample_hints = below & hints[sample_idx]
    if np.count_nonzero(sample_hints) < 60:
        return None

    tree = cKDTree(sample)
    _, neighbours = tree.query(sample, k=_NEIGHBOURS, workers=4)
    local = sample[neighbours] - sample[:, None, :]
    local -= local.mean(axis=1, keepdims=True)
    normals = np.linalg.eigh(np.einsum("nki,nkj->nij", local, local))[1][:, :, 0]
    best = None
    best_score = (0, 0)
    for candidate in _propose_pipes(sample, normals, sample_hints, rng):
        score = _surface_support(sample, normals, candidate)
        if score[0] >= 5 and score > best_score:
            best, best_score = candidate, score
    if best is None:
        return None

    pipe = best
    reach = pipe.radius + _LABEL_BAND_M
    lo = np.minimum(pipe.start, pipe.end) - reach
    hi = np.maximum(pipe.start, pipe.end) + reach
    indices = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    along, offset, radial = _pipe_coordinates(xyz[indices], pipe.start, pipe.direction)
    length = np.linalg.norm(pipe.end - pipe.start)
    near = (along >= 0) & (along <= length) & (np.abs(radial - pipe.radius) < _LABEL_BAND_M)
    _, nearest = tree.query(xyz[indices[near]], workers=4)
    observed = _aligned_normals(normals[nearest], offset[near], radial[near])
    return pipe, indices[near][observed]
