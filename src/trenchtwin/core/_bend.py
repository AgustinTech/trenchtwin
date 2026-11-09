"""Recover supported straight pipe runs on the two legs of a trench elbow."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.stats import theilslopes

from trenchtwin.config import AnalysisConfig
from trenchtwin.model import Plane

from ._floor import find_floor
from ._legacy.models import Pipe, PointCloud, Trench
from ._legacy.pipes import detect_pipes
from ._legacy.trench import _ransac_plane, _refine_plane

_LEG_SEARCH_HALF_WIDTH_M = 1.10
_ELBOW_MARGIN_M = 0.32
_MAX_STATIONS = 120


def _upper_ground(xyz: np.ndarray, seed: int) -> Plane:
    """Prefer an upper dominant surface when the floor dominates the point count."""
    origin = np.median(xyz, axis=0)
    local = xyz - origin
    upper = local[local[:, 2] >= np.percentile(local[:, 2], 40)]
    initial = _ransac_plane(upper, np.random.default_rng(seed))
    (a, b, c), _ = _refine_plane(local, initial)
    normal = np.array([-a, -b, 1.0])
    return Plane(normal, -float(c + normal @ origin))


def _occupied_xy(xy: np.ndarray, cell_size: float, min_points: int) -> np.ndarray:
    grid = np.floor(xy / cell_size).astype(np.int64)
    cells, counts = np.unique(grid, axis=0, return_counts=True)
    return (cells[counts >= min_points] + 0.5) * cell_size


def _centre_path(cells: np.ndarray) -> np.ndarray | None:
    """Fit a continuous two-line centre to equally weighted occupied cells."""
    if len(cells) < 60:
        return None
    origin = cells.mean(axis=0)
    relative = cells - origin
    _, directions = np.linalg.eigh(relative.T @ relative)
    axis = directions[:, -1]
    lateral = np.array([-axis[1], axis[0]])
    u, v = relative @ axis, relative @ lateral
    slices = []
    lo, hi = np.quantile(u, (0.01, 0.99))
    slice_size = max(0.23, (hi - lo) / _MAX_STATIONS)
    for lower in np.arange(lo, hi, slice_size):
        mask = (u >= lower) & (u < lower + slice_size)
        if np.count_nonzero(mask) >= 5:
            slices.append((np.median(u[mask]), np.median(v[mask])))
    if len(slices) < 12:
        return None

    stations, offsets = np.asarray(slices).T
    straight = np.column_stack((np.ones(len(stations)), stations))
    fit = np.linalg.lstsq(straight, offsets, rcond=None)[0]
    straight_error = float(np.mean((straight @ fit - offsets) ** 2))
    best_error = float("inf")
    best_knot = 0.0
    best_fit = np.zeros(3)
    for knot in stations[5:-5]:
        hinge = np.column_stack((straight, np.maximum(stations - knot, 0)))
        candidate = np.linalg.lstsq(hinge, offsets, rcond=None)[0]
        error = float(np.mean((hinge @ candidate - offsets) ** 2))
        if error < best_error:
            best_error, best_knot, best_fit = error, float(knot), candidate
    if straight_error < 0.12**2 or best_error > 0.60**2 * straight_error:
        return None

    u_path = np.array([stations[0], best_knot, stations[-1]])
    v_path = best_fit[0] + best_fit[1] * u_path + best_fit[2] * np.maximum(u_path - best_knot, 0)
    path = origin + u_path[:, None] * axis + v_path[:, None] * lateral
    legs = np.diff(path, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    if float(lengths.min()) < 1.0:
        return None
    cosine = float((legs[0] @ legs[1]) / (lengths[0] * lengths[1]))
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    return path if 20 <= angle <= 115 else None


def _refine_ends(path: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Correct each outer endpoint using the middle of the supported width on that leg."""
    refined = path.copy()
    for i, (start, end) in enumerate(pairwise(path)):
        direction = end - start
        length = float(np.linalg.norm(direction))
        axis = direction / length
        lateral = np.array([-axis[1], axis[0]])
        relative = cells - start
        u, v = relative @ axis, relative @ lateral
        samples = []
        for station in np.arange(0.40, length - 0.42, max(0.21, length / _MAX_STATIONS)):
            mask = (np.abs(u - station) < 0.14) & (np.abs(v) < _LEG_SEARCH_HALF_WIDTH_M)
            if np.count_nonzero(mask) < 6:
                continue
            lo, hi = np.quantile(v[mask], (0.05, 0.95))
            if hi - lo >= 0.22:
                samples.append((station, (lo + hi) / 2))
        if len(samples) < 5:
            continue
        stations, offsets = np.asarray(samples).T
        slope = float(theilslopes(offsets, stations).slope)
        offset = float(np.median(offsets - slope * stations))
        endpoint_shift = offset if i == 0 else offset + length * slope
        if abs(endpoint_shift) <= _LEG_SEARCH_HALF_WIDTH_M / 2:
            refined[0 if i == 0 else -1] += endpoint_shift * lateral
    return refined


def _leg_pipes(
    xyz: np.ndarray,
    depth: np.ndarray,
    ground: Plane,
    start: np.ndarray,
    end: np.ndarray,
    config: AnalysisConfig,
    *,
    first: bool,
) -> list[Pipe]:
    direction = end - start
    length = float(np.linalg.norm(direction))
    axis = direction / length
    lateral = np.array([-axis[1], axis[0]])
    relative = xyz[:, :2] - start
    u, v = relative @ axis, relative @ lateral
    z = xyz[:, 2]
    lo = 0.0 if first else _ELBOW_MARGIN_M
    hi = length - _ELBOW_MARGIN_M if first else length
    along = (u > lo) & (u < hi)
    possible_floor = along & (depth > 0.18) & (np.abs(v) < _LEG_SEARCH_HALF_WIDTH_M)
    if np.count_nonzero(possible_floor) < config.utility_min_points:
        return []
    floor = find_floor(z[possible_floor], 0.012)
    if not np.isfinite(floor):
        return []

    spans = []
    for station in np.arange(lo + 0.15, hi - 0.10, max(0.24, length / _MAX_STATIONS)):
        mask = possible_floor & (np.abs(u - station) < 0.15) & (np.abs(z - floor) < 0.40)
        if np.count_nonzero(mask) >= 25:
            spans.append(np.quantile(v[mask], (0.03, 0.97)))
    if len(spans) < 5:
        return []
    lower_edges, upper_edges = np.asarray(spans).T
    width = float(np.median(upper_edges - lower_edges))
    offset = float(np.median((lower_edges + upper_edges) / 2))
    # Set the local width from the observed floor band and leave the walls outside the fit.
    mask = along & (np.abs(v - offset) < 0.43 * width - 0.025) & (z > floor - 0.035)
    mask &= depth > 0.06
    xy = start + np.linspace(lo, hi, 5)[:, None] * axis + offset * lateral
    line = np.column_stack((xy, np.full(len(xy), floor)))
    x, y = (start + end) / 2
    rim = float(ground.z_at(x, y))
    leg = Trench(
        ground_z=rim,
        floor_z=floor,
        width=width,
        length=hi - lo,
        centre_line=line,
        mask=mask,
        depth=rim - floor,
    )
    return detect_pipes(
        PointCloud(points=xyz),
        leg,
        min_inliers=config.utility_min_points,
        radius_range=(config.utility_min_radius, config.utility_max_radius),
        seed=config.seed,
        strict_support=True,
    )


def recover_bend_pipes(
    xyz: np.ndarray, config: AnalysisConfig, nominal_depth: float
) -> tuple[Plane, list[Pipe]] | None:
    """Return independently supported runs and their rim plane for one clear elbow."""
    try:
        ground = _upper_ground(xyz, config.seed)
    except (ValueError, np.linalg.LinAlgError):
        return None
    depth = -ground.signed_distance(xyz)
    cutoff = float(np.clip(0.45 * nominal_depth, 0.20, 0.65))
    deep_xy = xyz[depth > cutoff, :2]
    path = _centre_path(_occupied_xy(deep_xy, 0.12, 3))
    if path is None:
        return None
    start, bend, end = _refine_ends(path, _occupied_xy(deep_xy, 0.10, 1))
    first = _leg_pipes(xyz, depth, ground, start, bend, config, first=True)
    second = _leg_pipes(xyz, depth, ground, bend, end, config, first=False)
    return ground, first + second
