"""Trench measurements: length, width, depth statistics and excavated volume.

The reported length and width are those of the detected :class:`~trenchtwin.models.Trench`.
Depth statistics and volume are integrated from the point cloud:

1. The surrounding ground is modelled as a plane.  Its height at the trench centre is
   ``trench.ground_z``; only its slope is estimated from the points outside the trench
   (deterministic RANSAC followed by a least-squares refinement).
2. The points of ``trench.mask`` are rasterised on a grid aligned with the trench axis.  Each
   cell holds the median of ``ground(x, y) - z``.  Pipe points are removed first, so the volume is
   the *excavated* volume (pipes occupy part of the void).  Cells whose depth spread is
   implausibly large (points sampled on a vertical wall) are dropped together with their
   neighbours, and every missing cell is filled from its nearest valid neighbour.
3. ``volume = mean depth over the footprint * footprint area``.  The area is
   ``trench.length * trench.width``.  ``trench.width`` is the *mean* (mid-depth) width, which for
   a trapezoidal cross-section times the mean depth gives the exact volume.  Only if that product
   exceeds twice the rasterised footprint (a bend, an L-shape or a badly clipped mask: the
   rectangle then clearly does not describe the trench) or is below 0.7 times it, the raster area
   is used instead.  ``trench.mask`` is inset from the walls by a few millimetres to centimetres, so
   the raster area is first corrected for the pixelation bias and grown by the typical inset;
   a log warning is emitted whenever this fallback is used.

The gross excavated volume is reported: pipes are *not* subtracted (pipe points are removed and
their footprint is filled from the floor around them).  Net volume is
``volume_m3 - sum(pi * r^2 * L)`` of the detected pipes; the synthetic ``truth["volume_m3"]`` is net.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from .models import Measurements, Pipe, PointCloud, Trench

_SEED = 0
_MIN_MASK_POINTS = 10

_PIPE_RADIAL_MARGIN_M = 0.02
_PIPE_AXIAL_MARGIN_M = 0.05

_TARGET_POINTS_PER_CELL = 8.0
_CELL_MIN_M = 0.04
_CELL_MAX_M = 0.20
_MAX_CELLS = 4_000_000
_GRID_PAD_CELLS = 2

_WALL_RANGE_FRACTION = 0.5
_WALL_RANGE_MIN_M = 0.12

_GROUND_INNER_MARGIN_M = 0.15
_GROUND_BANDS_M = (2.0, 4.0, 8.0, np.inf)
_GROUND_MIN_POINTS = 200
_GROUND_MIN_INLIERS = 100
_GROUND_MAX_POINTS = 20_000
_GROUND_TRIALS = 150
_GROUND_THRESHOLD_M = 0.03
_GROUND_MAX_TILT_DEG = 20.0

# Accepted range of ``length * width / raster_area``.  The mask is inset from the walls and a
# curved or noisy trench is clipped by the straight footprint box, so ratios up to ~1.5 are normal;
# only a ratio beyond 2 shows that the rectangle is not the footprint.
_AREA_RATIO_LIMITS = (0.7, 2.0)
# trench.py insets the mask by max(0.02, 3 * wall noise) on every side; the fallback restores this.
_MASK_INSET_M = 0.03
_BOUNDARY_CELL_WEIGHT = 0.75
_MAX_DEPTH_PERCENTILE = 99.0

_LOG = logging.getLogger(__name__)


def _principal_axis(xy: np.ndarray) -> np.ndarray | None:
    """Unit vector of the dominant direction of 2D points, or None if degenerate."""
    if len(xy) < 2:
        return None
    centred = xy - xy.mean(axis=0)
    cov = centred.T @ centred / len(centred)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[-1] < 1e-12:
        return None
    axis = eigvecs[:, -1]
    return axis / np.linalg.norm(axis)


def _pipe_hits(points: np.ndarray, pipes: Sequence[Pipe]) -> np.ndarray:
    """Boolean mask of points lying on (or just around) any of the pipe cylinders."""
    hit = np.zeros(len(points), dtype=bool)
    for pipe in pipes:
        direction = np.asarray(pipe.direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if not np.isfinite(norm) or norm < 1e-9:
            continue
        direction = direction / norm
        start = np.asarray(pipe.start, dtype=float)
        end = np.asarray(pipe.end, dtype=float)
        rel = points - start
        along = rel @ direction
        radial = np.linalg.norm(rel - np.outer(along, direction), axis=1)
        near = radial <= float(pipe.radius) + _PIPE_RADIAL_MARGIN_M
        end_along = float((end - start) @ direction)
        lo, hi = min(0.0, end_along), max(0.0, end_along)
        if hi - lo > 1e-6:
            near &= (along >= lo - _PIPE_AXIAL_MARGIN_M) & (along <= hi + _PIPE_AXIAL_MARGIN_M)
        hit |= near
    return hit


def _ground_slopes(
    points: np.ndarray,
    mask: np.ndarray,
    s_all: np.ndarray,
    t_all: np.ndarray,
    bounds: tuple[float, float, float, float],
    centre_xy: np.ndarray,
    ground_z: float,
) -> tuple[float, float]:
    """Slopes (dz/dx, dz/dy) of the ground plane fitted around the trench; (0, 0) if unknown."""
    s_lo, s_hi, t_lo, t_hi = bounds
    margin = _GROUND_INNER_MARGIN_M
    outside = (
        (s_all < s_lo - margin)
        | (s_all > s_hi + margin)
        | (t_all < t_lo - margin)
        | (t_all > t_hi + margin)
    ) & ~mask
    selected = outside
    for band in _GROUND_BANDS_M:
        near = (
            (s_all >= s_lo - band)
            & (s_all <= s_hi + band)
            & (t_all >= t_lo - band)
            & (t_all <= t_hi + band)
        )
        selected = outside & near
        if int(selected.sum()) >= _GROUND_MIN_POINTS:
            break
    else:
        return 0.0, 0.0

    xyz = points[selected] - np.array([centre_xy[0], centre_xy[1], ground_z])
    rng = np.random.default_rng(_SEED)
    if len(xyz) > _GROUND_MAX_POINTS:
        xyz = xyz[rng.choice(len(xyz), _GROUND_MAX_POINTS, replace=False)]
    n = len(xyz)

    cos_max = float(np.cos(np.radians(_GROUND_MAX_TILT_DEG)))
    best: np.ndarray | None = None
    best_count = 0
    for _ in range(_GROUND_TRIALS):
        p0, p1, p2 = xyz[rng.choice(n, 3, replace=False)]
        normal = np.cross(p1 - p0, p2 - p0)
        length = float(np.linalg.norm(normal))
        if length < 1e-12:
            continue
        normal = normal / length
        if normal[2] < 0:
            normal = -normal
        if normal[2] < cos_max:
            continue
        inliers = np.abs((xyz - p0) @ normal) < _GROUND_THRESHOLD_M
        count = int(inliers.sum())
        if count > best_count:
            best, best_count = inliers, count
    if best is None or best_count < _GROUND_MIN_INLIERS:
        return 0.0, 0.0

    inliers = best
    coef = np.zeros(3)
    for _ in range(3):
        design = np.column_stack([xyz[inliers, 0], xyz[inliers, 1], np.ones(int(inliers.sum()))])
        coef, *_ = np.linalg.lstsq(design, xyz[inliers, 2], rcond=None)
        resid = xyz[:, 2] - (xyz[:, :2] @ coef[:2] + coef[2])
        sigma = 1.4826 * float(np.median(np.abs(resid[inliers])))
        refined = np.abs(resid) < max(0.015, 3.0 * sigma)
        if int(refined.sum()) < _GROUND_MIN_INLIERS:
            break
        inliers = refined
    slope = float(np.hypot(coef[0], coef[1]))
    if slope > np.tan(np.radians(_GROUND_MAX_TILT_DEG)):
        return 0.0, 0.0
    return float(coef[0]), float(coef[1])


def _cell_stats(
    cell_ids: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell (ids, median, max - min, count) of ``values``."""
    order = np.lexsort((values, cell_ids))
    ids_sorted = cell_ids[order]
    vals_sorted = values[order]
    unique_ids, start, counts = np.unique(ids_sorted, return_index=True, return_counts=True)
    median = 0.5 * (vals_sorted[start + (counts - 1) // 2] + vals_sorted[start + counts // 2])
    spread = vals_sorted[start + counts - 1] - vals_sorted[start]
    return unique_ids, median, spread, counts


def _scatter(shape: tuple[int, int], flat_ids: np.ndarray) -> np.ndarray:
    """Boolean grid of the given shape that is True at the given flat cell ids."""
    grid = np.zeros(shape[0] * shape[1], dtype=bool)
    grid[flat_ids] = True
    return grid.reshape(shape)


def _exposed_faces(footprint: np.ndarray) -> int:
    """Number of cell faces on the boundary of a boolean footprint."""
    padded = np.pad(footprint, 1)
    core = padded[1:-1, 1:-1]
    return int(
        (core & ~padded[:-2, 1:-1]).sum()
        + (core & ~padded[2:, 1:-1]).sum()
        + (core & ~padded[1:-1, :-2]).sum()
        + (core & ~padded[1:-1, 2:]).sum()
    )


def compute_measurements(cloud: PointCloud, trench: Trench, pipes: Sequence[Pipe]) -> Measurements:
    """Measure a detected trench.

    Args:
        cloud: the (cleaned) point cloud the trench was detected in.
        trench: detection result; ``trench.mask`` selects the interior points of ``cloud``.
        pipes: detected pipes; they are treated as part of the excavated void.

    Returns:
        Length and mean width (as reported by ``trench``), maximum and mean depth relative to the
        local ground plane, excavated volume by grid integration, pipe diameters and point count.

    Raises:
        ValueError: if the mask does not match the cloud or holds too few points.
    """
    pts = np.asarray(cloud.points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("cloud.points must have shape (N, 3)")
    mask = np.asarray(trench.mask, dtype=bool)
    if mask.shape != (len(pts),):
        raise ValueError("trench.mask must be a boolean array with one entry per cloud point")
    mask = mask & np.isfinite(pts).all(axis=1)
    if int(mask.sum()) < _MIN_MASK_POINTS:
        raise ValueError("trench mask holds too few points to measure")

    mp = pts[mask]
    ground_z = float(trench.ground_z)

    # Trench-aligned frame (s along the axis, t across it).
    centre_line = np.asarray(trench.centre_line, dtype=float)
    ref_xy = mp[:, :2]
    if centre_line.ndim == 2 and centre_line.shape[1] == 3 and len(centre_line) >= 2:
        ref_xy = centre_line[:, :2]
    axis = _principal_axis(ref_xy)
    if axis is None:
        axis = _principal_axis(mp[:, :2])
    if axis is None:
        axis = np.array([1.0, 0.0])
    across = np.array([-axis[1], axis[0]])
    centre_xy = ref_xy.mean(axis=0)
    s_all = (pts[:, :2] - centre_xy) @ axis
    t_all = (pts[:, :2] - centre_xy) @ across
    s_m, t_m = s_all[mask], t_all[mask]
    bounds = (float(s_m.min()), float(s_m.max()), float(t_m.min()), float(t_m.max()))

    # Depth of every trench point below the local ground plane.
    gx, gy = _ground_slopes(pts, mask, s_all, t_all, bounds, centre_xy, ground_z)
    depth_m = ground_z + gx * (mp[:, 0] - centre_xy[0]) + gy * (mp[:, 1] - centre_xy[1]) - mp[:, 2]
    on_pipe = _pipe_hits(mp, pipes)

    length_mask = bounds[1] - bounds[0]
    width_mask = bounds[3] - bounds[2]
    length_ref = float(trench.length)
    width_ref = float(trench.width)
    refs_ok = bool(np.isfinite(length_ref) and length_ref > 0 and np.isfinite(width_ref))
    refs_ok = refs_ok and width_ref > 0
    area_guess = length_ref * width_ref if refs_ok else length_mask * width_mask

    # Grid aligned on the lower bounds, so the first row and column carry no overshoot.
    cell = float(
        np.clip(
            np.sqrt(_TARGET_POINTS_PER_CELL * max(area_guess, 1e-6) / len(mp)),
            _CELL_MIN_M,
            _CELL_MAX_M,
        )
    )
    while (length_mask / cell + 5) * (width_mask / cell + 5) > _MAX_CELLS:
        cell *= 1.5
    ii = np.floor((s_m - bounds[0]) / cell).astype(np.intp) + _GRID_PAD_CELLS
    jj = np.floor((t_m - bounds[2]) / cell).astype(np.intp) + _GRID_PAD_CELLS
    shape = (int(ii.max()) + 1 + _GRID_PAD_CELLS, int(jj.max()) + 1 + _GRID_PAD_CELLS)
    cell_ids = ii * shape[1] + jj

    occupied = np.zeros(shape, dtype=bool)
    occupied[ii, jj] = True
    footprint = ndimage.binary_closing(occupied, structure=np.ones((3, 3), dtype=bool))
    footprint = ndimage.binary_fill_holes(footprint)

    depth_ref = float(trench.depth)
    if not depth_ref > 0:
        depth_ref = ground_z - float(trench.floor_z)

    # Per-cell depth from the non-pipe points; wall-contaminated cells are discarded.
    depth_grid = np.full(shape[0] * shape[1], np.nan)
    keep = ~on_pipe
    if keep.any():
        ids, median, spread, count = _cell_stats(cell_ids[keep], depth_m[keep])
        if not depth_ref > 0:
            depth_ref = float(np.percentile(median, 90))
        limit = max(_WALL_RANGE_FRACTION * depth_ref, _WALL_RANGE_MIN_M)
        walled = (count >= 2) & (spread > limit)
        # Cells next to a wall cell hold a minority of stray wall points: drop them as well.
        contaminated = ndimage.binary_dilation(
            _scatter(shape, ids[walled]), structure=np.ones((3, 3), dtype=bool)
        ).ravel()
        good = ~contaminated[ids]
        depth_grid[ids[good]] = median[good]
    depth_grid = depth_grid.reshape(shape)
    source = np.isfinite(depth_grid) & footprint
    if source.any():
        _, (near_i, near_j) = ndimage.distance_transform_edt(~source, return_indices=True)
        filled = depth_grid[near_i, near_j]
    else:
        filled = np.full(shape, max(depth_ref, 0.0))

    values = np.clip(filled[footprint], 0.0, None)
    # Boundary cells are only partly covered by the trench: give them a reduced weight.
    interior = ndimage.binary_erosion(footprint, structure=np.ones((3, 3), dtype=bool))
    weights = np.where(interior[footprint], 1.0, _BOUNDARY_CELL_WEIGHT)
    mean_depth = float(np.average(values, weights=weights))
    max_depth = float(np.percentile(values, _MAX_DEPTH_PERCENTILE))

    # Footprint area: the reported rectangle unless it clearly disagrees with the mask raster.
    # Pixelation: n_cells - exposed/2 + 1 is unbiased for a simple region (a rectangle of occupied
    # cells overshoots by half a cell per side; the +1 restores the four corners), and the mask is
    # inset from the walls, so the raster area is grown by the inset along the perimeter.
    n_cells = int(footprint.sum())
    exposed = _exposed_faces(footprint)
    perimeter = cell * exposed
    raster_area = max(cell * cell * (n_cells - 0.5 * exposed + 1.0), cell * cell)
    raster_area += _MASK_INSET_M * perimeter + np.pi * _MASK_INSET_M**2
    area = raster_area
    if refs_ok:
        ratio = length_ref * width_ref / raster_area
        if _AREA_RATIO_LIMITS[0] <= ratio <= _AREA_RATIO_LIMITS[1]:
            area = length_ref * width_ref
        else:
            _LOG.warning(
                "footprint area taken from the mask raster (%.2f m2) instead of length * width "
                "(%.2f m2): the trench is not a straight rectangle or the mask is clipped",
                raster_area,
                length_ref * width_ref,
            )
    length = length_ref if length_ref > 0 and np.isfinite(length_ref) else length_mask
    width = width_ref if width_ref > 0 and np.isfinite(width_ref) else area / max(length, 1e-9)

    return Measurements(
        length_m=round(float(length), 4),
        mean_width_m=round(float(width), 4),
        max_depth_m=round(max_depth, 4),
        mean_depth_m=round(mean_depth, 4),
        volume_m3=round(mean_depth * area, 4),
        n_pipes=len(pipes),
        pipe_diameters_mm=[round(2000.0 * float(p.radius), 1) for p in pipes],
        point_count=len(cloud),
    )
