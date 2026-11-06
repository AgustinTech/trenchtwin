"""Trench detection in a point cloud of an open trench (phone scan, any orientation).

All work is done in coordinates recentred on the cloud median, so a cloud sitting at UTM-like
offsets (e.g. x = 500000, y = 5400000) keeps full float64 precision; the results are shifted back
to the input frame at the very end.

Pipeline:

1. **Ground plane**: RANSAC on the upper points (``ground_percentile``), preferring the highest of
   the dominant near-horizontal planes (so a large floor can never be mistaken for the ground), then
   iterated least squares on the inliers. The ground noise is estimated from the residual MAD.
2. **Depressed region**: points deeper than a few noise sigmas below the plane are rasterised on a
   density-adaptive 2-D grid; the largest connected blob (holes filled) is the trench candidate.
   Its PCA gives the in-plane trench axis for *any* yaw.
3. **Floor level**: the lowest dense layer of the z histogram inside the blob, refined by a
   mean-shift to its mode.
4. **Geometry refinement**: points on the walls (30-70 % of the local depth) are collected; the two
   side walls are fitted with robust lines (their mean slope corrects the axis angle, their
   separation is the width) and the end walls give the length. A few passes shrink the search window.
5. **Final ground / floor**: the ground plane is refitted on a ring around the trench and evaluated
   at the trench centre (the spread about it is the ground sigma, relief included; the spread
   about local planes on the ring is the scan noise); the floor is estimated in 0.5 m slices along the axis and a robust line is
   fitted through them (``floor_z`` and the centre line at floor level).
6. **Mask**: points inside the footprint (inset by the wall noise so the walls are excluded), below
   the ground and not below the floor.

A ``ValueError`` is raised if the cloud is too small or no trench is found.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .models import PointCloud, Trench

__all__ = ["detect_trench"]

_MIN_POINTS = 200
_RANSAC_THR = 0.03  # m, inlier threshold of the first plane hypothesis search
_RANSAC_ITERS = 300
_RANSAC_EVAL = 8000  # points used to score the hypotheses
_MAX_GROUND_TILT_DEG = 35.0
_MIN_TRENCH_AREA_M2 = 0.25
_MIN_TRENCH_DEPTH_M = 0.10
_MIN_TRENCH_SIZE_M = 0.15
_MIN_WALL_POINTS = 30
_MAX_GRID_CELLS = 4_000_000
_FLOOR_SLICE_M = 0.5
_CENTRE_LINE_STEP_M = 0.1
_GROUND_RING_M = 4.0  # ground used for the final plane refit: this far from the trench rim
_NOISE_CELL_POINTS = 30  # points per cell (on average) of the local planes of the noise estimate
_NOISE_CELL_M = (0.15, 0.5)  # their side (m), clipped to this range
_MIN_NOISE_CELL_POINTS = 8


# --------------------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------------------
def _mad_sigma(x: np.ndarray) -> float:
    """Robust standard deviation (1.4826 * MAD) of ``x``.

    For very large arrays the median is taken over a deterministic strided
    subsample (at most ~131k values): the median of a systematic subsample is an
    unbiased estimator of the full median with sampling error
    ``O(sigma / sqrt(n))`` (~3e-5 m here), far below the bin widths and clipped
    thresholds the sigma feeds, at a fraction of the partition cost.
    """
    if x.size == 0:
        return 0.0
    if x.size > 65_536:
        x = x[:: math.ceil(x.size / 65_536)]
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _local_sigma(p: np.ndarray) -> float:
    """Scan noise of a surface ``p`` (N, 3) about planes fitted in small square cells.

    The residual about one plane mixes the scan noise with the relief of the surface (a ground
    that rises and falls by decimetres around the trench). Over a cell of a few decimetres the
    relief is a plane, so the residuals about each cell's own least-squares plane are the
    noise; each is scaled by ``sqrt(n / (n - 3))`` for the three fitted parameters, and the
    robust sigma of all of them is returned. The cell side gives about
    :data:`_NOISE_CELL_POINTS` points per cell. NaN when too few cells hold enough points.
    """
    if len(p) < 10 * _MIN_NOISE_CELL_POINTS:
        return float("nan")
    xy = p[:, :2] - p[:, :2].min(axis=0)

    def cells(side: float) -> np.ndarray:
        # cell ids on the grid; compacted only when the grid is too large to count directly
        ij = np.floor(xy / side).astype(np.int64)
        ny = int(ij[:, 1].max()) + 1
        lin = np.asarray(ij[:, 0] * ny + ij[:, 1])
        if (int(ij[:, 0].max()) + 1) * ny > _MAX_GRID_CELLS:
            lin = np.unique(lin, return_inverse=True)[1].ravel()
        return lin

    probe = 0.25
    density = len(p) / (np.count_nonzero(np.bincount(cells(probe))) * probe * probe)
    cell = float(np.clip(math.sqrt(_NOISE_CELL_POINTS / density), *_NOISE_CELL_M))
    cid = cells(cell)
    n = np.bincount(cid).astype(np.float64)
    inv_n = 1.0 / np.maximum(n, 1.0)
    centred = [c - (np.bincount(cid, c) * inv_n)[cid] for c in (xy[:, 0], xy[:, 1], p[:, 2])]
    x, y, z = centred
    sxx, sxy, syy = np.bincount(cid, x * x), np.bincount(cid, x * y), np.bincount(cid, y * y)
    sxz, syz = np.bincount(cid, x * z), np.bincount(cid, y * z)
    det = sxx * syy - sxy * sxy
    good = (n >= _MIN_NOISE_CELL_POINTS) & (det > 1e-12)
    if int(good.sum()) < 5:
        return float("nan")
    safe = np.where(good, det, 1.0)
    b = (sxz * syy - syz * sxy) / safe
    c = (syz * sxx - sxz * sxy) / safe
    keep = good[cid]
    res = (z - b[cid] * x - c[cid] * y) * np.sqrt(n / np.maximum(n - 3.0, 1.0))[cid]
    return _mad_sigma(res[keep])


def _fit_plane(p: np.ndarray) -> tuple[float, float, float]:
    """Least-squares plane ``z = a x + b y + c`` through ``p`` (N, 3).

    Solved via the 3x3 normal equations — mathematically the identical
    least-squares solution as ``lstsq`` for this well-conditioned design
    (coordinates are recentred), without the SVD overhead. The normal matrix is
    accumulated with sums, so no (N, 3) design matrix is materialised.
    """
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    sxx = float(x @ x)
    sxy = float(x @ y)
    sx = float(x.sum())
    syy = float(y @ y)
    sy = float(y.sum())
    n = float(len(p))
    normal = np.array([[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, n]])
    rhs = np.array([float(x @ z), float(y @ z), float(z.sum())])
    sol = np.linalg.solve(normal, rhs)
    return float(sol[0]), float(sol[1]), float(sol[2])


def _plane_height(p: np.ndarray, plane: tuple[float, float, float]) -> np.ndarray:
    """Height of ``plane`` above/below each point's (x, y)."""
    return plane[0] * p[:, 0] + plane[1] * p[:, 1] + plane[2]


def _robust_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit ``y = a + b x`` with trimmed least squares; returns ``(a, b, sigma)``.

    The 2x2 normal equations give the identical least-squares solution as
    ``lstsq`` (inputs are recentred, so no conditioning loss).
    """
    keep = np.ones(len(x), dtype=bool)
    a, b, sigma = float(np.median(y)), 0.0, 0.0
    for _ in range(3):
        xk, yk = x[keep], y[keep]
        s0, s1 = float(len(xk)), float(xk.sum())
        s2 = float(xk @ xk)
        t1 = float(yk.sum())
        t2 = float(xk @ yk)
        det = s0 * s2 - s1 * s1
        if abs(det) < 1e-12:
            break
        a, b = (t1 * s2 - s1 * t2) / det, (s0 * t2 - s1 * t1) / det
        res = y - (a + b * x)
        sigma = _mad_sigma(res[keep])
        new_keep = np.abs(res) < max(3.0 * sigma, 0.004)
        if new_keep.sum() < 10:
            break
        keep = new_keep
    return a, b, sigma


def _floor_level(z: np.ndarray, win: float) -> float:
    """Height of the lowest dense horizontal layer of ``z`` (the trench floor), NaN if unknown.

    The first histogram bin (from below) that is a sizeable fraction of the tallest bin marks the
    layer; a median mean-shift then moves to its mode. Sparse outliers below the floor are skipped.
    """
    z = z[np.isfinite(z)]
    if z.size < 10:
        return float("nan")
    lo, hi = np.percentile(z, [0.05, 99.95])
    if hi - lo < 1e-6:
        return float(np.median(z))
    bw = max(0.01, (hi - lo) / 2000.0)
    hist, edges = np.histogram(z, bins=math.ceil((hi - lo) / bw) + 1, range=(lo, hi + bw))
    first = int(np.argmax(hist >= max(8.0, 0.35 * hist.max())))
    m = float(edges[first] + 0.5 * bw)
    for _ in range(40):
        sel = z[np.abs(z - m) < win]
        if sel.size < 5:
            break
        new = float(np.median(sel))
        done = abs(new - m) < 2e-4
        m = new
        if done:
            break
    return m


# --------------------------------------------------------------------------------------
# Ground plane
# --------------------------------------------------------------------------------------
def _ransac_plane(cand: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    """RANSAC near-horizontal plane; of the dominant hypotheses the highest one wins."""
    if len(cand) < 3:
        raise ValueError("not enough points to fit a ground plane")
    if len(cand) > _RANSAC_EVAL:
        sub = cand[rng.choice(len(cand), _RANSAC_EVAL, replace=False)]
    else:
        sub = cand
    idx = rng.integers(0, len(sub), size=(_RANSAC_ITERS, 3))
    p1, p2, p3 = sub[idx[:, 0]], sub[idx[:, 1]], sub[idx[:, 2]]
    n = np.cross(p2 - p1, p3 - p1)
    norm = np.linalg.norm(n, axis=1)
    ok = (norm > 1e-12) & (np.abs(n[:, 2]) > math.cos(math.radians(_MAX_GROUND_TILT_DEG)) * norm)
    nz = np.where(ok, n[:, 2], 1.0)
    a = -n[:, 0] / nz
    b = -n[:, 1] / nz
    c = p1[:, 2] - a * p1[:, 0] - b * p1[:, 1]
    counts = np.zeros(_RANSAC_ITERS, dtype=np.int64)
    sx, sy, sz = (np.ascontiguousarray(sub[:, k]) for k in range(3))
    for s in range(0, _RANSAC_ITERS, 200):  # chunked to bound memory
        e = slice(s, s + 200)
        # |z - (a x + b y + c)| for the block, in one buffer
        res = a[e, None] * sx[None, :]
        res += b[e, None] * sy[None, :]
        res += c[e, None]
        res -= sz[None, :]
        np.abs(res, out=res)
        counts[e] = np.count_nonzero(res < _RANSAC_THR, axis=1)
    counts[~ok] = 0
    best = int(counts.max())
    if best < 3:
        raise ValueError("no ground plane found")
    good = np.flatnonzero(counts >= 0.5 * best)
    mx, my = np.median(sub[:, 0]), np.median(sub[:, 1])
    height = a[good] * mx + b[good] * my + c[good]
    k = int(good[int(np.argmax(height))])
    return float(a[k]), float(b[k]), float(c[k])


def _refine_plane(
    p: np.ndarray, plane: tuple[float, float, float]
) -> tuple[tuple[float, float, float], float]:
    """Iterated least squares on the inliers; returns ``(plane, noise sigma)``."""
    sigma = 0.01
    for _ in range(4):
        res = p[:, 2] - _plane_height(p, plane)
        near = np.abs(res) < 0.12
        if near.sum() < _MIN_POINTS:
            raise ValueError("no ground plane found (too few points near the plane)")
        sigma = max(_mad_sigma(res[near]), 1e-4)
        inl = np.abs(res) < float(np.clip(3.5 * sigma, 0.02, 0.12))
        if inl.sum() < 50:
            break
        plane = _fit_plane(p[inl])
    res = p[:, 2] - _plane_height(p, plane)
    near = np.abs(res) < 0.12
    return plane, max(_mad_sigma(res[near]), 1e-4)


# --------------------------------------------------------------------------------------
# Depressed region
# --------------------------------------------------------------------------------------
def _choose_cell_size(xy_ground: np.ndarray) -> float:
    """Grid cell size giving ~12 ground points per cell, from the measured surface density."""
    if len(xy_ground) < 10:
        return 0.1
    ij = np.floor(xy_ground / 0.25).astype(np.int64)
    ij -= ij.min(axis=0)
    key = ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]
    density = len(xy_ground) / (np.unique(key).size * 0.0625)
    return float(np.clip(math.sqrt(12.0 / density), 0.05, 0.5))


def _largest_depression(
    xy: np.ndarray, dep: np.ndarray, cs: float
) -> tuple[np.ndarray, np.ndarray]:
    """Largest connected blob of cells holding depressed points.

    Returns ``(in_blob, centres)``: ``in_blob`` is an (N,) bool per input point and ``centres``
    the (M, 2) cell centres of the blob. Raises ``ValueError`` if there is no sizeable blob.
    """
    lo = xy.min(axis=0)
    span = xy.max(axis=0) - lo
    cs = max(cs, math.sqrt(float(span[0] * span[1]) / _MAX_GRID_CELLS) + 1e-9)
    nx, ny = int(span[0] / cs) + 1, int(span[1] / cs) + 1
    ij = np.minimum(np.floor((xy - lo) / cs).astype(np.int64), [nx - 1, ny - 1])
    flat = ij[:, 0] * ny + ij[:, 1]
    counts = np.bincount(flat[dep], minlength=nx * ny).reshape(nx, ny)
    labels, n_labels = ndimage.label(counts >= 3, structure=np.ones((3, 3), dtype=bool))
    if n_labels == 0:
        raise ValueError("no trench found: no depressed region in the cloud")
    sizes = np.bincount(labels.ravel())[1:]
    best = int(np.argmax(sizes)) + 1
    if sizes[best - 1] * cs * cs < _MIN_TRENCH_AREA_M2:
        raise ValueError("no trench found: depressed region too small")
    blob = ndimage.binary_fill_holes(labels == best)
    centres = (np.argwhere(blob) + 0.5) * cs + lo
    return blob[ij[:, 0], ij[:, 1]], centres


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def detect_trench(cloud: PointCloud, ground_percentile: float = 40.0, seed: int = 0) -> Trench:
    """Detect the open trench in ``cloud`` and measure it.

    The trench may have any yaw and the ground may be tilted or offset (UTM-like coordinates are
    fine). Units are those of the cloud (metres).

    Args:
        cloud: points ``(N, 3)``; non-finite rows are ignored (and are never in the mask).
        ground_percentile: points above this percentile of z form the candidate set of the
            initial ground-plane RANSAC (the lower part, mostly trench interior, is skipped).
        seed: seed of the RANSAC sampling (the result is deterministic).

    Returns:
        A :class:`Trench`: ``width``/``length`` of the footprint (parallel-wall mean), ``ground_z``
        the fitted ground height at the trench centre, ``floor_z`` the floor height at the centre,
        ``depth = ground_z - floor_z``, ``centre_line`` ``(M, 3)`` samples (about every 0.1 m) along
        the trench axis at floor level, oriented with a non-negative x component, and ``mask``
        ``(N,)`` marking the points inside the trench: below the ground, not below the floor and
        inside the footprint inset by the wall noise, i.e. floor, pipes and anything between,
        but not the walls.

    Raises:
        ValueError: bad input, or no trench found (e.g. a flat plane).
    """
    pts = np.asarray(cloud.points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"cloud.points must have shape (N, 3), got {pts.shape}")
    if not 0.0 <= ground_percentile < 95.0:
        raise ValueError("ground_percentile must be in [0, 95)")
    valid = np.flatnonzero(np.isfinite(pts).all(axis=1))
    if valid.size < _MIN_POINTS:
        raise ValueError(f"need at least {_MIN_POINTS} finite points, got {valid.size}")

    # recentre on a representative point (median of an even subsample): no precision loss
    # at UTM-like offsets, without partitioning the whole cloud three times
    origin = np.median(pts[valid[:: max(1, valid.size // 4096)]], axis=0)
    p = pts[valid] - origin
    rng = np.random.default_rng(seed)

    # ---- 1. ground plane ---------------------------------------------------------------
    cut = np.percentile(p[:, 2], ground_percentile)
    plane, sigma = _refine_plane(p, _ransac_plane(p[p[:, 2] >= cut], rng))
    thr_g = float(np.clip(3.5 * sigma, 0.02, 0.12))
    thr_dep = float(np.clip(5.0 * sigma, 0.04, 0.15))
    d = _plane_height(p, plane) - p[:, 2]  # depth below the ground plane
    dep = d > thr_dep
    if int(dep.sum()) < 50:
        raise ValueError("no trench found: nothing lies below the ground plane")

    # ---- 2. depressed region and its principal axis ---------------------------------------
    cs = _choose_cell_size(p[np.abs(d) < thr_g, :2])
    in_blob, centres = _largest_depression(p[:, :2], dep, cs)
    cand = dep & in_blob
    mean_c = centres.mean(axis=0)
    _evals, evecs = np.linalg.eigh(np.cov((centres - mean_c).T))
    ang = math.atan2(evecs[1, 1], evecs[0, 1])
    if ang > math.pi / 2:
        ang -= math.pi
    elif ang <= -math.pi / 2:
        ang += math.pi
    ax = np.array([math.cos(ang), math.sin(ang)])
    lat = np.array([-ax[1], ax[0]])
    u0, v0 = (centres - mean_c) @ ax, (centres - mean_c) @ lat
    length = float(u0.max() - u0.min())
    width = float(v0.max() - v0.min())
    origin_xy = mean_c + 0.5 * (u0.max() + u0.min()) * ax + 0.5 * (v0.max() + v0.min()) * lat

    # ---- 3. floor level ------------------------------------------------------------------
    win = max(0.03, 4.0 * sigma)
    floor0 = _floor_level(p[cand, 2], win)
    if not np.isfinite(floor0):
        raise ValueError("no trench found: cannot determine the floor")
    ground_c = float(_plane_height(np.array([[*origin_xy, 0.0]]), plane)[0])
    if ground_c - floor0 < _MIN_TRENCH_DEPTH_M:
        raise ValueError("no trench found: the depression is too shallow")

    # ---- 4. wall-based refinement of axis, width and length --------------------------------
    cp = p[cand]
    local_depth = _plane_height(cp, plane) - floor0
    frac = (cp[:, 2] - floor0) / np.where(local_depth > 0.05, local_depth, np.inf)
    wall_xy = cp[(frac >= 0.3) & (frac <= 0.7), :2]
    sig_wall = sigma
    for hw in (0.25, 0.12, 0.08, 0.08):
        ax = np.array([math.cos(ang), math.sin(ang)])
        lat = np.array([-ax[1], ax[0]])
        rel = wall_xy - origin_xy
        u, v = rel @ ax, rel @ lat
        corner = min(0.25, 0.2 * length)
        lines = []
        for side in (1.0, -1.0):
            m = (np.abs(v - side * width / 2) < min(hw, 0.45 * width)) & (
                np.abs(u) < length / 2 - corner
            )
            if int(m.sum()) < _MIN_WALL_POINTS:
                break
            lines.append(_robust_line(u[m], v[m]))
        if len(lines) < 2:
            break
        ends = []
        v_ok = np.abs(v) < max(0.3 * width / 2, width / 2 - 0.15)
        for side in (1.0, -1.0):
            m = (np.abs(u - side * length / 2) < hw + 0.1) & v_ok
            ends.append(
                float(np.median(u[m])) if int(m.sum()) >= _MIN_WALL_POINTS else side * length / 2
            )
        (a_p, b_p, s_p), (a_m, b_m, s_m) = lines
        d_ang = math.atan(0.5 * (b_p + b_m))
        sig_wall = max(s_p, s_m, 1e-4)
        width = (a_p - a_m) * math.cos(d_ang)
        length = ends[0] - ends[1]
        origin_xy = origin_xy + 0.5 * (ends[0] + ends[1]) * ax + 0.5 * (a_p + a_m) * lat
        ang += d_ang
    if width < _MIN_TRENCH_SIZE_M or length < _MIN_TRENCH_SIZE_M:
        raise ValueError("no trench found: degenerate footprint")
    ax = np.array([math.cos(ang), math.sin(ang)])
    lat = np.array([-ax[1], ax[0]])
    rel_all = p[:, :2] - origin_xy
    u_all, v_all = rel_all @ ax, rel_all @ lat

    # ---- 5a. ground plane refit on a ring around the trench ---------------------------------
    dist = np.hypot(
        np.maximum(np.abs(u_all) - length / 2, 0.0), np.maximum(np.abs(v_all) - width / 2, 0.0)
    )
    ring = (dist > 0.15) & (dist < _GROUND_RING_M)
    for _ in range(2):
        res = p[:, 2] - _plane_height(p, plane)
        sel = ring & (np.abs(res) < thr_g)
        if int(sel.sum()) < 200:
            break
        plane = _fit_plane(p[sel])
        sigma = max(_mad_sigma((p[:, 2] - _plane_height(p, plane))[sel]), 1e-4)
    thr_dep = float(np.clip(5.0 * sigma, 0.04, 0.15))
    d = _plane_height(p, plane) - p[:, 2]
    ground_z = float(_plane_height(np.array([[*origin_xy, 0.0]]), plane)[0])
    res = p[:, 2] - _plane_height(p, plane)
    local = _local_sigma(p[ring & (np.abs(res) < thr_g)])
    scan_sigma = min(local, sigma) if math.isfinite(local) else sigma

    # ---- 5b. floor along the axis ---------------------------------------------------------------
    margin = max(0.02, 3.0 * sig_wall)
    tol = max(0.05, 5.0 * sigma)
    inside = (
        (np.abs(u_all) <= length / 2 - margin)
        & (np.abs(v_all) <= width / 2 - margin)
        & (d > thr_dep)
    )
    win = max(0.03, 4.0 * sigma)
    f_mid, f_slope = floor0, 0.0
    sel = np.flatnonzero(inside)
    if sel.size >= 10:
        u_in, z_in = u_all[sel], p[sel, 2]
        n_slices = int(np.clip(round(length / _FLOOR_SLICE_M), 1, 60))
        edges = np.linspace(-length / 2, length / 2, n_slices + 1)
        slice_id = np.clip(np.searchsorted(edges, u_in, side="right") - 1, 0, n_slices - 1)
        su, sz = [], []
        for k in range(n_slices):
            m = slice_id == k
            if int(m.sum()) < 40:
                continue
            level = _floor_level(z_in[m], win)
            if np.isfinite(level):
                su.append(float(u_in[m].mean()))
                sz.append(level)
        if sz:
            f_mid = float(np.median(sz))
        if len(sz) >= 3 and np.ptp(su) > 0.5 * length:
            a_f, b_f, _ = _robust_line(np.asarray(su), np.asarray(sz))
            if abs(b_f) < 0.3:
                f_mid, f_slope = a_f, b_f
        elif len(sz) < 3:
            level = _floor_level(z_in, win)
            f_mid = level if np.isfinite(level) else floor0
    floor_z = float(f_mid)
    if ground_z - floor_z < _MIN_TRENCH_DEPTH_M:
        raise ValueError("no trench found: the depression is too shallow")

    # ---- 6. centre line and mask ------------------------------------------------------------------
    n_line = max(2, round(length / _CENTRE_LINE_STEP_M) + 1)
    u_line = np.linspace(-length / 2, length / 2, n_line)
    centre_line = np.empty((n_line, 3))
    centre_line[:, :2] = origin_xy + u_line[:, None] * ax
    centre_line[:, 2] = floor_z + f_slope * u_line
    centre_line += origin

    keep = (
        (np.abs(u_all) <= length / 2 - margin)
        & (np.abs(v_all) <= width / 2 - margin)
        & (d > thr_dep)
        & (p[:, 2] >= floor_z + f_slope * u_all - tol)
    )
    mask = np.zeros(len(pts), dtype=bool)
    mask[valid[keep]] = True

    # plane in the input coordinates: z - oz = a (x - ox) + b (y - oy) + c
    a_g, b_g, c_g = plane
    c_in = c_g + float(origin[2]) - a_g * float(origin[0]) - b_g * float(origin[1])
    return Trench(
        ground_z=ground_z + float(origin[2]),
        floor_z=floor_z + float(origin[2]),
        width=float(width),
        length=float(length),
        centre_line=centre_line,
        mask=mask,
        depth=ground_z - floor_z,
        ground_plane=(float(a_g), float(b_g), float(c_in)),
        ground_sigma=float(sigma),
        scan_sigma=float(max(scan_sigma, 1e-4)),
        wall_sigma=float(sig_wall),
        floor_slope=float(f_slope),
    )
