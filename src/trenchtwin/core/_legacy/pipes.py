"""Pipe detection inside a detected trench.

Pipes lie (roughly) parallel to the trench axis, so the cloud is looked at *along* the axis: every
point of a pipe then falls on the same circle of the cross-section plane.

Pipeline (:func:`detect_pipes`):

1. **Frame**: the trench axis is the 3-D direction of ``trench.centre_line`` (so a sloping floor and
   any yaw are handled), its slope corrected from the floor points themselves; ``u`` runs along it,
   ``v`` is the horizontal lateral coordinate (left of the axis direction) and ``w`` the coordinate
   perpendicular to both, i.e. the height above the floor plane. The floor is the plane ``w = 0``.
   Coordinates are recentred on the centre line, so UTM-like offsets cost no precision.
2. **Candidates**: points of ``trench.mask`` clearly above the floor. The floor layer is re-estimated
   from the points (its offset and its noise), the cut is a few noise sigmas above it. The
   candidate and fitting tolerances follow that estimate up to a 3 cm noise cap. This is a
   numerical guard, not a claim that pipes can be resolved at that noise level.
3. **Blobs**: in the ``(v, w)`` plane separate pipes are separate blobs; they are searched one blob
   at a time, so that a large circle through the tops of several neighbouring pipes cannot outscore
   the real ones.
4. **Circles, one at a time**: in each blob RANSAC (MSAC score) over 3-point circles in the
   ``(v, w)`` plane with the radius restricted to ``radius_range`` proposes a few distinct
   hypotheses. Each is refined by iterated gated least squares of the geometric circle, which also
   fits a small direction drift ``(d v / d u, d w / d u)`` of the axis (limited to a few degrees),
   and kept only when it is plausible: enough inliers, radius and position in range, an arc seen
   without gaps (a circle bridging two neighbouring pipes has a gap) and inliers spread along the
   axis. The best
   refined hypothesis wins, its points (a few sigmas wide band) are removed, and the search repeats
   until nothing credible is left.
5. **Extent**: start and end are the extreme inlier positions along the axis; an end that falls
   within a few centimetres of a trench end wall (the mask is inset from the walls) is snapped to the
   wall, since a pipe cannot be seen through the wall.

The pipes are returned sorted by lateral offset (``v`` of the axis midpoint); the lateral direction is
``cross(z, direction)`` of the returned pipes, and the direction follows ``trench.centre_line``
(start to end), so its sign is a convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

from .models import Pipe, PointCloud, Trench

__all__ = ["detect_pipes"]

_RANSAC_ITERS = 2000
_RANSAC_EVAL = 4000  # points used to score the hypotheses
_RANSAC_CHUNK = 250  # hypotheses scored per vectorised block
_RANSAC_TOP = 6  # distinct hypotheses refined per extraction
_FIT_EVAL = 2500  # points used by the refinement of one hypothesis (more are subsampled)
_MAX_DRIFT_RAD = math.radians(5.0)  # largest pipe/axis misalignment that is fitted
_MIN_SPAN_FRACTION = 0.25  # a pipe must cover this fraction of the trench length
_SIGMA_MAX = 0.03  # m, the scan noise the tolerances can follow (they scale with sigma up to here)
_ANGLE_BINS = 12
_MIN_ANGLE_BINS = 4  # >= 45..60 degrees of arc seen
_MAX_ARC_GAPS = 1  # empty stretches (>= 2 bins) allowed in the angular histogram: the unseen half
_U_BINS = 8
_MIN_U_BIN_FRACTION = 0.6
_CLUSTER_CELL_M = 0.02  # grid cell of the (v, w) occupancy map used to split the pipes into blobs
_RADIUS_SLACK = 0.1  # the fitted radius may exceed radius_range by this fraction
_SNAP_M = 0.15  # pipe ends this close to a trench end are snapped to it
_FLOOR_SEARCH = 0.15  # m, the floor layer is searched within this distance of w = 0
_FLOOR_BIN = 0.004  # m, histogram bin of the floor-layer search
_F_RESTING = 4.0  # F statistic below which the resting-on-the-floor cylinder is preferred


@dataclass(frozen=True)
class _Limits:
    """Thresholds shared by the circle search (all lengths in metres)."""

    min_inliers: int
    r_lo: float
    r_hi: float
    sigma: float  # scan noise
    tol_score: float  # hypothesis scoring band
    tol: float  # inlier band of a refined circle
    half_width: float  # of the trench
    length: float  # of the trench
    floor: float = 0.0  # level ``w`` of the floor layer


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def _mad_sigma(x: np.ndarray) -> float:
    """Robust standard deviation (1.4826 * MAD) of ``x``."""
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _axis_frame(centre_line: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Origin and orthonormal frame ``(axis, lateral, up)`` of the trench centre line.

    ``axis`` points from the first to the last centre-line sample (including the floor slope),
    ``lateral = cross(z, axis)`` is horizontal and ``up = cross(axis, lateral)`` is perpendicular to
    both; ``(axis, lateral, up)`` is right-handed.
    """
    cl = np.asarray(centre_line, dtype=np.float64)
    if cl.ndim != 2 or cl.shape[1] != 3 or len(cl) < 2 or not np.isfinite(cl).all():
        raise ValueError("trench.centre_line must be a finite (M, 3) array with M >= 2")
    origin = cl.mean(axis=0)
    chord = cl[-1] - cl[0]
    if np.linalg.norm(chord) < 1e-6:
        raise ValueError("trench.centre_line has zero length")
    _, _, vt = np.linalg.svd(cl - origin, full_matrices=False)
    axis = vt[0] if float(vt[0] @ chord) >= 0.0 else -vt[0]
    axis = axis / np.linalg.norm(axis)
    horiz = math.hypot(axis[0], axis[1])
    if horiz < 1e-6:
        raise ValueError("the trench axis must not be vertical")
    lateral = np.array([-axis[1], axis[0], 0.0]) / horiz
    up = np.cross(axis, lateral)
    return origin, axis, lateral, up


def _floor_slope(u: np.ndarray, w: np.ndarray) -> float:
    """Slope ``dw/du`` of the floor layer near ``w = 0`` (0.0 when it cannot be measured).

    Corrects the small error of the floor slope of ``trench.centre_line``: a trimmed least-squares
    line through the points close to the floor, with a shrinking window.
    """
    a = b = 0.0
    for win in (0.05, 0.04, 0.03, 0.03, 0.03):
        sel = np.abs(w - a - b * u) < win
        if int(sel.sum()) < 100 or float(np.ptp(u[sel])) < 0.5:
            return 0.0 if win == 0.05 else float(b)
        design = np.column_stack([np.ones(int(sel.sum())), u[sel]])
        coef, *_ = np.linalg.lstsq(design, w[sel], rcond=None)
        a, b = float(coef[0]), float(coef[1])
    return float(b) if abs(b) < math.tan(_MAX_DRIFT_RAD) else 0.0


def _floor_layer(w: np.ndarray) -> tuple[float, float]:
    """Offset and noise sigma of the floor layer, from candidate heights ``w`` around ``w = 0``.

    The layer is the densest height near ``w = 0`` (peak of a smoothed histogram). Its noise is
    measured on the points *below* the peak only: pipes lying on the floor add points above the
    layer and nothing below it, so a symmetric spread (or a window that grows with it) is
    inflated by them, which in turn raised the candidate cut until a small pipe at high noise
    was only seen by its crown. The one-sided MAD (median of ``m - w`` below ``m``, which is
    0.674 sigma for a Gaussian layer) is free of that contamination. ``(0.0, 0.005)`` when too
    few points are near the floor (a floor fully hidden by pipes).
    """
    near = w[np.abs(w) < _FLOOR_SEARCH]
    if near.size < 30:
        return 0.0, 0.005
    n_bins = round(2 * _FLOOR_SEARCH / _FLOOR_BIN)
    hist, edges = np.histogram(near, bins=n_bins, range=(-_FLOOR_SEARCH, _FLOOR_SEARCH))
    k = int(np.argmax(np.convolve(hist, [1.0, 2.0, 3.0, 2.0, 1.0], mode="same")))
    m = float(0.5 * (edges[k] + edges[k + 1]))
    sigma = 0.005
    for _ in range(3):
        below = m - near[(near < m) & (near > m - _FLOOR_SEARCH)]
        if below.size < 15:
            break
        sigma = max(float(1.4826 * np.median(below)), 0.002)
        # re-centre on the layer: symmetric window of +-1.5 sigma around the current level
        sel = near[np.abs(near - m) < max(1.5 * sigma, _FLOOR_BIN)]
        if sel.size < 10:
            break
        m = float(np.mean(sel))
    return m, max(sigma, 0.002)


def _blobs(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Connected blobs of the ``(v, w)`` occupancy map.

    Returns ``(labels, sizes)``: ``labels`` is an ``(N,)`` int array (1-based blob id of each
    point, 0 for none) and ``sizes[k]`` the number of points of blob ``k + 1``. Sparse points
    (floor noise, outliers) do not mark a cell, and one empty cell between occupied ones is bridged.
    """
    lo = q.min(axis=0)
    span = q.max(axis=0) - lo
    cell = max(_CLUSTER_CELL_M, math.sqrt(float(span[0] * span[1]) / 4_000_000) + 1e-9)
    nx, ny = int(span[0] / cell) + 1, int(span[1] / cell) + 1
    ij = np.minimum(np.floor((q - lo) / cell).astype(np.int64), [nx - 1, ny - 1])
    counts = np.bincount(ij[:, 0] * ny + ij[:, 1], minlength=nx * ny).reshape(nx, ny)
    grid = ndimage.binary_dilation(counts >= 2, structure=np.ones((3, 3), dtype=bool))
    cell_labels, n_blobs = ndimage.label(grid, structure=np.ones((3, 3), dtype=bool))
    labels = cell_labels[ij[:, 0], ij[:, 1]]
    return labels, np.bincount(labels, minlength=n_blobs + 1)[1:]


# --------------------------------------------------------------------------------------
# Circle fitting
# --------------------------------------------------------------------------------------
def _circumcircle(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Circles through point triples (rows of ``p1``, ``p2``, ``p3``): ``(cx, cy, r)``, NaN if collinear."""
    ax, ay = p1[:, 0], p1[:, 1]
    bx, by = p2[:, 0], p2[:, 1]
    cx, cy = p3[:, 0], p3[:, 1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    with np.errstate(divide="ignore", invalid="ignore"):
        a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
        ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
        r = np.hypot(ax - ux, ay - uy)
    bad = ~np.isfinite(r) | (np.abs(d) < 1e-12)
    ux[bad] = np.nan
    uy[bad] = np.nan
    r[bad] = np.nan
    return ux, uy, r


def _msac(dist: np.ndarray, tol: float) -> float:
    """MSAC score of signed distances: points within ``tol`` count, closer ones more."""
    return float(np.clip(1.0 - (dist / tol) ** 2, 0.0, None).sum())


def _ransac_circles(
    q: np.ndarray,
    rng: np.random.Generator,
    r_lo: float,
    r_hi: float,
    tol: float,
    bottom_min: float = -math.inf,
    half_width: float = math.inf,
) -> list[tuple[float, float, float]]:
    """Up to ``_RANSAC_TOP`` distinct circles ``(cv, cw, r)``, best MSAC score first.

    Hypotheses that no refinement could make plausible are dropped before scoring: a circle
    whose bottom lies below ``bottom_min`` (it would cut into the floor), whose centre is
    beyond ``half_width`` of the axis, or whose sample points lie on its lower half on average
    (a scan from above sees the top of a pipe, never its underside from within). Without this,
    at high noise (when neighbouring pipes merge into one blob) a huge circle through the
    crowns of two pipes outscores both pipes and fills the hypothesis list.
    """
    n = len(q)
    if n < 3:
        return []
    sub = q if n <= _RANSAC_EVAL else q[rng.choice(n, _RANSAC_EVAL, replace=False)]
    idx = rng.integers(0, len(sub), size=(_RANSAC_ITERS, 3))
    cx, cy, r = _circumcircle(sub[idx[:, 0]], sub[idx[:, 1]], sub[idx[:, 2]])
    with np.errstate(invalid="ignore"):
        ok = (
            np.isfinite(r)
            & (r >= 0.7 * r_lo)
            & (r <= 1.3 * r_hi)
            & (cy - r >= bottom_min)
            & (np.abs(cx) <= half_width)
            & ((sub[idx[:, 0], 1] + sub[idx[:, 1], 1] + sub[idx[:, 2], 1]) / 3.0 > cy)
        )
    scores = np.full(_RANSAC_ITERS, -1.0)
    for s in range(0, _RANSAC_ITERS, _RANSAC_CHUNK):
        keep = s + np.flatnonzero(ok[s : s + _RANSAC_CHUNK])
        if keep.size == 0:
            continue
        dist = (
            np.hypot(sub[None, :, 0] - cx[keep, None], sub[None, :, 1] - cy[keep, None])
            - r[keep, None]
        )
        scores[keep] = np.clip(1.0 - (dist / tol) ** 2, 0.0, None).sum(axis=1)
    out: list[tuple[float, float, float]] = []
    while len(out) < _RANSAC_TOP:
        k = int(np.argmax(scores))
        if scores[k] <= 0.0:
            break
        out.append((float(cx[k]), float(cy[k]), float(r[k])))
        near = np.hypot(cx - cx[k], cy - cy[k]) + np.abs(r - r[k]) < max(0.02, 0.5 * r[k])
        scores[near | ~ok] = -1.0  # non-maximum suppression
    return out


def _residuals(x: np.ndarray, q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Signed distance of ``(v, w)`` points to the cylinder ``x = (cv, cw, r, dv/du, dw/du)``."""
    return np.hypot(q[:, 0] - x[0] - x[3] * u, q[:, 1] - x[1] - x[4] * u) - x[2]


def _lm_cylinder(q: np.ndarray, u: np.ndarray, x0: np.ndarray, drift: bool) -> np.ndarray:
    """Geometric least-squares fit of the circle (and optionally its drift along ``u``)."""
    n_par = 5 if drift else 3

    def split(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dv, dw = q[:, 0] - p[0], q[:, 1] - p[1]
        if drift:
            dv = dv - p[3] * u
            dw = dw - p[4] * u
        return dv, dw

    def fun(p: np.ndarray) -> np.ndarray:
        dv, dw = split(p)
        return np.hypot(dv, dw) - p[2]

    def jac(p: np.ndarray) -> np.ndarray:
        dv, dw = split(p)
        rho = np.maximum(np.hypot(dv, dw), 1e-12)
        jac_m = np.empty((len(q), n_par))
        jac_m[:, 0] = -dv / rho
        jac_m[:, 1] = -dw / rho
        jac_m[:, 2] = -1.0
        if drift:
            jac_m[:, 3] = -dv / rho * u
            jac_m[:, 4] = -dw / rho * u
        return jac_m

    sol = least_squares(fun, x0[:n_par], jac=jac, method="lm", max_nfev=200)
    out = np.zeros(5)
    out[:n_par] = sol.x
    return out


def _sane(x: np.ndarray, r_bounds: tuple[float, float]) -> bool:
    """True when the fitted parameters are finite and the radius is within ``r_bounds``."""
    return bool(np.all(np.isfinite(x)) and r_bounds[0] <= x[2] <= r_bounds[1])


def _refine_cylinder(
    q: np.ndarray,
    u: np.ndarray,
    circle: tuple[float, float, float],
    tol: float,
    r_bounds: tuple[float, float],
) -> np.ndarray | None:
    """Iterated gated fit starting from a RANSAC circle.

    Returns the parameters ``(cv, cw, r, dv/du, dw/du)`` or ``None`` if the fit collapses or its
    radius leaves ``r_bounds``. The drift is only fitted when the inliers span the axis well.
    """
    x = np.array([circle[0], circle[1], circle[2], 0.0, 0.0])
    inl = np.zeros(len(q), dtype=bool)
    schedule = (2.0, 1.5, 1.2, 1.0, 1.0, 1.0, 1.0)
    for k, factor in enumerate(schedule):
        inl_new = np.abs(_residuals(x, q, u)) < factor * tol
        if int(inl_new.sum()) < 8:
            return None
        use_drift = k >= 1 and float(np.ptp(u[inl_new])) > 0.5
        x_new = _lm_cylinder(q[inl_new], u[inl_new], x, use_drift)
        if not _sane(x_new, r_bounds):
            return None
        if use_drift and max(abs(x_new[3]), abs(x_new[4])) > math.tan(_MAX_DRIFT_RAD):
            x_new = _lm_cylinder(q[inl_new], u[inl_new], x, False)
            if not _sane(x_new, r_bounds):
                return None
        converged = k >= 3 and np.array_equal(inl_new, inl) and np.abs(x_new - x).max() < 1e-5
        x, inl = x_new, inl_new
        if converged:
            break
    return x


def _seen_from_above(q: np.ndarray, u: np.ndarray, x: np.ndarray) -> bool:
    """True when the inliers lie on the upper half of the circle on average (seen from above)."""
    return bool(len(q) > 0 and float(np.mean(q[:, 1] - x[1] - x[4] * u)) > 0.0)


def _coverage_ok(q: np.ndarray, u: np.ndarray, x: np.ndarray, length: float) -> bool:
    """True when the inliers see a gap-free arc and cover enough of the axis to be a pipe."""
    if len(q) < 3:
        return False
    ang = np.arctan2(q[:, 1] - x[1] - x[4] * u, q[:, 0] - x[0] - x[3] * u)
    bins = np.minimum(
        ((ang + math.pi) / (2.0 * math.pi) * _ANGLE_BINS).astype(int), _ANGLE_BINS - 1
    )
    seen = np.bincount(bins, minlength=_ANGLE_BINS) >= max(3, 0.01 * len(q))
    if int(seen.sum()) < _MIN_ANGLE_BINS:
        return False
    # empty stretches of >= 2 bins around the circle: the unseen half, but nothing else
    empty = np.roll(~seen, -int(np.argmax(seen)))  # start the circle at an occupied bin
    runs, run = [], 0
    for e in empty:
        if e:
            run += 1
        else:
            runs.append(run)
            run = 0
    runs.append(run)
    if sum(1 for r in runs if r >= 2) > _MAX_ARC_GAPS:
        return False
    lo, hi = float(u.min()), float(u.max())
    if hi - lo < _MIN_SPAN_FRACTION * length:
        return False
    ub = np.minimum(((u - lo) / (hi - lo) * _U_BINS).astype(int), _U_BINS - 1)
    return int((np.bincount(ub, minlength=_U_BINS) > 0).sum()) >= _MIN_U_BIN_FRACTION * _U_BINS


def _best_cylinder(
    q: np.ndarray, u: np.ndarray, rng: np.random.Generator, lim: _Limits
) -> tuple[np.ndarray, np.ndarray] | None:
    """Best plausible cylinder among the RANSAC hypotheses of the points ``(q, u)``.

    Returns ``(params, inlier mask over q)`` or ``None`` when no hypothesis is credible.
    """
    r_bounds = (0.5 * lim.r_lo, 2.0 * lim.r_hi)
    if len(q) > _FIT_EVAL:
        fit_idx = rng.choice(len(q), _FIT_EVAL, replace=False)
    else:
        fit_idx = np.arange(len(q))
    best: tuple[float, np.ndarray] | None = None
    bottom_min = lim.floor - max(0.05, 4.0 * lim.sigma)
    circles = _ransac_circles(
        q, rng, lim.r_lo, lim.r_hi, lim.tol_score, bottom_min, lim.half_width + 0.05
    )
    for circle in circles:
        x = _refine_cylinder(q[fit_idx], u[fit_idx], circle, lim.tol, r_bounds)
        if x is None:
            continue
        x = _prefer_resting(x, q[fit_idx], u[fit_idx], lim, r_bounds)
        # the subsample found the shape; the final inlier set uses every point
        inl = np.abs(_residuals(x, q, u)) < lim.tol
        r = float(x[2])
        plausible = (
            int(inl.sum()) >= lim.min_inliers
            and (1.0 - _RADIUS_SLACK) * lim.r_lo <= r <= (1.0 + _RADIUS_SLACK) * lim.r_hi
            and abs(x[0]) <= lim.half_width + 0.05
            and x[1] - r >= bottom_min
            and _seen_from_above(q[inl], u[inl], x)
            and _coverage_ok(q[inl], u[inl], x, lim.length)
        )
        if not plausible:
            continue
        score = _msac(_residuals(x, q, u), lim.tol_score)
        if best is None or score > best[0]:
            best = (score, x)
    if best is None:
        return None
    x = best[1]
    return x, np.abs(_residuals(x, q, u)) < lim.tol


def _lm_resting(q: np.ndarray, u: np.ndarray, x0: np.ndarray, floor: float) -> np.ndarray:
    """Least-squares cylinder resting on the floor plane ``w = floor`` (axis at ``floor + r``).

    Parameters ``(cv, r, dv/du)``; returned in the full layout ``(cv, cw, r, dv/du, dw/du)``.
    """

    def split(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return q[:, 0] - p[0] - p[2] * u, q[:, 1] - floor - p[1]

    def fun(p: np.ndarray) -> np.ndarray:
        dv, dw = split(p)
        return np.hypot(dv, dw) - p[1]

    def jac(p: np.ndarray) -> np.ndarray:
        dv, dw = split(p)
        rho = np.maximum(np.hypot(dv, dw), 1e-12)
        return np.column_stack([-dv / rho, -dw / rho - 1.0, -dv / rho * u])

    p0 = np.array([x0[0], x0[2], x0[3]])
    sol = least_squares(fun, p0, jac=jac, method="lm", max_nfev=200)
    cv, r, dv = sol.x
    return np.array([cv, floor + r, r, dv, 0.0])


def _prefer_resting(
    x: np.ndarray, q: np.ndarray, u: np.ndarray, lim: _Limits, r_bounds: tuple[float, float]
) -> np.ndarray:
    """The cylinder resting on the floor instead of the free fit ``x`` when the data allow it.

    The circle search sees only points a few noise sigmas above the floor layer. At high noise
    a small pipe on the floor is then seen by its crown alone, and a free circle through a cap
    cannot tell its radius from its centre height (a DN110 came out 80-195 mm at 20 mm noise).
    Most pipes rest on the floor (or its bedding), so the nested model "bottom on the floor
    plane" is tested against the free fit on the same inliers with an F test: unless the free
    fit explains the arc significantly better (a pipe clearly hanging or bedded below the
    floor, seen well enough to show it), the resting fit is used.
    """
    inl = np.abs(_residuals(x, q, u)) < lim.tol
    n = int(inl.sum())
    drift = bool(x[3] != 0.0 or x[4] != 0.0)
    p_free, p_rest = (5, 3) if drift else (3, 2)
    if n <= p_free + 2:
        return x
    xr = _lm_resting(q[inl], u[inl], x, lim.floor)
    if not drift:
        xr[3] = 0.0
    if not _sane(xr, r_bounds) or abs(xr[3]) > math.tan(_MAX_DRIFT_RAD):
        return x
    rss_free = float(np.sum(_residuals(x, q[inl], u[inl]) ** 2))
    rss_rest = float(np.sum(_residuals(xr, q[inl], u[inl]) ** 2))
    if rss_free <= 0.0:
        return x
    f_stat = ((rss_rest - rss_free) / (p_free - p_rest)) / (rss_free / (n - p_free))
    return xr if f_stat < _F_RESTING else x


def _make_pipe(
    x: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    u_range: tuple[float, float],
) -> tuple[float, Pipe]:
    """Build the :class:`Pipe` of fitted parameters ``x`` and its inlier points ``(q, u)``.

    Returns ``(lateral offset, pipe)``. The ends are the extreme inlier positions along the axis
    (0.1 / 99.9 percentiles), snapped to the trench ends when within ``_SNAP_M``.
    """
    origin, axis, lateral, up = frame
    u_min, u_max = u_range
    lo, hi = (float(c) for c in np.percentile(u, [0.1, 99.9]))
    snap = max(_SNAP_M, 0.02 * (u_max - u_min))
    if lo - u_min < snap:
        lo = u_min
    if u_max - hi < snap:
        hi = u_max

    def point(u_val: float) -> np.ndarray:
        return origin + axis * u_val + lateral * (x[0] + x[3] * u_val) + up * (x[1] + x[4] * u_val)

    start, end = point(lo), point(hi)
    mid = 0.5 * (start + end)
    res = _residuals(x, q, u)
    pipe = Pipe(
        axis_point=mid,
        direction=(end - start) / np.linalg.norm(end - start),
        radius=float(x[2]),
        start=start,
        end=end,
        n_inliers=len(q),
        rms_error=float(math.sqrt(float(np.mean(res * res)))),
    )
    return float((mid - origin) @ lateral), pipe


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def detect_pipes(
    cloud: PointCloud,
    trench: Trench,
    min_inliers: int = 150,
    radius_range: tuple[float, float] = (0.02, 0.3),
    max_pipes: int = 6,
    seed: int = 0,
) -> list[Pipe]:
    """Find the straight pipes lying in a detected trench.

    The pipes are assumed to run roughly along the trench axis (a misalignment of up to a few
    degrees is fitted). Only the points of ``trench.mask`` that stand clearly above the floor are
    used, so the floor itself and the walls never reach the circle search. Units are those of the
    cloud (metres); any yaw and UTM-like offsets are fine.

    Args:
        cloud: the point cloud ``trench`` was detected in.
        trench: result of :func:`trenchtwin.trench.detect_trench` on ``cloud``.
        min_inliers: minimum number of points on a pipe surface for it to count.
        radius_range: ``(min, max)`` pipe radius in metres; a fitted radius may exceed it by 10 %.
        max_pipes: stop after this many pipes (the ones with the most points are found first).
        seed: seed of the RANSAC sampling (the result is deterministic).

    Returns:
        A list of :class:`Pipe` sorted by lateral offset (``v`` of the axis midpoint, with the
        lateral direction ``cross(z, direction)``). ``direction`` follows ``trench.centre_line``
        (start to end, so its sign is a convention); ``start``/``end`` are the axis end points,
        snapped to the trench end walls when within 15 cm of them; ``axis_point`` is the midpoint;
        ``n_inliers`` and ``rms_error`` describe the circle fit. An empty list means no pipes.

    Raises:
        ValueError: on malformed input (shapes, ``radius_range``, ``min_inliers``).
    """
    pts = np.asarray(cloud.points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"cloud.points must have shape (N, 3), got {pts.shape}")
    mask = np.asarray(trench.mask, dtype=bool)
    if mask.shape != (len(pts),):
        raise ValueError(f"trench.mask must have shape ({len(pts)},), got {mask.shape}")
    r_lo, r_hi = float(radius_range[0]), float(radius_range[1])
    if not (0.0 < r_lo < r_hi and math.isfinite(r_hi)):
        raise ValueError("radius_range must satisfy 0 < min < max")
    if min_inliers < 3:
        raise ValueError("min_inliers must be >= 3")
    if max_pipes <= 0:
        return []

    origin, axis, lateral, up = _axis_frame(trench.centre_line)
    sel = np.flatnonzero(mask & np.isfinite(pts).all(axis=1))
    if sel.size < min_inliers:
        return []
    rel = pts[sel] - origin
    # tilt the frame about the lateral axis so that the floor of the points is the plane w = 0
    slope = _floor_slope(rel @ axis, rel @ up)
    axis = (axis + slope * up) / math.hypot(1.0, slope)
    up = np.cross(axis, lateral)
    u, v, w = rel @ axis, rel @ lateral, rel @ up
    cl_u = (np.asarray(trench.centre_line, dtype=np.float64) - origin) @ axis
    u_range = (float(cl_u.min()), float(cl_u.max()))

    # ---- candidates: points above the floor layer ---------------------------------------------
    floor_off, sigma = _floor_layer(w)
    sigma_c = min(sigma, _SIGMA_MAX)  # guard against a garbage estimate; tolerances follow it
    above = w > floor_off + max(3.0 * sigma_c, 0.012)
    if int(above.sum()) < min_inliers:
        return []
    q = np.column_stack([v[above], w[above]])
    uu = u[above]
    lim = _Limits(
        min_inliers=min_inliers,
        r_lo=r_lo,
        r_hi=r_hi,
        sigma=sigma,
        tol_score=max(1.5 * sigma_c, 0.005),
        tol=max(2.5 * sigma_c, 0.006),
        half_width=0.5 * float(trench.width),
        length=u_range[1] - u_range[0],
        floor=floor_off,
    )
    tol_remove = max(3.5 * sigma_c, 0.01)

    # ---- circles, blob by blob, one pipe at a time ----------------------------------------------
    rng = np.random.default_rng(seed)
    labels, sizes = _blobs(q)
    found: list[tuple[float, Pipe]] = []
    for blob in np.argsort(-sizes, kind="stable"):  # biggest blob first
        remaining = np.flatnonzero(labels == blob + 1)
        while len(found) < max_pipes and remaining.size >= min_inliers:
            best = _best_cylinder(q[remaining], uu[remaining], rng, lim)
            if best is None:
                break  # nothing credible is left in this blob
            x, inl = best
            members = remaining[inl]
            found.append(
                _make_pipe(x, q[members], uu[members], (origin, axis, lateral, up), u_range)
            )
            gone = np.abs(_residuals(x, q[remaining], uu[remaining])) < tol_remove
            remaining = remaining[~gone]
    found.sort(key=lambda item: item[0])
    return [pipe for _, pipe in found]
