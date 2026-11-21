"""Pipe detection inside a detected trench.

Pipes run along the trench or cross it at a shallow angle, so the cloud is looked at *along* the
axis (or along a sheared direction): every point of a pipe then falls on the same circle of the
cross-section plane. Crossings steeper than about 35 deg (pipes across the trench) are not
detected.

Pipeline (:func:`detect_pipes`):

1. **Frame**: the trench axis is the 3-D direction of ``trench.centre_line`` (so a sloping floor and
   any yaw are handled), its slope corrected from the floor points themselves; ``u`` runs along it,
   ``v`` is the horizontal lateral coordinate (left of the axis direction) and ``w`` the coordinate
   perpendicular to both, i.e. the height above the floor plane. The floor is the plane ``w = 0``.
   Coordinates are recentred on the centre line, so UTM-like offsets cost no precision.
2. **Candidates**: points of ``trench.mask`` clearly above the floor. The floor layer is re-estimated
   from the points (its offset and its noise), the cut is a few noise sigmas above it. The
   fitting tolerances follow the smaller of that estimate and the scan noise the caller gives (on
   a rough floor the layer's spread is mostly roughness), up to a 3 cm noise cap. This is a
   numerical guard, not a claim that pipes can be resolved at that noise level.
3. **Blobs**: in the ``(v, w)`` plane separate pipes are separate blobs; they are searched one blob
   at a time, so that a large circle through the tops of several neighbouring pipes cannot outscore
   the real ones.
4. **Circles, one at a time**: in each blob RANSAC (MSAC score) over 3-point circles in the
   ``(v, w)`` plane with the radius restricted to ``radius_range`` proposes a few distinct
   hypotheses. A pipe that crosses the trench obliquely (a house connection) is smeared along
   ``v`` in that view, so the cross-section is also sheared by the lateral drift (up to 35 deg)
   that makes the candidates most concentrated, and searched again. Each hypothesis is refined
   by iterated gated least squares of the cylinder (distance measured perpendicular to its axis),
   which also fits the direction drift ``(d v / d u, d w / d u)``, and kept only when it is
   plausible: enough inliers, radius and position in range, an arc seen without gaps (a circle
   bridging two neighbouring pipes has a gap), inliers spread along the axis and a low radial
   RMS error. When the noise
   is a sizeable fraction of the radius only the crown clears the candidate cut; the cylinder
   resting on the local floor is then preferred unless the free fit has clearly more support.
   The best refined hypothesis wins, its points (a few sigmas wide band) are removed, and the
   search repeats until nothing credible is left. Fits that interpenetrate a better-supported
   one (fragments of an oblique pipe) are dropped at the end.
5. **Extent**: start and end are the extreme inlier positions along the axis; an end that falls
   within a few centimetres of a trench end wall (the mask is inset from the walls) is snapped to the
   wall, since a pipe cannot be seen through the wall.

The pipes are returned sorted by lateral offset (``v`` of the axis midpoint); the lateral direction is
``cross(z, direction)`` of the returned pipes, and the direction follows ``trench.centre_line``
(start to end), so its sign is a convention.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.optimize import leastsq

from .models import Pipe, PointCloud, Trench

__all__ = ["detect_pipes"]

_RANSAC_ITERS = 2000
_GROW_MAX_RMS = 0.026  # m, residual limit of a piece grown from its neighbour's fit
_RANSAC_EVAL = 4000  # points used to score the hypotheses
_RANSAC_CHUNK = 250  # hypotheses scored per vectorised block
_RANSAC_TOP = 6  # distinct hypotheses refined per extraction
_SEARCH_RUNS = 4  # random streams the search runs on; the best run is kept (see _search)
_STRETCH_M = 2.0  # m, longest stretch a long trench is searched again over (_search_stretches)
_MAX_UNDERSIDE = 0.1  # share of inliers a pipe may have over 30 deg below its equator
_FIT_EVAL = 2500  # points used by the refinement of one hypothesis (more are subsampled)
_MAX_DRIFT_RAD = math.radians(15.0)  # largest vertical pipe/floor misalignment that is fitted
_MAX_CROSSING_RAD = math.radians(35.0)  # largest horizontal pipe/axis angle that is fitted
_MIN_SPAN_FRACTION = 0.25  # a pipe must cover this fraction of the trench length
_MIN_STRETCH_SPAN = 0.5  # a piece of a long pipe must cover this fraction of its stretch
_SIGMA_MAX = 0.03  # m, the scan noise the tolerances can follow (they scale with sigma up to here)
_MAX_RMS_ERROR_M = 0.020
_STRICT_MAX_RMS_ERROR_M = 0.017
_ANGLE_BINS = 12
_MIN_ANGLE_BINS = 4  # >= 45..60 degrees of arc seen
_MAX_ARC_GAPS = 1  # empty stretches (>= 2 bins) allowed in the angular histogram: the unseen half
_CROWN_BINS = (8, 9)  # angle bins 60..120 degrees: the crown, which a scan from above sees
_U_BINS = 8
_MIN_U_BIN_FRACTION = 0.6
_U_BIN_DENSITY = 0.25  # a stretch counts as seen with this fraction of the mean inliers per bin
_CLUSTER_CELL_M = 0.02  # grid cell of the (v, w) occupancy map used to split the pipes into blobs
_RADIUS_SLACK = 0.1  # the fitted radius may exceed radius_range by this fraction
_SNAP_M = 0.15  # pipe ends this close to a trench end are snapped to it
_FLOOR_SEARCH = 0.15  # m, the floor layer is searched within this distance of w = 0
_FLOOR_BIN = 0.004  # m, histogram bin of the floor-layer search
_FLOOR_PEAK_FRACTION = 0.4  # the floor peak must reach this fraction of the densest height
_SHEAR_DEG = np.arange(-35.0, 35.01, 1.25)  # drifts tried for an oblique pipe (0 included)
_SHEAR_MIN_RAD = math.radians(1.0)  # a zero drift is the axis-aligned view itself
_SHEAR_CELL_M = 0.01  # occupancy cell of the shear search
_SHEAR_EVAL = 20_000  # points used by the shear search (evenly thinned)
_GATE_SCHEDULE = (2.0, 1.5, 1.2, 1.0, 1.0, 1.0, 1.0)  # refinement gates, in units of tol
_TIGHT_SCHEDULE = (1.0,) * 7  # gates of the retry that stays on its hypothesis
_RUNAWAY_RADIUS = 2.0  # a fit is abandoned once its radius is this times the largest kept one
_REST_SLACK = 0.03  # the resting cylinder is used unless the free one has > 3 % more support
_BEDDING_TOL = 0.02  # m, a free fit whose bottom is this close to the floor is taken as resting
_DENSITY_CELL_M = 0.1  # cell of the floor occupancy grid that measures the scan density
_MIN_SUPPORT = 0.5  # a pipe returns at least this fraction of the points its arc should
_FOLLOW_GAIN = 1.1  # pipes bending with the floor relief must explain this much more
_ARC_SLICE_M = 0.05  # slices across the axis in which the inliers must follow the arc
_ARC_POWER = 1.4  # the arc test applies when the predicted heights spread over this many sigmas
_MIN_ARC_SLOPE = 0.3  # inlier heights follow the predicted ones with at least this slope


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
    span: float = _MIN_SPAN_FRACTION  # fraction of ``length`` a pipe must cover
    strict_support: bool = False
    station_support: bool = False  # require the station support of strict_support only
    floor: float = 0.0  # level ``w`` of the floor layer
    floor_pts: np.ndarray | None = None  # (M, 3) ``(v, w, u)`` of floor-layer points (subsample)
    cut: float = -math.inf  # level ``w`` above which points are candidates
    density: float = 0.0  # points per m^2 of the visible floor (0: unknown)
    # (u, height) of the floor's relief along the trench, about its line (None: straight)
    relief: tuple[np.ndarray, np.ndarray] | None = None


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

    ``axis`` is the direction of the least-squares line through the centre-line samples
    (including the floor slope), pointing from the first towards the last, ``lateral = cross(z, axis)`` is horizontal and ``up = cross(axis, lateral)`` is perpendicular to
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


def _floor_layer(w: np.ndarray, search: float = _FLOOR_SEARCH) -> tuple[float, float]:
    """Offset and noise sigma of the floor layer, from candidate heights ``w`` around ``w = 0``.

    The layer is the lowest dense height near ``w = 0`` (the lowest peak of a smoothed histogram
    that reaches ``_FLOOR_PEAK_FRACTION`` of the highest one). Its noise is
    measured on the points *below* the peak only: pipes lying on the floor add points above the
    layer and nothing below it, so a symmetric spread (or a window that grows with it) is
    inflated by them, which in turn raised the candidate cut until a small pipe at high noise
    was only seen by its crown. The one-sided MAD (median of ``m - w`` below ``m``, which is
    0.674 sigma for a Gaussian layer) is free of that contamination. ``(0.0, 0.005)`` when too
    few points are near the floor (a floor fully hidden by pipes).

    ``search`` is the half height of the window around ``w = 0``. A caller whose centre line
    already lies on a measured floor passes a few noise sigmas: in a slot trench a large pipe
    fills most of the width, its flanks (near-vertical, so dense in ``w``) out-dense the
    strips of floor beside it many times, and a wide window put the floor on the pipe's
    equator (a DN200 in a 0.27 m trench came out DN100).
    """
    near = w[np.abs(w) < search]
    if near.size < 30:
        return 0.0, 0.005
    n_bins = max(1, round(2 * search / _FLOOR_BIN))
    hist, edges = np.histogram(near, bins=n_bins, range=(-search, search))
    sm = np.convolve(hist, [1.0, 2.0, 3.0, 2.0, 1.0], mode="same")
    # the floor is the lowest surface: start at the lowest bin that reaches a good fraction of
    # the highest peak and climb to the top of that peak (a few bins of look-ahead step over
    # noise wiggles). Pipes covering most of a narrow floor can out-dense it, so the plain
    # argmax put the "floor" on the pipes.
    k = int(np.flatnonzero(sm >= _FLOOR_PEAK_FRACTION * sm.max())[0])
    while True:
        ahead = sm[k + 1 : k + 4]
        if ahead.size == 0 or ahead.max() <= sm[k]:
            break
        k = k + 1 + int(np.argmax(ahead))
    m = float(0.5 * (edges[k] + edges[k + 1]))
    sigma = 0.005
    for _ in range(3):
        below = m - near[(near < m) & (near > m - search)]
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
    crowns of two pipes outscores both pipes and fills the hypothesis list. Nor is a circle
    with more points in its core than on its rim kept: seen from outside a pipe is a hollow
    shell, and :func:`_encloses_material` drops such a fit later on. On OpenTrench3D such
    circles, through the mixed material of a bank, took the place of the pipes beside it.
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
    sv, sw = np.ascontiguousarray(sub[:, 0]), np.ascontiguousarray(sub[:, 1])
    inv_tol = 1.0 / tol
    for s in range(0, _RANSAC_ITERS, _RANSAC_CHUNK):
        keep = s + np.flatnonzero(ok[s : s + _RANSAC_CHUNK])
        if keep.size == 0:
            continue
        # MSAC score of every hypothesis in the block, in place (one (hyps, points) buffer):
        # sum over points of max(0, 1 - ((|p - c| - r) / tol)^2)
        d = sv[None, :] - cx[keep, None]
        dw = sw[None, :] - cy[keep, None]
        d *= d
        dw *= dw
        d += dw
        np.sqrt(d, out=d)
        d -= r[keep, None]
        core = np.count_nonzero(d < -np.maximum(0.3 * r[keep], 2.0 * tol)[:, None], axis=1)
        d *= inv_tol
        d *= d
        np.subtract(1.0, d, out=d)
        np.maximum(d, 0.0, out=d)
        scores[keep] = d.sum(axis=1)
        enclosing = keep[core > scores[keep]]
        ok[enclosing] = False
        scores[enclosing] = -1.0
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
    """Signed distance of ``(v, w)`` points to the cylinder ``x = (cv, cw, r, dv/du, dw/du)``.

    The distance is measured perpendicular to the axis, not in the ``u = const`` slice: a pipe that
    runs obliquely across the trench (lateral drift ``a = dv/du``) cuts the slice in an ellipse
    whose lateral half-axis is ``r * sqrt(1 + a^2)``, so the lateral offset is scaled back by
    ``1 / sqrt(1 + a^2)`` (exact for a horizontal axis; the vertical drift is a few per cent at
    most and its effect is second order).
    """
    s = 1.0 / math.sqrt(1.0 + float(x[3]) ** 2)
    return np.hypot(s * (q[:, 0] - x[0] - x[3] * u), q[:, 1] - x[1] - x[4] * u) - x[2]


def _foot(x: np.ndarray, q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The points ``(v, w)`` moved along the radius onto the surface of the cylinder ``x``
    (see :func:`_residuals`): where on it each point lies, whatever its own scatter."""
    s = 1.0 / math.sqrt(1.0 + float(x[3]) ** 2)
    dv, dw = s * (q[:, 0] - x[0] - x[3] * u), q[:, 1] - x[1] - x[4] * u
    scale = x[2] / np.maximum(np.hypot(dv, dw), 1e-12)
    return np.column_stack([x[0] + x[3] * u + dv * scale / s, x[1] + x[4] * u + dw * scale])


def _lm(
    fun: Callable[[np.ndarray], np.ndarray],
    jac: Callable[[np.ndarray], np.ndarray],
    p0: np.ndarray,
) -> np.ndarray:
    """Levenberg-Marquardt (MINPACK ``lmder``) least squares of ``fun`` from ``p0``.

    The same call, tolerances and scaling as ``least_squares(fun, p0, jac=jac, method="lm",
    max_nfev=200)`` in SciPy 1.16 or later and the same result, without that function's
    per-call wrapping and its extra Jacobian evaluation: 0.39 against 0.45 ms for a typical
    700-point fit. Before 1.16 ``least_squares`` scaled the parameters by a fixed unit instead
    of by the Jacobian, so the fits depended on the SciPy installed; these do not.
    """
    return np.asarray(
        leastsq(fun, p0, Dfun=jac, full_output=True, ftol=1e-8, xtol=1e-8, gtol=1e-8, maxfev=200)[0]
    )


class _RunawayFit(Exception):
    """The radius of a least-squares fit ran past its limit (see :func:`_lm_cylinder`)."""


def _lm_cylinder(
    q: np.ndarray, u: np.ndarray, x0: np.ndarray, drift: bool, r_max: float = math.inf
) -> np.ndarray:
    """Geometric least-squares fit of the circle (and optionally its drift along ``u``).

    Points that do not lie on an arc (a slice of floor or wall) pull the circle towards a
    straight line: its radius grows without bound, to tens of metres, and the fit runs to its
    evaluation limit (on the seven OpenTrench3D scans 51 of 3951 fits used over 100 evaluations
    and 346 of the 1134 ms spent fitting). Once the radius passes ``r_max`` the fit is abandoned
    and the parameters are NaN, which :func:`_sane` rejects as it would the radius. No fit of a
    cylinder that was kept there went above 0.61 of the largest radius kept.
    """
    n_par = 5 if drift else 3
    # MINPACK asks for the Jacobian at the point it has just evaluated: the terms of the last
    # evaluation are kept for it (the same arithmetic, so the same result)
    last_p = [b""]  # the parameters' bytes: an exact match, cheaper to test than the arrays
    last: list[np.ndarray] = []

    def terms(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        key = p.tobytes()
        if key == last_p[0]:
            return last[0], last[1], last[2], float(last[3]), last[4]
        dv, dw = q[:, 0] - p[0], q[:, 1] - p[1]
        s = 1.0
        if drift:
            dv = dv - p[3] * u
            dw = dw - p[4] * u
            s = 1.0 / math.sqrt(1.0 + float(p[3]) ** 2)
        dvs = s * dv
        dist = np.hypot(dvs, dw)
        last_p[0] = key
        last[:] = [dv, dw, dvs, np.float64(s), dist]
        return dv, dw, dvs, s, dist

    def fun(p: np.ndarray) -> np.ndarray:
        if p[2] > r_max:
            raise _RunawayFit
        return terms(p)[4] - p[2]

    def jac(p: np.ndarray) -> np.ndarray:
        dv, dw, dvs, s, dist = terms(p)
        rho = np.maximum(dist, 1e-12)
        jac_m = np.empty((len(q), n_par))
        jac_m[:, 0] = -s * dvs / rho
        jac_m[:, 1] = -dw / rho
        jac_m[:, 2] = -1.0
        if drift:
            # d(s * dv)/da = -s u - a s^3 dv  (s = (1 + a^2)^-1/2, dv = v - cv - a u)
            jac_m[:, 3] = dvs * (-s * u - p[3] * s**3 * dv) / rho
            jac_m[:, 4] = -dw / rho * u
        return jac_m

    try:
        sol = _lm(fun, jac, x0[:n_par])
    except _RunawayFit:
        return np.full(5, np.nan)
    out = np.zeros(5)
    out[:n_par] = sol
    return out


def _drift_too_large(x: np.ndarray) -> bool:
    """True when the axis of ``x`` turns further from the trench axis than is fitted."""
    return bool(abs(x[3]) > math.tan(_MAX_CROSSING_RAD) or abs(x[4]) > math.tan(_MAX_DRIFT_RAD))


def _sane(x: np.ndarray, r_bounds: tuple[float, float]) -> bool:
    """True when the fitted parameters are finite and the radius is within ``r_bounds``."""
    return bool(np.all(np.isfinite(x)) and r_bounds[0] <= x[2] <= r_bounds[1])


def _bottom_min(lim: _Limits) -> float:
    """Lowest level ``w`` a fitted cylinder's bottom may reach: lower, it cuts into the floor."""
    return lim.floor - max(0.05, 4.0 * lim.sigma)


def _within_limits(
    x: np.ndarray, residuals: np.ndarray, lim: _Limits, max_rms: float | None = None
) -> bool:
    """The search's limits on where a cylinder ``x`` lies and how closely it fits: within the
    trench's width, its bottom not cutting into the floor (:func:`_bottom_min`), and the
    residuals of its inliers among the candidates (``residuals``) within the surface-fit limit.
    """
    inl = np.abs(residuals) < lim.tol
    if max_rms is None:
        max_rms = _STRICT_MAX_RMS_ERROR_M if lim.strict_support else _MAX_RMS_ERROR_M
    max_mean_square = max_rms**2
    return bool(
        abs(x[0]) <= lim.half_width + 0.05
        and x[1] - x[2] >= _bottom_min(lim)
        # A noisy floor may widen the search, but cannot justify a poor surface fit.
        and inl.any()
        and np.mean(residuals[inl] ** 2) <= max_mean_square
    )


def _refine_cylinder(
    q: np.ndarray,
    u: np.ndarray,
    circle: tuple[float, float, float],
    tol: float,
    r_bounds: tuple[float, float],
    shear: float = 0.0,
    schedule: tuple[float, ...] = _GATE_SCHEDULE,
) -> np.ndarray | None:
    """Iterated gated fit starting from a RANSAC circle.

    Returns the parameters ``(cv, cw, r, dv/du, dw/du)`` or ``None`` if the fit collapses or its
    radius leaves ``r_bounds``. The drift is only fitted when the inliers span the axis well.
    ``shear`` is the lateral drift the circle was found under (see :func:`_best_shear`); the
    fit then starts from that direction instead of the trench axis. ``schedule`` is the gate
    (in units of ``tol``) of each iteration; it starts wide so that a rough hypothesis can
    still collect its whole arc.
    """
    x = np.array([circle[0], circle[1], circle[2], shear, 0.0])
    inl = np.zeros(len(q), dtype=bool)
    r_max = _RUNAWAY_RADIUS * r_bounds[1]
    for k, factor in enumerate(schedule):
        inl_new = np.abs(_residuals(x, q, u)) < factor * tol
        if int(inl_new.sum()) < 8:
            return None
        use_drift = (k >= 1 or shear != 0.0) and float(np.ptp(u[inl_new])) > 0.5
        x_new = _lm_cylinder(q[inl_new], u[inl_new], x, use_drift, r_max)
        if not _sane(x_new, r_bounds):
            return None
        if use_drift and _drift_too_large(x_new):
            x_new = _lm_cylinder(q[inl_new], u[inl_new], x, False, r_max)
            if not _sane(x_new, r_bounds):
                return None
        converged = k >= 3 and np.array_equal(inl_new, inl) and np.abs(x_new - x).max() < 1e-5
        x, inl = x_new, inl_new
        if converged:
            break
    return x


def _coverage_ok(
    q: np.ndarray,
    u: np.ndarray,
    x: np.ndarray,
    length: float,
    width: float = math.inf,
    span: float = _MIN_SPAN_FRACTION,
) -> bool:
    """True when the inliers see a gap-free arc and cover enough of the axis to be a pipe.

    A pipe crossing the trench at an angle is only visible between the side walls, over
    ``width / tan(angle)`` of the axis at most, so the span it must cover is a fraction
    (``span``) of that or of the trench ``length``, whichever is shorter. Over that span a pipe
    returns points evenly: most stretches of it must hold a quarter of the mean count. A cylinder
    fitted through a pipe that crosses more steeply than the shear search follows collects
    its inliers in a few dense clumps (where the two surfaces meet), with a thin scatter
    between them that alone would pass a plain occupancy test. The arc must include the
    crown: a scan of an open trench looks down on a pipe, so its top is the part it always
    sees, while a circle tucked into the corner between a wall and a floor that rises along
    the trench gathers inliers on its side and bottom only.
    """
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
    if not bool(seen[list(_CROWN_BINS)].any()):
        return False
    lo, hi = float(u.min()), float(u.max())
    reach = length if abs(x[3]) < 1e-9 else min(length, width / abs(float(x[3])))
    if hi - lo < span * reach:
        return False
    ub = np.minimum(((u - lo) / (hi - lo) * _U_BINS).astype(int), _U_BINS - 1)
    counts = np.bincount(ub, minlength=_U_BINS)
    filled = counts >= max(1.0, _U_BIN_DENSITY * len(u) / _U_BINS)
    return int(filled.sum()) >= _MIN_U_BIN_FRACTION * _U_BINS


def _follows_arc(x: np.ndarray, q: np.ndarray, u: np.ndarray, sigma: float) -> bool:
    """True unless the inliers of cylinder ``x`` lie flat where its arc should curve.

    Looked at along the axis, a floor that undulates along the trench (the scallops a bucket
    leaves) fills a band of heights, and a circle through that band collects inliers all
    along the axis. In each thin slice across the axis, though, those inliers are points of
    one floor line at one height, where the circle predicts heights that follow its arc. A
    pipe's inliers follow the arc in every slice. Within slices, the regression of the
    inliers' heights on the heights the arc predicts at their lateral positions has slope 1
    for a pipe and near 0 for a floor; the test only rejects when the predicted heights
    spread over :data:`_ARC_POWER` noise sigmas or more, so that a pipe seen by its crown
    alone at high noise (whose arc is flat within the noise) is never rejected by it.
    """
    if len(q) < 3 or float(np.ptp(u)) <= 0.0:
        return True
    s = 1.0 / math.sqrt(1.0 + float(x[3]) ** 2)
    lateral = s * (q[:, 0] - x[0] - x[3] * u)
    centre = x[1] + x[4] * u
    root = np.sqrt(np.clip(x[2] * x[2] - lateral * lateral, 0.0, None))
    predicted = centre + np.where(q[:, 1] >= centre, root, -root)
    n_sl = max(1, int(float(np.ptp(u)) / _ARC_SLICE_M))
    k = np.minimum(((u - u.min()) / float(np.ptp(u)) * n_sl).astype(np.intp), n_sl - 1)
    cnt = np.bincount(k, minlength=n_sl)
    use = cnt[k] >= 3
    if int(use.sum()) < 10:
        return True
    k = k[use]
    w = q[use, 1]
    pred = predicted[use]
    dw = w - (np.bincount(k, w, n_sl) / np.maximum(cnt, 1))[k]
    dp = pred - (np.bincount(k, pred, n_sl) / np.maximum(cnt, 1))[k]
    var_p = float(dp @ dp) / dp.size
    if var_p < (_ARC_POWER * max(sigma, 1e-3)) ** 2:
        return True
    return float(dw @ dp) / (var_p * dp.size) >= _MIN_ARC_SLOPE


def _best_shear(q: np.ndarray, u: np.ndarray) -> float:
    """Lateral drift ``dv/du`` under which the points look most like crisp circles.

    The circle search looks along the trench axis, where a pipe that crosses the trench at an
    angle (a house connection) is smeared into a wide band. Shearing the cross-section by
    ``v - a u`` for a range of drifts ``a`` and keeping the one with the most concentrated
    ``(v, w)`` occupancy (sum of squared cell counts) recovers its direction; the circles are
    then also searched in that sheared view.
    """
    if len(q) < 3:
        return 0.0
    step = max(1, len(q) // _SHEAR_EVAL)
    qs, us = q[::step], u[::step]
    w_cell = np.floor((qs[:, 1] - qs[:, 1].min()) / _SHEAR_CELL_M).astype(np.int64)
    best_a, best_score = 0.0, -1.0
    for a in np.tan(np.radians(_SHEAR_DEG)):
        vs = qs[:, 0] - a * us
        v_cell = np.floor((vs - vs.min()) / _SHEAR_CELL_M).astype(np.int64)
        counts = np.bincount(v_cell * (int(w_cell.max()) + 1) + w_cell)
        score = float(np.dot(counts, counts))
        if score > best_score:
            best_a, best_score = float(a), score
    return best_a


def _station_support_ok(q: np.ndarray, u: np.ndarray, x: np.ndarray) -> bool:
    """Require a crown and flanks along the fit, not a circle assembled across stations."""
    angles = np.arctan2(q[:, 1] - x[1] - x[4] * u, q[:, 0] - x[0] - x[3] * u)
    lo, hi = float(u.min()), float(u.max())
    stations = np.linspace(lo, hi, _U_BINS + 1)
    crown = (angles > math.pi / 3) & (angles < 2 * math.pi / 3)
    counts = np.histogram(u[crown], bins=stations)[0]
    if np.count_nonzero(counts >= max(3, int(crown.sum() * 0.025))) < 5:
        return False
    sectors = np.linspace(0, math.pi, 7)
    arc_counts = np.histogram2d(u, angles, bins=(stations, sectors))[0]
    return np.count_nonzero(np.count_nonzero(arc_counts >= 3, axis=1) >= 3) >= 4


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
    bottom_min = _bottom_min(lim)
    shears = [0.0]
    oblique = _best_shear(q, u)
    if abs(oblique) > math.tan(_SHEAR_MIN_RAD):
        shears.append(oblique)
    circles: list[tuple[tuple[float, float, float], float]] = []
    for shear in shears:
        qs = q if shear == 0.0 else np.column_stack([q[:, 0] - shear * u, q[:, 1]])
        circles += [
            (circle, shear)
            for circle in _ransac_circles(
                qs, rng, lim.r_lo, lim.r_hi, lim.tol_score, bottom_min, lim.half_width + 0.05
            )
        ]
    u_mid = float(np.median(u[fit_idx])) if len(fit_idx) else 0.0
    refined: list[np.ndarray] = []
    for circle, shear in circles:
        # a hypothesis that already sits on a refined cylinder converges to it again: skip it
        cv, cw = circle[0] + shear * u_mid, circle[1]
        if any(
            math.hypot(cv - y[0] - y[3] * u_mid, cw - y[1] - y[4] * u_mid) < lim.tol
            and abs(circle[2] - y[2]) < lim.tol
            for y in refined
        ):
            continue
        x = _refine_cylinder(q[fit_idx], u[fit_idx], circle, lim.tol, r_bounds, shear)
        if x is not None and x[1] - x[2] < bottom_min and shear == 0.0:
            # At high noise the first, wide gate (2 tol, 10 cm at 20 mm noise) reaches the crown
            # of a neighbouring pipe and the fit runs off to one large circle through both
            # crowns, which cuts into the floor and is rejected (two DN160 10 cm apart at 20 mm
            # noise were both lost although RANSAC had found each). Refit the hypothesis with
            # the final gate from the start, so it stays on its own arc.
            x = _refine_cylinder(
                q[fit_idx], u[fit_idx], circle, lim.tol, r_bounds, shear, _TIGHT_SCHEDULE
            )
            if x is not None and x[1] - x[2] < bottom_min:
                # At 16 mm noise that gate (4 cm) still reaches the crown of a DN110 5 cm away
                # (both pipes of such a pair were lost); refit on the hypothesis's own span
                own = np.abs(q[fit_idx, 0] - circle[0]) <= circle[2] + lim.tol
                x = _refine_cylinder(
                    q[fit_idx][own],
                    u[fit_idx][own],
                    circle,
                    lim.tol,
                    r_bounds,
                    shear,
                    _TIGHT_SCHEDULE,
                )
        if x is None:
            continue
        refined.append(x)
        x = _prefer_resting(x, q[fit_idx], u[fit_idx], lim, r_bounds)
        # the subsample found the shape; the final inlier set uses every point
        residuals = _residuals(x, q, u)
        inl = np.abs(residuals) < lim.tol
        if not _plausible(x, residuals, inl, q, u, lim):
            continue
        score = _msac(residuals, lim.tol_score)
        if best is None or score > best[0]:
            best = (score, x)
    if best is None:
        return None
    x = best[1]
    return x, np.abs(_residuals(x, q, u)) < lim.tol


def _plausible(
    x: np.ndarray,
    residuals: np.ndarray,
    inl: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    lim: _Limits,
    max_rms: float | None = None,
) -> bool:
    """Whether the refined cylinder ``x``, with ``residuals`` and inliers ``inl`` over the
    points ``(q, u)``, passes the search's tests of a pipe (``max_rms``: the residual limit of
    :func:`_within_limits`, by default that of the search)."""
    r = float(x[2])
    return (
        int(inl.sum()) >= lim.min_inliers
        and (1.0 - _RADIUS_SLACK) * lim.r_lo <= r <= (1.0 + _RADIUS_SLACK) * lim.r_hi
        and _within_limits(x, residuals, lim, max_rms)
        and _coverage_ok(q[inl], u[inl], x, lim.length, 2.0 * lim.half_width, lim.span)
        and _support_ratio(x, u[inl], int(inl.sum()), lim) >= _MIN_SUPPORT
        and _follows_arc(x, q[inl], u[inl], lim.sigma)
        and (
            not (lim.strict_support or lim.station_support)
            or _station_support_ok(q[inl], u[inl], x)
        )
    )


def _lm_resting(q: np.ndarray, u: np.ndarray, x0: np.ndarray, floor: float) -> np.ndarray:
    """Least-squares cylinder resting on the floor plane ``w = floor`` (axis at ``floor + r``).

    Parameters ``(cv, r, dv/du)``; returned in the full layout ``(cv, cw, r, dv/du, dw/du)``.
    """

    def split(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        s = 1.0 / math.sqrt(1.0 + float(p[2]) ** 2)
        return q[:, 0] - p[0] - p[2] * u, q[:, 1] - floor - p[1], s

    def fun(p: np.ndarray) -> np.ndarray:
        dv, dw, s = split(p)
        return np.hypot(s * dv, dw) - p[1]

    def jac(p: np.ndarray) -> np.ndarray:
        dv, dw, s = split(p)
        dvs = s * dv
        rho = np.maximum(np.hypot(dvs, dw), 1e-12)
        return np.column_stack(
            [-s * dvs / rho, -dw / rho - 1.0, dvs * (-s * u - p[2] * s**3 * dv) / rho]
        )

    p0 = np.array([x0[0], x0[2], x0[3]])
    cv, r, dv = _lm(fun, jac, p0)
    return np.array([cv, floor + r, r, dv, 0.0])


def _prefer_resting(
    x: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    lim: _Limits,
    r_bounds: tuple[float, float],
) -> np.ndarray:
    """The cylinder resting on the floor instead of the free fit ``x`` when the data allow it.

    The circle search sees only points a few noise sigmas above the floor layer. At high noise
    a small pipe on the floor is then seen by its crown alone, and a free circle through a cap
    cannot tell its radius from its centre height (a DN110 came out 80-195 mm at 20 mm noise).
    The resting model is only considered when the candidate cut is at least half a radius above
    the floor; below that the arc is seen far enough down for the free fit to be well posed.
    Most pipes rest on the floor (or its bedding), so the nested model "bottom on the floor
    plane" (two parameters fewer) is preferred unless the free fit explains clearly more of the
    points: its robust support (MSAC score over all of ``q``, the same data for both models) must
    exceed the resting one by more than ``_REST_SLACK``. A pipe clearly hanging or bedded below
    the floor loses a large part of its support under the resting model and keeps its free fit.
    An F test on the free fit's own inliers was tried first: those inliers are selected by the
    free model and truncated at the candidate cut, so at high noise the free fit always won.

    A free fit whose bottom already lies on the floor, or a little into its bedding (up to
    ``max(sigma, _BEDDING_TOL)`` below it, or half a sigma above), is kept: it agrees with the
    resting model and also measures how far the pipe sits in its bed, which the resting model
    would turn into a smaller radius (a DN110 bedded 1 cm deep came out 103 mm). The free fits
    that go wrong on a crown at high noise put the bottom several sigmas below or above the
    floor, and so does one whose arc is cut off at a wall as well as at the candidate cut: a
    DN110 1 cm from a wall at 10 mm noise came out 91-98 mm with its bottom 12-19 mm up, which
    passed for bedding while the tolerance was the same above the floor as below it.
    """
    if lim.cut - lim.floor < 0.5 * x[2]:
        return x  # the candidates reach well below the crown: the free fit is well posed
    inl = np.abs(_residuals(x, q, u)) < lim.tol
    if int(inl.sum()) < 8:
        return x
    floor = _local_floor(x, lim) + _crest(u[inl], lim)
    bedded = -max(lim.sigma, _BEDDING_TOL) <= float(x[1] - x[2]) - floor <= 0.5 * lim.sigma
    drift = bool(x[3] != 0.0 or x[4] != 0.0)
    xr = _lm_resting(q[inl], u[inl], x, floor)
    if not drift:
        xr[3] = 0.0
    if not _sane(xr, r_bounds) or _drift_too_large(xr):
        return x
    score_free = _msac(_residuals(x, q, u), lim.tol_score)
    score_rest = _msac(_residuals(xr, q, u), lim.tol_score)
    slack = 0.0 if bedded else _REST_SLACK
    return xr if score_rest >= (1.0 - slack) * score_free else x


def _centre_line_profile(
    cl_u: np.ndarray, cl_w: np.ndarray, u: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """``(u, height)`` of the floor the centre line follows, in the frame levelled on the
    points ``(u, w)`` (None if the centre line is straight).

    A caller that has measured the floor along the trench passes it as the centre line; a
    straight centre line gives ``None``, and the search is the plain one above a plane. The
    height is the centre line's with its trend about the points' floor taken out, since that
    floor lies level in the frame (see :func:`_floor_slope`). The centre line's own
    least-squares line is not that trend when the floor steps: a 0.35 m step 1.6 m from one
    end of a 7 m trench tilts it by 6 % while both levels lie level in the frame, the heights
    above the floor then fell 0.37 m along the trench and floor points became candidates (a
    DN160 on the upper level came out 205 mm, an empty trench gave six pipes).
    """
    line = _shaped_line(cl_u, cl_w)
    if line is None:
        return None
    cu, cw = line
    return cu, cw + _floor_slope(u, w - np.interp(u, cu, cw)) * cu


def _shaped_line(cl_u: np.ndarray, cl_w: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The centre line's samples ``(u, w)`` in order along ``u`` (None if it is straight)."""
    if cl_u.size < 3 or float(np.ptp(cl_u)) <= 0.0:
        return None
    order = np.argsort(cl_u, kind="stable")
    cu, cw = cl_u[order], cl_w[order]
    b, a = np.polyfit(cu, cw, 1)
    if float(np.max(np.abs(cw - (a + b * cu)))) < 1e-6:
        return None
    return cu, cw


def _level_slope(u: np.ndarray, w: np.ndarray, cl_u: np.ndarray, cl_w: np.ndarray) -> float:
    """Slope ``dw/du`` that levels the floor of the points ``(u, w)`` in the frame.

    Under a straight centre line, the floor's slope (:func:`_floor_slope`). Under one that
    follows the floor, the median slope between its samples (that of the levels the floor
    keeps; a step or a short ramp is a few samples) plus the slope of the floor about it. The
    floor's own slope at a step is a compromise between its levels: a 0.17 m step near the
    middle of a 7 m trench left a pipe lying on one level 3 % off the frame's axis, and the
    search found it in two pieces.
    """
    line = _shaped_line(cl_u, cl_w)
    if line is None:
        return _floor_slope(u, w)
    cu, cw = line
    du = np.diff(cu)
    keep = du > 0.0
    levels = float(np.median(np.diff(cw)[keep] / du[keep]))
    return levels + _floor_slope(u, w - np.interp(u, cu, cw))


def _profile_at(u: np.ndarray, profile: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Height of the centre-line ``profile`` at each ``u`` (zeros without one)."""
    if profile is None:
        return np.zeros(len(u))
    return np.asarray(np.interp(u, profile[0], profile[1]))


def _crest(u: np.ndarray, lim: _Limits) -> float:
    """Highest relief of the floor along the span ``u`` of a pipe (0 on a straight floor).

    A straight pipe lying on a floor that undulates along the trench rests on its crests, not on
    its mean level: resting it on the mean made a DN90 on a 2 cm wave 2 cm too large. The span
    is that of the bulk of the pipe's points (1st to 99th percentile).
    """
    if lim.relief is None or u.size < 2:
        return 0.0
    cu, dev = lim.relief
    lo, hi = np.percentile(u, [1.0, 99.0])
    inside = (cu > lo) & (cu < hi)
    at = np.concatenate([[lo, hi], cu[inside]])
    return float(np.max(np.interp(at, cu, dev)))


def _floor_layer_vu(
    v: np.ndarray, w: np.ndarray, u: np.ndarray, level: float, sigma: float
) -> tuple[np.ndarray, np.ndarray]:
    """``(v, u)`` of every floor-layer point (within 2.5 sigma of the layer)."""
    sel = np.abs(w - level) < 2.5 * max(sigma, 0.002)
    return v[sel], u[sel]


def _surface_density(v: np.ndarray, u: np.ndarray) -> float:
    """Points per m^2 of a scanned surface from its ``(v, u)`` positions (0.0 if unknown).

    The median count of the occupied 10 cm cells: cells hidden under a pipe or beyond the
    trench are empty and do not dilute it, as they would a count over the whole footprint.
    """
    if v.size < 50:
        return 0.0
    ij = np.floor(np.column_stack([v - v.min(), u - u.min()]) / _DENSITY_CELL_M).astype(np.int64)
    counts = np.bincount(ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1])
    counts = counts[counts > 0]
    if counts.size < 10:
        return 0.0
    return float(np.median(counts)) / _DENSITY_CELL_M**2


def _support_ratio(x: np.ndarray, u_inl: np.ndarray, n_inl: int, lim: _Limits) -> float:
    """Inliers of cylinder ``x`` relative to the points its visible surface should return.

    The scan sees the upper half of a pipe, here only the part above the candidate cut, over
    the axis span of its inliers; at the surface density of the floor (a lower bound for the
    pipe, which is nearer the scanner) that arc returns ``density * arc * span`` points. A
    real pipe returns most of them; a cylinder fitted through scattered points (pieces of a
    pipe crossing the trench more steeply than the search follows, floor noise) returns a
    small fraction. ``inf`` when the density is unknown.
    """
    if lim.density <= 0.0 or u_inl.size < 2:
        return math.inf
    r = float(x[2])
    s0 = float(np.clip((lim.cut - float(x[1])) / r, -1.0, 1.0))
    arc = r * (math.pi - 2.0 * math.asin(max(s0, 0.0)))
    lo, hi = np.percentile(u_inl, [1.0, 99.0])
    span = float(hi - lo) * math.sqrt(1.0 + float(x[3]) ** 2 + float(x[4]) ** 2)
    expected = lim.density * arc * span
    return n_inl / expected if expected > 0.0 else math.inf


def _floor_points(
    v: np.ndarray,
    w: np.ndarray,
    u: np.ndarray,
    level: float,
    sigma: float,
    w_floor: np.ndarray | None = None,
) -> np.ndarray:
    """``(v, w, u)`` of the floor-layer points, evenly thinned to at most 20 000.

    The layer is ``level`` on ``w_floor`` (heights above a floor that follows the centre line,
    ``w`` when not given); the points keep their ``w``.
    """
    idx = np.flatnonzero(
        np.abs((w if w_floor is None else w_floor) - level) < 2.5 * max(sigma, 0.002)
    )
    if idx.size > 20_000:
        idx = idx[:: -(-idx.size // 20_000)]
    return np.column_stack([v[idx], w[idx], u[idx]])


def _local_floor(x: np.ndarray, lim: _Limits) -> float:
    """Floor level under the axis of cylinder ``x``, from the floor on either side of it.

    A line ``w = a + b * d`` is fitted to the floor-layer points at lateral distance
    ``r + 2 sigma .. r + 20 cm`` from the axis (``d`` signed, perpendicular to the axis) and read
    at ``d = 0``: a floor with a cross fall (or a scan that is not quite level) is then met under
    the pipe and not at its mean level across the whole trench. Falls back to the global level.
    """
    if lim.floor_pts is None:
        return lim.floor
    fv, fw, fu = lim.floor_pts.T
    d = (fv - x[0] - x[3] * fu) / math.sqrt(1.0 + float(x[3]) ** 2)
    ad = np.abs(d)
    ring = (ad > x[2] + 2.0 * lim.sigma + 0.01) & (ad < x[2] + 0.2)
    if int(ring.sum()) < 30:
        return lim.floor
    d, fw = d[ring], fw[ring]
    # a floor seen on one side only (a pipe against a wall) is not extrapolated across the pipe
    two_sided = min(int((d > 0).sum()), int((d < 0).sum())) >= 10
    keep = np.ones(len(d), dtype=bool)
    level = lim.floor
    for _ in range(2):  # one trimming pass against stray points
        if int(keep.sum()) < 30 or float(np.ptp(d[keep])) < 0.02:
            return lim.floor
        b, a = np.polyfit(d[keep], fw[keep], 1) if two_sided else (0.0, np.median(fw[keep]))
        level = float(a)
        keep = np.abs(fw - a - b * d) < 2.5 * max(lim.sigma, 0.002)
    return level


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


def _search(
    q: np.ndarray, uu: np.ndarray, lim: _Limits, max_pipes: int, tol_remove: float, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cylinders among the candidates ``(q, uu)``: ``(parameters, member indices into q)``.

    The search (:func:`_search_run`) is run on :data:`_SEARCH_RUNS` random streams drawn from
    ``seed``, and the run whose cylinders explain the candidates best (the MSAC score of all of
    them about the nearest cylinder) is kept. A pipe that one stream misses is then found by
    another, so the pipes found hardly depend on ``seed``. A cylinder counts only when another
    stream fits one on most of the same points: in OpenTrench3D Heating Area 1 every run kept
    was found by two streams or more, while the two false runs (46,000-49,000 false positives
    each) that won a seed's best score were found by one.
    """
    labels, sizes = _blobs(q)
    runs = [
        _search_run(q, uu, lim, max_pipes, tol_remove, labels, sizes, np.random.default_rng(st))
        for st in np.random.SeedSequence(seed).spawn(_SEARCH_RUNS)
    ]
    best: list[tuple[np.ndarray, np.ndarray]] = []
    best_score = -math.inf
    for i, found in enumerate(runs):
        others = [m for j, run in enumerate(runs) if j != i for _, m in run]
        confirmed = [(x, m) for x, m in found if any(_same_points(m, o) for o in others)]
        score = _total_score(confirmed, q, uu, lim.tol_score)
        if score > best_score:
            best, best_score = confirmed, score
    return best


def _search_stretches(
    q: np.ndarray,
    uu: np.ndarray,
    lim: _Limits,
    max_pipes: int,
    tol_remove: float,
    seed: int,
    found: list[tuple[np.ndarray, np.ndarray]],
    u_range: tuple[float, float],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``found``, the cylinders fitted over the whole trench, with the straight runs of the
    pipes that bend along it: ``(parameters, member indices into q)``.

    A long pipe that bends in plan or in elevation is no straight cylinder over the whole
    trench. In OpenTrench3D Heating Area 1 (district-heating pipes in 5-11 m pieces of a
    long trench) such fits left 23-35 mm of residuals, more than a fit may have, and the
    pipes were lost. A pipe bent to a 10 m radius strays 5 cm from a straight line over 2 m,
    which leaves a fit to scan noise of 1 cm within the limit. The trench is cut into equal
    stretches of at most :data:`_STRETCH_M`, and each is searched on its own (:func:`_search`).
    A piece stands for a pipe that runs through its stretch, so it must cover half of it
    (:data:`_MIN_STRETCH_SPAN`; a quarter let 0.5 m fragments through as pipes in synthetic
    scenes), and as a short run it must show its crown and flanks at several stations; its
    residual limit stays that of a run along the trench, since the bend is what it must
    absorb. Pieces that clash with a whole-trench cylinder replace it when they explain
    clearly more of the points of both (:data:`_FOLLOW_GAIN`), counted within the band of the
    floor layer's spread rather than the fit's own: a scan that warps smoothly (8 mm over 0.3 m,
    as a phone scan can) moves a straight pipe's surface by more than its scan noise along the
    trench, and counting within a band of that noise alone split such a pipe into pieces. The
    others are kept beside it.
    Runs crossing the trench (``lim.strict_support``) are searched whole: such a run must be
    seen over most of the wall-to-wall width, which no piece of it is. On 197 OpenTrench3D
    development-area captures the pieces raised utility IoU from 21.6 % to 29.4 %, at 91.7 %
    precision (92.0 % without them).
    """
    count = math.ceil((u_range[1] - u_range[0]) / _STRETCH_M)
    if count < 2 or lim.strict_support:
        return found
    edges = np.linspace(u_range[0], u_range[1], count + 1)
    stretch = np.clip(np.searchsorted(edges, uu, side="right") - 1, 0, count - 1)
    length = (u_range[1] - u_range[0]) / count
    short = replace(lim, length=length, span=_MIN_STRETCH_SPAN, station_support=True)
    per: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for i in range(count):
        idx = np.flatnonzero(stretch == i)
        per.append(
            [(x, idx[m]) for x, m in _search(q[idx], uu[idx], short, max_pipes, tol_remove, seed)]
            if idx.size >= lim.min_inliers
            else []
        )
    grown = True
    while grown:
        grown = False
        for i in range(count):
            for j in (i - 1, i + 1):
                if not 0 <= j < count or len(per[j]) >= max_pipes:
                    continue
                edge = float(edges[max(i, j)])
                for x, m in list(per[i]):
                    # a pipe the whole-trench search found needs no pieces: grow only the others
                    if any(_continues(x, y, edge) for y, _ in per[j]) or any(
                        _clash(fit, (x, m), uu) for fit in found
                    ):
                        continue
                    piece = _grow_piece(x, q, uu, np.flatnonzero(stretch == j), per[j], short, edge)
                    if piece is not None and not any(_clash(fit, piece, uu) for fit in found):
                        per[j].append(piece)
                        grown = True
    pieces = [piece for found_i in per for piece in found_i]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for fit in found:
        mine = [piece for piece in pieces if _clash(fit, piece, uu)]
        pieces = [piece for piece in pieces if not any(piece is m for m in mine)]
        if mine:
            near = np.unique(np.concatenate([fit[1], *(m for _, m in mine)]))
            follow = max(2.5 * min(lim.sigma, _SIGMA_MAX), 0.006)
            more = _explained(mine, q[near], uu[near], follow)
            if more > _FOLLOW_GAIN * _explained([fit], q[near], uu[near], follow):
                out += mine
                continue
        out.append(fit)
    return out + pieces


def _continues(x: np.ndarray, y: np.ndarray, edge: float) -> bool:
    """Whether the cylinders ``x`` and ``y`` of neighbouring stretches are one pipe at the
    stretches' common edge ``u = edge``: radii within 30 %, axes within the larger radius."""
    r = max(float(x[2]), float(y[2]))
    gap = math.hypot(
        float(x[0] + x[3] * edge - y[0] - y[3] * edge),
        float(x[1] + x[4] * edge - y[1] - y[4] * edge),
    )
    return abs(float(x[2] - y[2])) <= 0.3 * r and gap <= r


def _grow_piece(
    x: np.ndarray,
    q: np.ndarray,
    uu: np.ndarray,
    idx: np.ndarray,
    there: list[tuple[np.ndarray, np.ndarray]],
    lim: _Limits,
    edge: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """The piece of the pipe ``x`` in the neighbouring stretch (candidate rows ``idx``), fitted
    from ``x`` itself, or ``None``. The random search of a stretch can miss a pipe that the next
    stretch found: in OpenTrench3D Heating Area 1 two pipes over a 7.03 m trench came out as
    four 1.8 m pieces of the two middle stretches. The fit starts on the stretch's points not
    explained by its pieces ``there``, uses the tight gate of a refit, and must pass the tests
    of a piece the search found, with up to :data:`_GROW_MAX_RMS` of residuals (the end
    stretches' refits there left 20-26 mm), and continue ``x`` at the ``edge``."""
    for y, _ in there:
        idx = idx[np.abs(_residuals(y, q[idx], uu[idx])) >= lim.tol]
    if idx.size < lim.min_inliers:
        return None
    r_bounds = (0.5 * lim.r_lo, 2.0 * lim.r_hi)
    fit = idx[:: max(1, idx.size // _FIT_EVAL)]
    u_mid = float(np.median(uu[fit]))
    circle = (float(x[0]), float(x[1] + x[4] * u_mid), float(x[2]))
    y = _refine_cylinder(q[fit], uu[fit], circle, lim.tol, r_bounds, float(x[3]), _TIGHT_SCHEDULE)
    if y is None:
        return None
    y = _prefer_resting(y, q[fit], uu[fit], lim, r_bounds)
    residuals = _residuals(y, q[idx], uu[idx])
    inl = np.abs(residuals) < lim.tol
    if not (
        _plausible(y, residuals, inl, q[idx], uu[idx], lim, _GROW_MAX_RMS)
        and _continues(x, y, edge)
    ):
        return None
    return y, idx[inl]


def _explained(
    fits: list[tuple[np.ndarray, np.ndarray]], q: np.ndarray, u: np.ndarray, tol: float
) -> int:
    """Points ``(q, u)`` within ``tol`` of the nearest of the cylinders ``fits``."""
    return int(
        np.count_nonzero(np.min(np.abs([_residuals(x, q, u) for x, _ in fits]), axis=0) < tol)
    )


def _same_points(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two fits share most of the points of the smaller one (member indices)."""
    shared = np.intersect1d(a, b, assume_unique=True).size
    return shared > 0 and 2 * shared >= min(a.size, b.size)


def _search_run(
    q: np.ndarray,
    uu: np.ndarray,
    lim: _Limits,
    max_pipes: int,
    tol_remove: float,
    labels: np.ndarray,
    sizes: np.ndarray,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """One run of the search on one random stream: blob by blob (``labels``, ``sizes``), one
    pipe at a time."""
    fits: list[tuple[np.ndarray, np.ndarray]] = []
    for blob in np.argsort(-sizes, kind="stable"):  # biggest blob first
        remaining = np.flatnonzero(labels == blob + 1)
        while len(fits) < max_pipes and remaining.size >= lim.min_inliers:
            best = _best_cylinder(q[remaining], uu[remaining], rng, lim)
            if best is None:
                break  # nothing credible is left in this blob
            x, inl = best
            fits.append((x, remaining[inl]))
            gone = np.abs(_residuals(x, q[remaining], uu[remaining])) < tol_remove
            remaining = remaining[~gone]
    seen = [(x, m) for x, m in fits if _underside(x, q[m], uu[m], lim.sigma) <= _MAX_UNDERSIDE]
    kept = _drop_interpenetrating(seen, q, uu, lim.tol_score)
    if len(kept) < len(fits):  # the survivors may have lost points to the dropped fragments
        kept = [_polish(x, m, q, uu, lim) for x, m in kept]
        kept = [(x, m) for x, m in kept if _support_ratio(x, uu[m], len(m), lim) >= _MIN_SUPPORT]
    return _share_out(kept, q, uu, lim)


def _underside(x: np.ndarray, q: np.ndarray, u: np.ndarray, sigma: float) -> float:
    """Share of the points ``(q, u)`` lying over 30 degrees below the equator of cylinder ``x``
    (and over three noise ``sigma`` below it, so a small pipe's noise is not taken for one).

    A scan from above sees the top of a pipe and at most its flanks, never its underside. A
    cylinder with many inliers there is fitted to a hollow or an edge: the floor and a wall
    beneath a circle through a pipe's crown, or the ground and the face of a bank at the rim.
    """
    if len(q) == 0:
        return 0.0
    return float(np.mean(q[:, 1] - (x[1] + x[4] * u) < -max(0.5 * x[2], 3.0 * sigma)))


def _total_score(
    fits: list[tuple[np.ndarray, np.ndarray]], q: np.ndarray, u: np.ndarray, tol: float
) -> float:
    """MSAC score of all the candidates ``(q, u)`` about the nearest of the cylinders ``fits``."""
    if not fits:
        return 0.0
    dist = np.min(np.abs([_residuals(x, q, u) for x, _ in fits]), axis=0)
    return _msac(dist, tol)


def _unfollow(x: np.ndarray, u: np.ndarray, profile: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Cylinder ``x`` fitted on heights above the floor's relief, back on ``w``: its axis rises
    and falls with the relief's least-squares line over the pipe's span ``u``."""
    rel = _profile_at(u, profile)
    slope, level = np.polyfit(u, rel, 1) if float(np.ptp(u)) > 0.0 else (0.0, float(rel.mean()))
    out = np.array(x, dtype=np.float64)
    out[1] += level
    out[4] += slope
    return out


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
    floor_window: float = _FLOOR_SEARCH,
    *,
    strict_support: bool = False,
    noise: float | None = None,
) -> list[Pipe]:
    """Find the straight pipes lying in a detected trench.

    A pipe that bends along a long trench comes out as straight runs end to end.

    The pipes are assumed to run along the trench axis or at up to 35 degrees to it in plan
    (and up to 15 degrees to the floor). Only the points of ``trench.mask`` that stand clearly
    above the floor are used, so the floor itself and the walls never reach the circle search.
    Units are those of the cloud (metres); any yaw and UTM-like offsets are fine.

    Args:
        cloud: the point cloud ``trench`` was detected in.
        trench: result of :func:`trenchtwin.trench.detect_trench` on ``cloud``.
        min_inliers: minimum number of points on a pipe surface for it to count.
        radius_range: ``(min, max)`` pipe radius in metres; a fitted radius may exceed it by 10 %.
        max_pipes: stop after this many pipes (the ones with the most points are found first).
        seed: seed of the RANSAC sampling (the result is deterministic).
        floor_window: half height (m) of the search for the floor layer around the centre
            line. The default suits a centre line near the floor; a caller that has measured
            the floor along the centre line passes a few noise sigmas.
        strict_support: require crown and flank observations at multiple stations, as of a
            short run crossing the trench (which is searched whole).
        noise: the scan noise (m), measured about local planes of the ground. Below the spread
            of the floor layer, it sizes the bands of the circle fits (inliers, score, points
            removed after a fit): on a rough floor that spread is mostly the floor's own
            roughness, and a band sized from it took the floor beside a pipe into its surface
            (a DN200 on 4 cm of floor scatter came out 258 mm). The floor cut and the choice
            between a whole run and its pieces keep the floor's spread (see
            :func:`_search_stretches`).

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
    cl_rel = np.asarray(trench.centre_line, dtype=np.float64) - origin
    # tilt the frame about the lateral axis so that the floor of the points is the plane w = 0
    slope = _level_slope(rel @ axis, rel @ up, cl_rel @ axis, cl_rel @ up)
    axis = (axis + slope * up) / math.hypot(1.0, slope)
    up = np.cross(axis, lateral)
    u, v, w = rel @ axis, rel @ lateral, rel @ up
    cl_u = cl_rel @ axis
    u_range = (float(cl_u.min()), float(cl_u.max()))
    # heights above the floor where the centre line follows it along the trench (a floor that
    # undulates): the floor layer and the candidates are taken on them, the circles on ``w``
    profile = _centre_line_profile(cl_u, cl_rel @ up, u, w)
    if profile is not None:
        # w = 0 on the level the floor keeps over most of the trench (its median), where the
        # search gates the circles on ``w`` against the floor layer measured on ``w_floor``
        lift = float(np.median(profile[1]))
        origin, w, profile = origin + lift * up, w - lift, (profile[0], profile[1] - lift)
    w_floor = w - _profile_at(u, profile)
    # and above a floor that falls across the trench
    fall = np.asarray(trench.floor_cross, dtype=np.float64)
    if fall.any():
        w_floor -= rel[:, :2] @ fall

    # ---- candidates: points above the floor layer ---------------------------------------------
    floor_off, sigma = _floor_layer(w_floor, floor_window)
    sigma_f = min(sigma, _SIGMA_MAX)  # guard against a garbage estimate
    cut = floor_off + max(3.0 * sigma_f, 0.012)
    sigma_c = min(sigma_f, noise) if noise is not None and noise > 0.0 else sigma_f
    above = w_floor > cut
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
        strict_support=strict_support,
        floor=floor_off,
        # the floor about its relief, so the level beside a pipe is that of the floor line there
        floor_pts=_floor_points(v, w - _profile_at(u, profile), u, floor_off, sigma, w_floor),
        cut=cut,
        density=_surface_density(*_floor_layer_vu(v, w_floor, u, floor_off, sigma)),
        relief=profile,
    )
    tol_remove = max(3.5 * sigma_c, 0.01)
    kept = _search(q, uu, lim, max_pipes, tol_remove, seed)
    if profile is not None and float(np.max(np.abs(profile[1]))) > sigma_f:
        # A stiff pipe bridges a floor that undulates along the trench and rests on its crests
        # (the search above: circles on ``w``); a flexible one bends with it, and is a straight
        # cylinder only on the heights above the floor's relief. The data decide: the pipes
        # found that way replace the others when they explain the candidates clearly better.
        q_f = np.column_stack([q[:, 0], q[:, 1] - _profile_at(uu, profile)])
        lim_f = replace(lim, relief=None)
        kept_f = _search(q_f, uu, lim_f, max_pipes, tol_remove, seed)
        score_f = _total_score(kept_f, q_f, uu, lim.tol_score)
        if score_f > _FOLLOW_GAIN * _total_score(kept, q, uu, lim.tol_score):
            kept_f = _search_stretches(q_f, uu, lim_f, max_pipes, tol_remove, seed, kept_f, u_range)
            followed = [(_unfollow(x, uu[m], profile), m) for x, m in kept_f]
            return _pipes_found(followed, q, uu, (origin, axis, lateral, up), u_range)
    kept = _search_stretches(q, uu, lim, max_pipes, tol_remove, seed, kept, u_range)
    return _pipes_found(kept, q, uu, (origin, axis, lateral, up), u_range)


def _pipes_found(
    kept: list[tuple[np.ndarray, np.ndarray]],
    q: np.ndarray,
    uu: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    u_range: tuple[float, float],
) -> list[Pipe]:
    """The fits ``kept`` as pipes, sorted by lateral offset."""
    found = [_make_pipe(x, q[m], uu[m], frame, u_range) for x, m in kept]
    found.sort(key=lambda item: item[0])
    return [pipe for _, pipe in found]


def _fitted_radius_range(lim: _Limits) -> tuple[float, float]:
    """Radii a returned cylinder may have: ``radius_range`` with :data:`_RADIUS_SLACK` either side.

    The refits of a kept cylinder use it as their bound too. Bounded only by the search's
    wider range, the refit of shared points turned a 0.73 m fit on an OpenTrench3D bank into a
    2.55 m one, which no later test of the radius saw. That happened with a trial blob search
    that was not adopted.
    """
    return (1.0 - _RADIUS_SLACK) * lim.r_lo, (1.0 + _RADIUS_SLACK) * lim.r_hi


def _share_out(
    fits: list[tuple[np.ndarray, np.ndarray]], q: np.ndarray, u: np.ndarray, lim: _Limits
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Refit cylinders that share points on the points nearer their own surface.

    The first of two pipes side by side is fitted while its neighbour is still there: within
    its inlier band (2.5 noise sigmas) lie the neighbour's flank and the floor between them,
    and its circle grows towards them (a DN110 2 cm from another came out 140 mm at 10 mm
    noise, while the second, fitted on what the first left, came out right). Each cylinder
    whose band shares points with another one's is refitted, a few times, without the points
    whose foot on its surface lies within the other one's band, and without those nearer the
    other surface: the stretch of surface the two bands share (the valley between two pipes
    that touch) is left to neither, as either circle grows into it. The stretch is told by
    where on the surface a point lies, not by its own distance to either: leaving out the
    points about as near to both took the ones scattered towards the other pipe and kept those
    scattered inwards, and a DN160 touching another came out 150-156 mm at 10 mm noise. A
    cylinder that shares no point is left as it is, and so is one whose refit would break the
    search's limits on where a cylinder lies and how closely it fits (:func:`_within_limits`):
    in OpenTrench3D Heating Area 1 a 40 mm fit 3 cm above the floor came out 216 mm with its
    bottom 27 cm below it.
    """
    if len(fits) < 2:
        return fits
    r_bounds = _fitted_radius_range(lim)
    fits = list(fits)
    for _ in range(3):
        res = np.abs(np.array([_residuals(x, q, u) for x, _ in fits]))
        changed = False
        for k, (x, _) in enumerate(fits):
            band = res[k] < lim.tol
            other = np.delete(res, k, axis=0).min(axis=0)
            shared = band & (other < lim.tol)
            if not shared.any():
                continue
            foot = _foot(x, q, u)
            near = np.min(
                [np.abs(_residuals(y, foot, u)) for j, (y, _) in enumerate(fits) if j != k], axis=0
            )
            own = np.flatnonzero(band & (near >= lim.tol) & (other >= res[k]))
            if own.size < 8:
                continue
            drift = float(np.ptp(u[own])) > 0.5
            x_new = _lm_cylinder(q[own], u[own], x, drift)
            if not _sane(x_new, r_bounds) or _drift_too_large(x_new):
                continue
            x_new = _prefer_resting(x_new, q[own], u[own], lim, r_bounds)
            if not _within_limits(x_new, _residuals(x_new, q, u), lim):
                continue
            fits[k] = (x_new, own)
            changed = True
        if not changed:
            break
    return fits


def _polish(
    x: np.ndarray, members: np.ndarray, q: np.ndarray, u: np.ndarray, lim: _Limits
) -> tuple[np.ndarray, np.ndarray]:
    """Refit a kept cylinder on all candidate points near it (not only those left to it).

    Returns the new ``(parameters, member indices)``, or the old ones when the refit is not sane
    or breaks the search's limits (:func:`_within_limits`). Stopping at the first refit that
    cuts into the floor, but not at one that breaks the residual limit, kept such a refit in
    OpenTrench3D Heating Area 1 (a 50 mm fit came out 131 mm at 21 mm rms), and two pipes beside
    it were lost.
    """
    r_bounds = _fitted_radius_range(lim)
    for _ in range(3):
        near = np.flatnonzero(np.abs(_residuals(x, q, u)) < lim.tol)
        if near.size < max(8, members.size):
            break
        drift = float(np.ptp(u[near])) > 0.5
        x_new = _lm_cylinder(q[near], u[near], x, drift)
        if not _sane(x_new, r_bounds) or _drift_too_large(x_new):
            break
        x_new = _prefer_resting(x_new, q[near], u[near], lim, r_bounds)
        if not _within_limits(x_new, _residuals(x_new, q, u), lim):
            break
        x, members = x_new, np.flatnonzero(np.abs(_residuals(x_new, q, u)) < lim.tol)
    return x, members


def _drop_interpenetrating(
    fits: list[tuple[np.ndarray, np.ndarray]], q: np.ndarray, u: np.ndarray, tol: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Drop fitted cylinders that pass through a better-supported one.

    Two real pipes cannot occupy the same space: where both exist along the axis, their axes are
    at least the sum of their radii apart. A pipe that runs obliquely across the trench can leave
    short, mis-oriented fragments (fitted while the pipe itself was only partly extracted) that
    cross it; of two cylinders that interpenetrate, the one that explains fewer of all the
    candidate points (MSAC score over every point above the floor) is not a pipe.
    """
    if len(fits) < 2:
        return fits
    scores = [_msac(_residuals(x, q, u), tol) for x, _ in fits]
    order = sorted(range(len(fits)), key=lambda i: -scores[i])
    kept: list[int] = []
    for i in order:
        if not any(_clash(fits[i], fits[j], u) for j in kept):
            kept.append(i)
    return [fits[i] for i in sorted(kept)]


def _clash(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], u: np.ndarray
) -> bool:
    """Whether two fits ``(parameters, member indices)`` occupy the same space where both are
    seen along the axis (``u`` of the points): their axes come closer than 0.8 of the sum of
    their radii there."""
    (xi, mi), (xj, mj) = a, b
    lo = max(float(u[mi].min()), float(u[mj].min()))
    hi = min(float(u[mi].max()), float(u[mj].max()))
    if hi <= lo:
        return False
    us = np.linspace(lo, hi, 64)
    gap = np.hypot((xi[0] - xj[0]) + (xi[3] - xj[3]) * us, (xi[1] - xj[1]) + (xi[4] - xj[4]) * us)
    return float(gap.min()) < 0.8 * (xi[2] + xj[2])
