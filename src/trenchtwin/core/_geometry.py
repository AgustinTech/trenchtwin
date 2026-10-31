"""Trench geometry from a detected frame: wall fits, floor profile, depth, widths and labels.

Everything here works in the trench frame of :class:`~trenchtwin.model.TrenchFrame`: ``u`` along
the axis (``0`` at the middle of the trench), ``v`` across it (+v is the left wall) and ``h`` the
height above the frame origin (ground level at the trench centre).

Design notes
------------
* **Each side wall is fitted on its own** (``v = a + b h``, trimmed least squares) from points at
  mid height (15-85 % of the local depth) in a lateral window that scales with the trench width,
  so the opposite wall never enters the fit, from 0.25 m slot trenches to 3 m wide pits.
* **The floor is measured between the walls, not in a fixed central strip.** Floor candidates are
  inset from each fitted wall by its own noise and exclude the neighbourhood of every detected
  pipe, so a pipe lying on the centre line of a narrow trench leaves the floor on both of its
  sides to measure. Each profile station takes a mode-seeking median of its floor points; gaps
  are interpolated, and only when no station sees the floor does the detector's floor line stand
  in (with a warning), so depth is never silently zero.
* **Depth range is measured at the rim.** Mean depth is the centre-line mean (exact for a planar
  ground over a rectangular opening), but the deepest and shallowest wall heights sit at the rim,
  where a ground tilted across or along the trench is highest or lowest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trenchtwin.model import Label, Plane, TrenchFrame

__all__ = [
    "FloorModel",
    "GroundModel",
    "WallLine",
    "classify",
    "fit_end_walls",
    "fit_floor",
    "fit_walls",
    "local_wall_offsets",
    "near_pipes",
    "robust_line",
]

#: Wall points are taken from this fraction of the local depth (floor .. ground).
_WALL_FRAC = (0.15, 0.85)
#: Absolute clearance of wall points from the floor and from the ground (m).
_WALL_CLEAR = 0.04
#: Minimum wall points for a line fit, and minimum height span they must cover (m).
_MIN_WALL_POINTS = 20
_MIN_WALL_SPAN = 0.05
#: Steepest wall batter accepted as a wall (|dv/dh|; 1.5 is ~34 deg from horizontal).
_MAX_WALL_BATTER = 1.5
#: Height bins of the wall band in which the outermost layer is located, and how many of them
#: must see it for a wall fit.
_WALL_BINS = 7
_MIN_WALL_BINS = 4
#: Minimum points in a height bin, and the fraction of the bin's densest lateral position the
#: outermost layer must reach (a wall behind a denser pipe flank still counts).
_MIN_BIN_POINTS = 8
_OUTER_PEAK_FRACTION = 0.3
#: Minimum floor points for a station to count as measured.
_MIN_STATION_POINTS = 5
#: Minimum wall points in a station window for a local width (else the global wall line).
_MIN_LOCAL_WALL_POINTS = 8


def robust_line(x: np.ndarray, y: np.ndarray, iters: int = 4) -> tuple[float, float, float]:
    """Fit ``y = a + b x`` by iteratively trimmed least squares; returns ``(a, b, sigma)``.

    Each pass refits on the points within ``max(3 sigma, 4 mm)`` of the previous line, with
    ``sigma = 1.4826 MAD`` of the kept residuals. The 2x2 normal equations are solved on
    centred ``x`` so the solution is well conditioned whatever the offset of ``x``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size == 0:
        return float("nan"), 0.0, float("nan")
    x0 = float(np.mean(x))
    xc = x - x0
    keep = np.ones(x.size, dtype=bool)
    a, b, sigma = float(np.median(y)), 0.0, 1e-4
    for _ in range(iters):
        xk, yk = xc[keep], y[keep]
        n = float(xk.size)
        sx, sxx = float(xk.sum()), float(xk @ xk)
        sy, sxy = float(yk.sum()), float(xk @ yk)
        det = n * sxx - sx * sx
        if abs(det) < 1e-12:
            a = float(np.median(yk))
            b = 0.0
        else:
            a, b = (sy * sxx - sx * sxy) / det, (n * sxy - sx * sy) / det
        res = y - (a + b * xc)
        sigma = float(1.4826 * np.median(np.abs(res[keep])))
        new_keep = np.abs(res) < max(3.0 * sigma, 0.004)
        if int(new_keep.sum()) < 10:
            break
        keep = new_keep
    return a - b * x0, b, max(sigma, 1e-4)


@dataclass(frozen=True, slots=True)
class GroundModel:
    """Ground plane in the trench frame: ``h = h0 + gu * u + gv * v``; ``sigma`` its noise."""

    h0: float
    gu: float
    gv: float
    sigma: float

    @classmethod
    def from_plane(cls, plane: Plane, frame: TrenchFrame, sigma: float) -> GroundModel:
        """Express ``plane`` (local xyz) in the horizontal trench ``frame``."""
        n = plane.normal
        gx, gy = -float(n[0] / n[2]), -float(n[1] / n[2])
        z0 = float(plane.z_at(frame.origin[0], frame.origin[1]))
        return cls(
            h0=z0 - float(frame.origin[2]),
            gu=gx * float(frame.u[0]) + gy * float(frame.u[1]),
            gv=gx * float(frame.v[0]) + gy * float(frame.v[1]),
            sigma=float(sigma),
        )

    def at(self, u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
        """Ground height at frame position ``(u, v)``."""
        return np.asarray(self.h0 + self.gu * np.asarray(u) + self.gv * np.asarray(v))

    def rim_height(self, u: np.ndarray, a: np.ndarray, b: float) -> np.ndarray:
        """Height where the wall ``v = a + b h`` meets the ground at station ``u`` (exact)."""
        den = 1.0 - self.gv * b
        if abs(den) < 1e-9:
            den = 1e-9
        return np.asarray((self.h0 + self.gu * u + self.gv * a) / den)


@dataclass(frozen=True, slots=True)
class WallLine:
    """Side wall ``v = a + b h`` in the trench frame; ``n == 0`` marks a fallback (not fitted)."""

    a: float
    b: float
    sigma: float
    n: int

    def at(self, h: np.ndarray | float) -> np.ndarray:
        """Lateral position of the wall at height ``h``."""
        return np.asarray(self.a + self.b * np.asarray(h))

    @property
    def angle_deg(self) -> float:
        """Inclination from horizontal in degrees (90 = vertical)."""
        if abs(self.b) < 1e-9:
            return 90.0
        return math.degrees(math.atan(1.0 / abs(self.b)))

    @property
    def band(self) -> float:
        """Half thickness of the wall layer (noise-adaptive, at least 3 cm)."""
        return max(0.03, 4.0 * self.sigma)


@dataclass(frozen=True, slots=True)
class FloorModel:
    """Floor height along the axis, sampled at the profile stations."""

    #: Station positions along ``u`` (frame coordinates, centred).
    u: np.ndarray
    #: Floor height per station; gaps interpolated, never NaN.
    h: np.ndarray
    #: True where the station had its own floor points.
    measured: np.ndarray
    #: Robust noise of the floor points about the profile (m).
    sigma: float
    #: True when no station saw the floor and ``h`` is the detector's floor line.
    fallback: bool

    def at(self, u: np.ndarray | float) -> np.ndarray:
        """Floor height at arbitrary ``u`` (linear between stations, constant beyond)."""
        return np.asarray(np.interp(u, self.u, self.h))

    @property
    def band(self) -> float:
        """Half thickness of the floor layer (noise-adaptive, at least 3 cm)."""
        return max(0.03, 4.0 * self.sigma)


def _floor_ref(u: np.ndarray, h0: float, slope: float) -> np.ndarray:
    return h0 + slope * u


def _wall_band(
    suv: np.ndarray,
    ground: GroundModel,
    floor_h0: float,
    floor_slope: float,
    frac: tuple[float, float] = _WALL_FRAC,
    clear: float = _WALL_CLEAR,
) -> np.ndarray:
    """(N,) bool: points between the floor and the ground at ``frac`` of the local depth.

    Inside an open trench, only the walls (and the odd raised pipe or clutter) have points at
    mid height, so the default 15-85 % band isolates wall points without knowing where the walls
    are. ``clear`` keeps the band that far (m) from the floor and from the ground.
    """
    rel, above, below = _relative_height(suv, ground, floor_h0, floor_slope)
    return np.asarray((rel >= frac[0]) & (rel <= frac[1]) & (above > clear) & (below > clear))


def _relative_height(
    suv: np.ndarray, ground: GroundModel, floor_h0: float, floor_slope: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rel, above_floor, below_ground)`` per point: height as a fraction of the local depth
    (0 at the floor, 1 at the ground; 0 where the depth is under 5 cm) and the distances (m)
    above the floor line and below the ground plane."""
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    above = h - _floor_ref(u, floor_h0, floor_slope)
    below = ground.at(u, v) - h
    local_depth = above + below
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = above / np.where(local_depth > 0.05, local_depth, np.inf)
    return rel, above, below


def _densest(x: np.ndarray, lo: float, hi: float, bin_w: float) -> float | None:
    """Centre of the densest ``bin_w`` bin of ``x`` within ``[lo, hi]`` ([1, 2, 1] smoothed)."""
    sel = x[(x >= lo) & (x <= hi)]
    if sel.size < _MIN_WALL_POINTS or hi <= lo:
        return None
    n_bins = max(1, math.ceil((hi - lo) / bin_w))
    hist, edges = np.histogram(sel, bins=n_bins, range=(lo, hi))
    k = int(np.argmax(np.convolve(hist, [1, 2, 1], mode="same")))
    return float(0.5 * (edges[k] + edges[k + 1]))


def _fit_plane_wall(
    x: np.ndarray,
    h: np.ndarray,
    seed: np.ndarray,
    full: np.ndarray,
    centre: float,
    half_window: float,
) -> WallLine | None:
    """Robust ``x = a + b h``: seeded on the ``seed`` points near ``centre``, then refitted on
    the ``full`` points within the noise gate of the seed line.

    The second pass recovers the parts of the wall the seed missed (a battered wall spreads
    over more than the window across its height) and lengthens the lever arm of the slope, so
    the wall position extrapolates better to the floor and to the rim.

    The seed line is fitted on the upper half (by height) of the window's points when that is
    enough: pipes lie on the floor, so in a shallow trench the flank of a large pipe next to
    the wall fills the lower part of the band and would tilt a line fitted on all of it (a
    DN200 9 cm from the wall of a 0.6 m deep trench turned the wall to 70 deg).
    """
    near = seed & (np.abs(x - centre) < half_window)
    line = None
    if int(near.sum()) >= 2 * _MIN_WALL_POINTS:
        upper = near & (h >= float(np.median(h[near])))
        line = _fit_one_wall(x[upper], h[upper])
    if line is None:
        line = _fit_one_wall(x[near], h[near])
    if line is None:
        return None
    sel = full & (np.abs(x - line.at(h)) < max(0.04, 4.0 * line.sigma))
    return _fit_one_wall(x[sel], h[sel]) or line


def _repeated_median_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Siegel's repeated-median line ``y = a + b x`` (robust to just under half bad points).

    For the handful of per-height wall samples: a trimmed least-squares fit needs more points
    than that to tell an outlier from the line.
    """
    dx = x[None, :] - x[:, None]
    dy = y[None, :] - y[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.where(dx != 0.0, dy / dx, np.nan)
    b = float(np.nanmedian(np.nanmedian(slopes, axis=1)))
    return float(np.median(y - b * x)), b


def _outer_layer(
    s: np.ndarray, h: np.ndarray, rel: np.ndarray, reach: float, bin_w: float, gate: float
) -> tuple[np.ndarray, np.ndarray]:
    """Outermost dense layer of ``s`` (outward distance) in each wall height bin.

    Returns ``(height, position)`` for the ``_WALL_BINS`` bins of ``rel`` across
    :data:`_WALL_FRAC` (NaN where a bin has too few points or no layer): the median height of
    the bin's points and the position of its outer layer. In each bin the smoothed histogram
    of ``s`` is walked from the outside in to the first bin reaching
    :data:`_OUTER_PEAK_FRACTION` of the bin's highest one, then a few median steps within
    ``gate`` settle on that layer.
    """
    lo, hi = _WALL_FRAC
    k = np.clip(((rel - lo) / (hi - lo) * _WALL_BINS).astype(np.intp), 0, _WALL_BINS - 1)
    n_s = max(1, math.ceil(reach / bin_w))
    j = np.clip((s / bin_w).astype(np.intp), 0, n_s - 1)
    hist = np.bincount(k * n_s + j, minlength=_WALL_BINS * n_s).reshape(_WALL_BINS, n_s)
    sm = 2 * hist
    sm[:, 1:] += hist[:, :-1]
    sm[:, :-1] += hist[:, 1:]
    h_bin = np.full(_WALL_BINS, np.nan)
    pos = np.full(_WALL_BINS, np.nan)
    order = np.argsort(k, kind="stable")
    bounds = np.searchsorted(k[order], np.arange(_WALL_BINS + 1))
    for b in range(_WALL_BINS):
        if bounds[b + 1] - bounds[b] < _MIN_BIN_POINTS:
            continue
        row = sm[b]
        dense = np.flatnonzero(row >= max(_OUTER_PEAK_FRACTION * row.max(), 5))
        if dense.size == 0:
            continue
        idx = order[bounds[b] : bounds[b + 1]]
        sb = s[idx]
        m = (dense[-1] + 0.5) * bin_w
        for _ in range(4):
            sel = np.abs(sb - m) < gate
            if int(sel.sum()) < 3:
                break
            m = float(np.median(sb[sel]))
        pos[b] = m
        h_bin[b] = float(np.median(h[idx]))
    return h_bin, pos


def _fit_side_wall(
    v: np.ndarray,
    h: np.ndarray,
    rel: np.ndarray,
    band: np.ndarray,
    full: np.ndarray,
    side: float,
    reach: float,
    noise: float,
) -> WallLine | None:
    """One side wall ``v = a + b h`` from the outer envelope of the trench interior.

    Nothing is seen behind a wall: at every height the wall is the outermost dense layer of
    points on its side, whatever lies inside the trench (a pipe flank next to the wall, a pipe
    crossing at mid height, debris). The outer layer is found in each of a few height bins of
    the mid-height band, a repeated-median line through those positions seeds the wall, and a
    trimmed least-squares fit over every point of the full height within a noise gate of the
    seed gives the final line. The gate follows the spread of the points *behind* the seed
    line (only wall noise lies there), so a pipe a few centimetres inside the wall stays out.
    """
    s = side * v
    on_side = band & (s > 0.0) & (s < reach)
    gate0 = max(0.015, 3.0 * noise)
    hk, pos = _outer_layer(
        s[on_side], h[on_side], rel[on_side], reach, max(0.01, 2.0 * noise), gate0
    )
    ok = np.isfinite(pos)
    if int(ok.sum()) < _MIN_WALL_BINS:
        return None
    a0, b0 = _repeated_median_line(hk[ok], pos[ok])
    cand = np.flatnonzero(full & (s > 0.0))
    res = s[cand] - (a0 + b0 * h[cand])
    behind = res[(res > 0.0) & (res < 0.1)]
    spread = 1.4826 * float(np.median(behind)) if behind.size >= _MIN_WALL_POINTS else noise
    gate = max(0.012, 3.0 * spread, 3.0 * noise)
    near = cand[np.abs(res) < gate]
    return _fit_one_wall(v[near], h[near])


def fit_walls(
    suv: np.ndarray,
    ground: GroundModel,
    floor_h0: float,
    floor_slope: float,
    width: float,
    length: float,
) -> tuple[WallLine, WallLine]:
    """Fit the left (+v) and right (-v) side walls independently.

    Each wall is the outer envelope of the points on its own side of the axis (see
    :func:`_fit_side_wall`), so neither the opposite wall nor anything inside the trench enters
    its fit, from 0.25 m slot trenches to 3 m wide pits and battered walls.

    Args:
        suv: (N, 3) points in the trench frame ``(u, v, h)``.
        ground: ground model in the frame.
        floor_h0, floor_slope: detector floor line ``h = floor_h0 + floor_slope * u``.
        width, length: detector footprint; they bound the search, they do not place the walls.

    Returns:
        ``(left, right)``. A wall that cannot be fitted (too few points, too little height
        span, implausible batter) falls back to a vertical line through the detector's wall
        position with ``n == 0`` and the ground noise as its sigma. The detector measures the
        walls at mid depth, so for a wall of constant batter that line still gives the true
        mean width and cross-section area (and volume); only the batter is lost.
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    corner = min(0.25, 0.2 * length)
    core = np.abs(u) < length / 2 - corner
    rel, above_floor, below_ground = _relative_height(suv, ground, floor_h0, floor_slope)
    lo, hi = _WALL_FRAC
    band = (
        core
        & (rel >= lo)
        & (rel <= hi)
        & (above_floor > _WALL_CLEAR)
        & (below_ground > _WALL_CLEAR)
    )
    clear = max(0.03, 4.0 * ground.sigma)
    full = core & (above_floor > clear) & (below_ground > clear) & (rel <= 1.0)
    depth = float(ground.h0 - floor_h0)
    # a wall battered up to the steepest accepted batter, over the band's height around mid depth
    reach = width / 2 + 0.3 + _MAX_WALL_BATTER * 0.5 * (hi - lo) * max(depth, 0.0)
    out: list[WallLine] = []
    for side in (1.0, -1.0):
        line = _fit_side_wall(v, h, rel, band, full, side, reach, ground.sigma)
        ok = line is not None and abs(line.b) <= _MAX_WALL_BATTER and side * line.a > 0.0
        if ok and line is not None:
            out.append(line)
        else:
            out.append(WallLine(a=side * width / 2, b=0.0, sigma=max(ground.sigma, 1e-3), n=0))
    return out[0], out[1]


def fit_end_walls(
    suv: np.ndarray,
    ground: GroundModel,
    floor_h0: float,
    floor_slope: float,
    left: WallLine,
    right: WallLine,
    length: float,
) -> tuple[float, float] | None:
    """Positions ``(u_minus, u_plus)`` of the two end walls at mid depth, or ``None``.

    Uses the mid-height points strictly between the fitted side walls: in an open trench these
    are end-wall points (pipes and clutter spread along ``u`` and do not form a peak). Each end
    wall is a robust line ``u = a + b h`` evaluated halfway between floor and ground.
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    inset_l = max(0.03, 3.0 * left.sigma)
    inset_r = max(0.03, 3.0 * right.sigma)
    between = (v < left.at(h) - inset_l) & (v > right.at(h) + inset_r)
    band = _wall_band(suv, ground, floor_h0, floor_slope) & between
    clear = max(0.03, 4.0 * ground.sigma)
    full = _wall_band(suv, ground, floor_h0, floor_slope, (0.0, 1.0), clear) & between
    bin_w = max(0.01, 2.0 * ground.sigma)
    reach = length / 2 + 0.5
    ends: list[float] = []
    for side in (-1.0, 1.0):
        peak = _densest(u[band], 0.0 if side > 0 else -reach, reach if side > 0 else 0.0, bin_w)
        if peak is None:
            return None
        line = _fit_plane_wall(u, h, band, full, peak, 0.15)
        if line is None or abs(line.b) > _MAX_WALL_BATTER:
            return None
        h_mid = 0.5 * (
            float(_floor_ref(np.array(line.a), floor_h0, floor_slope))
            + float(ground.at(line.a, 0.0))
        )
        ends.append(float(line.at(h_mid)))
    if ends[1] - ends[0] < 0.15:
        return None
    return ends[0], ends[1]


def _fit_one_wall(v: np.ndarray, h: np.ndarray) -> WallLine | None:
    if v.size < _MIN_WALL_POINTS or float(np.ptp(h)) < _MIN_WALL_SPAN:
        return None
    a, b, sigma = robust_line(h, v)
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    return WallLine(a=a, b=b, sigma=sigma, n=int(v.size))


def fit_floor(
    suv: np.ndarray,
    pipes: list[tuple[np.ndarray, np.ndarray, float]],
    left: WallLine,
    right: WallLine,
    floor_h0: float,
    floor_slope: float,
    length: float,
    stations_u: np.ndarray,
    half_window: float,
    ground_sigma: float,
) -> FloorModel:
    """Floor height at each station from the floor points between the walls.

    Args:
        suv: (N, 3) points in the trench frame.
        pipes: detected pipes ``(axis point, unit direction, radius)`` in frame coordinates;
            their surface layers are excluded from the floor.
        left, right: fitted side walls; the floor is inset from each by its own noise.
        floor_h0, floor_slope: detector floor line, the reference for the search window.
        length: trench length (the floor is inset from the end walls as well).
        stations_u: station positions along ``u``.
        half_window: half length of the along-axis window of a station.
        ground_sigma: scan noise, scales the vertical search window.
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    hf = _floor_ref(u, floor_h0, floor_slope)
    inset_l = max(0.02, 3.0 * left.sigma)
    inset_r = max(0.02, 3.0 * right.sigma)
    inset_e = max(0.02, 3.0 * max(left.sigma, right.sigma))
    win = max(0.10, 6.0 * ground_sigma)
    cand = (
        (np.abs(h - hf) < win)
        & (v < left.at(hf) - inset_l)
        & (v > right.at(hf) + inset_r)
        & (np.abs(u) < length / 2 - inset_e)
    )
    if pipes:
        idx = np.flatnonzero(cand)
        cand[idx[near_pipes(suv[idx], pipes, ground_sigma)]] = False
    n_st = len(stations_u)
    h_st = np.full(n_st, np.nan)
    sigma = max(ground_sigma, 1e-3)
    if int(cand.sum()) >= _MIN_STATION_POINTS:
        uc, hc = u[cand], h[cand]
        res = hc - hf[cand]
        sigma = max(float(1.4826 * np.median(np.abs(res - np.median(res)))), 1e-3)
        gate = max(0.03, 3.0 * sigma)
        order = np.argsort(uc, kind="stable")
        uc, hc = uc[order], hc[order]
        lo = np.searchsorted(uc, stations_u - half_window, side="left")
        hi = np.searchsorted(uc, stations_u + half_window, side="right")
        for i in range(n_st):
            if hi[i] - lo[i] >= _MIN_STATION_POINTS:
                h_st[i] = _mode_median(hc[lo[i] : hi[i]], gate)
    measured = np.isfinite(h_st)
    fallback = not measured.any()
    if fallback:
        h_st = _floor_ref(stations_u, floor_h0, floor_slope)
    elif not measured.all():
        h_st = _fill_gaps(stations_u, h_st, measured)
    return FloorModel(u=stations_u, h=h_st, measured=measured, sigma=sigma, fallback=fallback)


def _mode_median(z: np.ndarray, gate: float) -> float:
    """Median that walks to the lowest dense layer: re-centred on the points within ``gate``.

    The walk starts at a low quantile, not at the median: the floor is the lowest surface, and
    where pipes (or debris) cover most of a narrow floor the median of the station lies on
    them (a deep 0.44 m trench with two DN110 side by side measured 6 cm shallow).
    """
    m = float(np.quantile(z, 0.15))
    for _ in range(3):
        sel = z[np.abs(z - m) < gate]
        if sel.size < _MIN_STATION_POINTS:
            break
        new = float(np.median(sel))
        if abs(new - m) < 1e-5:
            return new
        m = new
    return m


def _fill_gaps(x: np.ndarray, y: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Interpolate interior gaps; extend the ends along a line fit when it is well supported."""
    xo, yo = x[ok], y[ok]
    out = np.interp(x, xo, yo)
    if xo.size >= 3 and float(np.ptp(xo)) > 0.25 * float(np.ptp(x)):
        a, b, _ = robust_line(xo, yo)
        ends = (x < xo[0]) | (x > xo[-1])
        out[ends] = a + b * x[ends]
    return np.asarray(out)


def local_wall_offsets(
    suv: np.ndarray, wall: WallLine, centres: np.ndarray, half_window: float, keep: np.ndarray
) -> np.ndarray:
    """Per-window wall offset ``a`` (the slope ``b`` stays global); NaN where too few points.

    The wall points are those of ``keep`` within the wall layer of the global line. The median
    of ``v - b h`` in each window along ``u`` is a robust local wall position.
    """
    out = np.full(len(centres), np.nan)
    if wall.n == 0:
        return out
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    sel = keep & (np.abs(v - wall.at(h)) < max(0.03, 3.0 * wall.sigma))
    if int(sel.sum()) < _MIN_LOCAL_WALL_POINTS:
        return out
    us = u[sel]
    off = v[sel] - wall.b * h[sel]
    order = np.argsort(us, kind="stable")
    us, off = us[order], off[order]
    lo = np.searchsorted(us, centres - half_window, side="left")
    hi = np.searchsorted(us, centres + half_window, side="right")
    for i in range(len(centres)):
        if hi[i] - lo[i] >= _MIN_LOCAL_WALL_POINTS:
            out[i] = float(np.median(off[lo[i] : hi[i]]))
    return out


def classify(
    suv: np.ndarray,
    ground: GroundModel,
    left: WallLine,
    right: WallLine,
    floor: FloorModel,
    length: float,
    pipes: list[tuple[np.ndarray, np.ndarray, float]],
) -> np.ndarray:
    """Per-point labels from the fitted trench model (vectorised, any number of points).

    Args:
        suv: (N, 3) points in the trench frame.
        ground, left, right, floor: the fitted model.
        length: trench length.
        pipes: ``(axis_point, unit direction, radius)`` per utility, in frame coordinates.

    Returns:
        (N,) uint8 :class:`~trenchtwin.model.Label` values. GROUND outside the opening,
        FLOOR / WALL inside it (the end walls included), UTILITY around each detected pipe,
        UNCLASSIFIED for anything else (debris, vegetation, points above the ground).
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    labels = np.full(len(suv), Label.UNCLASSIFIED, dtype=np.uint8)
    thr_g = float(np.clip(3.5 * ground.sigma, 0.02, 0.12))
    dg = h - ground.at(u, v)
    hf = floor.at(u)
    end_band = max(left.band, right.band)
    v_l, v_r = left.at(h), right.at(h)
    # inside the opening, with room for the wall noise behind the wall surfaces
    in_plan = (v < v_l + left.band) & (v > v_r - right.band) & (np.abs(u) < length / 2 + end_band)
    below = dg < -thr_g
    labels[np.abs(dg) < thr_g] = Label.GROUND
    in_trench = in_plan & below & (h > hf - floor.band)
    is_floor = in_trench & (h < hf + floor.band)
    labels[is_floor] = Label.FLOOR
    near_wall = (
        (np.abs(v - v_l) < left.band)
        | (np.abs(v - v_r) < right.band)
        | (np.abs(np.abs(u) - length / 2) < end_band)
    )
    labels[in_trench & ~is_floor & near_wall] = Label.WALL
    if pipes:
        idx = np.flatnonzero(in_plan & below)
        labels[idx[near_pipes(suv[idx], pipes, floor.sigma)]] = Label.UTILITY
    return labels


def near_pipes(
    suv: np.ndarray, pipes: list[tuple[np.ndarray, np.ndarray, float]], sigma: float
) -> np.ndarray:
    """(N,) bool: points within the surface layer of any pipe (radius + noise band)."""
    mask = np.zeros(len(suv), dtype=bool)
    for point, direction, radius in pipes:
        rel = suv - point
        along = rel @ direction
        radial = np.linalg.norm(rel - np.outer(along, direction), axis=1)
        mask |= radial < radius + max(0.02, 3.0 * sigma, 0.2 * radius)
    return mask
