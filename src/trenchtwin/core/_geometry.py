"""Trench geometry from a detected frame: wall fits, floor profile, depth, widths and labels.

Everything here works in the trench frame of :class:`~trenchtwin.model.TrenchFrame`: ``u`` along
the axis (``0`` at the middle of the trench), ``v`` across it (+v is the left wall) and ``h`` the
height above the frame origin (ground level at the trench centre).

Design notes
------------
* **Each side wall is fitted on its own** as a plane ``v = a + b h + c u`` from the points on
  its side of the axis, so the opposite wall never enters the fit, from 0.25 m slot trenches
  to 3 m wide pits. Nothing is seen behind a wall, so its seed is the outermost dense layer of
  mid-height points (15-85 % of the local depth) in cells along the axis and up the wall, in a
  frame sheared until the wall is vertical and parallel to the axis there (a pipe flank beside
  the wall, a 45 deg batter or a slightly turned detector axis cannot move it). The final
  plane is a trimmed fit around the wall's measured relief, so a rough wall is averaged, not
  enveloped. The drift ``c`` of the two walls turns the frame onto them.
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

from trenchtwin.model import Label, TrenchFrame

from ._ground import GroundSurface

__all__ = [
    "FloorModel",
    "FloorStep",
    "GroundModel",
    "WallLine",
    "classify",
    "find_floor_step",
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
#: Distances (m) from an end wall's face over which the wall band and the floor are counted inside
#: the trench and beyond the face, and the share of the inside count beyond which they go on past
#: the face, so that it is no end wall. The floor is counted from farther out: a face's own foot
#: can lie behind the face fitted to the band (see fit_end_walls).
_END_WINDOW = (0.1, 0.5)
_FLOOR_WINDOW = (0.3, 0.5)
_MAX_BEYOND_END = 0.5
#: Height bins of the wall band in which the outermost layer is located, and how many of them
#: must see it for a wall fit.
_WALL_BINS = 7
_MIN_WALL_BINS = 4
#: Minimum points in a height bin, and the fraction of the bin's densest lateral position the
#: outermost layer must reach (a wall behind a denser pipe flank still counts).
_MIN_BIN_POINTS = 8
_OUTER_PEAK_FRACTION = 0.3
#: Passes of the wall seed: each measures the outer layer in a frame sheared by the batter and
#: drift of the previous one (the first assumes a vertical wall parallel to the axis).
_WALL_SEED_PASSES = 3
#: Along-axis slabs of the wall cells: at least this long (m), about this many points per cell
#: on average, and at most this many slabs.
_WALL_SLAB = 0.3
_WALL_CELL_POINTS = 40
_MAX_WALL_SLABS = 24
#: Thin slabs that follow the relief of a wall along the axis: at least this long (m) and about
#: this many points each.
_WALL_FINE_SLAB = 0.05
_WALL_SLAB_POINTS = 60
#: Minimum floor points for a station to count as measured.
_MIN_STATION_POINTS = 5
#: The floor layer is the lowest height bin reaching this fraction of the densest one (and
#: this smoothed count, ~2 points per bin): a pipe crown in a narrow trench can out-dense the
#: floor beside it, stray points below the floor never reach it.
_LAYER_FRACTION = 0.3
_LAYER_MIN_COUNT = 18.0
#: A station level with more than this fraction of its layer over 2.5 sigma below it sits on
#: something lying on the floor, not on the floor (see :func:`_lowest_layer`).
_BELOW_FRACTION = 0.1
#: Lateral strips of a station window (see :func:`_strip_centre`): at least this wide (m),
#: about this many points each on average, and at least this many strips with points for the
#: strip estimate (else the lowest layer stands).
_STRIP_WIDTH = 0.03
_STRIP_POINTS = 10
_MIN_STRIPS = 3
#: Strips whose medians agree within this many standard errors form the floor.
_STRIP_AGREE = 2.5
#: At most this fraction of the strips may disagree with the floor strips (a duct or a cable
#: lying on the floor); more of them and the lowest layer of the window is the floor.
_STRIP_OUTLIERS = 0.1
#: Strips a station needs for a second chance (a line across the trench, or smooth relief
#: in the tolerance; see :func:`_strip_centre`): fewer prove nothing about a line.
_MIN_SECOND_STRIPS = 8
#: Steepest fall of the floor across the trench (|dh/dv|) the strips follow; the fraction of
#: the stations with strips that must find it, and how closely (|dh/dv|).
_MAX_CROSS_FALL = 0.3
_CROSS_SUPPORT = 1.0 / 3.0
_CROSS_AGREE = 0.02
#: Strip medians scattered about the floor by smooth relief across it (scan noise
#: correlated over decimetres warps a phone scan by millimetres) still agree within this
#: many sigmas of that relief: the robust scatter of the strips below the floor's centre
#: (whatever lies on the floor only raises strips) beyond what neighbouring strips differ by
#: (scan noise and anything alternating across, like ducts side by side). It is capped by
#: the ground's own spread beyond the scan noise (the same scanner warps the ground as
#: much; a scan without that has no relief allowance at all) and by :data:`_RELIEF_CAP`
#: (m): the strips over a pipe lie a radius or more above the floor beside it.
_STRIP_RELIEF = 3.0
_RELIEF_CAP = 0.01
#: The strips' level is not the floor when their lower tail outweighs their upper one by this
#: fraction of their points: a floor layer is symmetric about its centre.
_STRIP_SKEW = 0.05
#: The thickest floor layer (a sigma, from its lower half) the strips measure: this many scan
#: noise sigmas, or the absolute value below, whichever is larger. A rough bottom stays well
#: under it; strips that reach up a pipe flank or an end wall do not.
_STRIP_THICK = 3.0
_STRIP_THICK_MIN = 0.03
#: Where the strips disagree, the lowest layer is located with the floor's own spread when
#: that exceeds the scan noise by this factor (see :func:`fit_floor`).
_OWN_SPREAD = 1.5
#: ... measured on at least this many stations whose strips agree per station where they do
#: not (a few agreeing stations in a trench whose floor is covered are no measure of it).
_OWN_SEEN = 0.5
#: Fraction of the width between the walls the floor strips must span to count as wall to wall.
_WALL_TO_WALL = 0.7
#: Half length (m) of the window along the axis in which the wall foot is located, and the
#: wall-foot points a station's own window needs for a local foot level.
_FOOT_HALF_WINDOW = 0.5
_MIN_FOOT_POINTS = 20
#: Minimum wall points in a station window for a local width (else the global wall line).
_MIN_LOCAL_WALL_POINTS = 8
#: A step in the floor (see :func:`find_floor_step`): smallest change of level (m) modelled,
#: longest drop along the axis (m, a steep ramp; longer is a slope), stations each level needs,
#: and the half height (m) of the band about the detector's floor line it is searched in.
_STEP_MIN = 0.10
_STEP_RAMP_MAX = 1.0
_STEP_PLATEAU = 4
_STEP_BAND = 0.8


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


#: Fixed-point steps that move a rim height from the ground's plane onto its surface.
_RIM_STEPS = 6


@dataclass(frozen=True, slots=True)
class GroundModel:
    """Ground in the trench frame: the plane ``h = h0 + gu * u + gv * v``, or the ground
    ``surface`` (local xyz) when it departs from that plane; ``sigma`` its noise."""

    h0: float
    gu: float
    gv: float
    sigma: float
    #: non-planar ground (local xyz) and the frame that maps ``(u, v)`` onto it
    surface: GroundSurface | None = None
    frame: TrenchFrame | None = None

    @classmethod
    def from_surface(cls, surface: GroundSurface, frame: TrenchFrame, sigma: float) -> GroundModel:
        """Express ``surface`` (local xyz) in the horizontal trench ``frame``; ``gu``/``gv`` are
        the slopes of its plane."""
        z0 = float(surface.z_at(frame.origin[0], frame.origin[1]))
        return cls(
            h0=z0 - float(frame.origin[2]),
            gu=surface.a * float(frame.u[0]) + surface.b * float(frame.u[1]),
            gv=surface.a * float(frame.v[0]) + surface.b * float(frame.v[1]),
            sigma=float(sigma),
            surface=None if surface.is_plane else surface,
            frame=None if surface.is_plane else frame,
        )

    def at(self, u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
        """Ground height at frame position ``(u, v)``."""
        if self.surface is None or self.frame is None:
            return np.asarray(self.h0 + self.gu * np.asarray(u) + self.gv * np.asarray(v))
        f = self.frame
        u, v = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
        x = float(f.origin[0]) + u * float(f.u[0]) + v * float(f.v[0])
        y = float(f.origin[1]) + u * float(f.u[1]) + v * float(f.v[1])
        return np.asarray(self.surface.z_at(x, y) - float(f.origin[2]))

    def rim_height(self, u: np.ndarray, a: np.ndarray, b: float) -> np.ndarray:
        """Height where the wall ``v = a + b h`` meets the ground at station ``u`` (exact on a
        plane; a few fixed-point steps on the surface from there)."""
        den = 1.0 - self.gv * b
        if abs(den) < 1e-9:
            den = 1e-9
        h = np.asarray((self.h0 + self.gu * u + self.gv * a) / den)
        if self.surface is not None:
            for _ in range(_RIM_STEPS):
                h = self.at(u, np.asarray(a) + b * h)
        return h


@dataclass(frozen=True, slots=True)
class WallLine:
    """Side wall ``v = a + b h`` in the trench frame; ``n == 0`` marks a fallback (not fitted).

    ``c`` is the lateral drift ``dv/du`` of the fitted wall plane: the angle (``atan c``) at
    which the wall runs against the frame axis. It is measured to align the frame with the
    walls and is not part of :meth:`at`.
    """

    a: float
    b: float
    sigma: float
    n: int
    c: float = 0.0
    #: Curvature of the wall in plan: its points lie ``bend * u**2`` (plus a constant) off the
    #: plane, so a trench that curves bows both walls the same way (1/m).
    bend: float = 0.0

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
class FloorStep:
    """A change of floor level along the trench: the floor ``h = h0 + slope u`` drops (or
    rises) by ``jump`` between ``u0`` and ``u1`` (equal for a vertical face, apart for a ramp).
    """

    h0: float
    slope: float
    u0: float
    u1: float
    jump: float

    def offset(self, u: np.ndarray | float) -> np.ndarray:
        """Departure of the floor from its line ``h0 + slope u`` at ``u``."""
        t = (np.asarray(u, dtype=np.float64) - self.u0) / max(self.u1 - self.u0, 1e-6)
        return np.asarray(self.jump * np.clip(t, 0.0, 1.0))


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
    #: True where the floor between the walls was hidden (or sat on something lying on it) and
    #: ``h`` is the height of the wall foot instead; such stations are not ``measured``.
    covered: np.ndarray
    #: One-sided noise of the floor points *above* the profile (m); well over ``sigma`` when
    #: something not identified as a pipe lies on the floor.
    sigma_above: float = 0.0
    #: True where the station's level could not be checked against the foot of the walls (too
    #: few points there) nor was seen from wall to wall: whatever covered the floor there
    #: unidentified would hold the level up unnoticed. ``None``: no station is unchecked.
    unchecked: np.ndarray | None = None
    #: True where the station's level is the centre of a floor layer seen consistently from
    #: wall to wall (lateral strips that agree): nothing covers the floor there, so the level
    #: follows the floor's own relief along the trench. ``None``: no such station.
    wall_to_wall: np.ndarray | None = None
    #: Fall of the floor across the trench (``dh/dv``) per station, where its level was
    #: measured about it; ``h`` is the level at ``v_mid``. ``None``: no station falls across.
    cross: np.ndarray | None = None
    #: Middle of the floor between the walls (``v``) per station; set with ``cross``.
    v_mid: np.ndarray | None = None
    #: Standard error (m) of the level at the stations seen from wall to wall (NaN
    #: elsewhere); ``None``: not measured.
    level_se: np.ndarray | None = None
    #: A step of the floor between stations (:func:`find_floor_step`), kept sharp by :meth:`at`.
    step: FloorStep | None = None

    def at(self, u: np.ndarray | float) -> np.ndarray:
        """Floor height at arbitrary ``u`` (linear between stations, constant beyond), in the
        middle of the floor between the walls. A step is interpolated with its drop taken out
        and put back where it is, so it is not smeared over the stations either side."""
        if self.step is None:
            return _interp_stations(u, self.u, self.h)
        flat = _interp_stations(u, self.u, self.h - self.step.offset(self.u))
        return np.asarray(flat + self.step.offset(u))

    def at_uv(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Floor height at ``(u, v)``: :meth:`at` plus the fall across the trench."""
        h = self.at(u)
        if self.cross is None or self.v_mid is None:
            return h
        cross = _interp_stations(u, self.u, self.cross)
        return np.asarray(h + cross * (v - _interp_stations(u, self.u, self.v_mid)))

    @property
    def band(self) -> float:
        """Half thickness of the floor layer (noise-adaptive, at least 3 cm)."""
        return max(0.03, 4.0 * self.sigma)


def _interp_stations(x: np.ndarray | float, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """``np.interp(x, xp, fp)`` for evenly spaced ``xp``, by direct indexing.

    The profile stations are evenly spaced, so the segment of each ``x`` is an index, not a
    binary search: about 3x faster on the full cloud, equal to ``np.interp`` to rounding.
    Falls back to ``np.interp`` for uneven or very short station lists and for scalars.
    """
    n = len(xp)
    xa = np.asarray(x, dtype=np.float64)
    if n < 3 or xa.ndim == 0 or xa.size < 1024:
        return np.asarray(np.interp(xa, xp, fp))
    step = (float(xp[-1]) - float(xp[0])) / (n - 1)
    if step <= 0.0 or not np.allclose(np.diff(xp), step, rtol=1e-9, atol=0.0):
        return np.asarray(np.interp(xa, xp, fp))
    t = (xa - float(xp[0])) * (1.0 / step)
    if not np.isfinite(t).all():  # NaN propagates in np.interp; an index cannot
        return np.asarray(np.interp(xa, xp, fp))
    j = np.clip(t, 0.0, n - 2).astype(np.intp)
    w = np.clip(t - j, 0.0, 1.0)
    f0 = fp[j]
    return np.asarray(f0 + (fp[j + 1] - f0) * w)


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


def _outer_cells(t: np.ndarray, cell: np.ndarray, n_cells: int, bin_w: float) -> np.ndarray:
    """Position of the outermost dense layer of ``t`` (outward distance, ``>= 0``) per cell.

    In each cell the smoothed histogram of ``t`` is walked from the outside in to the first bin
    reaching :data:`_OUTER_PEAK_FRACTION` of the cell's highest one (so a wall behind a denser
    pipe flank still counts, and stray points behind the wall never do); a few mean-shift steps
    with a flat kernel of one bin settle on that layer. NaN where a cell holds fewer than
    :data:`_MIN_BIN_POINTS` points or has no layer. Vectorised over all cells.
    """
    n_t = max(1, math.ceil(float(t.max()) / bin_w) + 1) if t.size else 1
    j = np.minimum((t / bin_w).astype(np.intp), n_t - 1)
    hist = np.bincount(cell * n_t + j, minlength=n_cells * n_t).reshape(n_cells, n_t)
    sm = 2 * hist
    sm[:, 1:] += hist[:, :-1]
    sm[:, :-1] += hist[:, 1:]
    dense = sm >= np.maximum(_OUTER_PEAK_FRACTION * sm.max(axis=1), 5)[:, None]
    has = dense.any(axis=1) & (np.bincount(cell, minlength=n_cells) >= _MIN_BIN_POINTS)
    m = (n_t - 0.5 - np.argmax(dense[:, ::-1], axis=1)) * bin_w
    for _ in range(4):
        d = t - m[cell]
        sel = np.abs(d) < bin_w
        n_sel = np.bincount(cell[sel], minlength=n_cells)
        shift = np.bincount(cell[sel], weights=d[sel], minlength=n_cells)
        m = m + np.where(n_sel >= 3, shift / np.maximum(n_sel, 1), 0.0)
    return np.where(has, m, np.nan)


def _nanmedian_rows(x: np.ndarray) -> np.ndarray:
    """Median of each row ignoring NaN (NaN for an all-NaN row), without the warning."""
    out = np.full(x.shape[0], np.nan)
    ok = np.isfinite(x).any(axis=1)
    if ok.any():
        out[ok] = np.nanmedian(x[ok], axis=1)
    return out


def _two_way_plane(
    pos: np.ndarray, hk: np.ndarray, uk: np.ndarray
) -> tuple[float, float, float] | None:
    """Robust plane ``pos = a + b h + c u`` through a (height bin x slab) grid of positions.

    Median-polish style: ``c`` is a repeated-median line through the slab medians of
    ``pos - b h``, then ``(a, b)`` one through the height-bin medians of ``pos - c u``. A row
    or column that is wrong as a whole (the flank of a large pipe filling the lower bins, a
    stretch of wall hidden by spoil) is outvoted, not averaged in. ``None`` when fewer than
    :data:`_MIN_WALL_BINS` height bins hold a position.
    """
    ok = np.isfinite(pos)
    rows = np.flatnonzero(ok.sum(axis=1) > 0)
    if rows.size < _MIN_WALL_BINS:
        return None
    hk = np.where(ok, hk, np.nan)
    uk = np.where(ok, uk, np.nan)
    cols = np.flatnonzero(ok.sum(axis=0) >= 2)
    h_row = _nanmedian_rows(hk)[rows]
    u_col = _nanmedian_rows(uk.T)[cols]
    a = b = c = 0.0
    for _ in range(3):
        if cols.size >= 2 and float(np.ptp(u_col)) > 0.0:
            _, c = _repeated_median_line(u_col, _nanmedian_rows((pos - b * hk).T)[cols])
        a, b = _repeated_median_line(h_row, _nanmedian_rows(pos - c * uk)[rows])
    return a, b, c


def _robust_plane(
    h: np.ndarray, u: np.ndarray, y: np.ndarray, iters: int = 4
) -> tuple[float, float, float, float]:
    """``y = a + b h + c u`` by iteratively trimmed least squares; returns ``(a, b, c, sigma)``.

    The plane counterpart of :func:`robust_line` (same trimming at ``max(3 sigma, 4 mm)``),
    solved on centred coordinates so it stays well conditioned at any offset.
    """
    h0, u0 = float(np.mean(h)), float(np.mean(u))
    hc, uc = h - h0, u - u0
    keep = np.ones(h.size, dtype=bool)
    coef = np.array([float(np.median(y)), 0.0, 0.0])
    sigma = 1e-4
    for _ in range(iters):
        # 3x3 normal equations on centred coordinates (the same least-squares plane as an
        # SVD solve for this well-conditioned design, without building the design matrix)
        hk, uk, yk = hc[keep], uc[keep], y[keep]
        sh, su, sy = float(hk.sum()), float(uk.sum()), float(yk.sum())
        normal = np.array(
            [
                [float(hk.size), sh, su],
                [sh, float(hk @ hk), float(hk @ uk)],
                [su, float(hk @ uk), float(uk @ uk)],
            ]
        )
        rhs = np.array([sy, float(hk @ yk), float(uk @ yk)])
        try:
            coef = np.linalg.solve(normal, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(normal, rhs, rcond=None)[0]
        res = y - (coef[0] + coef[1] * hc + coef[2] * uc)
        sigma = float(1.4826 * np.median(np.abs(res[keep])))
        new_keep = np.abs(res) < max(3.0 * sigma, 0.004)
        if int(new_keep.sum()) < 10:
            break
        keep = new_keep
    a = float(coef[0] - coef[1] * h0 - coef[2] * u0)
    return a, float(coef[1]), float(coef[2]), max(sigma, 1e-4)


def _fit_side_wall(
    u: np.ndarray,
    v: np.ndarray,
    h: np.ndarray,
    rel: np.ndarray,
    band: np.ndarray,
    full: np.ndarray,
    side: float,
    reach: float,
    noise: float,
    core_half: float,
) -> WallLine | None:
    """One side wall ``v = a + b h (+ c u)`` from the outer envelope of the trench interior.

    Nothing is seen behind a wall: at every height the wall is the outermost dense layer of
    points on its side, whatever lies inside the trench (a pipe flank next to the wall, a pipe
    crossing at mid height, debris). The mid-height band on this side is cut into cells (a few
    height bins times slabs along the axis), the outer layer is located in each cell, and a
    robust two-way fit through the cell positions (:func:`_two_way_plane`) seeds the wall
    plane. The cells are taken in a frame sheared by the seed of the previous pass, so in the
    end the wall is vertical and parallel to the axis in that frame: the outer layer of a
    cell is then the wall itself, not the outer edge of a slanted strip of it (half a bin
    height times the batter further out, 6 cm for a 45 deg wall) or of a wall the detector's
    axis is slightly turned against (both walls 2-4 cm out over an 11 m trench at 0.5 deg).

    A trimmed least-squares plane over every point of the full height within a gate of the
    seed gives the final wall. The gate follows the spread of the points *behind* the seed
    (only the wall itself lies there: its noise and roughness), so a pipe a few centimetres
    inside a smooth wall stays out while a rough wall is averaged and not enveloped.
    The returned line carries the plane's lateral drift ``c`` (``dv/du``) for the frame.
    """
    s = side * v
    on = np.flatnonzero(band & (s > 0.0) & (s < reach))
    if on.size < _MIN_WALL_POINTS:
        return None
    s_on, h_on, u_on = s[on], h[on], u[on]
    lo, hi = _WALL_FRAC
    k = np.clip(((rel[on] - lo) / (hi - lo) * _WALL_BINS).astype(np.intp), 0, _WALL_BINS - 1)
    n_slab = int(
        np.clip(
            on.size // (_WALL_BINS * _WALL_CELL_POINTS),
            1,
            max(1, min(_MAX_WALL_SLABS, int(2.0 * core_half / _WALL_SLAB))),
        )
    )
    slab = np.clip(((u_on + core_half) / (2.0 * core_half) * n_slab).astype(np.intp), 0, n_slab - 1)
    cell = k * n_slab + slab
    n_cells = _WALL_BINS * n_slab
    cnt = np.maximum(np.bincount(cell, minlength=n_cells), 1)
    hk = (np.bincount(cell, weights=h_on, minlength=n_cells) / cnt).reshape(_WALL_BINS, n_slab)
    uk = (np.bincount(cell, weights=u_on, minlength=n_cells) / cnt).reshape(_WALL_BINS, n_slab)
    a0, b0, c0 = 0.0, 0.0, 0.0
    for _ in range(_WALL_SEED_PASSES):
        stretch = math.sqrt(1.0 + b0 * b0)  # lateral thickness of a wall layer of normal noise
        t = s_on - b0 * h_on - c0 * u_on
        t0 = float(np.min(t))
        pos = _outer_cells(t - t0, cell, n_cells, max(0.01, 2.0 * noise * stretch)) + t0
        plane = _two_way_plane(pos.reshape(_WALL_BINS, n_slab), hk, uk)
        if plane is None:
            return None
        da, db, dc = plane
        a0, b0, c0 = da, b0 + db, c0 + dc
        if abs(db) < 0.005 and abs(dc) * core_half < 0.005:
            break
    stretch = math.sqrt(1.0 + b0 * b0)
    bin_w = max(0.01, 2.0 * noise * stretch)
    # The wall's own relief along the axis (a rough or wavy face): the outer layer of thin
    # slabs over the whole band height, in the frame where the seed plane is vertical and
    # parallel to the axis. Gating around this local surface instead of the plane keeps the
    # hollows of a rough wall in the final fit (a plane gated on the bumps envelopes it).
    t = s_on - b0 * h_on - c0 * u_on
    t0 = float(np.min(t))
    n_fine = int(
        np.clip(on.size // _WALL_SLAB_POINTS, 1, max(1, int(2.0 * core_half / _WALL_FINE_SLAB)))
    )
    fine = np.clip(((u_on + core_half) / (2.0 * core_half) * n_fine).astype(np.intp), 0, n_fine - 1)
    local = _outer_cells(t - t0, fine, n_fine, bin_w) + t0 - a0
    seen = np.isfinite(local)
    centres = -core_half + (np.arange(n_fine) + 0.5) * (2.0 * core_half / n_fine)
    cand = np.flatnonzero(full & (s > 0.0))
    res = s[cand] - (a0 + b0 * h[cand] + c0 * u[cand])
    if int(seen.sum()) >= 2:
        res = res - np.interp(u[cand], centres[seen], local[seen])
    behind = res[(res > 0.0) & (res < 0.1)]
    spread = 1.4826 * float(np.median(behind)) if behind.size >= _MIN_WALL_POINTS else noise
    gate = max(0.012, 3.0 * spread, 3.0 * noise * stretch)
    near = cand[np.abs(res) < gate]
    if near.size < _MIN_WALL_POINTS or float(np.ptp(h[near])) < _MIN_WALL_SPAN:
        return None
    a, b, c, sigma = _robust_plane(h[near], u[near], v[near])
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return None
    return WallLine(
        a=a, b=b, sigma=sigma, n=int(near.size), c=c, bend=_bend(near, u, v, h, a, b, c)
    )


def _bend(near: np.ndarray, u: np.ndarray, v: np.ndarray, h: np.ndarray, *abc: float) -> float:
    """Least-squares ``k`` of the wall points' offsets from their plane as ``k u^2`` + const."""
    a, b, c = abc
    uu = u[near]
    q = uu * uu - float(np.mean(uu * uu))
    den = float(q @ q)
    if den <= 0.0:
        return 0.0
    return float(q @ (v[near] - (a + b * h[near] + c * uu))) / den


def fit_walls(
    suv: np.ndarray,
    ground: GroundModel,
    floor_h0: float,
    floor_slope: float,
    width: float,
    length: float,
) -> tuple[WallLine, WallLine]:
    """Fit the left (+v) and right (-v) side walls independently.

    Each wall is seeded on the outer layer of the points on its own side of the axis and
    fitted around its own relief (see :func:`_fit_side_wall`), so neither the opposite wall
    nor anything inside the trench enters its fit, from 0.25 m slot trenches to 3 m wide pits,
    and from vertical walls to 45 deg batters.

    Args:
        suv: (N, 3) points in the trench frame ``(u, v, h)``.
        ground: ground model in the frame.
        floor_h0, floor_slope: detector floor line ``h = floor_h0 + floor_slope * u``.
        width, length: detector footprint; they bound the search, they do not place the walls.

    Returns:
        ``(left, right)``, each with the lateral drift ``c`` of its plane. A wall that cannot
        be fitted (too few points, too little height span, implausible batter) falls back to
        a vertical line at half the detector's width with ``n == 0`` and the ground noise as
        its sigma; the pipeline reports it.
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
        line = _fit_side_wall(
            u, v, h, rel, band, full, side, reach, ground.sigma, length / 2 - corner
        )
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

    Large pipes can fill that band all along the trench, and then the densest stretch of their
    surface is the peak: in OpenTrench3D Heating Area 1, pieces of a long trench open at both
    ends, a 7.03 m trench came out 2.45 m long between two such faces, its pipes cut off with
    it. Nothing is seen behind an end wall, so a face past which the band holds more than half
    the points it holds as far inside the trench (:data:`_END_WINDOW`) and the floor (below the
    band) does too is not one, and there are no end walls. The band alone does not tell: in
    OpenTrench3D Water Area 3 an end wall was dug back around the pipe entering it, from low on
    the wall up, and of the 123 end walls of 197 development-area captures whose band went on
    past the face, the floor went on past 40 (21 of the 24 whose face was mostly pipe surface,
    19 of the 99 whose face was soil). The floor is counted 0.3-0.5 m either side of the face
    (:data:`_FLOOR_WINDOW`): in OpenTrench3D Water Area 1 the floor layer 0.1-0.5 m behind two
    soil end walls (935 and 1,171 points) was their own foot, behind the face fitted to the
    band, none of it farther than 0.3 m; dropping them let the pipe search run on over the
    slope behind one of them (an upright stood in front of it), and its pipe was lost.
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    inset_l = max(0.03, 3.0 * left.sigma)
    inset_r = max(0.03, 3.0 * right.sigma)
    between = (v < left.at(h) - inset_l) & (v > right.at(h) + inset_r)
    band = _wall_band(suv, ground, floor_h0, floor_slope) & between
    clear = max(0.03, 4.0 * ground.sigma)
    full = _wall_band(suv, ground, floor_h0, floor_slope, (0.0, 1.0), clear) & between
    rel, above, _ = _relative_height(suv, ground, floor_h0, floor_slope)
    floor = between & (rel < _WALL_FRAC[0]) & (above > -clear)  # below the band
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
        past = side * (u - line.at(h))
        if _goes_on(past[band], _END_WINDOW) and _goes_on(past[floor], _FLOOR_WINDOW):
            return None
        h_mid = 0.5 * (
            float(_floor_ref(np.array(line.a), floor_h0, floor_slope))
            + float(ground.at(line.a, 0.0))
        )
        ends.append(float(line.at(h_mid)))
    if ends[1] - ends[0] < 0.15:
        return None
    return ends[0], ends[1]


def _goes_on(past: np.ndarray, window: tuple[float, float]) -> bool:
    """Whether points at distances ``past`` beyond an end wall's face (negative: in front of
    it) go on past it: more than half as many lie beyond it as in front, within ``window``."""
    lo, hi = window
    beyond = int(np.count_nonzero((past > lo) & (past < hi)))
    inside = int(np.count_nonzero((past < -lo) & (past > -hi)))
    return beyond >= _MIN_WALL_POINTS and beyond > _MAX_BEYOND_END * inside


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
    relief: float = 0.0,
    step: FloorStep | None = None,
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
        relief: spread (m) of the ground about its plane beyond the scan noise; the floor
            strips may scatter across the trench by as much (see :func:`_strip_centre`).
        step: a step of the floor (:func:`find_floor_step`); the reference line, and with it
            the search window, follows it, so neither level falls out of the window.
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    noise = max(ground_sigma, 1e-3)

    def ref(x: np.ndarray) -> np.ndarray:
        line = _floor_ref(x, floor_h0, floor_slope)
        return line if step is None else line + step.offset(x)

    hf = ref(u)
    rel = h - hf
    inset_l = max(0.02, 3.0 * left.sigma)
    inset_r = max(0.02, 3.0 * right.sigma)
    inset_e = max(0.02, 3.0 * max(left.sigma, right.sigma))
    core = np.abs(u) < length / 2 - inset_e
    # Nothing lies below the floor but stray points, so the search reaches well below the
    # reference line (it may sit on a pipe crown); above it, only a band.
    window = core & (rel > -max(0.25, 10.0 * noise)) & (rel < max(0.10, 6.0 * noise))
    cand = window & (v < left.at(hf) - inset_l) & (v > right.at(hf) + inset_r)
    pipe_pts = np.zeros(len(suv), dtype=bool)
    if pipes:
        idx = np.flatnonzero(window)
        pipe_pts[idx[near_pipes(suv[idx], pipes, ground_sigma)]] = True
        cand &= ~pipe_pts
    n_st = len(stations_u)
    # Heights relative to the reference line: a floor falling along the axis does not smear a
    # station's layer over its window (8 % over a 0.35 m window is 2.8 cm).
    ref_st = ref(stations_u)
    lowest = _station_layers(u[cand], rel[cand], stations_u, half_window, noise)
    # the floor level is measured in the middle between the walls: a floor falling across the
    # trench is as deep there as on average across its width
    v_mid = 0.5 * (left.at(ref_st) + right.at(ref_st))
    centre, extent, cross, spread, level_se = _station_centres(
        u[cand], v[cand], rel[cand], stations_u, half_window, noise, lowest, v_mid, relief
    )
    # A floor layer seen consistently from wall to wall is the floor even where the wall
    # foot lies lower (nothing can cover the floor and leave the wall below it in view).
    interior = (left.at(ref_st) - inset_l) - (right.at(ref_st) + inset_r)
    wall_to_wall = np.isfinite(centre) & (extent >= _WALL_TO_WALL * interior)
    # The foot of the walls is the trench bottom wherever the floor between them is hidden.
    foot_pts = window & ~pipe_pts & (_near_wall(v, h, left) | _near_wall(v, h, right))
    # It is located over a long window (the wall foot is sparse) and, where it is dense enough,
    # in the station's own window too: a floor that rises along the axis (an undulating
    # bottom) is compared with the foot at the same place, not with a lower one nearby.
    foot = _station_layers(
        u[foot_pts], rel[foot_pts], stations_u, max(half_window, _FOOT_HALF_WINDOW), noise
    )
    covered = np.zeros(n_st, dtype=bool)
    tol = max(0.03, 4.0 * noise)
    gap = max(0.02, 2.5 * noise)
    raised = np.isfinite(foot) & ~(lowest - foot <= gap)  # NaN: raised
    if raised.any():
        foot_here = _station_layers(
            u[foot_pts], rel[foot_pts], stations_u, half_window, noise, _MIN_FOOT_POINTS, raised
        )
        raised &= ~(lowest - foot_here <= gap) & ~(wall_to_wall & np.isfinite(foot_here))
        raised &= ~_foot_on_one_side(
            u[foot_pts], rel[foot_pts], stations_u, lowest, noise, gap, raised
        )
    h_st = np.where(np.isfinite(centre), centre, lowest)
    seen = np.isfinite(centre)
    unseen = ~seen & np.isfinite(lowest)
    if unseen.any() and int(seen.sum()) >= max(_MIN_STRIPS, _OWN_SEEN * int(unseen.sum())):
        # Where the strips disagree the lowest layer stands. On a floor that spreads more than
        # the scan noise of the ground (smooth relief, scan noise correlated over decimetres)
        # it is located with the floor's own spread, measured below the level of the stations
        # whose strips agree: with the ground's noise it is the floor's deepest hollow.
        own = float(np.median(spread[seen]))
        if own > _OWN_SPREAD * noise:
            wide = _station_layers(u[cand], rel[cand], stations_u, half_window, own, only=~seen)
            h_st = np.where(seen, h_st, wide)
    if raised.any():
        uc, hc = _sorted_by_u(u[cand], rel[cand])
        lo = np.searchsorted(uc, stations_u - half_window, side="left")
        hi = np.searchsorted(uc, stations_u + half_window, side="right")
        for i in np.flatnonzero(raised):
            # a sparser floor layer next to whatever covers the middle, at the foot level (the
            # foot estimate leans up a little: the wall rises from it)
            near = hc[lo[i] : hi[i]]
            near = near[(near > foot[i] - tol) & (near < foot[i] + max(0.01, 1.5 * noise))]
            if near.size >= _MIN_STATION_POINTS:
                h_st[i] = _layer_mean(near, float(foot[i]), noise)
            else:
                h_st[i] = foot[i]
                covered[i] = True
    h_st = h_st + ref_st
    measured = np.isfinite(h_st) & ~covered
    fallback = not np.isfinite(h_st).any()
    if fallback:
        h_st = ref(stations_u)
    elif not np.isfinite(h_st).all():
        h_st = _fill_gaps(stations_u, h_st, np.isfinite(h_st))
    # the fall across the trench where the station level came from it (0 elsewhere)
    cross = np.where(np.isfinite(centre) & measured & ~raised, cross, 0.0)
    has_cross = bool(np.any(cross != 0.0))
    fall = (cross, v_mid) if has_cross else None
    sigma, sigma_above = _floor_noise(u[cand], v[cand], h[cand], stations_u, h_st, noise, fall)
    return FloorModel(
        u=stations_u,
        h=h_st,
        measured=measured,
        sigma=sigma,
        fallback=fallback,
        covered=covered,
        sigma_above=sigma_above,
        unchecked=measured & ~np.isfinite(foot) & ~wall_to_wall,
        wall_to_wall=wall_to_wall & measured,
        cross=cross if has_cross else None,
        v_mid=v_mid if has_cross else None,
        level_se=np.where(wall_to_wall & measured, level_se, np.nan),
        step=step,
    )


def _foot_on_one_side(
    u: np.ndarray,
    h: np.ndarray,
    stations_u: np.ndarray,
    lowest: np.ndarray,
    noise: float,
    gap: float,
    only: np.ndarray,
) -> np.ndarray:
    """(n_st,) bool: stations (among ``only``) whose floor level ``lowest`` is the wall foot
    (points ``u, h`` near the walls) on one side of them along the axis, where the foot on
    the other side lies lower: a floor stepping down along the axis.

    The foot is sparse and located over :data:`_FOOT_HALF_WINDOW` each way, which reaches
    past such a step: the station above it found the lower foot beyond it, read its own
    floor as covered and took the lower level (a 22 cm step made the mean depth 9-16 mm too
    deep, with a false "floor hidden" warning). Whatever covers a floor runs along the trench
    and leaves the foot below it on both sides of the station at one level. A step needs both
    signs: the station's level within ``gap`` of the higher side's foot and the two sides'
    feet more than ``gap`` apart; each side needs :data:`_MIN_FOOT_POINTS` (a pipe covering a
    station 40 mm above a noisy foot came within the gap of one side's foot by chance).
    """
    w = _FOOT_HALF_WINDOW / 2
    before = _station_layers(u, h, stations_u - w, w, noise, _MIN_FOOT_POINTS, only)
    after = _station_layers(u, h, stations_u + w, w, noise, _MIN_FOOT_POINTS, only)
    upper, lower = np.fmax(before, after), np.fmin(before, after)
    return np.asarray((np.abs(lowest - upper) <= gap) & (upper - lower > gap))


def find_floor_step(
    suv: np.ndarray,
    left: WallLine,
    right: WallLine,
    floor_h0: float,
    floor_slope: float,
    length: float,
    stations_u: np.ndarray,
    half_window: float,
    ground_sigma: float,
) -> FloorStep | None:
    """A step of the floor along the trench, or ``None`` when the floor has no clear one.

    :func:`fit_floor` searches the floor in a band about the detector's straight floor line.
    A step of 0.3 m or more leaves that line far from both levels next to it: the upper floor
    there fell out of the band, the profile took the lower level up to a metre upstream (a
    false "floor hidden" warning, depth 20-80 mm too deep) and the upper floor, standing above
    the profile, was fitted as pipes.

    Each station's level is the lowest dense layer between the walls within
    :data:`_STEP_BAND` of the detector line, kept only where it is seen beside one wall or the
    other (a pipe crown or a wall fragment is not). Seen on both halves only, it was lost where
    two pipes side by side hide one half (a DN160 beside a DN315: the step was then followed as
    relief, and the DN160 lost). A step is two levels, each a straight line of
    the same slope over at least :data:`_STEP_PLATEAU` stations, that differ by
    :data:`_STEP_MIN` or more, with at most :data:`_STEP_RAMP_MAX` between them. The foot of
    the walls must agree with both levels: a pipe ending in the middle of the trench raises
    the lowest layer between the walls but not the wall foot. Where the drop starts and ends
    is located on the floor points of each level next to it.
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    noise = max(ground_sigma, 1e-3)
    rel = h - _floor_ref(u, floor_h0, floor_slope)
    inset_e = max(0.02, 3.0 * max(left.sigma, right.sigma))
    band = (np.abs(u) < length / 2 - inset_e) & (np.abs(rel) < _STEP_BAND)
    pts = (
        band
        & (v < left.at(h) - max(0.02, 3.0 * left.sigma))
        & (v > right.at(h) + max(0.02, 3.0 * right.sigma))
    )
    if int(pts.sum()) < 2 * _STEP_PLATEAU * _MIN_STATION_POINTS:
        return None
    v_mid = 0.5 * float(left.at(floor_h0) + right.at(floor_h0))
    side = 0.2 * float(left.at(floor_h0) - right.at(floor_h0))
    tol = max(0.02, 3.0 * noise)
    order = np.argsort(u[pts], kind="stable")
    us, hs, vs = u[pts][order], rel[pts][order], v[pts][order]
    lo = np.searchsorted(us, stations_u - half_window, side="left")
    hi = np.searchsorted(us, stations_u + half_window, side="right")
    levels = np.full(len(stations_u), np.nan)
    for i in range(len(stations_u)):
        if hi[i] - lo[i] < _MIN_STATION_POINTS:
            continue
        level = _lowest_layer(hs[lo[i] : hi[i]], noise)
        near = np.abs(hs[lo[i] : hi[i]] - level) < tol
        vw = vs[lo[i] : hi[i]]
        if (near & (vw < v_mid - side)).sum() >= 5 or (near & (vw > v_mid + side)).sum() >= 5:
            levels[i] = level
    idx = np.flatnonzero(np.isfinite(levels))
    n = idx.size
    if n < 2 * _STEP_PLATEAU:
        return None
    su, lv = stations_u[idx], levels[idx]

    def fit(sel: np.ndarray, after: np.ndarray) -> np.ndarray:
        x = np.column_stack([np.ones(int(sel.sum())), su[sel], after[sel].astype(np.float64)])
        return np.asarray(np.linalg.lstsq(x, lv[sel], rcond=None)[0])

    pos = np.arange(n)
    best: tuple[float, int] | None = None
    for k in range(_STEP_PLATEAU - 1, n - _STEP_PLATEAU):
        c = fit(np.ones(n, dtype=bool), pos > k)
        sse = float(np.sum((lv - c[0] - c[1] * su - c[2] * (pos > k)) ** 2))
        if best is None or sse < best[0]:
            best = (sse, k)
    if best is None:
        return None
    k = best[1]
    c = fit(np.ones(n, dtype=bool), pos > k)
    if abs(c[2]) < _STEP_MIN:
        return None
    # stations part way between the two levels lie on a ramp: fit the levels without them
    t = (lv - c[0] - c[1] * su) / c[2]
    ka, kb = k, k + 1
    while ka >= 0 and 0.15 < t[ka] < 0.85:
        ka -= 1
    while kb < n and 0.15 < t[kb] < 0.85:
        kb += 1
    if ka + 1 < _STEP_PLATEAU or n - kb < _STEP_PLATEAU:
        return None
    if su[kb] - su[ka] > _STEP_RAMP_MAX + 2.0 * half_window:
        return None
    sel = (pos <= ka) | (pos >= kb)
    c = fit(sel, pos >= kb)
    res = lv[sel] - c[0] - c[1] * su[sel] - c[2] * (pos[sel] >= kb)
    spread = 1.4826 * float(np.median(np.abs(res)))
    if abs(c[2]) < max(_STEP_MIN, 10.0 * spread) or spread > max(0.015, 2.5 * noise):
        return None
    a, b, jump = float(c[0]), float(c[1]), float(c[2])
    # the wall foot is at the floor on both sides (see above); away from the drop
    foot = band & (_near_wall(v, h, left) | _near_wall(v, h, right))
    for in_side, lvl in (
        (u < su[ka] - half_window, a + b * u),
        (u > su[kb] + half_window, a + b * u + jump),
    ):
        foot_h = rel[foot & in_side] - lvl[foot & in_side]
        if foot_h.size < _MIN_FOOT_POINTS or abs(_lowest_layer(foot_h, noise)) > max(
            0.03, 4.0 * noise
        ):
            return None
    near_drop = pts & (u > su[ka] - half_window) & (u < su[kb] + half_window)
    d_a = rel - (a + b * u)
    ua = u[near_drop & (np.abs(d_a) < tol)]
    ub = u[near_drop & (np.abs(d_a - jump) < tol)]
    u0, u1 = float(su[ka]), float(su[kb])
    if ua.size >= _MIN_FOOT_POINTS and ub.size >= _MIN_FOOT_POINTS:
        u0, u1 = float(np.quantile(ua, 0.98)), float(np.quantile(ub, 0.02))
    if u1 < u0:
        u0 = u1 = 0.5 * (u0 + u1)
    return FloorStep(floor_h0 + a, floor_slope + b, u0, u1, jump)


def _sorted_by_u(u: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(u, kind="stable")
    return u[order], h[order]


def _near_wall(v: np.ndarray, h: np.ndarray, wall: WallLine) -> np.ndarray:
    """(N,) bool: points in the layer of a fitted wall (none for a fallback wall)."""
    if wall.n == 0:
        return np.zeros(len(v), dtype=bool)
    return np.asarray(np.abs(v - wall.at(h)) < max(0.02, 2.5 * wall.sigma))


def _station_layers(
    u: np.ndarray,
    h: np.ndarray,
    stations_u: np.ndarray,
    half_window: float,
    noise: float,
    min_points: int = _MIN_STATION_POINTS,
    only: np.ndarray | None = None,
) -> np.ndarray:
    """Lowest dense layer of ``h`` in the window of each station (NaN: too few points, or
    not among the stations ``only`` selects)."""
    out = np.full(len(stations_u), np.nan)
    if u.size < min_points:
        return out
    us, hs = _sorted_by_u(u, h)
    lo = np.searchsorted(us, stations_u - half_window, side="left")
    hi = np.searchsorted(us, stations_u + half_window, side="right")
    todo = range(len(stations_u)) if only is None else np.flatnonzero(only)
    for i in todo:
        if hi[i] - lo[i] >= min_points:
            out[i] = _lowest_layer(hs[lo[i] : hi[i]], noise)
    return out


def _station_centres(
    u: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    stations_u: np.ndarray,
    half_window: float,
    noise: float,
    lowest: np.ndarray,
    v_mid: np.ndarray,
    relief: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centre of the floor layer at each station from lateral strips (NaN: no clear floor),
    measured at ``v_mid`` (the middle of the floor between the walls), the lateral extent (m)
    of the strips it was measured on, the floor's fall across the trench (``dh/dv``), the
    spread of the floor layer below its centre (a sigma) and the standard error of the centre
    (both NaN with the centre).

    Points far below the station's lowest layer (stray returns) are left out first; see
    :func:`_strip_centre` for the rest. A floor that falls across the trench falls so along
    it (a bucket levels the floor in long passes), so a station's level is measured about a
    line across the trench only where at least :data:`_CROSS_SUPPORT` of the stations with
    strips find the same fall (within :data:`_CROSS_AGREE`); a fall found at a few stations
    alone is a pipe flank or an end wall, and those stations are measured without it.
    """
    out = np.full(len(stations_u), np.nan)
    extent = np.zeros(len(stations_u))
    cross = np.zeros(len(stations_u))
    spread = np.full(len(stations_u), np.nan)
    se = np.full(len(stations_u), np.nan)
    if u.size < _MIN_STRIPS * _MIN_STATION_POINTS:
        return out, extent, cross, spread, se
    order = np.argsort(u, kind="stable")
    us, vs, rs = u[order], v[order], r[order]
    lo = np.searchsorted(us, stations_u - half_window, side="left")
    hi = np.searchsorted(us, stations_u + half_window, side="right")
    below = max(4.0 * noise, 0.01)
    tried = np.zeros(len(stations_u), dtype=bool)

    def measure(i: int, line: bool) -> None:
        sl = slice(lo[i], hi[i])
        du, vv, rr = us[sl] - stations_u[i], vs[sl], rs[sl]
        if math.isfinite(lowest[i]):
            keep = rr > lowest[i] - below
            du, vv, rr = du[keep], vv[keep], rr[keep]
        out[i], extent[i], cross[i], spread[i], se[i] = _strip_centre(
            du, vv, rr, noise, half_window, float(v_mid[i]), relief, line
        )

    for i in range(len(stations_u)):
        if hi[i] - lo[i] >= _MIN_STRIPS * _MIN_STATION_POINTS:
            tried[i] = True
            measure(i, True)
    fell = np.flatnonzero(cross != 0.0)
    if fell.size:
        common = float(np.median(cross[fell]))
        agree = np.abs(cross[fell] - common) <= _CROSS_AGREE
        if int(agree.sum()) < max(_MIN_STRIPS, _CROSS_SUPPORT * int(tried.sum())):
            agree[:] = False
        for i in fell[~agree]:
            measure(int(i), False)
    return out, extent, cross, spread, se


def _along_shape(du: np.ndarray, r: np.ndarray, half_window: float) -> np.ndarray:
    """Least-squares shape ``b du + c du^2`` of heights ``r`` along the axis (no offset).

    A floor that rises or curves along the axis within a station window (a slope off the
    reference line, the scallops a bucket leaves) spreads the heights of a window although
    the floor is a thin layer. The quadratic term is only fitted when the window is seen on
    both sides of the station, the linear one when the points span a third of it; otherwise
    no shape is removed.
    """
    side = half_window / 3.0
    if min(int(np.count_nonzero(du < -side)), int(np.count_nonzero(du > side))) >= 5:
        order = 3
    elif float(np.ptp(du)) > 2.0 * half_window / 3.0:
        order = 2
    else:
        return np.zeros(du.size)
    # normal equations of the small (n, order) design: its power sums and moments
    d2 = du * du
    pw = [float(du.size), float(du.sum()), float(d2.sum()), float(d2 @ du), float(d2 @ d2)]
    gram = np.array([[pw[i + j] for j in range(order)] for i in range(order)])
    mom = np.array([float(r.sum()), float(du @ r), float(d2 @ r)][:order])
    try:
        coef = np.linalg.solve(gram, mom)
    except np.linalg.LinAlgError:
        return np.zeros(du.size)
    shape = coef[1] * du
    return np.asarray(shape + coef[2] * d2 if order == 3 else shape)


def _strip_centre(
    du: np.ndarray,
    v: np.ndarray,
    r: np.ndarray,
    noise: float,
    half_window: float,
    v_mid: float = 0.0,
    relief: float = 0.0,
    line: bool = True,
) -> tuple[float, float, float, float, float]:
    """Floor level of one station window from strips along the axis (NaN: no clear floor),
    the lateral extent (m) of the floor strips, the floor's fall across the trench
    (``dh/dv``; 0 unless the strips needed it to agree), the spread of the floor layer
    below its level (a sigma, from the strips' points) and the standard error of the level
    (both NaN with the level).

    Whatever lies on the floor without being identified as a pipe (a duct, a cable, spoil)
    runs along the trench or is local, so it raises the median of the strips it covers and
    leaves the others on the floor; the floor's own relief along the axis (bucket scallops,
    a wavy or rough bottom) and the scan noise on it are the same in every strip. The strips
    whose medians agree (within :data:`_STRIP_AGREE` standard errors, from the strips' own
    spread) form the floor when all but :data:`_STRIP_OUTLIERS` of them do. With its shape
    along the axis removed (:func:`_along_shape`) the floor is a layer symmetric about its
    centre, and the level is that centre (the median), however much the floor itself
    spreads: not its lowest part, which sits in the troughs of a wavy floor and a noise sigma
    or more below a rough one.

    A floor that falls across the trench, or whose strips scatter about it by more than
    their standard errors (scan noise correlated over decimetres warps a phone scan by
    millimetres), fails that test although nothing lies on it, and its lowest layer is its
    deep side. With :data:`_MIN_SECOND_STRIPS` strips or more it gets two second chances,
    one at a time (together they explain a pipe flank away): about a robust line across the
    trench (:data:`_MAX_CROSS_FALL` at most; not with ``line`` False), whose height at
    ``v_mid`` (the middle of the floor between the walls) is then the level; and with the
    strips' smooth relief in the
    tolerance (:func:`_smooth_relief`, :data:`_STRIP_RELIEF` sigmas, capped by ``relief``,
    the ground's spread beyond the scan noise).

    NaN when the strips do not agree or their common layer is not symmetric: a dense layer
    under it is the floor seen in the gaps of whatever covers every strip (ducts side by
    side across a narrow trench), and the lowest layer of the window is the floor there.
    """
    nan = (float("nan"), 0.0, 0.0, float("nan"), float("nan"))
    n = v.size
    if n < _MIN_STRIPS * _MIN_STATION_POINTS:
        return nan
    v0, span = float(v.min()), float(np.ptp(v))
    width = max(_STRIP_WIDTH, span * _STRIP_POINTS / n)
    n_s = int(span // width)
    if n_s < _MIN_STRIPS:
        return nan
    k = np.minimum(((v - v0) * (n_s / span)).astype(np.intp), n_s - 1)
    e = r - _along_shape(du, r, half_window)
    order = np.lexsort((e, k))
    ks, es = k[order], e[order]
    cnt = np.bincount(ks, minlength=n_s)
    ok = cnt >= _MIN_STATION_POINTS
    if int(ok.sum()) < _MIN_STRIPS:
        return nan
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    last = np.maximum(cnt - 1, 0)
    med = 0.5 * (es[start + last // 2] + es[start + (last + 1) // 2])
    # the spread of a strip from its lower half: anything on the floor only adds points above
    lower = med - es[start + last // 4]
    spread = max(float(np.median(lower[ok])) / 0.6745, 0.5 * noise)
    if spread > max(_STRIP_THICK * noise, _STRIP_THICK_MIN):
        return nan
    err = 1.2533 * spread / np.sqrt(np.maximum(cnt, 1))
    tol = _STRIP_AGREE * err + 0.25 * noise
    cross = 0.0
    floor = _agreeing_strips(med, err, tol, ok)
    if floor is None and int(ok.sum()) >= _MIN_SECOND_STRIPS:
        # second chances: about a line across the trench, or with the strips' smooth relief
        # in the tolerance (each alone: the two together explain a pipe flank away)
        vc = v0 + (np.arange(n_s) + 0.5) * (span / n_s) - v_mid
        _, fall = _repeated_median_line(vc[ok], med[ok]) if line else (0.0, 0.0)
        if line and abs(fall) <= _MAX_CROSS_FALL:
            floor = _agreeing_strips(med - fall * vc, err, tol, ok)
            if floor is not None:
                cross = fall
                e = e - cross * (v - v_mid)
        if floor is None:
            seen = min(_smooth_relief(med[ok]), relief, _RELIEF_CAP)
            if seen > 0.0:
                tol = np.hypot(_STRIP_AGREE * err, _STRIP_RELIEF * seen) + 0.25 * noise
                floor = _agreeing_strips(med, err, tol, ok)
    if floor is None:
        return nan
    pts = np.sort(e[floor[k]])
    q25, mid, q75 = _sorted_quantiles(pts, (0.25, 0.5, 0.75))
    t = 1.5 * max(float(q75 - q25) / 1.349, noise)
    if float(np.mean(pts < mid - t)) > float(np.mean(pts > mid + t)) + _STRIP_SKEW:
        return nan
    strips = np.flatnonzero(floor)
    below = mid - pts[: np.searchsorted(pts, mid)]
    sigma = 1.4826 * float(np.median(below)) if below.size else noise
    extent = float(strips[-1] - strips[0] + 1) * span / n_s
    return float(mid), extent, float(cross), sigma, 1.2533 * sigma / math.sqrt(pts.size)


def _smooth_relief(med: np.ndarray) -> float:
    """Scatter (a sigma) of strip medians that neighbouring strips share: the robust scatter of
    the strips below the median (whatever lies on the floor only raises strips) beyond what
    neighbouring strips differ by (scan noise, and anything alternating across like ducts
    side by side). 0 with fewer than :data:`_MIN_STRIPS` strips below the median."""
    dev = med - float(np.median(med))
    dev = -dev[dev < 0.0]
    if dev.size < _MIN_STRIPS:
        return 0.0
    scatter = 1.4826 * float(np.median(dev))
    local = 1.4826 * float(np.median(np.abs(np.diff(med)))) / math.sqrt(2.0)
    return math.sqrt(max(scatter**2 - local**2, 0.0))


def _agreeing_strips(
    med: np.ndarray, err: np.ndarray, tol: np.ndarray, ok: np.ndarray
) -> np.ndarray | None:
    """The strips whose medians agree within ``tol`` of their common median (None: fewer than
    all but :data:`_STRIP_OUTLIERS` of the ``ok`` strips).

    The search starts at the lowest strip (its median plus two standard errors ``err``):
    whatever lies on the floor raises strips, never lowers them.
    """
    c = float(np.min((med + 2.0 * err)[ok]))
    floor = np.zeros_like(ok)
    for _ in range(4):
        group = ok & (np.abs(med - c) <= tol)
        if not group.any():
            return None
        if np.array_equal(group, floor):
            break  # a fixed point: the same strips give the same centre
        floor = group
        c = float(np.median(med[floor]))
    n_ok = int(ok.sum())
    if n_ok - int(floor.sum()) > int(_STRIP_OUTLIERS * n_ok):
        return None
    return floor


def _sorted_quantiles(s: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    """Quantiles of the sorted array ``s`` (linear interpolation, as ``np.quantile``)."""
    out = []
    for q in qs:
        pos = q * (s.size - 1)
        lo = int(pos)
        hi = min(lo + 1, s.size - 1)
        out.append(float(s[lo] + (s[hi] - s[lo]) * (pos - lo)))
    return out


def _lowest_layer(z: np.ndarray, noise: float) -> float:
    """Height of the lowest dense layer of ``z`` (the floor), NaN when there is none.

    The floor is the lowest surface of a trench: pipes, debris and the walls only add points
    above it. In a narrow trench a pipe crown can hold more points than the strips of floor
    beside it, so neither the median nor the densest height is the floor. The smoothed
    histogram (bins of half the scan noise) is walked up from below to the first bin reaching
    :data:`_LAYER_FRACTION` of the highest one, climbs to the top of that peak, and a mean
    within +-1.5 noise sigma settles on the layer (stray points below it stay out: they never
    reach the fraction).

    At high noise a layer lying on the floor (the crowns of small ducts) merges with it
    without a dip between them, and the climb runs on to it (2 cm above the floor for three
    40 mm ducts at 12 mm noise). The floor then shows as a dense mass of points well below
    the level found: more than :data:`_BELOW_FRACTION` of the layer lies over 2.5 sigma under
    it, where a Gaussian layer has 0.6 %. The level is then measured from below, where only
    the floor lies (:func:`_level_from_below`).
    """
    if z.size < _MIN_STATION_POINTS:
        return float("nan")
    bw = max(0.004, 0.5 * noise)
    lo = float(z.min())
    k_pt = ((z - lo) / bw).astype(np.intp)
    hist = np.bincount(k_pt).astype(np.float64)
    sm = np.convolve(hist, [1.0, 2.0, 3.0, 2.0, 1.0], mode="same")
    above = np.flatnonzero(sm >= max(_LAYER_FRACTION * float(np.max(sm)), _LAYER_MIN_COUNT))
    if above.size == 0:
        return float("nan")
    k = int(above[0])
    while True:
        ahead = sm[k + 1 : k + 4]
        if ahead.size == 0 or float(np.max(ahead)) <= sm[k]:
            break
        k = k + 1 + int(np.argmax(ahead))
    level = _layer_mean(z, lo + (k + 0.5) * bw, noise)
    below = int(np.count_nonzero(z < level - 2.5 * noise))
    layer = int(np.count_nonzero(np.abs(z - level) < 2.5 * noise))
    if below > _BELOW_FRACTION * (below + layer):
        level = min(level, _level_from_below(z, lo + (int(above[0]) + 0.5) * bw, noise))
    return level


def _level_from_below(z: np.ndarray, start: float, noise: float) -> float:
    """Level of a Gaussian layer of known ``noise`` from its lower half only.

    Fixed point of ``m = mean(z in (m - 2 sigma, m]) + 0.7228 sigma`` (the mean of a normal
    truncated to ``(-2 sigma, 0]`` is ``-0.7228 sigma``), started at ``start`` on the lower
    flank: whatever lies on the layer adds points above it and does not move the estimate.
    """
    s = max(noise, 1e-3)
    m = start
    for _ in range(8):
        sel = z[(z > m - 2.0 * s) & (z <= m)]
        if sel.size < _MIN_STATION_POINTS:
            break
        new = float(np.mean(sel)) + 0.7228 * s
        if abs(new - m) < 1e-5:
            return new
        m = new
    return m


def _layer_mean(z: np.ndarray, start: float, noise: float) -> float:
    """Centre of the layer found at ``start``.

    A mean-shift with a flat kernel of +-1.5 noise sigma settles on the layer without being
    pulled towards a denser one nearby (a pipe lying on it); the level is then the mean of
    the points within +-2 sigma of it, a little wider than the kernel because a station has
    few points and the narrow mode alone is a noisy estimate.
    """
    half = max(1.5 * noise, 0.006)
    m = start
    for _ in range(4):
        sel = z[np.abs(z - m) < half]
        if sel.size < 3:
            break
        new = float(np.mean(sel))
        if abs(new - m) < 1e-5:
            break
        m = new
    sel = z[np.abs(z - m) < max(2.0 * noise, 0.01)]
    return float(np.mean(sel)) if sel.size >= 3 else m


def _floor_noise(
    u: np.ndarray,
    v: np.ndarray,
    h: np.ndarray,
    stations_u: np.ndarray,
    h_st: np.ndarray,
    noise: float,
    fall: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float]:
    """One-sided noise of the floor layer about the profile: ``(below, above)``.

    Anything left on the floor (an undetected pipe, debris) adds points above the floor and
    none below, so the one-sided MAD below the profile (0.674 sigma for a Gaussian layer) is
    the floor's own noise, and the one above it equals that on a clear floor. ``noise`` for a
    side with too few points. ``fall``: the floor's fall across the trench and the middle it
    falls from, per station (see :meth:`FloorModel.at_uv`).
    """
    if u.size < _MIN_STATION_POINTS:
        return noise, noise
    res = h - np.interp(u, stations_u, h_st)
    if fall is not None:
        res -= np.interp(u, stations_u, fall[0]) * (v - np.interp(u, stations_u, fall[1]))
    reach = max(0.05, 6.0 * noise)
    out = []
    for side in (-res[(res < 0.0) & (res > -reach)], res[(res > 0.0) & (res < reach)]):
        ok = side.size >= _MIN_STATION_POINTS
        out.append(max(float(1.4826 * np.median(side)), 1e-3) if ok else noise)
    return out[0], out[1]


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
    spans: list[float] | None = None,
    bands: list[float] | None = None,
) -> np.ndarray:
    """Per-point labels from the fitted trench model (vectorised, any number of points).

    Args:
        suv: (N, 3) points in the trench frame.
        ground, left, right, floor: the fitted model.
        length: trench length.
        pipes: ``(axis_point, unit direction, radius)`` per utility, in frame coordinates.
        spans: half the visible length of each pipe about its axis point; UTILITY then stops
            at the observed run instead of following the cylinder through the trench.
        bands: half thickness of each pipe's surface layer; UTILITY then covers that layer only
            (see :func:`near_pipes`).

    Returns:
        (N,) uint8 :class:`~trenchtwin.model.Label` values. GROUND outside the opening,
        FLOOR / WALL inside it (the end walls included), UTILITY around each detected pipe
        above the floor layer, UNCLASSIFIED for anything else (debris, vegetation, points
        above the ground).
    """
    u, v, h = suv[:, 0], suv[:, 1], suv[:, 2]
    labels = np.full(len(suv), Label.UNCLASSIFIED, dtype=np.uint8)
    thr_g = float(np.clip(3.5 * ground.sigma, 0.02, 0.12))
    dg = h - ground.at(u, v)
    hf = floor.at_uv(u, v)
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
        # The floor layer stays floor where a pipe lies on it or sinks into it: on the
        # OpenTrench3D development captures it held 27.5 % of the false utility points and
        # 0.5 % of the true ones (the pipe's own surface that close to the floor).
        idx = np.flatnonzero(in_plan & below & ~is_floor)
        labels[idx[near_pipes(suv[idx], pipes, floor.sigma, spans, bands)]] = Label.UTILITY
    return labels


def near_pipes(
    suv: np.ndarray,
    pipes: list[tuple[np.ndarray, np.ndarray, float]],
    sigma: float,
    spans: list[float] | None = None,
    bands: list[float] | None = None,
) -> np.ndarray:
    """(N,) bool: points within the surface layer of any pipe (radius + noise band).

    With ``spans`` (half visible length per pipe) only points within the observed run, plus the
    same band at each end, count. With ``bands`` (half thickness per pipe, at most the noise
    band) only the layer ``|distance - radius| <= band`` counts: soil against a pipe and stray
    points inside its circle are not the pipe.

    The squared distance to the axis is ``|rel|^2 - (rel . d)^2`` (``d`` a unit vector), so no
    (N, 3) projection is built per pipe.
    """
    mask = np.zeros(len(suv), dtype=bool)
    for i, (point, direction, radius) in enumerate(pipes):
        rel = suv - point
        along = rel @ direction
        reach = radius + max(0.02, 3.0 * sigma, 0.2 * radius)
        radial2 = np.einsum("ij,ij->i", rel, rel) - along * along
        margin = reach - radius
        if bands is not None:
            margin = min(bands[i], margin)
            inner = max(radius - margin, 0.0)
            near = (radial2 <= (radius + margin) ** 2) & (radial2 >= inner * inner)
        else:
            near = radial2 < reach * reach
        if spans is not None:
            near &= np.abs(along) <= spans[i] + margin
        mask |= near
    return mask
