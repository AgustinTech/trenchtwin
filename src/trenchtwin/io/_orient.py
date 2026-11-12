"""Which way is up, and what unit is a coordinate in: orientation and units of phone scans.

Phone LiDAR apps (3D Scanner App, Scaniverse, Polycam) write their scans in
ARKit's gravity-aligned frame: y up, metres, origin wherever the session
started. Some tools write z-up, millimetres or centimetres instead, and a file
rarely says which. This module estimates both from the geometry of a trench
scan, with a heuristic confidence in ``[0, 1]`` (a score, not a probability).

Up axis
-------
A trench scan seen along gravity is a *height field*: every patch of ground,
floor or pipe top is a single layer, and only the thin strips under the walls
hold several heights. Seen along any horizontal direction the scene folds over
itself: both walls, or the ground on both sides, or the whole trench length,
project onto the same cells. The *layer* cue scores candidate directions (the
three coordinate axes, the normals of the largest planes and the direction of
least spread) by the fraction of single-layer grid cells.

It has a blind spot: a house façade or a garden wall seen face-on is a large
single layer too, as large as the ground of a typical house-connection scan,
and the two directions tie. The *floor* cue breaks the tie. A trench floor is
flat, with a wall rising abruptly on two opposite sides, and it is the bottom
of its surroundings; :func:`sign_cues` counts such floor cells, seen from above
(valleys) or upside down (ridges). Only the vertical axis shows the floor: a
façade seen face-on lies between the ground and a second façade along one
diagonal only (not *enclosed*), the far wall of a narrow trench seen across it
has the ground behind it, the face of a spoil heap ends in a gentle slope.
Only height-field directions (:data:`MIN_LAYER_SCORE`) count.

Phone apps write gravity-aligned frames, so :func:`estimate_up` first asks
whether the cues single out one of the three coordinate axes: the floor cue
with :data:`MIN_FLOOR_MARGIN` over the other two, else the layer cue with
:data:`MIN_AXIS_MARGIN`. A slanted direction replaces that axis only when it
shows the floor better and is as good a height field (a scan that is not
gravity-aligned; up is then the ground normal). Otherwise all candidates
compete: a clear floor fixes a 45° cone, the layer cue picks within it among
the directions that show the floor themselves, and a direction within
:data:`SNAP_DEG` of an axis snaps to it, so a sloping street does not tilt the
result. Without a decision (a façade as large as the ground and no floor in
view) the axis is undecided, and :func:`~trenchtwin.io.load_scan` asks for it.

The layer cue cannot tell up from down; the floor cue can. Scanning apps write
y-up or z-up, never a negative up axis, so the positive end of the axis is the
prior: floor evidence of :data:`MIN_SIGN_EVIDENCE` confirms it, only evidence
of :data:`MIN_FLIP_EVIDENCE` against it turns the scan over, and in between
the positive axis is kept with confidence 0 (method ``"axis"``), but only on
an axis with evidence of :data:`MIN_PRIOR_AXIS_MARGIN`. The crest of a spoil
heap (gentle slopes) and the top of a pipe on the floor (the walls rise above
it) are not floor-like, so they cannot turn a scan over. A parked van is: its
flat roof between abrupt sides looks like a trench floor seen from below, so
a van as large as the visible floor leaves only the prior to decide, and the
confidence says so.

Units
-----
:func:`estimate_units` reads the scan in each unit and scores how far its
median point spacing, extent and relief (thickness) then lie outside what a
phone trench scan looks like (:func:`unit_scores`; metres, the unit of nearly
every file, get a head start). Spacing and extent alone cannot tell a dense
pit in millimetres from a sparse trench in centimetres; the relief can, since
a trench is decimetres to a few metres deep in any unit. The confidence is the
margin over the runner-up; :func:`~trenchtwin.io.load_scan` refuses to guess
when it is small.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from trenchtwin.model import FloatArray

#: Vertical axis of a file's coordinates: detected (``"auto"``) or a signed coordinate axis.
UpAxis: TypeAlias = Literal["auto", "x", "y", "z", "-x", "-y", "-z"]
#: Length unit of a file's coordinates: detected (``"auto"``), metres, centimetres or millimetres.
Units: TypeAlias = Literal["auto", "m", "cm", "mm"]

UP_AXES: Final[tuple[str, ...]] = ("auto", "x", "y", "z", "-x", "-y", "-z")
UNITS: Final[tuple[str, ...]] = ("auto", "m", "cm", "mm")
#: Metres per file unit.
UNIT_SCALE: Final[dict[str, float]] = {"m": 1.0, "cm": 0.01, "mm": 0.001}

#: A detected direction within this angle of a coordinate axis snaps to it.
SNAP_DEG: Final = 12.0
#: Sign evidence (in [0, 1]) needed to confirm the positive axis, and to overturn it: weaker
#: evidence leaves the positive axis, which every scanning app writes, with confidence 0.
MIN_SIGN_EVIDENCE: Final = 0.3
MIN_FLIP_EVIDENCE: Final = 0.5
#: Single-layer score below this (or an axis margin below MIN_AXIS_MARGIN) is inconclusive.
MIN_LAYER_SCORE: Final = 0.6
MIN_AXIS_MARGIN: Final = 0.25
#: Axis evidence needed when the sign comes from the prior alone (method ``"axis"``).
MIN_PRIOR_AXIS_MARGIN: Final = 0.5
#: Floor-cue margin at which the trench floor alone decides the vertical axis.
MIN_FLOOR_MARGIN: Final = 0.5
#: ... among the directions that show a floor themselves: at least this share of the most floor
#: any direction shows, or at least _MIN_FLOOR_CELLS cells (the face of a spoil heap, flat and
#: falling away on both sides, can show more "floor" than the trench floor seen from up).
_FLOOR_SHARE: Final = 0.5
_MIN_FLOOR_CELLS: Final = 20
#: Fewer points than this are too few to estimate anything; conventions apply.
MIN_POINTS: Final = 500

_SAMPLE: Final = 60_000
_ISOLATED: Final = 5.0  # points whose 3rd neighbour is this many times farther than usual
_THIN_M: Final = 0.15  # a cell whose heights span more than this holds several layers
_RELIEF_STEP_M: Final = 0.20  # a step higher than this beside a floor is a wall
_RELIEF_RADIUS_M: Final = 2.0  # how far a floor cell looks for the walls on either side
_CLIFF_LEAD_M: Final = 0.1  # a wall's step leaves the level within one cell; a slope does not
_FLAT_SLOPE: Final = math.tan(math.radians(15.0))  # floors are flatter, spoil heaps are not
_FLAT_MIN_TOL_M: Final = 0.02  # ... but cell medians may always differ by noise up to this
_FLAT_NEIGHBOURS: Final = 4  # of 8 neighbours at the same level: a floor edge has 5
_FULL_SUPPORT_CELLS: Final = 50  # valley + ridge cells needed for full sign evidence
_MAX_GROUND_SLOPE: Final = math.tan(math.radians(30.0))  # the dominant plane is ground or floor
_PLANE_TOL_M: Final = 0.05  # cell medians within this of the dominant plane lie on it
_MAX_GRID_CELLS: Final = 4_000_000  # bounds the memory of the relief rasters

_AXES: Final[dict[str, FloatArray]] = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}


# ---------------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------------


def axis_vector(axis: str) -> FloatArray:
    """Unit vector of a signed axis name (``"y"``, ``"-z"``, ``"+x"``)."""
    sign = -1.0 if axis.startswith("-") else 1.0
    return sign * _AXES[axis.lstrip("+-")]


def rotation_to_z(up: FloatArray) -> FloatArray:
    """Proper rotation ``R`` (det +1) with ``R @ up = +z``; ``world @ R.T`` turns a scan z-up.

    Coordinate axes map with exact 0/±1 matrices. ``+y`` gives the ARKit
    convention ``(x, y, z) -> (x, -z, y)`` (+90° about x), ``-z`` a half turn
    about x, ``±x`` a quarter turn about y. Any other direction rotates about
    ``up × z`` by the angle between them (Rodrigues), so the heading is kept.
    """
    n = np.asarray(up, dtype=np.float64)
    n = n / np.linalg.norm(n)
    exact = {
        (0.0, 0.0, 1.0): np.eye(3),
        (0.0, 0.0, -1.0): np.diag([1.0, -1.0, -1.0]),
        (0.0, 1.0, 0.0): np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]),
        (0.0, -1.0, 0.0): np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]),
        (1.0, 0.0, 0.0): np.array([[0, 0, -1.0], [0, 1.0, 0], [1.0, 0, 0]]),
        (-1.0, 0.0, 0.0): np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]]),
    }
    key = tuple(float(c) for c in n)
    if key in exact:
        return np.asarray(exact[key], dtype=np.float64) + 0.0  # + 0.0 turns -0.0 into 0.0
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(n, z)
    s, c = float(np.linalg.norm(axis)), float(n @ z)
    if s < 1e-12:  # parallel or antiparallel to z but not exactly an axis vector
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = axis / s
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + s * kx + (1.0 - c) * (kx @ kx)


def _axis_name(up: FloatArray) -> str | None:
    """``"+y"``-style name if ``up`` is exactly a signed coordinate axis."""
    for name, vec in _AXES.items():
        if np.array_equal(up, vec):
            return f"+{name}"
        if np.array_equal(up, -vec):
            return f"-{name}"
    return None


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class UpEstimate:
    """The vertical direction of a file's coordinates and how it was found."""

    #: Unit vector, in file coordinates, that points up.
    up: FloatArray
    #: ``"explicit"`` (given by the caller), ``"crs"`` (georeferenced: +z),
    #: ``"geometry"`` (axis and sign detected), ``"axis"`` (axis detected, the
    #: sign is the positive end by convention) or ``"convention"`` (the
    #: format's default, used when the geometry shows no vertical axis).
    method: str
    #: Heuristic confidence in [0, 1]: 1 for explicit choices, 0 for conventions.
    confidence: float
    #: Evidence for the axis (single-layer margin) and for its sign, each in [0, 1].
    axis_evidence: float = 0.0
    sign_evidence: float = 0.0

    @property
    def rotation(self) -> FloatArray:
        """Rotation that makes the coordinates z-up (apply as ``world @ rotation.T``)."""
        return rotation_to_z(self.up)

    @property
    def label(self) -> str:
        """``"+y"`` for an axis, else the direction and its angle to the nearest axis."""
        name = _axis_name(self.up)
        if name is not None:
            return name
        i = int(np.argmax(np.abs(self.up)))
        nearest = f"{'+' if self.up[i] > 0 else '-'}{'xyz'[i]}"
        angle = math.degrees(math.acos(min(1.0, abs(float(self.up[i])))))
        return f"ground normal, {angle:.1f}° from {nearest}"


@dataclass(frozen=True, slots=True)
class UnitsEstimate:
    """The length unit of a file's coordinates and how it was found."""

    #: ``"m"``, ``"cm"`` or ``"mm"``.
    unit: str
    #: ``"explicit"``, ``"geometry"``, ``"convention"`` (too little evidence: metres)
    #: or ``"crs"`` (georeferenced data are in the CRS unit, metres).
    method: str
    confidence: float
    #: Median nearest-neighbour spacing, robust extent and relief (see
    #: :func:`scan_statistics`), in file units (0 if unknown).
    spacing: float = 0.0
    extent: float = 0.0
    relief: float = 0.0

    @property
    def scale(self) -> float:
        """Metres per file unit."""
        return UNIT_SCALE[self.unit]


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

#: Hard limits: a phone trench scan's median point spacing and extent, in metres, lie within
#: these in its true unit; a unit that puts either outside is not considered.
_SPACING_RANGE: Final = (2e-4, 0.25)
_EXTENT_RANGE: Final = (0.3, 2000.0)
#: Typical bands of a phone trench scan, in metres: median point spacing (iPhone LiDAR exports
#: hold a point every few millimetres to few centimetres), extent (a pit to a long trench) and
#: relief (the trench depth with the ground beside it, perhaps a spoil heap or a wall). Inside
#: a band a statistic says nothing; outside, it counts against a unit by how far it lies out.
_SPACING_BAND: Final = (0.0025, 0.04)
_EXTENT_BAND: Final = (1.5, 300.0)
_RELIEF_BAND: Final = (0.3, 6.0)
#: Most files are in metres (ARKit, LAS): their score gets this head start (log units).
_METRE_PRIOR: Final = 0.5
#: Score margin (log units) at which a unit is chosen with full confidence.
_FULL_UNIT_MARGIN: Final = 1.0


def scan_statistics(world: FloatArray) -> tuple[float, float, float]:
    """Median nearest-neighbour spacing, robust extent and relief of a cloud, in its own units.

    The extent is the largest 1st–99th percentile span over the three axes
    (blind to stray outliers). The relief is the smallest 0.5th–99.5th
    percentile span over the cloud's principal axes: the scan's thickness,
    which for a trench scan is its depth with the ground beside it (or its
    width, for a deep trench scanned without ground); the trench's walls and
    floor hold far more than 0.5 % of the points even in wide scans. The
    spacing is the median distance to the nearest *distinct* point of 2 000
    sample points, measured in a random subset of at most 200 000 points and
    corrected to full density assuming points on surfaces (spacing ∝ 1/√density).
    """
    n = len(world)
    lo, hi = np.percentile(world, [1.0, 99.0], axis=0)
    extent = float(np.max(hi - lo))
    if n < 2:
        return 0.0, extent, 0.0
    rng = np.random.default_rng(0)
    n_tree = min(n, 200_000)
    sub = world[np.sort(rng.choice(n, n_tree, replace=False))] if n_tree < n else world
    sub = sub - np.median(sub, axis=0)
    principal = sub @ np.linalg.eigh(np.cov(sub, rowvar=False))[1]
    p_lo, p_hi = np.percentile(principal, [0.5, 99.5], axis=0)
    relief = float(np.min(p_hi - p_lo))
    queries = sub[rng.choice(len(sub), min(len(sub), 2000), replace=False)]
    dist, _ = cKDTree(sub).query(queries, k=min(len(sub), 8))
    dist = np.asarray(dist).reshape(len(queries), -1)[:, 1:]
    positive = np.where(dist > 0, dist, np.inf).min(axis=1)
    positive = positive[np.isfinite(positive)]
    if len(positive) == 0:
        return 0.0, extent, relief
    return float(np.median(positive)) * math.sqrt(n_tree / n), extent, relief


def _outside(value: float, band: tuple[float, float]) -> float:
    """How far ``value`` lies outside ``band``, on a log scale (0 inside)."""
    return max(0.0, math.log(band[0] / value), math.log(value / band[1]))


def unit_scores(spacing: float, extent: float, relief: float) -> dict[str, float]:
    """Atypicality (≥ 0, lower is better) of each unit that keeps the scan within the hard limits.

    The sum of how far spacing, extent and relief, read in that unit, lie
    outside the typical bands of a phone trench scan (log scale; a relief of 0,
    a perfectly flat cloud, says nothing). Metres get :data:`_METRE_PRIOR` off.
    """
    scores: dict[str, float] = {}
    for unit, scale in UNIT_SCALE.items():
        s, e, r = spacing * scale, extent * scale, relief * scale
        if not (
            _SPACING_RANGE[0] <= s <= _SPACING_RANGE[1]
            and _EXTENT_RANGE[0] <= e <= _EXTENT_RANGE[1]
        ):
            continue
        score = _outside(s, _SPACING_BAND) + _outside(e, _EXTENT_BAND)
        if r > 0.0:
            score += _outside(r, _RELIEF_BAND)
        scores[unit] = max(0.0, score - _METRE_PRIOR) if unit == "m" else score
    return scores


def estimate_units(world: FloatArray) -> UnitsEstimate:
    """Guess the length unit of a scan from its point spacing, extent and relief.

    Each unit that keeps spacing and extent within the hard limits is scored by
    :func:`unit_scores`; the lowest score wins. The confidence is the margin
    over the runner-up, reaching 1 at :data:`_FULL_UNIT_MARGIN` (1 when no
    other unit is plausible). Spacing alone cannot tell a dense pit in
    millimetres from a sparse trench in centimetres (both have, say, 5 mm and
    5 cm spacing in either reading); the relief does: a 1 m deep pit read as
    centimetres is 10 m deep, a 1.2 m deep trench read as millimetres 12 cm.
    Without a plausible unit, or with fewer than :data:`MIN_POINTS` points, the
    result is metres by convention with confidence 0 (the analysis then rejects
    absurd sizes with a message naming the units option).
    """
    if len(world) < MIN_POINTS:
        return UnitsEstimate("m", "convention", 0.0)
    spacing, extent, relief = scan_statistics(world)
    if spacing <= 0.0 or extent <= 0.0:
        return UnitsEstimate("m", "convention", 0.0, spacing, extent, relief)
    scores = unit_scores(spacing, extent, relief)
    if not scores:
        return UnitsEstimate("m", "convention", 0.0, spacing, extent, relief)
    ranked = sorted(scores, key=lambda u: (scores[u], u != "m"))
    margin = scores[ranked[1]] - scores[ranked[0]] if len(ranked) > 1 else math.inf
    confidence = round(min(1.0, margin / _FULL_UNIT_MARGIN), 3)
    return UnitsEstimate(ranked[0], "geometry", confidence, spacing, extent, relief)


# ---------------------------------------------------------------------------
# Up axis
# ---------------------------------------------------------------------------


def _basis(d: FloatArray) -> FloatArray:
    """Two unit vectors spanning the plane across ``d``, as rows; the same for ``d`` and ``-d``.

    Sharing the basis makes the grids of ``d`` and ``-d`` identical, so what
    one sees from above the other sees, exactly mirrored, from below.
    """
    i = int(np.argmax(np.abs(d)))
    d = d if d[i] > 0 else -d
    helper = np.eye(3)[int(np.argmin(np.abs(d)))]
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    return np.vstack([e1, np.cross(d, e1)])


@dataclass(frozen=True, slots=True)
class _Grid:
    """Points grouped into square cells of the plane across a direction ``d``."""

    #: (K, 2) integer cell indices and the (rows, columns) of the grid they lie in.
    ij: NDArray[np.intp]
    shape: tuple[int, int]
    #: Heights along ``d``, sorted by cell and, within a cell, ascending.
    heights: FloatArray
    #: Index of each cell's first height, and the number of points per cell.
    starts: NDArray[np.intp]
    counts: NDArray[np.intp]

    @classmethod
    def build(cls, points: FloatArray, d: FloatArray, cell: float) -> _Grid:
        uv = points @ _basis(d).T
        ij = np.floor((uv - uv.min(axis=0)) / cell).astype(np.int64)
        shape = (int(np.max(ij[:, 0])) + 1, int(np.max(ij[:, 1])) + 1)
        keys = ij[:, 0] * shape[1] + ij[:, 1]
        heights = points @ d
        order = np.lexsort((heights, keys))
        keys, heights = keys[order], heights[order]
        starts = np.flatnonzero(np.diff(keys, prepend=keys[0] - 1))
        counts = np.diff(np.append(starts, len(keys)))
        cell_keys = keys[starts]
        ij_cells = np.column_stack([cell_keys // shape[1], cell_keys % shape[1]])
        return cls(ij_cells, shape, heights, starts, counts)

    def single_layer_fraction(self) -> float:
        """Fraction of cells (with ≥ 3 points) whose heights span ≤ 0.15 m."""
        spread = self.heights[self.starts + self.counts - 1] - self.heights[self.starts]
        occupied = self.counts >= 3
        return float(np.mean(spread[occupied] <= _THIN_M)) if occupied.any() else 0.0

    def medians(self) -> FloatArray:
        """Median height of every cell (the mean of the middle two for even counts)."""
        lower = self.heights[self.starts + (self.counts - 1) // 2]
        return 0.5 * (lower + self.heights[self.starts + self.counts // 2])

    def robust_range(self) -> tuple[FloatArray, FloatArray]:
        """Lowest and highest height of every cell, ignoring one stray point.

        Cells with ≥ 4 points drop their lowest and highest point; smaller
        cells, where one stray point could be either, report their median.
        """
        few = self.counts < 4
        median = self.medians()
        low = np.where(
            few, median, self.heights[np.minimum(self.starts + 1, len(self.heights) - 1)]
        )
        high = np.where(few, median, self.heights[self.starts + self.counts - 2])
        return low, high

    def raster(self, values: FloatArray, fill: float) -> FloatArray:
        """Per-cell ``values`` as a dense (rows, columns) array; empty cells hold ``fill``."""
        out = np.full(self.shape, fill)
        out[self.ij[:, 0], self.ij[:, 1]] = values
        return out


def _plane_normals(points: FloatArray, rng: np.random.Generator, n_planes: int) -> list[FloatArray]:
    """Normals of the largest planes, found by sequential RANSAC (3 cm tolerance)."""
    normals: list[FloatArray] = []
    rest = points
    for _ in range(n_planes):
        if len(rest) < 50:
            break
        n_eval = min(len(rest), 6000)
        sub = rest[rng.choice(len(rest), n_eval, replace=False)]
        idx = rng.integers(0, n_eval, size=(300, 3))
        cand = np.cross(sub[idx[:, 1]] - sub[idx[:, 0]], sub[idx[:, 2]] - sub[idx[:, 0]])
        norms = np.linalg.norm(cand, axis=1)
        ok = norms > 1e-9
        if not ok.any():
            break
        cand = cand[ok] / norms[ok, None]
        offsets = -np.einsum("ij,ij->i", cand, sub[idx[ok, 0]])
        counts = (np.abs(sub @ cand.T + offsets) < 0.03).sum(axis=0)
        best = int(np.argmax(counts))
        inliers = np.abs(rest @ cand[best] + offsets[best]) < 0.03
        if inliers.sum() < 50:
            break
        # Least-squares refinement: the smallest principal axis of the inliers.
        centred = rest[inliers] - rest[inliers].mean(axis=0)
        normal = np.linalg.eigh(centred.T @ centred)[1][:, 0]
        normals.append(normal / np.linalg.norm(normal))
        rest = rest[~inliers]
    return normals


@dataclass(frozen=True, slots=True)
class SignCues:
    """What tells ``+d`` from ``-d``: flat cells at the bottom or the top of steps.

    Seen with ``+d`` up, a trench floor is a *valley*: flat, with the walls
    rising more than 0.2 m above it on two opposite sides within 2 m. Seen
    upside down the same floor is a *ridge*. All counts are numbers of grid
    cells, so the evidence is weighted by area.
    """

    #: Flat cells with a step up (valleys) or down (ridges) on two opposite sides.
    valleys: int
    ridges: int
    #: The valleys and ridges that look like a trench floor: the steps on both sides are
    #: abrupt (walls), and nothing within 2 m lies beyond the cell the other way (a floor is
    #: the bottom of its surroundings). The crest of a spoil heap falls away gently; above
    #: the top of a pipe on the floor the trench walls rise; neither is floor-like, seen
    #: either way up. A flat-topped van is: see the module docstring.
    floor_valleys: int = 0
    floor_ridges: int = 0
    #: Floor-like cells with steps on two opposite sides along at least two of the four grid
    #: directions: a floor between walls (a corridor, a pit). A façade seen face-on between
    #: the ground and a second façade (the inner corner of a house) has steps on opposite
    #: sides along one diagonal only. The floor cue of :func:`estimate_up` counts these.
    enclosed: int = 0

    def combined(self) -> float:
        """Evidence in [-1, 1] that ``+d`` points up, scaled down when few cells support it.

        Floor-like valleys count for ``+d``, floor-like ridges for ``-d``.
        """
        total = self.floor_valleys + self.floor_ridges
        if total == 0:
            return 0.0
        support = min(1.0, total / _FULL_SUPPORT_CELLS)
        return support * (self.floor_valleys - self.floor_ridges) / total


def _dominant_plane(xy: FloatArray, h: FloatArray) -> FloatArray:
    """Heights, at ``xy``, of the plane ``h = a x + b y + c`` (slope ≤ 30°) most cells lie on.

    RANSAC over cell medians (5 cm tolerance, fixed seed), refined by least
    squares on its inliers. Returns zeros when no such plane holds 10 cells.
    """
    n = len(h)
    flat_trend = np.zeros(n)
    if n < 10:
        return flat_trend
    rng = np.random.default_rng(1)
    idx = rng.integers(0, n, size=(200, 3))
    a_mat = np.stack([xy[idx, 0], xy[idx, 1], np.ones(idx.shape)], axis=2)
    solvable = np.abs(np.linalg.det(a_mat)) > 1e-9
    if not solvable.any():
        return flat_trend
    coef = np.linalg.solve(a_mat[solvable], h[idx[solvable]][..., None])[..., 0]
    coef = coef[np.hypot(coef[:, 0], coef[:, 1]) <= _MAX_GROUND_SLOPE]
    if len(coef) == 0:
        return flat_trend
    inliers = np.abs(xy @ coef[:, :2].T + coef[:, 2] - h[:, None]) <= _PLANE_TOL_M
    best = inliers[:, int(np.argmax(inliers.sum(axis=0)))]
    if best.sum() < 10:
        return flat_trend
    design = np.column_stack([xy[best], np.ones(int(best.sum()))])
    refined, *_ = np.linalg.lstsq(design, h[best], rcond=None)
    return np.asarray(xy @ refined[:2] + refined[2], dtype=np.float64)


def _shifted(a: FloatArray, di: int, dj: int, fill: float) -> FloatArray:
    """``out[i, j] = a[i + di, j + dj]``, with ``fill`` where that falls outside ``a``."""
    rows, cols = a.shape
    out = np.full_like(a, fill)
    if abs(di) < rows and abs(dj) < cols:
        out[max(0, -di) : rows - max(0, di), max(0, -dj) : cols - max(0, dj)] = a[
            max(0, di) : rows - max(0, -di), max(0, dj) : cols - max(0, -dj)
        ]
    return out


def _two_sided(
    level: FloatArray, other: FloatArray, opposite: FloatArray, cell: float, *, higher: bool
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """Per cell, along how many grid directions it has a step of more than 0.2 m up
    (``higher``) or down on two opposite sides; and whether it looks like a floor.

    Looks along the four grid directions (rows, columns, both diagonals) up to
    :data:`_RELIEF_RADIUS_M` on either side; ``other`` holds the robust top
    (``higher``) or bottom of every cell, ``opposite`` the other extreme, ±inf
    where a cell is empty. A cell looks like a floor (seen from ``+d`` for
    valleys, from ``-d`` for ridges) when the steps on both sides of some
    direction are *abrupt* (walls: the cell just before a step is still within
    :data:`_CLIFF_LEAD_M` of the level, or empty; a slope as gentle as a spoil
    heap's face has already left it) and nothing within the radius lies beyond
    the level the other way (a floor is the bottom of its surroundings; the top
    of a pipe on it, seen from above, is not: the walls rise higher).
    """
    sign = 1.0 if higher else -1.0
    target = sign * level + _RELIEF_STEP_M  # NaN (empty cell) compares False
    lead = sign * level + _CLIFF_LEAD_M
    beyond = sign * level - _RELIEF_STEP_M
    found = np.zeros(level.shape, dtype=np.intp)
    abrupt = np.zeros(level.shape, dtype=bool)
    extreme = np.ones(level.shape, dtype=bool)
    for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
        steps = math.ceil(_RELIEF_RADIUS_M / (cell * math.hypot(a, b)))
        sides, cliffs = [], []
        for direction in (1, -1):
            hit = np.zeros(level.shape, dtype=bool)
            cliff = np.zeros(level.shape, dtype=bool)
            before = sign * level  # the level of the cell before the k-th one along the ray
            for k in range(1, steps + 1):
                di, dj = direction * k * a, direction * k * b
                new = ~hit & (_shifted(sign * other, di, dj, -np.inf) > target)
                cliff |= new & ~(before > lead)  # NaN (an empty cell before the step) passes
                hit |= new
                before = _shifted(sign * level, di, dj, np.nan)
                extreme &= ~(_shifted(sign * opposite, di, dj, np.inf) < beyond)
            sides.append(hit)
            cliffs.append(cliff)
        found += sides[0] & sides[1]
        abrupt |= cliffs[0] & cliffs[1]
    return found, abrupt & extreme


def sign_cues(points: FloatArray, d: FloatArray, cell: float) -> SignCues:
    """Count the flat cells that look like a trench floor seen from ``+d`` and from ``-d``.

    A cell is flat when its points form one layer and at least 4 of its 8
    neighbours lie at its height (within a 15° slope, at least 2 cm). The slope
    is measured across ``d`` itself, not relative to the dominant plane, so
    only surfaces facing ``d`` count: a house façade seen from the side (a
    plane sloping steeply across a horizontal ``d``) never does. A floor
    cell beside a wall or a pipe still has 5 such neighbours; the crest of a
    steep spoil heap, level only along its length, mostly has 2 or 3 (where it
    straddles two cells, it can have 5: heaps weaken the evidence). A flat cell
    is a valley when some grid direction shows a step of more than 0.2 m *up*
    on both sides within 2 m, a ridge when it shows a step *down* on both
    sides. Only the floor of an excavation (a pit, a trench, any ground cut)
    is a valley; ground beside a trench sees a step on one side only. The test
    needs no ground plane, so scans that hold little or no ground around the
    trench (the floor then is the largest flat level) are judged like any other.
    """
    valley, ridge, floor_valley, floor_ridge = _cue_masks(points, d, cell)
    only_valley, only_ridge = (valley > 0) & (ridge == 0), (ridge > 0) & (valley == 0)
    floor_valley &= only_valley
    floor_ridge &= only_ridge
    enclosed = (floor_valley & (valley >= 2)) | (floor_ridge & (ridge >= 2))
    return SignCues(
        int(np.sum(only_valley)),
        int(np.sum(only_ridge)),
        int(np.sum(floor_valley)),
        int(np.sum(floor_ridge)),
        int(np.sum(enclosed)),
    )


def _cue_masks(
    points: FloatArray, d: FloatArray, cell: float
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.bool_], NDArray[np.bool_]]:
    """Valley and ridge cells of :func:`sign_cues` as rasters of the grid across ``d``: per
    flat cell, the number of grid directions with steps up (valley) or down (ridge) on two
    opposite sides (0 elsewhere), then the floor-like valley and ridge cells (see
    :func:`_two_sided`)."""
    grid = _Grid.build(points, d, cell)
    if grid.shape[0] * grid.shape[1] > _MAX_GRID_CELLS:  # sparse giant scan: coarser cells
        cell *= math.sqrt(grid.shape[0] * grid.shape[1] / _MAX_GRID_CELLS) * 1.01
        grid = _Grid.build(points, d, cell)
    # Steps are measured above the dominant gentle plane (ground, or floor when little ground
    # was scanned), so that a sloping street does not look like a step down behind the
    # trench. Flatness is not: a steep plane would pass as level once its own slope is gone.
    median = grid.medians()
    trend = _dominant_plane(np.asarray((grid.ij + 0.5) * cell, dtype=np.float64), median)
    low, high = (h - trend for h in grid.robust_range())
    level = grid.raster(median - trend, np.nan)
    heights = grid.raster(median, np.nan)
    thin = grid.raster((high - low <= _THIN_M).astype(np.float64), 0.0) > 0
    level_neighbours = np.zeros(level.shape, dtype=np.intp)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                tolerance = max(_FLAT_MIN_TOL_M, cell * math.hypot(di, dj) * _FLAT_SLOPE)
                gap = np.abs(_shifted(heights, di, dj, np.nan) - heights)
                level_neighbours += np.where(np.isnan(gap), False, gap <= tolerance)
    flat = thin & (level_neighbours >= _FLAT_NEIGHBOURS)
    tops, bottoms = grid.raster(high, -np.inf), grid.raster(low, np.inf)
    valley, floor_valley = _two_sided(level, tops, bottoms, cell, higher=True)
    ridge, floor_ridge = _two_sided(level, bottoms, tops, cell, higher=False)
    return flat * valley, flat * ridge, flat & floor_valley, flat & floor_ridge


def _positive(d: FloatArray) -> FloatArray:
    """``d`` or ``-d``, whichever has a positive largest component (the end apps write)."""
    return d if d[int(np.argmax(np.abs(d)))] > 0 else -d


def _margin(best: float, rival: float) -> float:
    """How much ``best`` beats ``rival``, as a fraction of ``best`` in [0, 1]."""
    return float(np.clip((best - rival) / best, 0.0, 1.0)) if best > 0 else 0.0


def estimate_up(world: FloatArray, *, convention: str = "z") -> UpEstimate:
    """Detect the up direction of a trench scan given in metres.

    Two cues compete for the vertical axis. The *floor* cue counts, along each
    candidate direction, the cells that look like a trench floor seen from
    above or below (:func:`sign_cues`); only the vertical axis shows the
    floor between its walls, so a direction that shows clearly the most
    floor (twice as many cells as any direction more than 45° away) wins,
    whatever else is in the scan. A house façade or a garden wall is a large
    flat surface too and can match the ground in the *layer* cue (single-layer
    cells, see the module docstring), but it shows no floor. The layer cue then
    picks the exact direction among those within the floor's 45° cone that
    show at least half as much floor themselves (snapping to a coordinate
    axis, see :data:`SNAP_DEG`), and decides alone when no direction shows a
    floor (flat ground, a scan without a visible floor).

    Args:
        world: ``(N, 3)`` coordinates in metres (any origin, any orientation).
        convention: The format's default up axis (``"y"`` for phone OBJ
            exports, ``"z"`` otherwise), reported when the geometry shows no
            vertical axis at all.

    Returns:
        The estimate. ``method`` is ``"geometry"`` when the scan decided both
        the axis and its sign, ``"axis"`` when it showed the vertical axis but
        not which way along it is up (the positive direction is then taken, as
        every scanning app writes it), and ``"convention"`` when it showed
        neither (:func:`~trenchtwin.io.load_scan` then asks for the up axis).
        ``axis_evidence`` is the larger of the two cues' margins.
    """
    fallback = UpEstimate(axis_vector(convention), "convention", 0.0)
    if len(world) < MIN_POINTS:
        return fallback
    rng = np.random.default_rng(0)
    sample = (
        world[np.sort(rng.choice(len(world), _SAMPLE, replace=False))]
        if len(world) > _SAMPLE
        else world
    )
    sample = sample - np.median(sample, axis=0)
    # Isolated points (stray returns, outliers) say nothing about the surfaces: drop them.
    dist = np.asarray(cKDTree(sample).query(sample, k=4)[0])
    sample = sample[dist[:, 3] <= _ISOLATED * max(float(np.median(dist[:, 3])), 1e-12)]
    nn = float(np.median(dist[:, 1]))
    cell = float(np.clip(5.0 * nn, 0.03, 0.5))

    # Candidates: the three axes first, then the largest planes' normals and the direction
    # of least spread (for scans not aligned with gravity), all with their positive end.
    directions = [*_AXES.values(), *_plane_normals(sample, rng, 3)]
    centred = sample - sample.mean(axis=0)
    directions.append(np.linalg.eigh(centred.T @ centred)[1][:, 0])
    dirs = np.array([_positive(d) for d in directions])
    layers = np.array([_Grid.build(sample, d, cell).single_layer_fraction() for d in dirs])
    cues = [sign_cues(sample, d, cell) for d in dirs]
    # Gravity makes the scene a height field seen from up, whatever stands in it: only such
    # directions count for the floor cue. Seen across a narrow, deep trench, the far wall
    # lies between the floor and the near rim, like a floor between walls; that direction
    # is no height field (both walls and the ground fold onto each other).
    height_field = layers >= MIN_LAYER_SCORE
    floors = np.where(height_field, [float(c.enclosed) for c in cues], 0.0)
    near = np.abs(dirs @ dirs.T) >= math.cos(math.radians(45.0))  # same cone as each other

    def floor_margin(i: int) -> float:
        """How clearly direction ``i`` itself shows more floor than any direction 45° away."""
        here = float(floors[i])
        rival = float(floors[~near[i]].max(initial=0.0))
        return min(1.0, here / _FULL_SUPPORT_CELLS) * _margin(here, rival)

    # Apps write gravity-aligned frames, so a coordinate axis is up when the cues single one
    # out among the three; a slanted direction replaces it only when it shows the trench
    # floor better and is as good a height field (a scan that is not gravity-aligned).
    best_or_none = _aligned_axis(layers, floors)
    doubt = False
    if best_or_none is not None:
        slanted = (np.abs(dirs @ dirs[best_or_none]) < math.cos(math.radians(SNAP_DEG))) & (
            near[best_or_none] & (layers >= layers[best_or_none])
        )
        slanted[:3] = False
        if np.any(slanted & (floors >= max(floors[best_or_none], _FULL_SUPPORT_CELLS))):
            best_or_none = None
        else:  # the largest plane slants to the axis: an unaligned scan, or a big spoil heap
            doubt = bool(slanted[3])
    if best_or_none is not None:
        best = best_or_none
    else:
        best = _any_direction(dirs, layers, floors, near, floor_margin)
    s1 = float(layers[best])
    layer_margin = _margin(s1, float(layers[~near[best]].max(initial=0.0)))
    axis_evidence = round(
        max(layer_margin if s1 >= MIN_LAYER_SCORE else 0.0, floor_margin(best)), 3
    )
    if axis_evidence < MIN_AXIS_MARGIN:
        return UpEstimate(fallback.up, "convention", 0.0, axis_evidence, 0.0)

    # Scanning apps write a positive up axis (ARKit +y, or +z): that end of the axis is
    # the prior. Geometry confirms it with modest evidence, overturns it only with strong.
    positive = dirs[best]
    sign = cues[best].combined()
    sign_evidence = round(abs(sign), 3)
    if sign >= MIN_SIGN_EVIDENCE or sign <= -MIN_FLIP_EVIDENCE:
        up = positive if sign > 0 else -positive
        confidence = round(min(axis_evidence, abs(sign)), 3)
        return UpEstimate(up + 0.0, "geometry", confidence, axis_evidence, sign_evidence)
    if doubt or _axis_name(positive) is None or axis_evidence < MIN_PRIOR_AXIS_MARGIN:
        # Without the sign from the trench, the prior picks it, and only on a clear axis: a
        # tilted up is a façade or a corner seen at a slant (or a spoil heap's face), and a
        # narrow layer margin a scan that is mostly a wall.
        return UpEstimate(fallback.up, "convention", 0.0, axis_evidence, sign_evidence)
    return UpEstimate(positive + 0.0, "axis", 0.0, axis_evidence, sign_evidence)


def _aligned_axis(layers: FloatArray, floors: FloatArray) -> int | None:
    """The coordinate axis (0, 1 or 2) that the floor cue, or else the layer cue, singles out.

    ``layers`` and ``floors`` hold the cues of the candidate directions, the three axes
    first. The floor cue decides with :data:`MIN_FLOOR_MARGIN` over the other two axes (and
    :data:`_FULL_SUPPORT_CELLS` floor cells for full weight); the layer cue with a score of
    :data:`MIN_LAYER_SCORE` and a margin of :data:`MIN_AXIS_MARGIN`. ``None``: neither does.
    """
    i = int(np.argmax(floors[:3]))
    rival = float(np.max(np.delete(floors[:3], i)))
    support = min(1.0, float(floors[i]) / _FULL_SUPPORT_CELLS)
    if support * _margin(float(floors[i]), rival) >= MIN_FLOOR_MARGIN:
        return i
    i = int(np.argmax(layers[:3]))
    rival = float(np.max(np.delete(layers[:3], i)))
    if layers[i] >= MIN_LAYER_SCORE and _margin(float(layers[i]), rival) >= MIN_AXIS_MARGIN:
        return i
    return None


def _any_direction(
    dirs: FloatArray,
    layers: FloatArray,
    floors: FloatArray,
    near: NDArray[np.bool_],
    floor_margin: Callable[[int], float],
) -> int:
    """The candidate direction (index into ``dirs``) the cues point to, axis or not.

    Used when no coordinate axis stands out (:func:`_aligned_axis`) or the scan is not
    gravity-aligned. A clear floor restricts the choice to the directions in its cone that
    show a floor themselves; the layer cue picks among them. Showing one matters: the
    bisector of the corner between the ground and a façade is a height field too (each
    surface is seen once), and it lies just inside the cone, but it shows little floor
    (seen 45° off, a floor is not flat). A direction within :data:`SNAP_DEG` of an axis
    that is nearly as good a height field snaps to the axis.
    """
    allowed = np.ones(len(dirs), dtype=bool)
    i_floor = int(np.argmax(floors))
    floor_decides = floor_margin(i_floor) >= MIN_FLOOR_MARGIN
    if floor_decides:
        shows_floor = floors >= min(_FLOOR_SHARE * floors[i_floor], _MIN_FLOOR_CELLS)
        allowed = near[i_floor] & shows_floor
    best = int(np.flatnonzero(allowed)[np.argmax(layers[allowed])])
    axes = np.flatnonzero(allowed[:3])
    if len(axes):
        best_axis = int(axes[np.argmax(layers[axes])])
        close = abs(float(dirs[best] @ dirs[best_axis])) >= math.cos(math.radians(SNAP_DEG))
        if close and layers[best_axis] >= layers[best] - 0.05:
            best = best_axis
        elif (
            floor_decides
            and not close
            and not (floors[best] >= floors[best_axis] and layers[best] >= layers[best_axis])
        ):
            # Apps write gravity-aligned frames: a coordinate axis that shows the floor is
            # up unless a tilted direction is better on both cues (an unaligned scan). A
            # direction that is only the better height field is a façade corner's bisector.
            best = best_axis
    return best


__all__ = [
    "MIN_FLIP_EVIDENCE",
    "MIN_FLOOR_MARGIN",
    "MIN_POINTS",
    "MIN_PRIOR_AXIS_MARGIN",
    "MIN_SIGN_EVIDENCE",
    "SNAP_DEG",
    "UNITS",
    "UNIT_SCALE",
    "UP_AXES",
    "Units",
    "UnitsEstimate",
    "UpAxis",
    "UpEstimate",
    "axis_vector",
    "estimate_units",
    "estimate_up",
    "rotation_to_z",
    "scan_statistics",
    "sign_cues",
    "unit_scores",
]
