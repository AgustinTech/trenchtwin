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
project onto the same cells. :func:`estimate_up` therefore scores candidate
directions (the three coordinate axes, the normals of the largest planes and
the direction of least spread) by the fraction of single-layer grid cells, and
snaps to a coordinate axis when one scores (nearly) as well as the best
direction within :data:`SNAP_DEG`: phone apps align their frame with gravity,
so a sloping street must not tilt the result.

That test cannot tell up from down. The sign comes from what makes a trench a
trench: its floor is flat ground with a step *up* on two opposite sides (the
walls). Seen upside down, the same floor has a step *down* on both sides, like
the roof of a box. :func:`sign_cues` counts such valley and ridge cells; the
test needs no ground plane, so it also holds for phone scans that show little
or no ground beside the trench, where the floor is the largest flat level.
Ground beside a trench sees a step on one side only, and spoil heaps are too
steep to count as flat. Flat-topped things beside the trench (a parked van)
count against it, and the confidence says so. Scanning apps write y-up or
z-up, never a negative up axis, so the positive end of the axis is the prior:
evidence of :data:`MIN_SIGN_EVIDENCE` confirms it, only evidence of
:data:`MIN_FLIP_EVIDENCE` against it turns the scan over, and anything in
between keeps the positive axis with confidence 0 (method ``"axis"``). A van
or a flat-topped spoil heap as large as the trench floor is such a case: the
scene upside down looks the same, and only the prior can decide.

Units
-----
:func:`estimate_units` compares two scale-dependent statistics with what a
phone trench scan looks like: the median point spacing (millimetres to a few
centimetres) and the scan extent (decimetres to a few hundred metres). Metres
win whenever they are plausible; otherwise the more typical of centimetres and
millimetres is chosen.
"""

from __future__ import annotations

import math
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
#: Fewer points than this are too few to estimate anything; conventions apply.
MIN_POINTS: Final = 500

_SAMPLE: Final = 60_000
_ISOLATED: Final = 5.0  # points whose 3rd neighbour is this many times farther than usual
_THIN_M: Final = 0.15  # a cell whose heights span more than this holds several layers
_RELIEF_STEP_M: Final = 0.20  # a step higher than this beside a floor is a wall
_RELIEF_RADIUS_M: Final = 2.0  # how far a floor cell looks for the walls on either side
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
    #: Median nearest-neighbour spacing and robust extent, in file units (0 if unknown).
    spacing: float = 0.0
    extent: float = 0.0

    @property
    def scale(self) -> float:
        """Metres per file unit."""
        return UNIT_SCALE[self.unit]


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------

#: Plausible median point spacing and extent of a phone trench scan, in metres.
_SPACING_RANGE: Final = (2e-4, 0.25)
_EXTENT_RANGE: Final = (0.3, 2000.0)
#: Typical values (geometric centre of the score).
_SPACING_TYPICAL: Final = 0.01
_EXTENT_TYPICAL: Final = 10.0


def scan_statistics(world: FloatArray) -> tuple[float, float]:
    """Median nearest-neighbour spacing and robust extent of a cloud, in its own units.

    The extent is the largest 1st–99th percentile span over the three axes
    (orientation-free and blind to stray outliers). The spacing is the median
    distance to the nearest *distinct* point of 2 000 sample points, measured
    in a random subset of at most 200 000 points and corrected to full density
    assuming points on surfaces (spacing ∝ 1/√density).
    """
    n = len(world)
    lo, hi = np.percentile(world, [1.0, 99.0], axis=0)
    extent = float(np.max(hi - lo))
    if n < 2:
        return 0.0, extent
    rng = np.random.default_rng(0)
    n_tree = min(n, 200_000)
    sub = world[np.sort(rng.choice(n, n_tree, replace=False))] if n_tree < n else world
    sub = sub - np.median(sub, axis=0)
    queries = sub[rng.choice(len(sub), min(len(sub), 2000), replace=False)]
    dist, _ = cKDTree(sub).query(queries, k=min(len(sub), 8))
    dist = np.asarray(dist).reshape(len(queries), -1)[:, 1:]
    positive = np.where(dist > 0, dist, np.inf).min(axis=1)
    positive = positive[np.isfinite(positive)]
    if len(positive) == 0:
        return 0.0, extent
    return float(np.median(positive)) * math.sqrt(n_tree / n), extent


def estimate_units(world: FloatArray) -> UnitsEstimate:
    """Guess the length unit of a scan from its point spacing and extent.

    Metres are chosen whenever both statistics are plausible in metres (most
    files are in metres); otherwise the plausible unit closest to a typical
    phone scan (1 cm spacing, 10 m extent, compared on a log scale). Without a
    plausible unit, or with fewer than :data:`MIN_POINTS` points, the result is
    metres by convention with confidence 0 (the analysis then rejects absurd
    sizes with a message naming the units option).
    """
    if len(world) < MIN_POINTS:
        return UnitsEstimate("m", "convention", 0.0)
    spacing, extent = scan_statistics(world)
    if spacing <= 0.0 or extent <= 0.0:
        return UnitsEstimate("m", "convention", 0.0, spacing, extent)
    plausible: dict[str, float] = {}
    for unit, scale in UNIT_SCALE.items():
        s, e = spacing * scale, extent * scale
        if (
            _SPACING_RANGE[0] <= s <= _SPACING_RANGE[1]
            and _EXTENT_RANGE[0] <= e <= _EXTENT_RANGE[1]
        ):
            plausible[unit] = abs(math.log(s / _SPACING_TYPICAL)) + abs(
                math.log(e / _EXTENT_TYPICAL)
            )
    if not plausible:
        return UnitsEstimate("m", "convention", 0.0, spacing, extent)
    if "m" in plausible:
        confidence = 1.0 if len(plausible) == 1 else 0.6
        return UnitsEstimate("m", "geometry", confidence, spacing, extent)
    ranked = sorted(plausible, key=plausible.__getitem__)
    margin = plausible[ranked[1]] - plausible[ranked[0]] if len(ranked) > 1 else math.inf
    confidence = 1.0 if math.isinf(margin) else float(min(1.0, 0.5 + margin / 4.0))
    return UnitsEstimate(ranked[0], "geometry", confidence, spacing, extent)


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
    """What tells ``+d`` from ``-d``: flat ground cells at the bottom or the top of steps.

    Seen with ``+d`` up, a trench floor is a *valley*: flat, with the walls
    rising more than 0.2 m above it on two opposite sides within 2 m. Seen
    upside down the same floor is a *ridge*. Both counts are numbers of grid
    cells, so the evidence is weighted by area.
    """

    valleys: int
    ridges: int

    def combined(self) -> float:
        """Evidence in [-1, 1] that ``+d`` points up, scaled down when few cells support it."""
        total = self.valleys + self.ridges
        if total == 0:
            return 0.0
        support = min(1.0, total / _FULL_SUPPORT_CELLS)
        return support * (self.valleys - self.ridges) / total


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
    level: FloatArray, other: FloatArray, cell: float, *, higher: bool
) -> NDArray[np.bool_]:
    """Cells with a step of more than 0.2 m up (``higher``) or down on two opposite sides.

    Looks along the four grid directions (rows, columns, both diagonals) up to
    :data:`_RELIEF_RADIUS_M` on either side; ``other`` holds the robust top
    (``higher``) or bottom of every cell, ±inf where a cell is empty.
    """
    sign = 1.0 if higher else -1.0
    target = sign * level + _RELIEF_STEP_M  # NaN (empty cell) compares False
    found = np.zeros(level.shape, dtype=bool)
    for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
        steps = math.ceil(_RELIEF_RADIUS_M / (cell * math.hypot(a, b)))
        sides = []
        for direction in (1, -1):
            extreme = np.full(level.shape, -np.inf)
            for k in range(1, steps + 1):
                np.maximum(
                    extreme,
                    _shifted(sign * other, direction * k * a, direction * k * b, -np.inf),
                    out=extreme,
                )
            sides.append(extreme > target)
        found |= sides[0] & sides[1]
    return found


def sign_cues(points: FloatArray, d: FloatArray, cell: float) -> SignCues:
    """Count the flat cells that look like a trench floor seen from ``+d`` and from ``-d``.

    A cell is flat when its points form one layer and at least 4 of its 8
    neighbours lie at its height (within a 15° slope, at least 2 cm). A floor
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
    valley, ridge = _cue_masks(points, d, cell)
    return SignCues(int(np.sum(valley & ~ridge)), int(np.sum(ridge & ~valley)))


def _cue_masks(
    points: FloatArray, d: FloatArray, cell: float
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Valley and ridge cells of :func:`sign_cues`, as rasters of the grid across ``d``."""
    grid = _Grid.build(points, d, cell)
    if grid.shape[0] * grid.shape[1] > _MAX_GRID_CELLS:  # sparse giant scan: coarser cells
        cell *= math.sqrt(grid.shape[0] * grid.shape[1] / _MAX_GRID_CELLS) * 1.01
        grid = _Grid.build(points, d, cell)
    # Heights above the dominant gentle plane (ground, or floor when little ground was
    # scanned), so that a sloping street does not look like a step down behind the trench.
    median = grid.medians()
    trend = _dominant_plane(np.asarray((grid.ij + 0.5) * cell, dtype=np.float64), median)
    low, high = (h - trend for h in grid.robust_range())
    level = grid.raster(median - trend, np.nan)
    thin = grid.raster((high - low <= _THIN_M).astype(np.float64), 0.0) > 0
    level_neighbours = np.zeros(level.shape, dtype=np.intp)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di or dj:
                tolerance = max(_FLAT_MIN_TOL_M, cell * math.hypot(di, dj) * _FLAT_SLOPE)
                gap = np.abs(_shifted(level, di, dj, np.nan) - level)
                level_neighbours += np.where(np.isnan(gap), False, gap <= tolerance)
    flat = thin & (level_neighbours >= _FLAT_NEIGHBOURS)
    valley = flat & _two_sided(level, grid.raster(high, -np.inf), cell, higher=True)
    ridge = flat & _two_sided(level, grid.raster(low, np.inf), cell, higher=False)
    return valley, ridge


def estimate_up(world: FloatArray, *, convention: str = "z") -> UpEstimate:
    """Detect the up direction of a trench scan given in metres.

    Args:
        world: ``(N, 3)`` coordinates in metres (any origin, any orientation).
        convention: The format's default up axis (``"y"`` for phone OBJ
            exports, ``"z"`` otherwise), used when the geometry shows no
            vertical axis at all.

    Returns:
        The estimate. ``method`` is ``"geometry"`` when the scan decided both
        the axis and its sign, ``"axis"`` when it showed the vertical axis but
        not which way along it is up (the positive direction is then taken, as
        every scanning app writes it), and ``"convention"`` when it showed
        neither.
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

    candidates: list[tuple[FloatArray, bool]] = [(vec, True) for vec in _AXES.values()]
    candidates += [(n, False) for n in _plane_normals(sample, rng, 3)]
    centred = sample - sample.mean(axis=0)
    candidates.append((np.linalg.eigh(centred.T @ centred)[1][:, 0], False))
    scores = np.array([_Grid.build(sample, d, cell).single_layer_fraction() for d, _ in candidates])

    best = int(np.argmax(scores))
    direction = candidates[best][0]
    axis_scores = scores[:3]
    best_axis = int(np.argmax(axis_scores))
    axis_vec = candidates[best_axis][0]
    if abs(float(direction @ axis_vec)) >= math.cos(math.radians(SNAP_DEG)) and (
        axis_scores[best_axis] >= scores[best] - 0.05
    ):
        best, direction = best_axis, axis_vec
    # Margin over the best direction that is clearly different (> 45° away).
    other = [
        s
        for (d, _), s in zip(candidates, scores, strict=True)
        if abs(float(d @ direction)) < math.cos(math.radians(45.0))
    ]
    s1, s2 = float(scores[best]), max(other, default=0.0)
    axis_evidence = float(np.clip((s1 - s2) / max(s1, 1e-9), 0.0, 1.0))
    if s1 < MIN_LAYER_SCORE or axis_evidence < MIN_AXIS_MARGIN:
        return UpEstimate(fallback.up, "convention", 0.0, round(axis_evidence, 3), 0.0)

    # Scanning apps write a positive up axis (ARKit +y, or +z): that end of the axis is
    # the prior. Geometry confirms it with modest evidence, overturns it only with strong.
    positive = direction if direction[int(np.argmax(np.abs(direction)))] > 0 else -direction
    sign = sign_cues(sample, positive, cell).combined()
    axis_evidence = round(axis_evidence, 3)
    if sign >= MIN_SIGN_EVIDENCE or sign <= -MIN_FLIP_EVIDENCE:
        up = positive if sign > 0 else -positive
        confidence = round(min(axis_evidence, abs(sign)), 3)
        return UpEstimate(up + 0.0, "geometry", confidence, axis_evidence, round(abs(sign), 3))
    return UpEstimate(positive + 0.0, "axis", 0.0, axis_evidence, round(abs(sign), 3))


__all__ = [
    "MIN_FLIP_EVIDENCE",
    "MIN_POINTS",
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
]
