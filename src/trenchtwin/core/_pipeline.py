"""Analysis pipeline: preprocess → frame → walls → utilities → floor → geometry → labels → QA."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial import cKDTree

from trenchtwin.config import AnalysisConfig, QAConfig
from trenchtwin.core._detection.models import Pipe as DetectedPipe
from trenchtwin.core._detection.models import PointCloud as DetectionCloud
from trenchtwin.core._detection.models import Trench as DetectedTrench
from trenchtwin.core._detection.pipes import detect_pipes
from trenchtwin.core._detection.trench import detect_trench
from trenchtwin.core._geometry import (
    FloorModel,
    FloorStep,
    GroundModel,
    WallLine,
    classify,
    find_floor_step,
    fit_end_walls,
    fit_floor,
    fit_walls,
    local_wall_offsets,
    robust_line,
)
from trenchtwin.core._ground import GroundSurface
from trenchtwin.model import (
    Analysis,
    CloudSummary,
    CrossSection,
    Label,
    LongProfile,
    Plane,
    PointCloud,
    QACheck,
    Status,
    TrenchFrame,
    TrenchGeometry,
    Utility,
    UtilityPart,
)

_LOG = logging.getLogger(__name__)
__all__ = ["AnalysisError", "run_pipeline"]

#: Largest mean lateral drift ``dv/du`` of the fitted side walls left uncorrected (2e-4 is
#: 2 mm over 10 m); above it the frame is turned onto the walls and they are fitted again.
_MAX_AXIS_DRIFT = 2e-4
#: The floor layer counts as covered by something unidentified when its one-sided noise above
#: the profile exceeds the one below by this factor and by this much (m). On 735 harness
#: scenes no scene without a missed pipe came above 1.46 and 2.5 mm.
_FLOOR_SKEW_RATIO = 1.5
_FLOOR_SKEW_MIN = 0.004
#: The floor profile is reported as unverified when more than this fraction of its measured
#: stations could not be checked against the wall foot (see ``FloorModel.unchecked``).
_UNCHECKED_FLOOR_FRACTION = 0.5
#: A station level departs from the floor line by relief when it is this many standard errors
#: off (see :func:`_floor_relief`).
_RELIEF_SE = 3.0
#: ... and at least this many scan-noise sigmas off: a smaller departure moves no fit, and
#: following it only perturbs the pipe search.
_RELIEF_MIN = 0.5
#: ... at no fewer than this many stations.
_RELIEF_STATIONS = 3
#: The pipe search runs again when the relief measured beside the pipes departs from the one
#: it followed by more than this many scan-noise sigmas somewhere.
_RELIEF_REDO = 1.0
#: ... and again while it keeps changing, this many times at most.
_RELIEF_REDOS = 2
#: ... and its pipes stand unless those found over the floor line run this many times their
#: length (the pipe search's own margin for following a relief, ``_FOLLOW_GAIN``).
_RELIEF_LOSS = 1.1
#: The trench is reported as curved when its walls bow more than this (m) off a straight line
#: over its length (the sagitta): every measurement uses one straight axis.
_MAX_BOW = 0.1
#: A pipe's diameter is reported as uncertain when the scan noise exceeds this fraction of its
#: radius: only the crown then stands clear of the floor noise. On 261 pipes of fresh harness
#: scenes the diameter error stayed under 9 mm (mean 0.2-2.2 mm) below a ratio of 0.25 (noise
#: over nominal radius) and reached 13-30 mm above it; the cover of a small pipe that does not
#: run parallel to the floor was off by up to 4 cm there.
_PIPE_NOISE_RATIO = 0.25
#: Below this ratio of length to top width the trench axis is ambiguous: on 853 harness scenes
#: the only three whose axis was swapped (pits wider at the top than long) reported 0.96-1.02,
#: and the next ones (correct) 1.06 and 1.08.
_AMBIGUOUS_AXIS_RATIO = 1.1
#: Largest inset (m) of the pipe search from a side wall, unless the scan noise needs more (the
#: inset is then four ground noise sigmas).
_MAX_WALL_INSET = 0.05
#: Smallest half height (m) of the pipe detector's floor-layer search around the measured floor
#: line (a rough floor deviates from the line by a few centimetres).
_PIPE_FLOOR_WINDOW = 0.04
_CROSSING_MIN_DEG = 45.0  # crossing-search runs nearer the axis belong to the along-axis search
_DIAGONAL_DEG = 45.0  # axis of the searches between the two, either side of the trench axis
_DIAGONAL_ANGLES = (30.0, 60.0)  # crossing angles (deg) those searches report
_CROSSING_MIN_SPAN = 0.8  # fraction of the wall-to-wall run a crossing pipe must be seen over
_HALO_M = 0.10  # m, the space above a crossing run beside its surface
_CROSSING_MAX_HALO = 0.25  # points there, as a fraction of the surface count, that reject it
_STEEP_ALONG_DEG = 30.0  # along-axis runs this steep or more are tested for crowding too
#: A cylinder whose crown lies less than this below the ground (m) and whose surface lies less
#: than _RIM_GAP from a side wall, or behind it, is the trench's rim (see :func:`_at_the_rim`)
_RIM_COVER = 0.25
_RIM_GAP = 0.08  # m
#: Voxels a pipe fitted to the segmented points needs to be kept at the rim.
_RIM_SEGMENTED_VOXELS = 500
#: With the network's labels, a pipe found by the search is kept only if this share of the points
#: within 3 cm of its surface is marked as utility. Over the 40 held-out development captures
#: this cost 0.01 points of the pipe surfaces' coverage and gave 2.37 points more precision.
_MIN_MARKED_SHARE = 0.5
#: With the network's probabilities, each pipe is judged in pieces this long (m) ...
_TRIM_PIECE_M = 0.05
#: ... and loses those where under this share of the surface points only they explain (at least
#: _TRIM_MIN_POINTS) reach _TRIM_SURE, the weakest _TRIM_ROUND of them at a time. Chosen on the
#: best F1 of 0.53, 0.65 and 0.8 over the 40 held-out development captures, four analysis seeds:
#: 0.92 points less recall of the pipe surfaces, 2.23 points more precision.
_TRIM_SHARE = 0.53
_TRIM_SURE = 0.5
_TRIM_MIN_POINTS = 4
_TRIM_ROUND = 0.15
#: ... and is carried on past its ends, one piece at a time and up to _CARRY_M (m), while this share
#: of the next piece's surface points that no other pipe explains (at least _CARRY_MIN_POINTS)
#: reach _TRIM_SURE. Chosen on the best F1 of 0.53, 0.65 and 0.8 over the 40 held-out development
#: captures; over four analysis seeds it gave 1.85 points more recall of the pipes alone, 0.25
#: with the parts, and 0.09 points less precision.
_CARRY_M = 0.3
_CARRY_SHARE = 0.8
_CARRY_MIN_POINTS = 6
#: Largest share of a fitted cylinder's surface count observed inside it (an earth bank or a
#: floor-wall corner fitted as a large pipe encloses material; a pipe is hollow to the scanner)
_MAX_ENCLOSED = 0.02
#: ... tested only where the cylinder's inner core is at least this wide (m, radius): a
#: straight model departs from a pipe that bends with the floor or enters a wall obliquely by
#: a few centimetres, and those departures must not reach the core
_MIN_ENCLOSED_CORE = 0.10
#: ... counting only the points this close to the axis (fraction of the radius): material fills
#: a cylinder fitted to a bank through its middle, while a pipe's own surface that bends away
#: from the straight model stays near the model's surface
_ENCLOSED_DEPTH = 0.5
#: ... unless more than this share of the surface count lies within 30 deg of the top: a
#: cylinder seen by its crown alone does not show its size, and a larger object it was fitted
#: to crosses its core with its own flanks
_MAX_CROWN_SHARE = 0.7
# m, largest bow shared by both walls before the straight axis is flagged
_STRAIGHT_AXIS_TOL_M = 0.10
#: Largest share of the trench opening seen covered at ground level before the scan is taken
#: for something other than an open trench (see :func:`_covered_opening`)
_MAX_COVERED_OPENING = 0.5
_COVER_CELL = 0.05  # m, the plan cells the cover of the opening is counted in


class AnalysisError(ValueError):
    """Cloud cannot be turned into an analysis (bad input or no trench found)."""


# ---------------------------------------------------------------------------
# 1. Pre-processing
# ---------------------------------------------------------------------------


def _col_min(a: np.ndarray) -> np.ndarray:
    """Column minima of an ``(N, k)`` array.

    Same values as ``a.min(axis=0)``, ~10x faster for ``k = 3``: numpy reduces a C-ordered
    array across rows with a slow strided inner loop, while a single column is a fast 1-D
    reduction.
    """
    return np.array([a[:, i].min() for i in range(a.shape[1])], dtype=a.dtype)


def _col_max(a: np.ndarray) -> np.ndarray:
    """Column maxima of an ``(N, k)`` array (see :func:`_col_min`)."""
    return np.array([a[:, i].max() for i in range(a.shape[1])], dtype=a.dtype)


def _voxel_downsample(xyz: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """One representative point per voxel (first point in array order wins).

    Returns ``(representatives, inverse)``: the indices of the kept points and, for every input
    point, the position (in ``representatives``) of the representative of its voxel, so results
    computed on the downsampled cloud can be mapped back to every input point.

    Vectorised: integer voxel keys are sorted once (stable order), each voxel group is
    contiguous, and its first member is kept.

    The representative is deliberately *unbiased* in z: picking the highest point
    of each voxel shifts every surface up by the expected maximum of the
    points-per-voxel count (a first-order statistic, ~+0.4 mm for 1 cm noise at
    2 cm voxels), which biases the fitted ground and floor — and therefore depth
    and volume — systematically. Keeping the first point is an arbitrary but
    unbiased draw, so surface levels stay consistent; isolated stray points that
    could be picked this way are removed by the subsequent outlier filter.
    """
    lo = _col_min(xyz)
    # every column of ``xyz - lo`` has its minimum at exactly 0, so the voxel indices start at 0
    ijk = np.floor((xyz - lo) / voxel).astype(np.int64)
    ny = int(ijk[:, 1].max()) + 1
    nz = int(ijk[:, 2].max()) + 1
    nxyz = int(ijk[:, 0].max()) + 1
    if nxyz * ny * nz > 2**62:  # linear key would overflow int64: sort the rows instead
        order = np.lexsort((ijk[:, 2], ijk[:, 1], ijk[:, 0]))
        ijk_s = ijk[order]
        newseg = np.empty(len(order), dtype=bool)
        newseg[0] = True
        np.any(ijk_s[1:] != ijk_s[:-1], axis=1, out=newseg[1:])
    else:
        key = (ijk[:, 0] * ny + ijk[:, 1]) * nz + ijk[:, 2]
        n = len(key)
        cells = nxyz * ny * nz
        if cells <= min(16_000_000, 4 * n) and n <= np.iinfo(np.int32).max:
            # Dense grid: a bounded lookup table (<= 64 MB) keeps the first index per voxel
            # without sorting every point; representatives come out in the same key order.
            first = np.full(cells, n, dtype=np.int32)
            np.minimum.at(first, key, np.arange(n, dtype=np.int32))
            occupied = first < n
            slot = np.cumsum(occupied, dtype=np.int32) - 1
            return first[occupied].astype(np.intp), slot[key].astype(np.intp)
        bits = max(int(n - 1).bit_length(), 1)
        if cells < 2 ** (63 - bits):
            # Stable argsort without a stable sort: with the point index packed into the low
            # bits every packed key is unique, so a plain (SIMD) value sort orders the points
            # exactly as a stable argsort of ``key`` would, about 3x faster.
            packed = np.sort((key << bits) | np.arange(n, dtype=np.int64))
            order = (packed & ((1 << bits) - 1)).astype(np.intp)
            key_s = packed >> bits
        else:
            order = np.argsort(key, kind="stable")
            key_s = key[order]
        newseg = np.empty(len(order), dtype=bool)
        newseg[0] = True
        np.not_equal(key_s[1:], key_s[:-1], out=newseg[1:])
    inverse = np.empty(len(order), dtype=np.intp)
    inverse[order] = np.cumsum(newseg) - 1
    return order[newseg].astype(np.intp), inverse


def _sor_filter(xyz: np.ndarray, k: int, std_mult: float) -> np.ndarray:
    """Statistical outlier removal; returns boolean keep mask.

    ``compact_nodes=False`` and ``balanced_tree=False`` only change how the tree
    is built; the k-nearest-neighbour query is exact either way (verified
    bit-identical distances), so the outlier statistic — mean distance to the
    ``k`` nearest neighbours, rejected above ``mean + std_mult * std`` — is
    unchanged while the build gets ~2.5x faster.
    """
    tree = cKDTree(xyz, compact_nodes=False, balanced_tree=False)
    dists, _ = tree.query(xyz, k=k + 1, workers=-1)
    mean_d = dists[:, 1:].mean(axis=1)
    return np.asarray(mean_d < mean_d.mean() + std_mult * mean_d.std())


# ---------------------------------------------------------------------------
# 2. Trench detection -> TrenchFrame + ground model
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Detection:
    frame: TrenchFrame
    length: float
    width: float
    floor_z: float
    ground_z_centre: float
    ground: Plane
    #: the ground itself: that plane, plus a smooth field where the ground departs from it
    surface: GroundSurface
    ground_sigma: float
    floor_slope: float
    #: Scan noise (m): the spread of the ground about local planes, without its relief.
    noise: float


@dataclass(frozen=True, slots=True)
class _Fit:
    """Walls, first floor line and pipes of one trench axis."""

    det: _Detection
    gm: GroundModel
    suv: np.ndarray
    left: WallLine
    right: WallLine
    shape: _FloorShape
    covered: float
    utilities: list[Utility]


def _stations(length: float, config: AnalysisConfig) -> tuple[np.ndarray, float]:
    """Profile stations along the trench and the half window of each."""
    n_st = max(2, round(length / config.profile_step) + 1)
    stations_u = np.linspace(-length / 2, length / 2, n_st)
    return stations_u, config.profile_step / 2 + config.section_half_width


def _walls_and_pipes(
    xyz: np.ndarray, det: _Detection, config: AnalysisConfig, *, along: bool
) -> _Fit:
    """Side and end walls, the first floor line and the pipes for the axis of ``det``: straight
    runs when ``along``, else the pipes of a bent trench."""
    det, gm, suv, left, right = _refine_frame(xyz, det)
    stations_u, half_window = _stations(det.length, config)
    # The pipe detector looks for pipes above the floor line: a first floor profile (lowest
    # layer between the walls, checked against the wall foot) replaces the detector's line,
    # which lands on a pipe crown when pipes cover most of a narrow floor.
    det, shape = _refine_floor_line(suv, det, left, right, stations_u, half_window)
    floor_h0 = det.floor_z - float(det.frame.origin[2])
    # Utilities run BEFORE the floor: the pipe neighbourhoods are excluded from the floor
    # points, so a pipe lying on the floor cannot lift the floor level (and depth/volume).
    # Under a lid the scan is no open trench and no pipes are searched: an indoor scan passed
    # for a 2.5 m deep trench, and two pipes were fitted to things on the room's floor.
    covered = _covered_opening(suv, gm, left, right, det.length, floor_h0, det.noise)
    if covered > _MAX_COVERED_OPENING:
        utilities: list[Utility] = []
    elif along:
        utilities = _detect_utilities(xyz, suv, det, left, right, config, shape)
    else:
        utilities = _bend_utilities(xyz, det, config)
    return _Fit(det, gm, suv, left, right, shape, covered, utilities)


def _is_square(det: _Detection) -> bool:
    """A pit about as wide as it is long, whose axis the footprint does not settle."""
    return max(det.length, det.width) < _AMBIGUOUS_AXIS_RATIO * min(det.length, det.width)


def _turned(det: _Detection) -> _Detection:
    """``det`` with its axis turned a quarter turn (x component kept non-negative)."""
    u = np.array([-float(det.frame.u[1]), float(det.frame.u[0])])
    if u[0] < 0.0 or (u[0] == 0.0 and u[1] < 0.0):
        u = -u
    frame = TrenchFrame.from_axis(det.frame.origin, u)
    return replace(det, frame=frame, length=det.width, width=det.length)


def _pipe_points(utilities: list[Utility]) -> int:
    """Points explained by the pipes found."""
    return sum(u.inliers for u in utilities)


def _pipe_length(utilities: list[Utility]) -> float:
    """Length (m) along which the pipes found are seen."""
    return sum(u.visible_length for u in utilities)


def _detect_frame(xyz: np.ndarray) -> _Detection:
    """Run the trench detector and express its result as a horizontal trench frame.

    The detector fits the ground on a ring around the trench (so a large floor can never pass
    for the ground) and refines axis, width and length from the walls. Its ground plane and noise
    estimates are reused for every later stage, so depth, labels and thresholds share one ground.
    Two noise figures are kept apart: the ground sigma (the spread about the ground plane,
    relief included) sets the ground band of the labels, and the scan noise (the spread about
    local planes of that ground) the floor, wall-inset and pipe thresholds and the noise
    warnings, so a ground that rises and falls around the trench is not taken for a noisy scan.
    """
    try:
        trench = detect_trench(DetectionCloud(points=xyz))
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc
    if trench.ground_plane is None or trench.ground_surface is None:  # pragma: no cover
        raise AnalysisError("No ground plane found.")
    cl = np.asarray(trench.centre_line, dtype=np.float64)
    chord = cl[-1] - cl[0]
    if np.linalg.norm(chord[:2]) < 1e-6:
        raise AnalysisError("Trench centre-line has zero horizontal length.")
    ax = chord[:2] / np.linalg.norm(chord[:2])
    origin_xy = 0.5 * (cl[0, :2] + cl[-1, :2])
    ground_z_centre = float(trench.ground_z)
    frame = TrenchFrame.from_axis(np.array([*origin_xy, ground_z_centre]), ax)
    a, b, _c = trench.ground_plane
    ground = Plane(normal=np.array([-a, -b, 1.0]), d=-_c)
    return _Detection(
        frame=frame,
        length=float(trench.length),
        width=float(trench.width),
        floor_z=float(trench.floor_z),
        ground_z_centre=ground_z_centre,
        ground=ground,
        surface=trench.ground_surface,
        ground_sigma=float(np.clip(trench.ground_sigma, 1e-3, 0.05)),
        floor_slope=float(trench.floor_slope),
        noise=float(np.clip(min(trench.scan_sigma, trench.ground_sigma), 1e-3, 0.05)),
    )


def _refine_frame(
    xyz: np.ndarray, det: _Detection
) -> tuple[_Detection, GroundModel, np.ndarray, WallLine, WallLine]:
    """Fit the walls in the detector frame, then re-centre the frame on them.

    The detector's footprint comes from a density grid refined by the walls; when the walls
    are sparse (low density, very narrow trenches) its length and centre keep the grid's
    resolution. The side walls (fitted independently, the frame first turned onto them) give
    the lateral centre at the trench bottom, and the end walls the length and the
    longitudinal centre. Re-centring only translates the frame, so the wall lines are carried
    over exactly (no refit). Returns ``(detection, ground model,
    frame coords, left, right)``.
    """
    frame = det.frame
    gm = GroundModel.from_surface(det.surface, frame, det.ground_sigma)
    suv = frame.to_frame(xyz)
    floor_h0 = det.floor_z - float(frame.origin[2])
    left, right = fit_walls(suv, gm, floor_h0, det.floor_slope, det.width, det.length)
    drifts = [w.c for w in (left, right) if w.n > 0]
    if drifts and abs(float(np.mean(drifts))) > _MAX_AXIS_DRIFT:
        # The walls run at an angle to the detector's axis: turn the frame onto their bisector
        # (about its origin) and fit them again, square to the new axis.
        theta = math.atan(float(np.mean(drifts)))
        ux, uy = float(frame.u[0]), float(frame.u[1])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        frame = TrenchFrame.from_axis(
            frame.origin, np.array([ux * cos_t - uy * sin_t, ux * sin_t + uy * cos_t])
        )
        det = replace(det, frame=frame)
        gm = GroundModel.from_surface(det.surface, frame, det.ground_sigma)
        suv = frame.to_frame(xyz)
        left, right = fit_walls(suv, gm, floor_h0, det.floor_slope, det.width, det.length)
    if left.n == 0 or right.n == 0:
        return det, gm, suv, left, right
    ends = fit_end_walls(suv, gm, floor_h0, det.floor_slope, left, right, det.length)
    length, c_u = det.length, 0.0
    if ends is not None:
        length, c_u = ends[1] - ends[0], 0.5 * (ends[0] + ends[1])
    # The centre line runs along the middle of the trench bottom, where pipes lie and depth is
    # measured; with unequal batters the middle at mid depth is off to one side, and on a
    # ground falling across the trench its depth differs (1.5 cm for a 14 deg batter on one
    # side of a 2 m deep trench with a 12 % cross-fall).
    c_v = 0.5 * float(left.at(floor_h0) + right.at(floor_h0))
    xy = frame.origin[:2] + c_u * frame.u[:2] + c_v * frame.v[:2]
    gz = float(det.surface.z_at(xy[0], xy[1]))
    dz = gz - float(frame.origin[2])
    frame = TrenchFrame.from_axis(np.array([xy[0], xy[1], gz]), frame.u[:2])
    det = replace(
        det,
        frame=frame,
        length=float(length),
        width=float(left.a - right.a),
        ground_z_centre=gz,
        floor_z=det.floor_z + det.floor_slope * c_u,
    )
    gm = GroundModel.from_surface(det.surface, frame, det.ground_sigma)
    suv = suv - np.array([c_u, c_v, dz])
    # v = a + b h in the old frame -> v' = (a + b dz - c_v) + b h' in the translated one
    left = replace(left, a=left.a + left.b * dz - c_v)
    right = replace(right, a=right.a + right.b * dz - c_v)
    return det, gm, suv, left, right


@dataclass(frozen=True)
class _FloorShape:
    """Shape of a first floor profile about its line, for the pipe search."""

    #: Station positions along ``u``.
    stations_u: np.ndarray
    #: Departure (m) of the floor from the line at each station (zeros where it is not used).
    relief: np.ndarray
    #: Fall of the floor across the trench (``dh/dv``), 0 when it is not measured or does
    #: not matter (under a noise sigma across the trench).
    cross: float = 0.0
    #: Middle of the floor between the walls (``v``), where the line is measured.
    v_mid: float = 0.0
    #: A step of the floor along the trench, on top of the line and its relief.
    step: FloorStep | None = None

    def step_offset(self, u: np.ndarray) -> np.ndarray:
        """Departure of the floor from its line at ``u`` due to the step (zeros without)."""
        return np.zeros(len(u)) if self.step is None else self.step.offset(u)


def _without_step(floor: FloorModel, shape: _FloorShape) -> FloorModel:
    """The floor profile with the step taken out, for lines and relief fitted through it."""
    if shape.step is None:
        return floor
    return replace(floor, h=floor.h - shape.step.offset(floor.u), step=None)


def _refine_floor_line(
    suv: np.ndarray,
    det: _Detection,
    left: WallLine,
    right: WallLine,
    stations_u: np.ndarray,
    half_window: float,
) -> tuple[_Detection, _FloorShape]:
    """The detection with its floor line re-fitted through a first floor profile, and the
    profile's shape about that line: its departure at each station and its fall across the
    trench.

    The profile is measured without any pipe excluded (none are known yet); its station
    levels are the lowest layer between the walls, checked against the wall foot, so a pipe
    the detector's line sat on does not hold it. A robust line through the stations that saw
    the floor (or the wall foot) replaces the detector's line when it spans enough of the
    trench; otherwise the detection is returned unchanged. The departures let the pipe
    search follow a floor that undulates along the trench, the fall a floor that slopes
    across it (see :func:`_detect_utilities`).
    """
    o_z = float(det.frame.origin[2])
    h0, slope = det.floor_z - o_z, det.floor_slope
    step = find_floor_step(
        suv, left, right, h0, slope, det.length, stations_u, half_window, det.noise
    )
    if step is not None:
        h0, slope = step.h0, step.slope
    flat = _FloorShape(stations_u, np.zeros(len(stations_u)), step=step)
    floor = fit_floor(
        suv,
        [],
        left,
        right,
        h0,
        slope,
        det.length,
        stations_u,
        half_window,
        det.noise,
        _ground_relief(det),
        step,
    )
    floor = _without_step(floor, flat)
    line = _profile_line(floor, stations_u, det.length)
    if line is None:
        if step is None:
            return det, flat
        return replace(det, floor_z=h0 + o_z, floor_slope=slope), flat
    a, b = line
    if step is not None:
        step = replace(step, h0=a, slope=b)
    shape = _FloorShape(stations_u, _floor_relief(floor, stations_u, a, b, det.noise), step=step)
    cross = _floor_cross(floor, float(left.a - right.a), det.noise)
    if cross != 0.0 and floor.v_mid is not None:
        shape = replace(shape, cross=cross, v_mid=float(np.median(floor.v_mid)))
    return replace(det, floor_z=float(a) + o_z, floor_slope=float(b)), shape


def _profile_line(
    floor: FloorModel, stations_u: np.ndarray, length: float
) -> tuple[float, float] | None:
    """Robust line ``(a, b)`` through the stations of a floor profile that saw the floor or the
    wall foot, or ``None`` when they span under half the trench or the line is implausible
    (steeper than 30 %)."""
    ok = floor.measured | floor.covered
    if floor.fallback or int(ok.sum()) < 3 or np.ptp(stations_u[ok]) < 0.5 * length:
        return None
    a, b, _ = robust_line(stations_u[ok], floor.h[ok])
    if not (math.isfinite(a) and abs(b) < 0.3):
        return None
    return float(a), float(b)


def _relief_beside_pipes(
    floor: FloorModel,
    stations_u: np.ndarray,
    length: float,
    line: tuple[float, float],
    noise: float,
    prior: np.ndarray,
) -> np.ndarray:
    """Relief (see :func:`_floor_relief`) of a floor profile measured with the pipes left out,
    about that profile's own line (``line`` when it has none; ``prior`` where it tells none).

    A profile lower everywhere once the pipes are left out of it (ducts covering a narrow
    floor held the first one up) is offset from the first line, not undulating about it, and
    following that offset at the few stations seen from wall to wall lost the ducts.
    """
    a, b = _profile_line(floor, stations_u, length) or line
    return _floor_relief(floor, stations_u, a, b, noise, prior)


def _floor_cross(floor: FloorModel, width: float, noise: float) -> float:
    """The floor's fall across the trench (``dh/dv``) for the pipe search: the median over
    the stations whose level was measured about it, when they are at least a third of the
    measured stations and the fall across the trench exceeds a noise sigma (else 0)."""
    if floor.cross is None:
        return 0.0
    falls = floor.cross[floor.cross != 0.0]
    if falls.size < max(3, int(floor.measured.sum()) // 3):
        return 0.0
    cross = float(np.median(falls))
    return cross if abs(cross) * width > noise else 0.0


def _ground_relief(det: _Detection) -> float:
    """Spread (m) of the ground about its plane beyond the scan noise: its relief, and scan
    noise correlated over decimetres (local planes take that in, the plane does not)."""
    return math.sqrt(max(det.ground_sigma**2 - det.noise**2, 0.0))


def _floor_relief(
    floor: FloorModel,
    stations_u: np.ndarray,
    a: float,
    b: float,
    noise: float,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """Departure (m) of the floor from the line ``a + b u`` at each station where it is told
    (``prior`` elsewhere, zeros without one).

    Only the stations where the floor was seen from wall to wall follow the floor's own
    relief: elsewhere a station's level may sit on whatever covers the floor (a pipe the
    profile does not know yet) or come from the wall foot, and a pipe search that followed it
    would lose the pipe holding it up. Between two such stations at most two steps apart the
    departure is interpolated; across a longer gap or beyond them it is unknown and keeps the
    ``prior`` (the relief an earlier profile told there).

    A station level is the centre of hundreds of floor points, so a departure is relief when
    it exceeds :data:`_RELIEF_SE` standard errors of that level, not when it exceeds the scan
    noise of one point (a 2 cm wave at 11 mm noise is relief, and a pipe resting on its crests
    came out 2 cm too large). A departure under :data:`_RELIEF_MIN` scan-noise sigmas is not
    followed either: it moves no fit, and a floor line that jitters by it only perturbs the
    pipe search (a 5 mm dip at one station of a 15 mm noise scan turned a DN90 into 67 mm).
    """
    out = np.zeros(len(stations_u)) if prior is None else np.array(prior, dtype=np.float64)
    seen = floor.wall_to_wall
    if seen is None or int(seen.sum()) < 3 or len(stations_u) < 2:
        return out
    idx = np.flatnonzero(seen)
    dev = floor.h[idx] - (a + b * stations_u[idx])
    # without a standard error the level is only known to the scan noise: two sigmas, as before
    se = floor.level_se[idx] if floor.level_se is not None else np.full(idx.size, np.nan)
    tell = np.where(np.isfinite(se), np.maximum(_RELIEF_SE * se, _RELIEF_MIN * noise), 2.0 * noise)
    dev = np.where(np.abs(dev) > tell, dev, 0.0)
    if int(np.count_nonzero(dev)) < _RELIEF_STATIONS:
        return out  # a departure at a station or two is a blip (an end of the trench), not relief
    out[idx] = dev
    for k in range(len(idx) - 1):
        i, j = int(idx[k]), int(idx[k + 1])
        if 1 < j - i <= 2:
            out[i + 1 : j] = np.interp(stations_u[i + 1 : j], stations_u[[i, j]], dev[k : k + 2])
    return out


# ---------------------------------------------------------------------------
# 3. Utility detection
# ---------------------------------------------------------------------------


def _wall_bow(u: np.ndarray, v: np.ndarray, length: float, width: float) -> float:
    """Lateral shift shared by both walls at two or more interior stations."""
    fractions = np.linspace(0.0, 1.0, 7)
    walls = np.full((len(fractions), 2), np.nan)
    for i, fraction in enumerate(fractions):
        station = (fraction - 0.5) * 0.8 * length
        offsets = v[np.abs(u - station) < length / 16]
        if len(offsets) >= 20:
            left, right = np.quantile(offsets, (0.2, 0.8))
            if right - left > 0.5 * width:
                walls[i] = (left, right)

    # Compare each side to its own chord so a straight taper does not look like a bend.
    chord = walls[0] + fractions[1:-1, None] * (walls[-1] - walls[0])
    shift = walls[1:-1] - chord
    common = np.where(shift[:, 0] * shift[:, 1] > 0, np.min(np.abs(shift), axis=1), 0.0)
    return float(np.sort(common)[-2])


def _footprint_conflict(
    suv: np.ndarray, depth_below: np.ndarray, length: float, width: float, depth: float
) -> str | None:
    """Detect strong evidence against a single straight trench footprint."""
    deep = (depth_below > max(0.15, 0.35 * depth)) & (np.abs(suv[:, 0]) < 0.56 * length)
    u, v = suv[deep, :2].T
    if len(v) < 90:
        return None
    outside = np.abs(v) > width / 2 + max(0.10, 0.10 * width)
    if float(outside.mean()) > 0.35:
        return "A large portion of the below-ground points falls outside the fitted trench."

    # A diagonal across an elbow can enclose most points. Its middle still departs
    # in the same lateral direction from both end slabs.
    end_a = v[(u > -0.44 * length) & (u < -0.26 * length)]
    middle = v[np.abs(u) < 0.09 * length]
    end_b = v[(u > 0.26 * length) & (u < 0.44 * length)]
    if min(len(end_a), len(middle), len(end_b)) < 30:
        return None
    mid_v = float(np.median(middle))
    shift_a = mid_v - float(np.median(end_a))
    shift_b = mid_v - float(np.median(end_b))
    if shift_a * shift_b > 0 and min(abs(shift_a), abs(shift_b)) > max(0.15, 0.30 * width):
        return "The below-ground footprint bends away from the fitted straight axis."
    return None


def _covered_opening(
    suv: np.ndarray,
    ground: GroundModel,
    left: WallLine,
    right: WallLine,
    length: float,
    floor_h0: float,
    noise: float,
) -> float:
    """Share of the trench opening seen covered at ground level (a ceiling, lid or plate).

    An open trench is seen through its opening, which holds no surface at the ground's level.
    Counted over the inner 80 % of the opening (between the walls at the floor and at the
    ground, whichever is narrower), in plan cells of :data:`_COVER_CELL`, as the share of the
    cells holding points that hold some within ``max(0.05, 3 noise)`` of the ground. On the 7
    OpenTrench3D scans it was at most 16 %, on 315 independent synthetic scenes 0; on an
    indoor phone scan taken for a 2.5 m deep trench (the ceiling for its ground) it was 100 %.
    """
    lo = max(float(right.at(floor_h0)), float(right.at(0.0)))
    hi = min(float(left.at(floor_h0)), float(left.at(0.0)))
    half = 0.4 * (hi - lo)
    u, v, h = suv.T
    inner = (np.abs(u) < 0.4 * length) & (np.abs(v - 0.5 * (lo + hi)) < half)
    if half <= 0.0 or not inner.any():
        return 0.0
    near = np.abs(h[inner] - ground.at(u[inner], v[inner])) < max(0.05, 3.0 * noise)
    cells = np.floor(suv[inner, :2] / _COVER_CELL).astype(np.int64)
    return len(np.unique(cells[near], axis=0)) / len(np.unique(cells, axis=0))


def _encloses_material(pipe: DetectedPipe, xyz: np.ndarray, noise: float) -> bool:
    """Whether observed points fill a fitted cylinder along its visible run.

    Seen from outside, a pipe is a hollow shell. On OpenTrench3D scans, large cylinders fitted
    to earth banks enclosed 5-34 % of their shell count in points; every pipe of the synthetic
    benchmark fit under 0.1 %. A pipe whose inner core is narrower than
    :data:`_MIN_ENCLOSED_CORE` is not tested: a DN110-160 that bends with a wavy floor, or
    crosses the trench at 17-30 deg into the walls, left 3-31 % of its count inside its
    straight model. Only points within :data:`_ENCLOSED_DEPTH` of the radius count, unless the
    cylinder is seen by its crown alone (:data:`_MAX_CROWN_SHARE`): on 197 OpenTrench3D
    development-area captures, counting the whole core dropped 18 fits on annotated utilities
    (a district-heating pipe whose surface lay 6 cm inside its straight fit along half the run
    held 8.6 % there) against 5 on other surfaces, four of which still hold 4-33 % in the
    middle. One of the 18 was a 0.179 m cylinder on the crown of a utility about 0.8 m wide,
    with 89 % of its surface count within 30 deg of its top; the 18 other fits tested in
    eleven of those captures held 25-51 % there.
    """
    radius = float(pipe.radius)
    inner = radius - max(0.3 * radius, 3.0 * noise)
    if inner < _MIN_ENCLOSED_CORE:
        return False
    band = max(0.01, 2.5 * noise)
    start, end = np.asarray(pipe.start, dtype=np.float64), np.asarray(pipe.end, dtype=np.float64)
    length = float(np.linalg.norm(end - start))
    if length <= 0.0:
        return False
    direction = (end - start) / length
    reach = radius + band
    lo, hi = np.minimum(start, end) - reach, np.maximum(start, end) + reach
    idx = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    rel = xyz[idx] - start
    along = rel @ direction
    radial = np.sqrt(np.maximum(np.einsum("ij,ij->i", rel, rel) - along * along, 0.0))
    run = (along >= 0.0) & (along <= length)
    on_shell = run & (np.abs(radial - radius) < band)
    shell = int(np.count_nonzero(on_shell))
    limit = _MAX_ENCLOSED * max(shell, 1)
    if np.count_nonzero(run & (radial < _ENCLOSED_DEPTH * radius)) > limit:
        return True
    if np.count_nonzero(run & (radial < inner)) <= limit:
        return False
    up = np.array([0.0, 0.0, 1.0]) - direction[2] * direction
    top = rel[on_shell] @ (up / np.linalg.norm(up)) > radial[on_shell] * math.cos(math.radians(30))
    return int(np.count_nonzero(top)) > _MAX_CROWN_SHARE * shell


def _utilities_from_pipes(
    pipes: list[DetectedPipe], frame: TrenchFrame, length: float, ground: GroundSurface
) -> list[Utility]:
    """Utilities from fitted cylinders; cover is measured to the ground above each pipe."""
    utilities = []
    for i, pipe in enumerate(pipes, start=1):
        mid = np.asarray(pipe.axis_point, dtype=np.float64)
        direction = np.asarray(pipe.direction, dtype=np.float64)
        radius = float(pipe.radius)
        cover = float(ground.z_at(mid[0], mid[1])) - (float(mid[2]) + radius)
        station = float(frame.to_frame(mid.reshape(1, 3))[0, 0] + length / 2)
        angle = math.degrees(math.acos(min(abs(float(direction @ frame.u)), 1.0)))
        visible_length = float(np.linalg.norm(np.asarray(pipe.end) - np.asarray(pipe.start)))
        rmse, n_inliers = float(pipe.rms_error), int(pipe.n_inliers)
        confidence = float(
            np.clip(
                0.4 * min(n_inliers / 500.0, 1.0)
                + 0.3 * max(0.0, 1.0 - rmse / 0.01)
                + 0.3 * min(visible_length / length, 1.0),
                0.0,
                1.0,
            )
        )
        utilities.append(
            Utility(
                id=f"U{i}",
                kind="pipe",
                axis_point=mid,
                direction=direction,
                radius=radius,
                cover=cover,
                station=station,
                crossing_angle_deg=angle,
                visible_length=visible_length,
                inliers=n_inliers,
                rmse=rmse,
                confidence=confidence,
            )
        )
    return utilities


def _detect_utilities(
    xyz: np.ndarray,
    suv: np.ndarray,
    det: _Detection,
    left: WallLine,
    right: WallLine,
    config: AnalysisConfig,
    shape: _FloorShape,
) -> list[Utility]:
    frame, length = det.frame, det.length
    floor_z, ground_z_centre = det.floor_z, det.ground_z_centre
    # Inset from the fitted walls (at each point's height) so wall points don't contaminate the
    # floor-layer estimation in the pipe detector. Include the whole floor layer (its lower tail
    # too, a few noise sigmas below the floor) so the detector measures its level and noise
    # without truncation. The side inset follows the wall's spread about its plane, but no more
    # than _MAX_WALL_INSET or four ground noise sigmas: on a rough wall that spread is mostly
    # relief, not noise, and a wider inset cut off the flanks of a large pipe in a slot trench
    # (a DN200 in a 0.33 m slot with 2 cm wall relief came out 146 mm, its cap alone fitted);
    # at high scan noise a 5 cm inset let the noisy wall layer into the candidates (two DN160
    # at 19 mm noise were lost).
    h = suv[:, 2]
    below_floor = max(0.05, 5.0 * det.noise)
    inset_cap = max(_MAX_WALL_INSET, 4.0 * det.noise)
    inset_l = float(np.clip(4.0 * left.sigma, 0.025, inset_cap))
    inset_r = float(np.clip(4.0 * right.sigma, 0.025, inset_cap))
    in_trench = (
        (np.abs(suv[:, 0]) <= length / 2 - max(0.05, 3.0 * max(left.sigma, right.sigma)))
        & (suv[:, 1] < left.at(h) - inset_l)
        & (suv[:, 1] > right.at(h) + inset_r)
        & (
            xyz[:, 2]
            > floor_z
            + shape.step_offset(suv[:, 0])
            + shape.cross * (suv[:, 1] - shape.v_mid)
            - below_floor
        )
        & (xyz[:, 2] < ground_z_centre - 0.02)
    )
    if in_trench.sum() < config.utility_min_points:
        return []

    n_cl = max(2, round(length / 0.1) + 1)
    u_cl = np.linspace(-length / 2, length / 2, n_cl)
    cl_xyz = frame.from_frame(np.column_stack([u_cl, np.zeros(n_cl), np.zeros(n_cl)]))
    # the centre line follows the measured floor, so the pipe search does not take the crests
    # of a floor undulating along the trench for things standing on it, and the floor's fall
    # across the trench (measured from the middle between the walls) is given to the search
    # as a gradient, so its high side is not taken for something standing on the floor
    cl_xyz[:, 2] = (
        floor_z
        + det.floor_slope * u_cl
        + np.interp(u_cl, shape.stations_u, shape.relief)
        + shape.step_offset(u_cl)
        - shape.cross * shape.v_mid
    )
    fall = shape.cross * np.asarray(frame.v, dtype=np.float64)[:2]

    detected_trench = DetectedTrench(
        ground_z=ground_z_centre,
        floor_z=floor_z,
        width=float(left.a - right.a),
        length=length,
        centre_line=cl_xyz,
        mask=in_trench,
        depth=ground_z_centre - floor_z,
        floor_cross=(float(fall[0]), float(fall[1])),
    )
    pipes = detect_pipes(
        DetectionCloud(points=xyz),
        detected_trench,
        min_inliers=config.utility_min_points,
        radius_range=(config.utility_min_radius, config.utility_max_radius),
        seed=config.seed,
        # the centre line lies on the measured floor profile (see _refine_floor_line)
        floor_window=max(_PIPE_FLOOR_WINDOW, 5.0 * det.noise),
        noise=det.noise,
    )

    pipes = [pipe for pipe in pipes if not _encloses_material(pipe, xyz, det.noise)]
    # a run near the search's 35 deg limit may be a piece of a pipe crossing more steeply,
    # fitted at that limit (a DN315 at 60 deg came out as a 159 mm run at 35 deg, and the cross
    # search then dropped the pipe itself, which passes through it): like a crossing run, it is
    # dropped when the rest of that pipe crowds the space beside it
    band = max(0.02, 3.0 * det.noise)
    pieces = []
    for pipe in pipes:
        angle = math.degrees(math.acos(min(abs(float(pipe.direction @ frame.u)), 1.0)))
        if angle < _STEEP_ALONG_DEG:
            continue
        others = np.zeros(len(xyz), dtype=bool)
        for other in pipes:
            if other is not pipe:
                others |= _near_axis(other, xyz, other.radius + band)
        if _crowded(pipe, xyz[in_trench & ~others], det.noise):
            pieces.append(pipe)
    pipes = [pipe for pipe in pipes if not any(pipe is piece for piece in pieces)]
    pipes += _crossing_pipes(xyz, suv, in_trench, pipes, det, left, right, config, shape)
    for side in (1.0, -1.0):  # pipes crossing at 35-55 deg, between the two searches above
        pipes += _crossing_pipes(
            xyz, suv, in_trench, pipes, det, left, right, config, shape, side * _DIAGONAL_DEG
        )
    pipes = [pipe for pipe in pipes if not _at_the_rim(pipe, frame, left, right, det.surface)]
    return _utilities_from_pipes(pipes, frame, length, det.surface)


def _at_the_rim(
    pipe: DetectedPipe, frame: TrenchFrame, left: WallLine, right: WallLine, ground: GroundSurface
) -> bool:
    """True for a cylinder fitted to the rim of the trench rather than to a pipe: its crown less
    than :data:`_RIM_COVER` below the ground and its surface less than :data:`_RIM_GAP` from a
    side wall, or behind it. On the 197 OpenTrench3D development captures 8 runs lay there
    (crowns 0.05-0.19 m down, one above the ground, surfaces within 5 cm of the wall), on bulges
    of the wall just below the rim, and no pipe did; the shallowest pipe within 8 cm of a wall
    has its crown 0.32 m down."""
    mid = np.asarray(pipe.axis_point, dtype=np.float64)
    radius = float(pipe.radius)
    if float(ground.z_at(mid[0], mid[1])) - (float(mid[2]) + radius) >= _RIM_COVER:
        return False
    _, v, h = frame.to_frame(mid.reshape(1, 3))[0]
    return min(float(left.at(h)) - v, v - float(right.at(h))) - radius < _RIM_GAP


def _crossing_pipes(
    xyz: np.ndarray,
    suv: np.ndarray,
    in_trench: np.ndarray,
    along: list[DetectedPipe],
    det: _Detection,
    left: WallLine,
    right: WallLine,
    config: AnalysisConfig,
    shape: _FloorShape,
    axis_deg: float = 90.0,
) -> list[DetectedPipe]:
    """Pipes crossing the trench in plan, such as an existing utility that spans the
    excavation: at 55-90 deg with the search axis across the trench (``axis_deg`` 90), at
    35-55 deg with it at 45 deg either side of the trench axis.

    The straight-pipe search fits pipes within 35 deg of its axis, so it runs again with its
    axis at ``axis_deg`` to the trench axis, on the points the pipes found so far (``along``)
    leave unexplained. Its centre line runs from wall to wall through the middle of the trench
    at the floor level most stations have; across it the floor is given as its linear
    gradient. The heights are not shifted by the
    floor's relief along the trench: a pipe lying across the floor reads as relief there, and
    shifting a crossing pipe's points by it would also bend its cross-section. Beyond a step
    of the floor, the search would take the other level for something standing on the floor,
    so that level's layer is left out, and so is the step's face up to the upper level's layer:
    its face and edge joined the arc of a pipe crossing there (a DN110 lying 13 cm from a 0.2 m
    step came out 148 mm). Rejecting every run beside a step instead lost most pipes crossing
    there (17 of 80 found on synthetic scenes, 53 with the face left out).

    A crossing run is one trench width long, so it must show its crown and flanks at several
    stations (strict support) and be seen from wall to wall. A run that would pass through
    another pipe, encloses material between the walls, or has points crowding the space beside
    it (:func:`_crowded`) is dropped.
    """
    frame = det.frame
    band = max(0.02, 3.0 * det.noise)
    candidates = in_trench.copy()
    for pipe in along:
        candidates &= ~_near_axis(pipe, xyz, pipe.radius + band)
    level = 0.0
    if shape.step is not None:
        u = suv[:, 0]
        step = shape.step_offset(u)
        level = float(np.median(shape.step_offset(shape.stations_u)))
        floor_here = (
            det.floor_z
            + det.floor_slope * u
            + np.interp(u, shape.stations_u, shape.relief)
            + step
            + shape.cross * (suv[:, 1] - shape.v_mid)
        )
        candidates &= ~(
            (np.abs(step - level) > max(0.02, 3.0 * det.noise))
            & (xyz[:, 2] < floor_here + max(0.03, 4.0 * det.noise))
        )
        lo_u = min(shape.step.u0, shape.step.u1) - band
        hi_u = max(shape.step.u0, shape.step.u1) + band
        upper = float(np.max(shape.step.offset(np.array([lo_u, hi_u]))))
        candidates &= ~(
            (u > lo_u)
            & (u < hi_u)
            & (xyz[:, 2] < floor_here - step + upper + max(0.03, 4.0 * det.noise))
        )
    if candidates.sum() < config.utility_min_points:
        return []

    width = float(left.a - right.a)
    cos_t, sin_t = math.cos(math.radians(axis_deg)), abs(math.sin(math.radians(axis_deg)))
    n_cl = max(2, round(width / sin_t / 0.1) + 1)
    v_cl = np.linspace(float(right.a), float(left.a), n_cl)
    s_cl = v_cl * cos_t / sin_t * math.copysign(1.0, axis_deg)
    centre_line = frame.from_frame(np.column_stack([s_cl, v_cl, np.zeros(n_cl)]))
    centre_line[:, 2] = (
        det.floor_z + level + det.floor_slope * s_cl + shape.cross * (v_cl - shape.v_mid)
    )
    # the floor's gradient across the centre line (along it, the centre line follows it)
    u_xy, v_xy = (np.asarray(e, dtype=np.float64)[:2] for e in (frame.u, frame.v))
    grad = det.floor_slope * u_xy + shape.cross * v_xy
    line_xy = centre_line[-1, :2] - centre_line[0, :2]
    line_xy /= np.linalg.norm(line_xy)
    fall = grad - (grad @ line_xy) * line_xy
    trench = DetectedTrench(
        ground_z=det.ground_z_centre,
        floor_z=det.floor_z,
        width=det.length * sin_t + width * abs(cos_t),
        length=width / sin_t,
        centre_line=centre_line,
        mask=candidates,
        depth=det.ground_z_centre - det.floor_z,
        floor_cross=(float(fall[0]), float(fall[1])),
    )
    lo, hi = (_CROSSING_MIN_DEG, 90.0) if axis_deg == 90.0 else _DIAGONAL_ANGLES
    found = detect_pipes(
        DetectionCloud(points=xyz),
        trench,
        min_inliers=config.utility_min_points,
        radius_range=(config.utility_min_radius, config.utility_max_radius),
        seed=config.seed,
        floor_window=max(_PIPE_FLOOR_WINDOW, 5.0 * det.noise),
        noise=det.noise,
        strict_support=True,
    )
    kept: list[DetectedPipe] = []
    for crossing in found:
        angle = math.degrees(math.acos(min(abs(float(crossing.direction @ frame.u)), 1.0)))
        if not lo <= angle <= hi:
            continue
        # a pipe that crosses the trench enters both walls: a run seen over part of the width
        # is a piece of something else (a large pipe at 35-55 deg came out as such pieces)
        h = float(frame.to_frame(np.asarray(crossing.axis_point).reshape(1, 3))[0, 2])
        span = float(left.at(h) - right.at(h)) / math.sin(math.radians(angle))
        run = float(np.linalg.norm(np.asarray(crossing.end) - np.asarray(crossing.start)))
        if run < _CROSSING_MIN_SPAN * span:
            continue
        # material inside it is tested between the walls, which the pipe enters at both ends
        if _encloses_material(crossing, xyz[in_trench], det.noise):
            continue
        others = np.zeros(len(xyz), dtype=bool)
        for other in found:
            if other is not crossing:
                others |= _near_axis(other, xyz, other.radius + band)
        if _crowded(crossing, xyz[candidates & ~others], det.noise):
            continue
        if any(_interpenetrate(crossing, other, det.noise) for other in along + kept):
            continue
        kept.append(crossing)
    return kept


def _crowded(pipe: DetectedPipe, xyz: np.ndarray, noise: float) -> bool:
    """Whether points crowd the space just above a fitted run, beside its surface.

    Beside a pipe there is air. Beside a piece of a larger object fitted at the wrong angle
    lies the rest of that object: on 46 synthetic crossing pipes at 55-90 deg the points within
    :data:`_HALO_M` above the axis (off the surface) were at most 1.4 % of the surface count,
    beside a wrong 222 mm piece of a DN315 at 45 deg 169 %. On the along-axis runs steeper than
    :data:`_STEEP_ALONG_DEG` in the synthetic sweeps, at most 0.3 % beside a pipe and 67-190 %
    beside pieces of DN200 and DN315 crossing at 60 deg.
    """
    band = max(0.01, 2.5 * noise)
    radius = float(pipe.radius)
    start, end = np.asarray(pipe.start, dtype=np.float64), np.asarray(pipe.end, dtype=np.float64)
    length = float(np.linalg.norm(end - start))
    if length <= 0.0:
        return False
    direction = (end - start) / length
    reach = radius + _HALO_M
    lo, hi = np.minimum(start, end) - reach, np.maximum(start, end) + reach
    rel = xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)] - start
    along = rel @ direction
    radial = np.sqrt(np.maximum(np.einsum("ij,ij->i", rel, rel) - along * along, 0.0))
    run = (along >= 0.0) & (along <= length)
    above = rel[:, 2] - along * direction[2] > 0.0
    shell = int(np.count_nonzero(run & (np.abs(radial - radius) < band)))
    halo = int(np.count_nonzero(run & above & (radial > radius + band) & (radial < reach)))
    return halo > _CROSSING_MAX_HALO * max(shell, 1)


def _near_axis(pipe: DetectedPipe, xyz: np.ndarray, reach: float) -> np.ndarray:
    """(N,) bool: points within ``reach`` of the axis of ``pipe`` along its run."""
    start, end = np.asarray(pipe.start, dtype=np.float64), np.asarray(pipe.end, dtype=np.float64)
    run = end - start
    length = float(np.linalg.norm(run))
    near = np.zeros(len(xyz), dtype=bool)
    if length <= 0.0:
        return near
    direction = run / length
    lo, hi = np.minimum(start, end) - reach, np.maximum(start, end) + reach
    idx = np.flatnonzero(np.all((xyz >= lo) & (xyz <= hi), axis=1))
    rel = xyz[idx] - start
    along = rel @ direction
    radial2 = np.einsum("ij,ij->i", rel, rel) - along * along
    near[idx] = (along >= -reach) & (along <= length + reach) & (radial2 < reach * reach)
    return near


def _interpenetrate(a: DetectedPipe, b: DetectedPipe, noise: float) -> bool:
    """Whether two fitted runs pass through each other by more than the scan noise."""
    a0, b0 = np.asarray(a.start, dtype=np.float64), np.asarray(b.start, dtype=np.float64)
    gap = _segment_distance(a0, np.asarray(a.end) - a0, b0, np.asarray(b.end) - b0)
    return gap < float(a.radius + b.radius) - max(0.01, 2.0 * noise)


def _bend_utilities(xyz: np.ndarray, det: _Detection, config: AnalysisConfig) -> list[Utility]:
    """Supported local pipe runs when the footprint is not one straight trench (an elbow).

    The runs are fitted against their own rim plane, which must agree with the detector's rim.
    The trench geometry keeps the detector's ground: it is flagged approximate in that case.
    """
    from trenchtwin.core._bend import recover_bend_pipes

    depth = det.ground_z_centre - det.floor_z
    recovery = recover_bend_pipes(xyz, config, depth)
    if recovery is None:
        return []
    upper_ground, candidates = recovery
    origin = det.frame.origin
    rim_error = abs(float(upper_ground.z_at(origin[0], origin[1])) - det.ground_z_centre)
    if not candidates or rim_error > max(0.20, 0.20 * depth):
        return []
    return _utilities_from_pipes(candidates, det.frame, det.length, upper_ground)


def _pipes_in_frame(
    utilities: list[Utility], frame: TrenchFrame
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Utility axes as ``(point, unit direction, radius)`` in trench-frame coordinates."""
    basis = frame.basis
    return [
        (frame.to_frame(u.axis_point.reshape(1, 3))[0], basis @ u.direction, u.radius)
        for u in utilities
    ]


# ---------------------------------------------------------------------------
# 4. Geometry
# ---------------------------------------------------------------------------


def _measure_geometry(
    xyz: np.ndarray,
    suv: np.ndarray,
    labels: np.ndarray,
    det: _Detection,
    gm: GroundModel,
    left: WallLine,
    right: WallLine,
    floor: FloorModel,
    config: AnalysisConfig,
) -> TrenchGeometry:
    frame, length, ground = det.frame, det.length, det.ground
    o_z = float(frame.origin[2])
    st_u = floor.u
    stations = st_u + length / 2
    n_st = len(st_u)
    step = config.profile_step
    hw_sec = config.section_half_width

    # --- ground and floor along the axis -----------------------------------------------------
    ground_h = gm.at(st_u, 0.0) + np.zeros(n_st)
    floor_h = floor.h
    depth_arr = np.clip(ground_h - floor_h, 0.0, None)
    floor_coverage = float(floor.measured.mean())

    measured = floor.measured
    if int(measured.sum()) >= 3:
        coef = np.polyfit(stations[measured], floor_h[measured], 1)
        floor_slope_pct = float(coef[0]) * 100.0
        res = floor_h[measured] - np.polyval(coef, stations[measured])
        floor_roughness = float(np.sqrt(np.mean(res**2)))
    else:
        floor_slope_pct = det.floor_slope * 100.0
        floor_roughness = 0.0

    # --- widths: global wall lines, and local wall positions per station --------------------
    wall_pts = labels == Label.WALL
    off_l = local_wall_offsets(suv, left, st_u, step / 2 + hw_sec, wall_pts)
    off_r = local_wall_offsets(suv, right, st_u, step / 2 + hw_sec, wall_pts)
    off_l = np.where(np.isfinite(off_l), off_l, left.a)
    off_r = np.where(np.isfinite(off_r), off_r, right.a)
    rim_l = gm.rim_height(st_u, off_l, left.b)
    rim_r = gm.rim_height(st_u, off_r, right.b)
    wb_arr = (off_l + left.b * floor_h) - (off_r + right.b * floor_h)
    wt_arr = (off_l + left.b * rim_l) - (off_r + right.b * rim_r)

    h_floor_c = float(floor.at(0.0))
    rim_l_c = float(gm.rim_height(np.array(0.0), np.array(left.a), left.b))
    rim_r_c = float(gm.rim_height(np.array(0.0), np.array(right.a), right.b))
    width_bottom = float(left.at(h_floor_c) - right.at(h_floor_c))
    width_top = float(left.at(rim_l_c) - right.at(rim_r_c))

    # --- depth: centre-line mean; range from the wall heights at the rim -----------------------
    depth_mean = float(np.mean(depth_arr))
    wall_h = np.concatenate([rim_l - floor_h, rim_r - floor_h])
    depth_min = float(max(np.min(wall_h), 0.0))
    depth_max = float(max(np.max(wall_h), 0.0))
    # Cross-section: the quadrilateral of the two wall feet and the two rim points (exact for
    # planar walls under a ground that falls across the trench, where centre depth times mean
    # width is not), integrated along the axis.
    area = np.clip(
        _quad_area(
            (off_r + right.b * floor_h, floor_h),
            (off_l + left.b * floor_h, floor_h),
            (off_l + left.b * rim_l, rim_l),
            (off_r + right.b * rim_r, rim_r),
        ),
        0.0,
        None,
    )
    volume = float(np.sum(0.5 * (area[1:] + area[:-1]) * np.diff(stations)))
    if floor.step is not None:
        # The stations sample a step between two of them as a slope: its drop is integrated
        # over the trench exactly instead (vertical walls: depth times the bottom width).
        fine = np.linspace(float(st_u[0]), float(st_u[-1]), 4001)
        drop = float(np.trapezoid(floor.step.offset(fine), fine))
        at_st = floor.step.offset(st_u)
        depth_mean -= drop / (float(st_u[-1]) - float(st_u[0])) - float(np.mean(at_st))
        volume -= float(np.mean(wb_arr)) * (drop - float(np.trapezoid(at_st, st_u)))

    # --- cross-sections ----------------------------------------------------------------------
    sec_interval = config.section_interval
    n_sec = max(1, round(length / sec_interval))
    sec_stations = np.linspace(0.0, length, n_sec + 1)[:-1] + sec_interval / 2
    sec_u = sec_stations - length / 2
    s_off_l = local_wall_offsets(suv, left, sec_u, hw_sec, wall_pts)
    s_off_r = local_wall_offsets(suv, right, sec_u, hw_sec, wall_pts)
    s_off_l = np.where(np.isfinite(s_off_l), s_off_l, np.interp(sec_u, st_u, off_l))
    s_off_r = np.where(np.isfinite(s_off_r), s_off_r, np.interp(sec_u, st_u, off_r))
    s_floor = floor.at(sec_u)
    s_ground = gm.at(sec_u, 0.0) + np.zeros(len(sec_u))
    s_rim_l = gm.rim_height(sec_u, s_off_l, left.b)
    s_rim_r = gm.rim_height(sec_u, s_off_r, right.b)
    shown = (labels != Label.NOISE) & (labels != Label.UNCLASSIFIED)
    # Only the points inside some slab are sorted (a few percent of the cloud).
    spacing = length / n_sec
    nearest = np.clip(np.rint((suv[:, 0] - sec_u[0]) / spacing), 0, n_sec - 1).astype(np.intp)
    in_slab = np.flatnonzero(shown & (np.abs(suv[:, 0] - sec_u[nearest]) <= hw_sec))
    order = in_slab[np.argsort(suv[in_slab, 0], kind="stable")]
    u_sorted = suv[order, 0]
    lo = np.searchsorted(u_sorted, sec_u - hw_sec, side="left")
    hi = np.searchsorted(u_sorted, sec_u + hw_sec, side="right")
    sections: list[CrossSection] = []
    for i, s in enumerate(sec_stations):
        idx = order[lo[i] : hi[i]]
        if idx.size < 4:
            continue
        tw = float((s_off_l[i] + left.b * s_rim_l[i]) - (s_off_r[i] + right.b * s_rim_r[i]))
        bw = float((s_off_l[i] + left.b * s_floor[i]) - (s_off_r[i] + right.b * s_floor[i]))
        sections.append(
            CrossSection(
                station=float(s),
                points=np.column_stack([suv[idx, 1], xyz[idx, 2]]),
                ground_z=float(s_ground[i]) + o_z,
                floor_z=float(s_floor[i]) + o_z,
                top_width=max(tw, 0.0),
                bottom_width=max(bw, 0.0),
                depth=float(max(s_ground[i] - s_floor[i], 0.0)),
            )
        )

    # --- polylines -------------------------------------------------------------------------------
    cl_pts = frame.from_frame(np.column_stack([st_u, np.zeros(n_st), floor_h]))
    outline = _make_outline(frame, length, rim_l_c, rim_r_c, left, right, det.surface)

    profile = LongProfile(
        stations=stations,
        ground_z=ground_h + o_z,
        floor_z=floor_h + o_z,
        depth=depth_arr,
        width_top=np.clip(wt_arr, 0.0, None),
        width_bottom=np.clip(wb_arr, 0.0, None),
        floor_observed=floor.measured.copy(),
    )

    return TrenchGeometry(
        length=round(length, 4),
        width_top=round(max(width_top, 0.0), 4),
        width_bottom=round(max(width_bottom, 0.0), 4),
        depth_mean=round(depth_mean, 4),
        depth_min=round(depth_min, 4),
        depth_max=round(depth_max, 4),
        volume=round(volume, 4),
        floor_slope_pct=round(floor_slope_pct, 4),
        floor_roughness=round(floor_roughness, 4),
        wall_angle_left_deg=round(left.angle_deg, 2),
        wall_angle_right_deg=round(right.angle_deg, 2),
        floor_coverage=round(floor_coverage, 4),
        ground_plane=ground,
        centerline=cl_pts,
        outline=outline,
        profile=profile,
        sections=sections,
    )


def _quad_area(*corners: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Signed area (shoelace) of the quadrilaterals with these ``(v, h)`` corners in order."""
    total = np.zeros_like(np.asarray(corners[0][0], dtype=np.float64))
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1], strict=True):
        total = total + (x0 * y1 - x1 * y0)
    return np.asarray(0.5 * total)


def _make_outline(
    frame: TrenchFrame,
    length: float,
    rim_l: float,
    rim_r: float,
    left: WallLine,
    right: WallLine,
    ground: GroundSurface,
) -> np.ndarray:
    """Closed rim polygon: each side wall where it meets the ground, at both trench ends."""
    hl = length / 2
    v_l, v_r = float(left.at(rim_l)), float(right.at(rim_r))
    corners = np.array(
        [[-hl, v_r, 0.0], [hl, v_r, 0.0], [hl, v_l, 0.0], [-hl, v_l, 0.0], [-hl, v_r, 0.0]]
    )
    pts = frame.from_frame(corners)
    pts[:, 2] = ground.z_at(pts[:, 0], pts[:, 1])
    return pts


# ---------------------------------------------------------------------------
# 7. QA
# ---------------------------------------------------------------------------


def _segment_distance(p: np.ndarray, d1: np.ndarray, q: np.ndarray, d2: np.ndarray) -> float:
    """Shortest distance between the segments ``p + s d1`` and ``q + t d2``, ``s, t`` in [0, 1]."""
    r = p - q
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s, t = 0.0, float(np.clip(f / e, 0.0, 1.0))
    else:
        c = float(d1 @ r)
        if e <= 1e-12:
            s, t = float(np.clip(-c / a, 0.0, 1.0)), 0.0
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > 1e-12 * a * e else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                s, t = float(np.clip(-c / a, 0.0, 1.0)), 0.0
            elif t > 1.0:
                s, t = float(np.clip((b - c) / a, 0.0, 1.0)), 1.0
    return float(np.linalg.norm(p + s * d1 - q - t * d2))


def _clearance(a: Utility, b: Utility) -> float:
    """Gap (m) between the surfaces of two pipes where their visible runs come closest."""
    da, db = a.visible_length * a.direction, b.visible_length * b.direction
    gap = _segment_distance(a.axis_point - 0.5 * da, da, b.axis_point - 0.5 * db, db)
    return gap - a.radius - b.radius


def _one_pipe(a: Utility, b: Utility) -> bool:
    """Whether ``a`` and ``b`` are consecutive runs of one pipe, as a pipe that bends along a
    long trench is reported (straight runs end to end): where they meet, halfway between their
    nearest ends, their axes lie within the smaller radius of each other, and the radii agree
    within a quarter of the larger one. Two pipes cannot share an axis, so a gap between such
    runs is no clearance."""
    ends = [
        [u.axis_point + s * 0.5 * u.visible_length * u.direction for s in (-1.0, 1.0)]
        for u in (a, b)
    ]
    ea, eb = min(
        ((p, q) for p in ends[0] for q in ends[1]), key=lambda e: float(np.linalg.norm(e[0] - e[1]))
    )
    at = 0.5 * (ea + eb)
    on_a, on_b = (
        u.axis_point + float((at - u.axis_point) @ u.direction) * u.direction for u in (a, b)
    )
    return bool(
        np.linalg.norm(on_a - on_b) < min(a.radius, b.radius)
        and abs(a.radius - b.radius) < 0.25 * max(a.radius, b.radius)
    )


def _run_qa(
    geom: TrenchGeometry,
    utilities: list[Utility],
    cs: CloudSummary,
    cfg: QAConfig,
    utilities_skipped: str | None = None,
) -> list[QACheck]:
    """QA checks; ``utilities_skipped`` is why the pipe search did not run, if it did not."""
    checks: list[QACheck] = []

    def _st(fail_cond: bool, warn_cond: bool = False) -> Status:
        if fail_cond:
            return Status.FAIL
        if warn_cond:
            return Status.WARN
        return Status.PASS

    def add(
        cid: str, title: str, value: float | None, limit_str: str, unit: str, st: Status, msg: str
    ) -> None:
        checks.append(QACheck(cid, title, st, value, limit_str, unit, msg))

    n = cs.n_points
    add(
        "points.count",
        "Point count",
        float(n),
        f"≥ {cfg.min_points}",
        "pts",
        _st(n < cfg.min_points),
        "OK" if n >= cfg.min_points else f"Only {n} pts.",
    )

    d = cs.density_pts_m2
    add(
        "points.density",
        "Scan density",
        d,
        f"≥ {cfg.min_density_pts_m2:.0f} pts/m²",
        "pts/m²",
        _st(False, d < cfg.min_density_pts_m2),
        "OK" if d >= cfg.min_density_pts_m2 else f"Low density {d:.0f} pts/m².",
    )

    fc = geom.floor_coverage
    add(
        "floor.coverage",
        "Floor coverage",
        fc,
        f"≥ {cfg.min_floor_coverage:.0%}",
        "fraction",
        _st(False, fc < cfg.min_floor_coverage),
        "OK" if fc >= cfg.min_floor_coverage else f"Floor {fc:.0%} covered.",
    )

    dm = geom.depth_mean
    add(
        "depth.range",
        "Depth within limits",
        dm,
        f"{cfg.min_depth:.2f}–{cfg.max_depth:.2f} m",
        "m",
        _st(dm < cfg.min_depth or dm > cfg.max_depth),
        "OK" if cfg.min_depth <= dm <= cfg.max_depth else f"Depth {dm:.2f} m out of range.",
    )

    if cfg.design_depth is not None:
        diff = abs(dm - cfg.design_depth)
        add(
            "depth.design",
            "Design depth",
            dm,
            f"{cfg.design_depth:.2f} ± {cfg.depth_tolerance:.3f} m",
            "m",
            _st(diff > cfg.depth_tolerance),
            "OK"
            if diff <= cfg.depth_tolerance
            else f"Depth {dm:.2f} m vs design {cfg.design_depth:.2f} m.",
        )

    wb = geom.width_bottom
    add(
        "width.bottom",
        "Bottom width",
        wb,
        f"≥ {cfg.min_width:.2f} m",
        "m",
        _st(wb < cfg.min_width),
        "OK" if wb >= cfg.min_width else f"Bottom width {wb:.2f} m < min.",
    )

    if cfg.design_width is not None:
        diff = abs(wb - cfg.design_width)
        add(
            "width.design",
            "Design width",
            wb,
            f"{cfg.design_width:.2f} ± {cfg.width_tolerance:.3f} m",
            "m",
            _st(diff > cfg.width_tolerance),
            "OK"
            if diff <= cfg.width_tolerance
            else f"Bottom width {wb:.2f} m vs design {cfg.design_width:.2f} m.",
        )

    fs = abs(geom.floor_slope_pct)
    add(
        "floor.slope",
        "Floor slope",
        fs,
        f"≤ {cfg.max_floor_slope_pct:.1f} %",
        "%",
        _st(False, fs > cfg.max_floor_slope_pct),
        "OK" if fs <= cfg.max_floor_slope_pct else f"Slope {fs:.1f} % > limit.",
    )

    if cfg.design_slope_pct is not None:
        # The stations run along the detector's axis, whose direction (which end is station 0)
        # is arbitrary: the same trench turned by a few degrees can number its stations the
        # other way. So the fall is checked by magnitude, and the message names the lower end
        # for a check of the direction against the drawings.
        fall, design = abs(geom.floor_slope_pct), abs(cfg.design_slope_pct)
        ok = abs(fall - design) <= cfg.slope_tolerance_pct
        lowest = f"lowest at station {0.0 if geom.floor_slope_pct > 0 else geom.length:.2f} m"
        add(
            "floor.slope_design",
            "Design floor fall",
            fall,
            f"{design:.2f} ± {cfg.slope_tolerance_pct:.2f} %",
            "%",
            _st(not ok),
            f"OK ({lowest})."
            if ok
            else f"Floor falls {fall:.2f} % vs design {design:.2f} % ({lowest}).",
        )

    fr = geom.floor_roughness
    add(
        "floor.roughness",
        "Floor roughness",
        fr,
        f"≤ {cfg.max_floor_roughness:.3f} m",
        "m",
        _st(False, fr > cfg.max_floor_roughness),
        "OK" if fr <= cfg.max_floor_roughness else f"Roughness {fr:.3f} m > limit.",
    )

    dep_max = geom.depth_max
    steep = min(geom.wall_angle_left_deg, geom.wall_angle_right_deg) > cfg.safe_wall_angle_deg
    if dep_max > cfg.shoring_depth and steep:
        add(
            "safety.shoring",
            "Shoring required",
            dep_max,
            f"≤ {cfg.shoring_depth:.2f} m with vertical walls",
            "m",
            Status.WARN,
            f"Depth {dep_max:.2f} m with near-vertical walls: shoring required.",
        )
    else:
        add(
            "safety.shoring",
            "Shoring required",
            dep_max,
            f"≤ {cfg.shoring_depth:.2f} m with vertical walls",
            "m",
            Status.PASS,
            "OK",
        )

    if utilities_skipped:
        add(
            "utilities.detected",
            "Utility detection",
            None,
            "informational",
            "",
            Status.WARN,
            f"Pipe fitting was skipped because the scan {utilities_skipped}.",
        )
    elif not utilities:
        add(
            "utilities.detected",
            "Utilities detected",
            0.0,
            "informational",
            "count",
            Status.WARN,
            "No utilities detected — confirm the trench is empty or increase scan density.",
        )
    else:
        add(
            "utilities.detected",
            "Utilities detected",
            float(len(utilities)),
            "informational",
            "count",
            Status.PASS,
            f"{len(utilities)} utility/utilities detected.",
        )

    for u in utilities:
        add(
            f"utility.{u.id}.cover",
            f"{u.id} cover",
            u.cover,
            f"≥ {cfg.min_utility_cover:.2f} m",
            "m",
            _st(u.cover < cfg.min_utility_cover),
            "OK" if u.cover >= cfg.min_utility_cover else f"{u.id} cover {u.cover:.2f} m < min.",
        )

    pipe = list(range(len(utilities)))  # runs of one pipe share the index of one of them
    for i, u1 in enumerate(utilities):
        for j, u2 in enumerate(utilities[i + 1 :], start=i + 1):
            if _one_pipe(u1, u2):
                pipe = [pipe[i] if k == pipe[j] else k for k in pipe]
    for i, u1 in enumerate(utilities):
        for j, u2 in enumerate(utilities[i + 1 :], start=i + 1):
            if pipe[i] == pipe[j]:
                continue
            gap = _clearance(u1, u2)
            add(
                f"utility.{u1.id}-{u2.id}.clearance",
                f"{u1.id}–{u2.id} clearance",
                gap,
                f"≥ {cfg.min_utility_clearance:.2f} m",
                "m",
                _st(False, gap < cfg.min_utility_clearance),
                "OK" if gap >= cfg.min_utility_clearance else f"Clearance {gap:.2f} m < min.",
            )

    return checks


# ---------------------------------------------------------------------------
# 8. Cloud summary
# ---------------------------------------------------------------------------


def _cloud_summary(cloud: PointCloud, n_used: int) -> CloudSummary:
    # min(x) + o == min(x + o) exactly (rounding is monotonic); no world copy of the cloud
    bounds_min = _col_min(cloud.xyz) + cloud.offset
    bounds_max = _col_max(cloud.xyz) + cloud.offset
    plan_area = max(float((bounds_max[0] - bounds_min[0]) * (bounds_max[1] - bounds_min[1])), 1e-6)
    density = float(len(cloud)) / plan_area
    rng2 = np.random.default_rng(0)
    sample_idx = rng2.choice(len(cloud), min(2000, len(cloud)), replace=False)
    sample = cloud.xyz[sample_idx]
    tree = cKDTree(sample, compact_nodes=False, balanced_tree=False)
    dists, _ = tree.query(sample, k=2, workers=-1)
    spacing = float(np.median(dists[:, 1]))
    return CloudSummary(
        n_points=len(cloud),
        n_used=n_used,
        bounds_min=bounds_min,
        bounds_max=bounds_max,
        offset=cloud.offset.copy(),
        crs=cloud.crs,
        density_pts_m2=density,
        spacing_m=spacing,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _learned_utility(
    cloud: PointCloud,
    weights: str,
    labels: np.ndarray,
    without_pipes: Callable[[], np.ndarray],
    warnings: list[str],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Utility labels from the trained segmentation network instead of the fitted pipes, and
    the network's utility probability of each point.

    In place. Points of a fitted pipe the network does not mark take the label they would have
    without that pipe: on the OpenTrench3D development captures the fitted pipes' points added
    more false utility points than they recovered (``docs/OPENTRENCH3D.md``).
    """
    if cloud.rgb is None:
        warnings.append(
            "The learned utility segmentation needs a coloured scan and this one has no RGB: "
            "the utility points are those of the fitted pipes."
        )
        return None
    try:
        from trenchtwin.core import _segnet
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise AnalysisError(
            "The learned utility segmentation needs PyTorch: pip install 'trenchtwin[learned]'."
        ) from exc
    prob = _segnet.utility_probability(np.asarray(cloud.xyz, dtype=np.float64), cloud.rgb, weights)
    mask = prob >= _segnet.THRESHOLD
    dropped = (labels == Label.UTILITY) & ~mask
    if dropped.any():
        labels[dropped] = without_pipes()[dropped]
    labels[mask] = Label.UTILITY
    return mask, prob


def _segmented_utilities(
    points: np.ndarray,
    utilities: list[Utility],
    det: _Detection,
    left: WallLine,
    right: WallLine,
    config: AnalysisConfig,
    xyz: np.ndarray,
    marked: np.ndarray,
    prob: np.ndarray,
) -> list[Utility]:
    """``utilities`` and those fitted to the network's utility points (2 cm voxels) that they do
    not explain, without the ones a better supported fit replaces or whose surface points
    (``xyz``) are mostly not ``marked`` (:data:`_MIN_MARKED_SHARE`), without the stretches the
    network's ``prob`` does not back (see :func:`_trimmed`) and carried on where it backs more
    (see :func:`_carried_on`), numbered anew. A fit at the
    trench rim (see :func:`_at_the_rim`) is kept only on :data:`_RIM_SEGMENTED_VOXELS` voxels:
    in the held-out development captures where the rim check dropped fits on more, 70-93% of
    the annotated points on their surfaces were utility, on fewer 0-30%."""
    from trenchtwin.core._segpipes import segmented_pipes

    found = [
        DetectedPipe(
            axis_point=u.axis_point,
            direction=u.direction,
            radius=u.radius,
            start=u.axis_point - u.direction * u.visible_length / 2,
            end=u.axis_point + u.direction * u.visible_length / 2,
            n_inliers=u.inliers,
            rms_error=u.rmse,
        )
        for u in utilities
    ]
    pipes, replaced = segmented_pipes(
        points,
        found,
        det.noise,
        config.utility_min_points,
        (config.utility_min_radius, config.utility_max_radius),
        lambda p: (
            p.n_inliers >= _RIM_SEGMENTED_VOXELS
            or not _at_the_rim(p, det.frame, left, right, det.surface)
        ),
    )
    kept = [
        u
        for i, u in enumerate(utilities)
        if i not in replaced and _marked_share(u, xyz, marked) >= _MIN_MARKED_SHARE
    ]
    added = _utilities_from_pipes(pipes, det.frame, det.length, det.surface)
    trimmed = _trimmed(kept + added, xyz, prob, det.frame, det.length, det.surface)
    carried = _carried_on(trimmed, xyz, prob, det.frame, det.length, det.surface)
    return [replace(u, id=f"U{i}") for i, u in enumerate(carried, start=1)]


def _carried_on(
    utilities: list[Utility],
    xyz: np.ndarray,
    prob: np.ndarray,
    frame: TrenchFrame,
    length: float,
    ground: GroundSurface,
) -> list[Utility]:
    """``utilities`` with each run carried on past its ends while the network backs the surface
    ahead that no other pipe explains (see :data:`_CARRY_SHARE`); a pipe that does not move is
    returned as the same object."""
    taken = np.zeros(len(xyz), dtype=np.int32)
    for u in utilities:
        taken[_surface_points(u, xyz, 0.0)[0]] += 1
    out: list[Utility] = []
    for u in utilities:
        on, along, d = _surface_points(u, xyz, _CARRY_M)
        half = u.visible_length / 2
        inside = np.abs(along) <= half
        free = taken[on] == inside.astype(np.int32)
        sure = prob[on] >= _TRIM_SURE
        hi = _carried_to(along, free, sure, half)
        lo = _carried_to(-along, free, sure, half)
        if hi == half and lo == half:
            out.append(u)
            continue
        pipe = DetectedPipe(
            axis_point=u.axis_point + d * (hi - lo) / 2,
            direction=d,
            radius=u.radius,
            start=u.axis_point - d * lo,
            end=u.axis_point + d * hi,
            n_inliers=max(1, round(u.inliers * (hi + lo) / u.visible_length)),
            rms_error=u.rmse,
        )
        out.extend(_utilities_from_pipes([pipe], frame, length, ground))
        taken[on[(along >= -lo) & (along <= hi) & ~inside]] += 1
    return out


def _surface_points(
    u: Utility, xyz: np.ndarray, margin: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices of the points within 3 cm of ``u``'s surface, along its run and ``margin`` (m) past
    each end, their position along the axis from its centre, and the unit axis."""
    d = u.direction / np.linalg.norm(u.direction)
    rel = xyz - u.axis_point
    along = rel @ d
    near = np.flatnonzero(np.abs(along) <= u.visible_length / 2 + margin)
    radial = np.linalg.norm(rel[near] - np.outer(along[near], d), axis=1)
    keep = np.abs(radial - u.radius) <= 0.03
    return near[keep], along[near][keep], d


def _carried_to(s: np.ndarray, free: np.ndarray, sure: np.ndarray, edge: float) -> float:
    """How far along ``s`` a run ending at ``edge`` goes on (see :data:`_CARRY_SHARE`)."""
    for _ in range(round(_CARRY_M / _TRIM_PIECE_M)):
        piece = free & (s > edge) & (s <= edge + _TRIM_PIECE_M)
        if piece.sum() < _CARRY_MIN_POINTS or sure[piece].mean() < _CARRY_SHARE:
            break
        edge += _TRIM_PIECE_M
    return edge


def _trimmed(
    utilities: list[Utility],
    xyz: np.ndarray,
    prob: np.ndarray,
    frame: TrenchFrame,
    length: float,
    ground: GroundSurface,
) -> list[Utility]:
    """``utilities`` without their :data:`_TRIM_PIECE_M` pieces the network does not back (see
    :data:`_TRIM_SHARE`). Points another piece also explains do not count: dropping the piece
    would leave them on a pipe. A pipe cut into runs is reported as one utility per run; a single
    dropped piece does not split it."""
    if not utilities:
        return []
    hits, pieces, first = [], [], [0]
    for u in utilities:
        d = u.direction / np.linalg.norm(u.direction)
        rel = xyz - u.axis_point
        along = rel @ d
        near = np.flatnonzero(np.abs(along) <= u.visible_length / 2)
        radial = np.linalg.norm(rel[near] - np.outer(along[near], d), axis=1)
        on = near[np.abs(radial - u.radius) <= 0.03]
        n = max(1, round(u.visible_length / _TRIM_PIECE_M))
        edges = np.linspace(-u.visible_length / 2, u.visible_length / 2, n + 1)
        piece = np.clip(np.searchsorted(edges, along[on], side="right") - 1, 0, n - 1)
        hits.append(on)
        pieces.append(first[-1] + piece)
        first.append(first[-1] + n)
    surface, points = np.unique(np.concatenate(hits), return_inverse=True)
    piece_of = np.concatenate(pieces)
    sure = prob[surface] >= _TRIM_SURE
    alive = np.ones(first[-1], dtype=bool)
    while True:
        live = alive[piece_of]
        own = live & (np.bincount(points[live], minlength=len(surface))[points] == 1)
        total = np.bincount(piece_of[own], minlength=len(alive))
        backed = np.bincount(piece_of[own], weights=sure[points[own]], minlength=len(alive))
        share = backed / np.maximum(total, 1)
        weak = np.flatnonzero(alive & (total >= _TRIM_MIN_POINTS) & (share < _TRIM_SHARE))
        if not weak.size:
            break
        worst_first = weak[np.argsort(share[weak], kind="stable")]
        alive[worst_first[: max(1, int(_TRIM_ROUND * weak.size))]] = False

    out: list[Utility] = []
    for i, u in enumerate(utilities):
        n = first[i + 1] - first[i]
        left = np.flatnonzero(alive[first[i] : first[i + 1]])
        if not left.size:
            continue
        d = u.direction / np.linalg.norm(u.direction)
        for run in np.split(left, np.flatnonzero(np.diff(left) > 2) + 1):
            if run[0] == 0 and run[-1] == n - 1:
                out.append(u)
                continue
            lo = u.visible_length * (run[0] / n - 0.5)
            hi = u.visible_length * ((run[-1] + 1) / n - 0.5)
            piece_pipe = DetectedPipe(
                axis_point=u.axis_point + d * (lo + hi) / 2,
                direction=d,
                radius=u.radius,
                start=u.axis_point + d * lo,
                end=u.axis_point + d * hi,
                n_inliers=max(1, round(u.inliers * (hi - lo) / u.visible_length)),
                rms_error=u.rmse,
            )
            out.extend(_utilities_from_pipes([piece_pipe], frame, length, ground))
    return out


def _marked_share(u: Utility, xyz: np.ndarray, marked: np.ndarray) -> float:
    """Share of the points within 3 cm of ``u``'s surface, along its run, that are ``marked``."""
    d = u.direction / np.linalg.norm(u.direction)
    rel = xyz - u.axis_point
    along = rel @ d
    near = np.abs(along) <= u.visible_length / 2
    radial = np.linalg.norm(rel[near] - np.outer(along[near], d), axis=1)
    on = np.abs(radial - u.radius) <= 0.03
    return float(marked[near][on].mean()) if on.any() else 0.0


def _utility_parts(
    xyz: np.ndarray, prob: np.ndarray, utilities: list[Utility], det: _Detection
) -> list[UtilityPart]:
    """Boxes around the points the network is sure are utility (``prob``) that lie farther than
    3 cm from every utility's surface or beyond its run (see :mod:`trenchtwin.core._parts`),
    numbered along the trench."""
    from trenchtwin.core._parts import _ALSO, part_boxes

    candidates = np.flatnonzero(prob >= _ALSO)
    near = np.zeros(len(candidates), dtype=bool)
    for u in utilities:
        d = u.direction / np.linalg.norm(u.direction)
        rel = xyz[candidates] - u.axis_point
        along = rel @ d
        radial = np.abs(np.linalg.norm(rel - np.outer(along, d), axis=1) - u.radius)
        near |= (np.abs(along) <= u.visible_length / 2 + 0.02) & (radial <= 0.03)
    explained = np.zeros(len(xyz), dtype=bool)
    explained[candidates[near]] = True
    parts = []
    for centre, axes, size, n in part_boxes(xyz, prob, explained):
        top = float(centre[2] + size[2] / 2)
        parts.append(
            UtilityPart(
                id="",
                center=centre,
                direction=axes[0],
                size=size,
                cover=float(det.surface.z_at(centre[0], centre[1])) - top,
                station=float(det.frame.to_frame(centre.reshape(1, 3))[0, 0] + det.length / 2),
                points=n,
            )
        )
    parts.sort(key=lambda part: part.station)
    return [replace(part, id=f"P{i}") for i, part in enumerate(parts, start=1)]


def run_pipeline(cloud: PointCloud, config: AnalysisConfig) -> Analysis:
    from trenchtwin import __version__

    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    warnings_list: list[str] = []

    def _tick(name: str, t_start: float) -> float:
        now = time.perf_counter()
        timings[name] = (now - t_start) * 1000
        return now

    xyz_local = cloud.xyz

    if len(cloud) < config.qa.min_points:
        raise AnalysisError(f"Cloud has only {len(cloud)} points; need ≥ {config.qa.min_points}.")

    t1 = time.perf_counter()

    # Pre-process: voxel representatives, then outlier removal on them. ``inverse`` maps every
    # input point to its voxel representative so labels and noise flags reach the full cloud.
    if config.voxel_size > 0:
        reps, inverse = _voxel_downsample(xyz_local, config.voxel_size)
    else:
        reps = np.arange(len(cloud), dtype=np.intp)
        inverse = reps
    rep_keep = np.ones(len(reps), dtype=bool)
    if config.outlier_k > 0 and len(reps) > config.outlier_k + 1:
        rep_keep = _sor_filter(xyz_local[reps], config.outlier_k, config.outlier_std)
    idx_keep = reps[rep_keep]
    xyz = xyz_local[idx_keep]
    n_used = len(xyz)
    t1 = _tick("preprocess", t1)

    if n_used < 100:
        raise AnalysisError("Too few points after pre-processing.")

    # Trench frame and the shared ground model
    det = _detect_frame(xyz)
    t1 = _tick("frame", t1)

    # Side walls, each fitted on its own; end walls give the length and re-centre the frame
    # Evidence against one straight trench, in the detector's own frame: a below-ground
    # footprint that leaves the fitted trench (an elbow), where straight pipes are not searched.
    depth_below = det.surface.depth(xyz)
    footprint_conflict = _footprint_conflict(
        det.frame.to_frame(xyz),
        depth_below,
        det.length,
        det.width,
        det.ground_z_centre - det.floor_z,
    )

    # In a pit about as wide as it is long the detector's axis is a guess: the pipes are
    # searched along both axes, and the one along which they explain more points is kept.
    fit = _walls_and_pipes(xyz, det, config, along=footprint_conflict is None)
    if footprint_conflict is None and _is_square(fit.det):
        turned = _walls_and_pipes(xyz, _turned(det), config, along=True)
        if _pipe_points(turned.utilities) > _pipe_points(fit.utilities):
            fit = turned
    det, gm, suv, left, right, shape = fit.det, fit.gm, fit.suv, fit.left, fit.right, fit.shape
    covered, utilities = fit.covered, fit.utilities
    frame, length = det.frame, det.length
    for name, wall in (("left", left), ("right", right)):
        if wall.n == 0:
            warnings_list.append(
                f"The {name} wall could not be fitted (too few wall points); its position "
                "comes from the trench footprint and is assumed vertical."
            )
    if left.n > 0 and right.n > 0:
        # both walls bow the same way when the trench curves in plan (opposite bows are a
        # trench wider or narrower in the middle); the sagitta over the trench length
        bow = 0.5 * (left.bend + right.bend) * (length / 2) ** 2
        if abs(bow) > _MAX_BOW:
            warnings_list.append(
                f"The trench curves in plan: its walls bow {100 * abs(bow):.0f} cm off a straight "
                "line over its length. Width, cross-sections and pipe positions are measured "
                "across one straight axis, so they may be off by a few centimetres."
            )
    # A bow shared by both walls: the trench curves in plan.
    height = xyz[:, 2] - det.floor_z
    mid_wall = (depth_below > 0.05) & (height >= 0.3 * depth_below) & (height <= 0.7 * depth_below)
    wall_scan = mid_wall & (np.abs(suv[:, 1]) < 1.5 * det.width)
    wall_bow = _wall_bow(suv[wall_scan, 0], suv[wall_scan, 1], length, det.width)
    stations_u, half_window = _stations(length, config)
    floor_h0 = det.floor_z - float(frame.origin[2])
    pipes_f = _pipes_in_frame(utilities, frame)
    floor = fit_floor(
        suv,
        pipes_f,
        left,
        right,
        floor_h0,
        det.floor_slope,
        length,
        stations_u,
        half_window,
        det.noise,
        _ground_relief(det),
        shape.step,
    )
    # The first profile does not know the pipes, and where they cover the floor of a narrow
    # trench it sees no relief from wall to wall. When the floor measured beside the pipes
    # undulates where the pipe search took it flat, the search runs again on that relief (a
    # pipe resting on the crests of a wavy floor was otherwise fitted down to its mean level).
    # A duct bending with the floor hides it until the duct is fitted right, so the profile
    # measured beside it may tell more relief once more (a DN110 came out 83 and 88 mm after
    # one search): the search runs again while the relief changes, twice at most. A relief
    # measured at a few stations may be none the pipes can follow (OpenTrench3D Heating Area 1,
    # Area_1_Site_3_part_2: departures of -37, -29 and +76 mm at three stations widened the
    # floor layer the search measured from 10 to 27 mm and lost half of two DN400), so the
    # pipes found on it stand only when they run about as far as those of the first search
    # (_RELIEF_LOSS). Their length, not their points: a pipe fitted down to the mean level of
    # a wavy floor is too large and explains more points than the right one.
    line0 = (floor_h0, det.floor_slope)
    first_length = _pipe_length(utilities)
    for _ in range(_RELIEF_REDOS):
        relief = _relief_beside_pipes(
            _without_step(floor, shape), stations_u, length, line0, det.noise, shape.relief
        )
        redo = np.max(np.abs(relief - shape.relief)) > _RELIEF_REDO * det.noise
        if not (footprint_conflict is None and utilities and redo):
            break
        redone = _detect_utilities(
            xyz, suv, det, left, right, config, replace(shape, relief=relief)
        )
        if first_length > _RELIEF_LOSS * _pipe_length(redone):
            break
        shape = replace(shape, relief=relief)
        utilities = redone
        pipes_f = _pipes_in_frame(utilities, frame)
        floor = fit_floor(
            suv,
            pipes_f,
            left,
            right,
            floor_h0,
            det.floor_slope,
            length,
            stations_u,
            half_window,
            det.noise,
            _ground_relief(det),
            shape.step,
        )
    for util in utilities:
        if det.noise > _PIPE_NOISE_RATIO * util.radius:
            warnings_list.append(
                f"{util.id}: the scan noise ({1000 * det.noise:.0f} mm) is over a quarter "
                f"of the pipe radius, so its {util.diameter_mm:.0f} mm diameter and its cover "
                "may be off by up to a few centimetres."
            )
    t1 = _tick("utilities", t1)

    if floor.fallback:
        warnings_list.append(
            "No floor points visible between the walls; depth and volume use the trench "
            "detector's floor estimate."
        )
    elif floor.covered.any():
        warnings_list.append(
            f"The floor between the walls is hidden at {int(floor.covered.sum())} of "
            f"{len(floor.covered)} profile stations (an undetected pipe or debris may lie on it); "
            "depth and volume use the foot of the walls there."
        )
    n_unchecked = 0 if floor.unchecked is None else int(floor.unchecked.sum())
    n_measured = int(floor.measured.sum())
    if n_unchecked > _UNCHECKED_FLOOR_FRACTION * n_measured:
        warnings_list.append(
            f"The floor level could not be checked against the foot of the walls at "
            f"{n_unchecked} of {n_measured} measured profile stations (too few points near the "
            "walls: a sparse scan). Small ducts lying on the floor unidentified would hold it "
            "up unnoticed there, and depth and volume may then be a few centimetres short."
        )
    excess = floor.sigma_above - floor.sigma
    if floor.sigma_above > _FLOOR_SKEW_RATIO * floor.sigma and excess > _FLOOR_SKEW_MIN:
        # A clear floor layer is as thick above the profile as below it; whatever lies on the
        # floor unidentified (small pipes at high noise, debris) thickens it upward only.
        warnings_list.append(
            f"Something not identified as a pipe lies on the floor: the floor layer is "
            f"{1000 * excess:.0f} mm thicker above its level than below. Small pipes or debris "
            "may be undetected there; depth and volume are measured to the floor beside them."
        )
    t1 = _tick("floor", t1)

    # Labels for every input point from the fitted model. A point of a voxel the outlier
    # filter removed is noise only when the model does not explain it either: the filter also
    # trims sparse but valid surface at the scan border.
    # UTILITY: the surface layer of each visible run, as thick as its fit's residuals allow
    spans = [util.visible_length / 2 for util in utilities]
    bands = [max(0.008, 2.5 * util.rmse) for util in utilities]
    labels_full = classify(
        frame.to_frame(xyz_local), gm, left, right, floor, length, pipes_f, spans, bands
    )
    labels_full[~rep_keep[inverse] & (labels_full == Label.UNCLASSIFIED)] = Label.NOISE
    labels_sub = labels_full[idx_keep]
    t1 = _tick("classify", t1)

    geom = _measure_geometry(xyz, suv, labels_sub, det, gm, left, right, floor, config)
    if geom.length < _AMBIGUOUS_AXIS_RATIO * geom.width_top:
        warnings_list.append(
            f"The excavation is about as wide at the top ({geom.width_top:.2f} m) as it is long "
            f"({geom.length:.2f} m), so its axis is ambiguous: length and width, the sections "
            "and the pipe crossing angles may refer to the other direction."
        )
    t1 = _tick("geometry", t1)

    parts: list[UtilityPart] = []
    if config.segmentation_weights is not None:
        # after the geometry, which the network's labels must not change
        def without_pipes() -> np.ndarray:
            out = classify(frame.to_frame(xyz_local), gm, left, right, floor, length, [])
            out[~rep_keep[inverse] & (out == Label.UNCLASSIFIED)] = Label.NOISE
            return out

        learned = _learned_utility(
            cloud, config.segmentation_weights, labels_full, without_pipes, warnings_list
        )
        if learned is not None and learned[0].any():
            marked, prob = learned
            # pipes the search missed, fitted to the marked points' 2 cm voxels
            local = np.asarray(xyz_local, dtype=np.float64)
            pts = local[marked]
            key = np.floor((pts - pts.min(axis=0)) / 0.02).astype(np.int64)
            _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
            inv = inv.ravel()
            vox = np.stack([np.bincount(inv, pts[:, i]) for i in range(3)], axis=1) / cnt[:, None]
            utilities = _segmented_utilities(
                vox, utilities, det, left, right, config, local, marked, prob
            )
            parts = _utility_parts(local, prob, utilities, det)
        t1 = _tick("segmentation", t1)

    cloud_summary = _cloud_summary(cloud, n_used)
    t1 = _tick("cloud_summary", t1)

    skipped = None
    if covered > _MAX_COVERED_OPENING:
        skipped = "did not show an open trench"
    elif footprint_conflict is not None and not utilities:
        skipped = "did not support a single straight trench"
    qa = _run_qa(geom, utilities, cloud_summary, config.qa, skipped)
    if covered > _MAX_COVERED_OPENING:
        qa.append(
            QACheck(
                "geometry.open_top",
                "Open trench",
                Status.FAIL,
                100.0 * covered,
                f"≤ {100 * _MAX_COVERED_OPENING:.0f} % of the opening covered",
                "%",
                "Points cover the trench opening at ground level (a ceiling, lid or plate), so "
                "the scan does not show an open trench. Treat the geometry and dimensions as "
                "unverified.",
            )
        )
    if footprint_conflict is not None:
        qa.append(
            QACheck(
                "geometry.footprint",
                "Trench footprint",
                Status.FAIL,
                None,
                "Single straight trench",
                "",
                footprint_conflict + " Treat the geometry and dimensions as approximate.",
            )
        )
        if utilities:
            qa.append(
                QACheck(
                    "utilities.partial",
                    "Partial pipe search",
                    Status.WARN,
                    float(len(utilities)),
                    "informational",
                    "count",
                    "Only supported local runs were fitted. Unreported runs require review.",
                )
            )
    if wall_bow > _STRAIGHT_AXIS_TOL_M:
        qa.append(
            QACheck(
                "geometry.straight_axis",
                "Straight-axis fit",
                Status.WARN,
                wall_bow,
                f"≤ {_STRAIGHT_AXIS_TOL_M:.2f} m",
                "m",
                "Both walls deviate from a straight alignment. Treat the dimensions and fitted "
                "utilities as approximate.",
            )
        )
    _tick("qa", t1)

    timings["total"] = (time.perf_counter() - t0) * 1000
    return Analysis(
        version=__version__,
        cloud=cloud_summary,
        frame=frame,
        geometry=geom,
        utilities=utilities,
        qa=qa,
        labels=labels_full,
        warnings=warnings_list,
        timings_ms=timings,
        utility_parts=parts,
    )
