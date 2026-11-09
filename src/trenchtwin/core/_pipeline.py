"""Full analysis pipeline: preprocess → frame → segment → geometry → utilities → QA."""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from trenchtwin.config import AnalysisConfig, QAConfig
from trenchtwin.core._floor import find_floor as _find_floor
from trenchtwin.core._legacy.models import Pipe as LegacyPipe
from trenchtwin.core._legacy.models import PointCloud as LegacyCloud
from trenchtwin.core._legacy.models import Trench as LegacyTrench
from trenchtwin.core._legacy.pipes import detect_pipes
from trenchtwin.core._legacy.trench import detect_trench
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
)

if TYPE_CHECKING:
    pass

_LOG = logging.getLogger(__name__)
__all__ = ["AnalysisError", "run_pipeline"]


class AnalysisError(ValueError):
    """Cloud cannot be turned into an analysis (bad input or no trench found)."""


# ---------------------------------------------------------------------------
# 1. Pre-processing
# ---------------------------------------------------------------------------


def _voxel_downsample(xyz: np.ndarray, voxel: float, rng: np.random.Generator) -> np.ndarray:
    """One representative point per voxel (first point in array order wins).

    A bounded lookup table keeps the first index per voxel on dense grids. Sparse
    grids use a stable key sort. Both return representatives in voxel-key order.

    The representative is deliberately *unbiased* in z: picking the highest point
    of each voxel shifts every surface up by the expected maximum of the
    points-per-voxel count (a first-order statistic, ~+0.4 mm for 1 cm noise at
    2 cm voxels), which biases the fitted ground and floor — and therefore depth
    and volume — systematically. Keeping the first point is an arbitrary but
    unbiased draw, so surface levels stay consistent; isolated stray points that
    could be picked this way are removed by the subsequent outlier filter.
    """
    # Build each integer axis separately to avoid full XYZ-sized float temporaries.
    ix, iy, iz = (np.floor((axis - axis.min()) / voxel).astype(np.int64) for axis in xyz.T)
    nx, ny, nz = (int(axis.max()) + 1 for axis in (ix, iy, iz))
    cells = nx * ny * nz
    if cells > 2**62:  # linear key would overflow int64: fall back to lexsort
        order = np.lexsort((xyz[:, 2], iz, iy, ix))
        ijk_s = np.column_stack((ix[order], iy[order], iz[order]))
        diff = np.any(ijk_s[1:] != ijk_s[:-1], axis=1)
        ends = np.concatenate([np.flatnonzero(diff) + 1, [len(order)]])
        return order[ends - 1].astype(np.intp)
    key = (ix * ny + iy) * nz + iz
    n_points = len(xyz)
    # Limit the lookup table to 64 MB and skip it for sparsely occupied grids.
    if cells <= min(16_000_000, 4 * n_points) and n_points <= np.iinfo(np.int32).max:
        first = np.full(cells, n_points, dtype=np.int32)
        np.minimum.at(first, key, np.arange(n_points, dtype=np.int32))
        return first[first < n_points].astype(np.intp)

    order = np.argsort(key, kind="stable")
    key_s = key[order]
    newseg = np.empty(len(order), dtype=bool)
    newseg[0] = True
    np.not_equal(key_s[1:], key_s[:-1], out=newseg[1:])
    starts = np.flatnonzero(newseg)
    return order[starts].astype(np.intp)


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
    return mean_d < mean_d.mean() + std_mult * mean_d.std()


# ---------------------------------------------------------------------------
# 2. Ground plane
# ---------------------------------------------------------------------------

_RANSAC_MAX_TILT_DEG = 40.0
_RANSAC_THR = 0.04


def _ransac_ground(xyz: np.ndarray, rng: np.random.Generator, n_iter: int) -> Plane:
    cut = float(np.percentile(xyz[:, 2], 40))
    cand = xyz[xyz[:, 2] >= cut]
    if len(cand) < 3:
        raise AnalysisError("Too few high points to fit a ground plane.")
    n_eval = min(len(cand), 8000)
    sub = cand[rng.choice(len(cand), n_eval, replace=False)]
    idx = rng.integers(0, n_eval, size=(n_iter, 3))
    p1, p2, p3 = sub[idx[:, 0]], sub[idx[:, 1]], sub[idx[:, 2]]
    normals = np.cross(p2 - p1, p3 - p1)
    norms = np.linalg.norm(normals, axis=1)
    cos_max = math.cos(math.radians(_RANSAC_MAX_TILT_DEG))
    valid = (norms > 1e-12) & (np.abs(normals[:, 2]) >= cos_max * norms)
    if not valid.any():
        raise AnalysisError("No near-horizontal plane found.")
    # Vectorised hypothesis scoring (batched to bound memory): score every valid
    # candidate plane against the evaluation subset at once.
    v_idx = np.flatnonzero(valid)
    n_v = normals[v_idx] / norms[v_idx, None]
    n_v[n_v[:, 2] < 0] *= -1.0
    d_v = -np.einsum("ij,ij->i", n_v, p1[v_idx])
    best_k, best_count = int(v_idx[0]), -1
    for s in range(0, len(v_idx), 64):
        e = slice(s, s + 64)
        counts = (np.abs(sub @ n_v[e].T + d_v[e]) < _RANSAC_THR).sum(axis=0)
        j = int(np.argmax(counts))
        if int(counts[j]) > best_count:
            best_k, best_count = int(v_idx[s + j]), int(counts[j])
    if best_count < 3:
        raise AnalysisError("Could not find a ground plane.")
    n_v = normals[best_k] / norms[best_k]
    if n_v[2] < 0:
        n_v = -n_v
    d_v = -float(n_v @ p1[best_k])
    for _ in range(5):
        dist = cand @ n_v + d_v
        inl_mask = np.abs(dist) < max(
            3.5 * float(np.std(dist[np.abs(dist) < _RANSAC_THR + 0.01])), _RANSAC_THR
        )
        if inl_mask.sum() < 10:
            break
        pinl = cand[inl_mask]
        design = np.column_stack([pinl[:, 0], pinl[:, 1], np.ones(len(pinl))])
        # Normal equations: same least-squares solution as lstsq up to float
        # rounding. Safe here because the inliers span a few metres in x/y, so
        # the 3x3 normal matrix is well-conditioned despite uncentred columns.
        coef = np.linalg.solve(design.T @ design, design.T @ pinl[:, 2])
        a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
        mag = math.sqrt(a * a + b * b + 1.0)
        n_v = np.array([-a / mag, -b / mag, 1.0 / mag])
        d_v = -c / mag
    return Plane(normal=n_v, d=d_v)


# ---------------------------------------------------------------------------
# 3. Trench detection -> TrenchFrame
# ---------------------------------------------------------------------------

_MIN_TRENCH_AREA_M2 = 0.25
_MAX_GRID_CELLS = 4_000_000
_STRAIGHT_AXIS_TOL_M = 0.10


def _robust_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    keep = np.ones(len(x), dtype=bool)
    a, b, sigma = float(np.median(y)), 0.0, 1e-4
    for _ in range(4):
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
        sigma = float(1.4826 * np.median(np.abs(res[keep])))
        new_keep = np.abs(res) < max(3.0 * sigma, 0.004)
        if new_keep.sum() < 10:
            break
        keep = new_keep
    return a, b, max(sigma, 1e-4)


def _ground_z_at(ground: Plane, xy: np.ndarray) -> float:
    """Evaluate ground plane z at a single (x, y) point."""
    n = ground.normal
    d = ground.d
    # n[0]*x + n[1]*y + n[2]*z + d = 0  =>  z = -(n[0]*x + n[1]*y + d) / n[2]
    return float(-(n[0] * xy[0] + n[1] * xy[1] + d) / n[2])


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


def _detect_frame(
    xyz: np.ndarray,
    depth_below: np.ndarray,
    rng: np.random.Generator,
    sigma_g: float,
) -> tuple[TrenchFrame, float, float, float, float, float, float]:
    """Use the legacy detect_trench for accuracy;
    return (frame, length, width, floor_z, ground_z_centre, wall_sigma, wall_bow)."""
    try:
        trench = detect_trench(LegacyCloud(points=xyz), seed=int(rng.integers(0, 2**31)))
    except ValueError as exc:
        raise AnalysisError(str(exc)) from exc

    floor_z = float(trench.floor_z)
    ground_z_centre = float(trench.ground_z)
    length = float(trench.length)
    width = float(trench.width)
    cl = np.asarray(trench.centre_line, dtype=np.float64)
    chord = cl[-1] - cl[0]
    if np.linalg.norm(chord[:2]) < 1e-6:
        raise AnalysisError("Trench centre-line has zero horizontal length.")
    ax = chord[:2] / np.linalg.norm(chord[:2])
    lat = np.array([-ax[1], ax[0]])
    origin_xy = 0.5 * (cl[0, :2] + cl[-1, :2])
    origin_3d = np.array([origin_xy[0], origin_xy[1], ground_z_centre])
    u_3d = np.array([ax[0], ax[1], 0.0])
    v_3d = np.array([lat[0], lat[1], 0.0])
    w_3d = np.array([0.0, 0.0, 1.0])
    frame = TrenchFrame(origin=origin_3d, u=u_3d, v=v_3d, w=w_3d)
    # Estimate wall sigma from mid-height wall points
    u_all = (xyz[:, :2] - origin_xy) @ ax
    v_all = (xyz[:, :2] - origin_xy) @ lat
    height = xyz[:, 2] - floor_z
    mid_wall = (depth_below > 0.05) & (height >= 0.3 * depth_below) & (height <= 0.7 * depth_below)
    wall_fit = mid_wall & (np.abs(u_all) <= length / 2 + 0.1) & (np.abs(v_all) <= width / 2 + 0.1)
    wall_sigma = sigma_g
    if np.count_nonzero(wall_fit) >= 20:
        _, _, ws = _robust_line(u_all[wall_fit], v_all[wall_fit])
        wall_sigma = max(ws, 1e-4)
    wall_scan = mid_wall & (np.abs(v_all) < 1.5 * width)
    bow = _wall_bow(u_all[wall_scan], v_all[wall_scan], length, width)
    return frame, length, width, floor_z, ground_z_centre, wall_sigma, bow


def _segment(
    xyz: np.ndarray,
    suv: np.ndarray,
    frame: TrenchFrame,
    length: float,
    width: float,
    floor_z: float,
    depth_below: np.ndarray,
    sigma_g: float,
    wall_sigma: float,
) -> np.ndarray:
    labels = np.full(len(xyz), Label.UNCLASSIFIED, dtype=np.uint8)
    thr_g = float(np.clip(3.5 * sigma_g, 0.02, 0.12))
    thr_dep = float(np.clip(5.0 * sigma_g, 0.04, 0.18))
    tol = max(0.05, 5.0 * sigma_g)
    margin = max(0.02, 3.0 * wall_sigma)
    wall_band = max(0.12, 3.0 * wall_sigma)

    inside = (np.abs(suv[:, 0]) <= length / 2 + margin) & (np.abs(suv[:, 1]) <= width / 2 + margin)

    on_ground = (np.abs(depth_below) < thr_g) & ~inside
    labels[on_ground] = Label.GROUND

    deep = depth_below > thr_dep
    in_trench = inside & deep

    floor_pts = in_trench & (xyz[:, 2] >= floor_z - tol) & (xyz[:, 2] <= floor_z + tol * 2)
    labels[floor_pts] = Label.FLOOR

    wall_height = deep & (xyz[:, 2] > floor_z + tol) & (xyz[:, 2] < frame.origin[2] + thr_g)
    near_lv = (suv[:, 1] > width / 2 - wall_band) & (suv[:, 1] < width / 2 + wall_band)
    near_rv = (suv[:, 1] < -width / 2 + wall_band) & (suv[:, 1] > -width / 2 - wall_band)
    near_ea = (suv[:, 0] > length / 2 - wall_band) & (suv[:, 0] < length / 2 + wall_band)
    near_eb = (suv[:, 0] < -length / 2 + wall_band) & (suv[:, 0] > -length / 2 - wall_band)
    walls = wall_height & (near_lv | near_rv | near_ea | near_eb)
    labels[walls] = Label.WALL

    return labels


# ---------------------------------------------------------------------------
# 5. Geometry
# ---------------------------------------------------------------------------


def _recover_stepped_floor(
    z: np.ndarray,
    suv: np.ndarray,
    labels: np.ndarray,
    width: float,
    floor_z: float,
    stations: np.ndarray,
    half_window: float,
) -> np.ndarray | None:
    """Recover two observed floor levels and update their point labels in place."""
    length = stations[-1]
    s = suv[:, 0] + length / 2
    v = suv[:, 1]
    end_inset = min(0.05, length / 20)
    candidates = (
        (s > end_inset)
        & (s < length - end_inset)
        & (np.abs(v) < width / 2 - min(0.05, width / 10))
        & (np.abs(z - floor_z) < 0.65)
        & (labels != Label.UTILITY)
    )
    if np.count_nonzero(candidates & (z < floor_z - 0.08)) < 24:
        return None

    s, v, z = s[candidates], v[candidates], z[candidates]
    levels = np.full(len(stations), np.nan)
    for i, station in enumerate(stations):
        slab = np.abs(s - station) < half_window
        if np.count_nonzero(slab) < 24:
            continue
        height = _find_floor(z[slab], 0.004)
        near = slab & (np.abs(z - height) < 0.02)
        # A pipe or wall fragment does not span both sides of a floor slab.
        if (
            np.count_nonzero(near & (v < -width / 5)) >= 5
            and np.count_nonzero(near & (v > width / 5)) >= 5
            and np.ptp(s[near]) >= 0.65 * half_window
        ):
            levels[i] = np.median(z[near])

    connected = np.abs(np.diff(levels)) < 0.04
    supported = np.r_[connected, False] | np.r_[False, connected]
    indices = np.flatnonzero(supported)
    if len(indices) < 4:
        return None
    observed = levels[indices]
    jumps = np.abs(np.diff(observed))
    split = int(np.argmax(jumps)) + 1
    # Require two stable plateaus separated by a local jump, not a ramp or an occlusion.
    if (
        jumps[split - 1] < 0.08
        or indices[split] - indices[split - 1] > 2
        or min(split, len(observed) - split) < 2
        or max(np.ptp(observed[:split]), np.ptp(observed[split:])) > 0.04
    ):
        return None

    levels[~supported] = np.nan
    station_index = np.searchsorted((stations[:-1] + stations[1:]) / 2, s)
    point_floor = levels[station_index]
    recovered = np.abs(z - point_floor) < 0.02
    selected_labels = labels[candidates]
    selected_labels[np.isfinite(point_floor) & (selected_labels == Label.FLOOR)] = (
        Label.UNCLASSIFIED
    )
    selected_labels[recovered] = Label.FLOOR
    labels[candidates] = selected_labels
    return levels


def _measure_geometry(
    xyz: np.ndarray,
    suv: np.ndarray,
    labels: np.ndarray,
    frame: TrenchFrame,
    length: float,
    width: float,
    floor_z: float,
    ground: Plane,
    config: AnalysisConfig,
    wall_sigma: float,
) -> TrenchGeometry:
    step = config.profile_step
    n_st = max(2, round(length / step) + 1)
    stations = np.linspace(0.0, length, n_st)
    # frame origin at trench centre; suv[:,0] in [-length/2, +length/2]
    # Map to profile station: s = suv[:,0] + length/2
    # Exclude a strip along the walls from the floor statistics: the lowest
    # `tol` of the walls falls inside the floor z-window (wall labelling only
    # starts at floor_z + tol), and that wall strip runs up to z = floor + tol,
    # biasing the floor medians — and with them depth and volume — upward.
    band = min(max(0.02, 3.0 * wall_sigma), 0.4 * width)
    floor_mask = (
        (labels == Label.FLOOR)
        & (np.abs(suv[:, 1]) < width / 2 - band)
        & (np.abs(suv[:, 0]) < length / 2 - band)
    )
    floor_xyz = xyz[floor_mask]
    floor_s = suv[floor_mask, 0] + length / 2

    floor_z_arr = np.full(n_st, np.nan)
    ground_z_arr = np.full(n_st, np.nan)
    hw_sec = config.section_half_width

    for i, s in enumerate(stations):
        m = np.abs(floor_s - s) < step / 2 + hw_sec
        if m.sum() >= 3:
            floor_z_arr[i] = float(np.median(floor_xyz[m, 2]))
        axis_pt = frame.from_frame(np.array([[s - length / 2, 0.0, 0.0]]))[0]
        ground_z_arr[i] = _ground_z_at(ground, axis_pt[:2])

    stepped_floor = None
    if np.count_nonzero(np.isfinite(floor_z_arr)) < 0.8 * n_st:
        stepped_floor = _recover_stepped_floor(
            xyz[:, 2], suv, labels, width, floor_z, stations, step / 2 + hw_sec
        )
        if stepped_floor is not None:
            floor_z_arr = stepped_floor

    valid = np.isfinite(floor_z_arr)
    floor_coverage = float(valid.mean()) if valid.any() else 0.0
    if valid.any() and not valid.all():
        idx = np.arange(n_st)
        floor_z_arr = np.where(valid, floor_z_arr, np.interp(idx, idx[valid], floor_z_arr[valid]))

    depth_arr = np.clip(ground_z_arr - floor_z_arr, 0.0, None)

    if valid.sum() >= 3:
        coef = np.polyfit(stations[valid], floor_z_arr[valid], 1)
        floor_slope_pct = float(coef[0]) * 100.0
        res = floor_z_arr[valid] - np.polyval(coef, stations[valid])
        floor_roughness = float(np.sqrt(np.mean(res**2)))
    else:
        coef = np.array([0.0, floor_z])
        floor_slope_pct = 0.0
        floor_roughness = 0.0

    # Cross-sections
    sec_interval = config.section_interval
    n_sec = max(1, round(length / sec_interval))
    sec_stations = np.linspace(0.0, length, n_sec + 1)[:-1] + sec_interval / 2

    sections: list[CrossSection] = []
    top_widths: list[float] = []
    bot_widths: list[float] = []

    for s in sec_stations:
        s_raw = s - length / 2
        m = (
            (np.abs(suv[:, 0] - s_raw) < hw_sec)
            & (labels != Label.NOISE)
            & (labels != Label.UNCLASSIFIED)
        )
        if m.sum() < 4:
            continue
        across = suv[m, 1]
        z_pts = xyz[m, 2]
        axis_pt = frame.from_frame(np.array([[s_raw, 0.0, 0.0]]))[0]
        gz = _ground_z_at(ground, axis_pt[:2])
        fl_m = labels[m] == Label.FLOOR
        if fl_m.sum() >= 2:
            fz = float(np.median(z_pts[fl_m]))
        elif stepped_floor is not None:
            fz = float(np.interp(s, stations, floor_z_arr))
        else:
            fz = floor_z
        depth_s = max(gz - fz, 0.01)
        near_top = z_pts >= gz - 0.3 * depth_s
        tw = float(np.ptp(across[near_top])) if near_top.sum() >= 2 else width
        near_bot = z_pts <= fz + 0.3 * depth_s
        bw_s = float(np.ptp(across[near_bot])) if near_bot.sum() >= 2 else tw
        section_pts = np.column_stack([across, z_pts])
        sections.append(CrossSection(s, section_pts, gz, fz, tw, bw_s, depth_s))
        top_widths.append(tw)
        bot_widths.append(bw_s)

    # Width from robust wall-line fits: the two side walls are fitted over their
    # full height and evaluated at floor and ground level. Falls back to the
    # median of the per-section extreme-point widths when the walls are too
    # sparse to fit.
    fitted = _wall_widths(suv[labels == Label.WALL], width, length, floor_z - frame.origin[2], 0.0)
    if fitted is not None and all(np.isfinite(fitted)):
        width_bottom, width_top = (float(max(w, 0.0)) for w in fitted)
    else:
        width_top = float(np.median(top_widths)) if top_widths else width
        width_bottom = float(np.median(bot_widths)) if bot_widths else width

    # Wall angles
    wall_suv = suv[labels == Label.WALL]
    wall_angle_left = _wall_angle(wall_suv, width / 2)
    wall_angle_right = _wall_angle(wall_suv, -width / 2)

    depth_mean = float(np.nanmean(depth_arr)) if np.isfinite(depth_arr).any() else 0.0
    depth_min = float(np.nanmin(depth_arr)) if np.isfinite(depth_arr).any() else 0.0
    depth_max = float(np.nanmax(depth_arr)) if np.isfinite(depth_arr).any() else 0.0
    volume = depth_mean * length * width_bottom

    # Centerline at floor level
    cl_u = np.linspace(-length / 2, length / 2, n_st)
    cl_pts = frame.from_frame(np.column_stack([cl_u, np.zeros(n_st), np.zeros(n_st)]))
    cl_pts[:, 2] = floor_z_arr

    outline = _make_outline(frame, length, width_top, ground)

    profile = LongProfile(
        stations=stations,
        ground_z=ground_z_arr,
        floor_z=floor_z_arr,
        depth=depth_arr,
        width_top=np.full(n_st, width_top),
        width_bottom=np.full(n_st, width_bottom),
        floor_observed=valid,
    )

    return TrenchGeometry(
        length=round(length, 4),
        width_top=round(width_top, 4),
        width_bottom=round(width_bottom, 4),
        depth_mean=round(depth_mean, 4),
        depth_min=round(depth_min, 4),
        depth_max=round(depth_max, 4),
        volume=round(volume, 4),
        floor_slope_pct=round(floor_slope_pct, 4),
        floor_roughness=round(floor_roughness, 4),
        wall_angle_left_deg=round(wall_angle_left, 2),
        wall_angle_right_deg=round(wall_angle_right, 2),
        floor_coverage=round(floor_coverage, 4),
        ground_plane=ground,
        centerline=cl_pts,
        outline=outline,
        profile=profile,
        sections=sections,
    )


def _wall_widths(
    wall_suv: np.ndarray, width: float, length: float, z_floor: float, z_top: float
) -> tuple[float, float] | None:
    """Robust wall-to-wall width at two heights from fitted wall lines.

    Fits ``v = a + b*z`` to each side wall with trimmed least squares (the same
    estimator the legacy detector uses for its width) and evaluates the two
    lines at ``z_floor`` and ``z_top``. Averaging each wall over its full height
    removes the extreme-point sampling bias of a raw ``ptp`` width, which grows
    with the wall noise and the number of points. Returns ``None`` when either
    wall is too sparse or flat in z to fit, so the caller can fall back.
    """
    # Exclude corner regions where the end walls contaminate the side walls
    # (same corner rule as the legacy wall refinement).
    core = np.abs(wall_suv[:, 0]) < length / 2 - min(0.25, 0.2 * length)
    lines: list[tuple[float, float]] = []
    for v_c in (width / 2, -width / 2):
        sel = core & (np.abs(wall_suv[:, 1] - v_c) < 0.30)
        if int(sel.sum()) < 30 or float(np.ptp(wall_suv[sel, 2])) < 0.05:
            return None
        a, b, _ = _robust_line(wall_suv[sel, 2], wall_suv[sel, 1])
        lines.append((a, b))
    (a_l, b_l), (a_r, b_r) = lines
    w_bottom = (a_l + b_l * z_floor) - (a_r + b_r * z_floor)
    w_top = (a_l + b_l * z_top) - (a_r + b_r * z_top)
    return w_bottom, w_top


def _wall_angle(wall_suv: np.ndarray, v_centre: float) -> float:
    sel = np.abs(wall_suv[:, 1] - v_centre) < 0.30
    if sel.sum() < 10:
        return 90.0
    v_pts = wall_suv[sel, 1]
    z_pts = wall_suv[sel, 2]  # height relative to frame origin
    if float(np.ptp(z_pts)) < 0.01:
        return 90.0
    coef = np.polyfit(z_pts, v_pts, 1)
    dv_dz = float(coef[0])
    if abs(dv_dz) < 1e-9:
        return 90.0
    return float(math.degrees(math.atan(1.0 / abs(dv_dz))))


def _make_outline(frame: TrenchFrame, length: float, width: float, ground: Plane) -> np.ndarray:
    hl, hw = length / 2, width / 2
    corners = np.array(
        [[-hl, -hw, 0.0], [hl, -hw, 0.0], [hl, hw, 0.0], [-hl, hw, 0.0], [-hl, -hw, 0.0]]
    )
    pts = frame.from_frame(corners)
    gz = np.array([_ground_z_at(ground, pts[i, :2]) for i in range(len(pts))])
    pts[:, 2] = gz
    return pts


# ---------------------------------------------------------------------------
# 6. Utility detection
# ---------------------------------------------------------------------------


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


def _detect_utilities(
    xyz: np.ndarray,
    suv: np.ndarray,
    labels: np.ndarray,
    frame: TrenchFrame,
    length: float,
    width: float,
    floor_z: float,
    ground_z_centre: float,
    ground: Plane,
    config: AnalysisConfig,
    rng: np.random.Generator,
) -> tuple[list[Utility], np.ndarray]:
    labels = labels.copy()
    # Inset from walls so wall points don't contaminate the floor-layer estimation
    # in the legacy pipe detector. Include floor points (z > floor_z - 0.05) so
    # _floor_layer finds a tight, unbiased floor offset.
    wall_inset = max(0.04, 0.05)
    in_trench = (
        (np.abs(suv[:, 0]) <= length / 2 - wall_inset)
        & (np.abs(suv[:, 1]) <= width / 2 - wall_inset)
        & (xyz[:, 2] > floor_z - 0.05)
        & (xyz[:, 2] < ground_z_centre - 0.02)
    )
    if in_trench.sum() < config.utility_min_points:
        return [], labels

    legacy_cloud = LegacyCloud(points=xyz)
    n_cl = max(2, round(length / 0.1) + 1)
    u_cl = np.linspace(-length / 2, length / 2, n_cl)
    cl_xyz = frame.from_frame(np.column_stack([u_cl, np.zeros(n_cl), np.zeros(n_cl)]))
    cl_xyz[:, 2] = floor_z

    legacy_trench = LegacyTrench(
        ground_z=ground_z_centre,
        floor_z=floor_z,
        width=width,
        length=length,
        centre_line=cl_xyz,
        mask=in_trench,
        depth=ground_z_centre - floor_z,
    )
    pipes = detect_pipes(
        legacy_cloud,
        legacy_trench,
        min_inliers=config.utility_min_points,
        radius_range=(config.utility_min_radius, config.utility_max_radius),
        seed=config.seed,
    )

    utilities = _utilities_from_pipes(pipes, frame, length, ground)
    for utility in utilities:
        vec = xyz - utility.axis_point
        along = vec @ utility.direction
        radial = np.linalg.norm(vec - np.outer(along, utility.direction), axis=1)
        labels[radial <= utility.radius * 1.5] = Label.UTILITY

    return utilities, labels


def _utilities_from_pipes(
    pipes: list[LegacyPipe], frame: TrenchFrame, length: float, ground: Plane
) -> list[Utility]:
    utilities = []
    for i, pipe in enumerate(pipes, start=1):
        mid, direction = pipe.axis_point, pipe.direction
        radius = float(pipe.radius)
        cover = _ground_z_at(ground, mid[:2]) - (float(mid[2]) + radius)
        station = float(frame.to_frame(mid.reshape(1, 3))[0, 0] + length / 2)
        angle = math.degrees(math.acos(min(abs(float(direction @ frame.u)), 1.0)))
        visible_length = float(np.linalg.norm(pipe.end - pipe.start))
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


def _label_local_pipe_surfaces(
    xyz: np.ndarray, labels: np.ndarray, pipes: list[LegacyPipe]
) -> None:
    """Label a bounded annulus around each recovered visible run."""
    x, y, z = xyz.T
    for pipe in pipes:
        tolerance = min(0.025, 0.25 * pipe.radius, max(0.008, 2.5 * pipe.rms_error))
        reach = pipe.radius + tolerance
        lo = np.minimum(pipe.start, pipe.end) - reach
        hi = np.maximum(pipe.start, pipe.end) + reach
        in_box = (
            (x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (z >= lo[2]) & (z <= hi[2])
        )
        indices = np.flatnonzero(in_box)
        delta = xyz[indices] - pipe.start
        axial = delta @ pipe.direction
        radial_sq = np.einsum("ij,ij->i", delta, delta) - axial**2
        visible = (axial >= 0) & (axial <= np.linalg.norm(pipe.end - pipe.start))
        surface = (radial_sq >= (pipe.radius - tolerance) ** 2) & (radial_sq <= reach**2)
        labels[indices[visible & surface]] = Label.UTILITY


# ---------------------------------------------------------------------------
# 7. QA
# ---------------------------------------------------------------------------


def _run_qa(
    geom: TrenchGeometry,
    utilities: list[Utility],
    cs: CloudSummary,
    cfg: QAConfig,
    utilities_skipped: bool,
) -> list[QACheck]:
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
            "Pipe fitting was skipped because the scan did not support a single straight trench.",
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

    for i, u1 in enumerate(utilities):
        for u2 in utilities[i + 1 :]:
            gap = float(np.linalg.norm(u1.axis_point - u2.axis_point)) - u1.radius - u2.radius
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
    # Translation preserves the extrema. Translate only the six bounds.
    bounds_min = np.array([axis.min() for axis in cloud.xyz.T]) + cloud.offset
    bounds_max = np.array([axis.max() for axis in cloud.xyz.T]) + cloud.offset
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


def run_pipeline(cloud: PointCloud, config: AnalysisConfig) -> Analysis:
    from trenchtwin import __version__

    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    warnings_list: list[str] = []

    def _tick(name: str, t_start: float) -> float:
        timings[name] = (time.perf_counter() - t_start) * 1000
        return time.perf_counter()

    rng = np.random.default_rng(config.seed)
    xyz_local = cloud.xyz

    if len(cloud) < config.qa.min_points:
        raise AnalysisError(f"Cloud has only {len(cloud)} points; need ≥ {config.qa.min_points}.")

    t1 = time.perf_counter()

    # Pre-process
    idx_keep: np.ndarray
    if config.voxel_size > 0:
        idx_keep = _voxel_downsample(xyz_local, config.voxel_size, rng)
    else:
        idx_keep = np.arange(len(cloud), dtype=np.intp)
    if config.outlier_k > 0 and len(idx_keep) > config.outlier_k + 1:
        keep_bool = _sor_filter(xyz_local[idx_keep], config.outlier_k, config.outlier_std)
        idx_keep = idx_keep[keep_bool]
    xyz = xyz_local[idx_keep]
    n_used = len(xyz)
    t1 = _tick("preprocess", t1)

    if n_used < 100:
        raise AnalysisError("Too few points after pre-processing.")

    # Ground
    try:
        ground = _ransac_ground(xyz, rng, config.ransac_iterations)
    except AnalysisError:
        raise
    t1 = _tick("ground", t1)

    depth_below = -ground.signed_distance(xyz)
    sigma_g = float(
        np.clip(
            1.4826 * np.median(np.abs(depth_below)),
            0.002,
            0.05,
        )
    )

    # Frame
    try:
        frame, length, width, floor_z, ground_z_centre, wall_sigma, wall_bow = _detect_frame(
            xyz, depth_below, rng, sigma_g
        )
    except AnalysisError:
        raise
    t1 = _tick("frame", t1)

    # Segment
    suv = frame.to_frame(xyz)
    labels_sub = _segment(xyz, suv, frame, length, width, floor_z, depth_below, sigma_g, wall_sigma)
    t1 = _tick("segment", t1)

    # Utilities run BEFORE geometry: the pipe neighbourhoods they relabel are not
    # floor, and leaving them labelled FLOOR biases the per-station floor medians
    # (and hence depth and volume) upward by the lower pipe arc inside the floor
    # window.
    footprint_conflict = _footprint_conflict(
        suv, depth_below, length, width, ground_z_centre - floor_z
    )
    utilities: list[Utility] = []
    local_pipes: list[LegacyPipe] = []
    if footprint_conflict is None:
        utilities, labels_sub = _detect_utilities(
            xyz,
            suv,
            labels_sub,
            frame,
            length,
            width,
            floor_z,
            ground_z_centre,
            ground,
            config,
            rng,
        )
    else:
        from trenchtwin.core._bend import recover_bend_pipes

        recovery = recover_bend_pipes(xyz, config, ground_z_centre - floor_z)
        if recovery is not None:
            upper_ground, candidates = recovery
            # The alternate plane must also agree with the independent rim estimate.
            rim_error = abs(_ground_z_at(upper_ground, frame.origin[:2]) - ground_z_centre)
            if candidates and rim_error <= max(0.20, 0.20 * (ground_z_centre - floor_z)):
                ground = upper_ground
                depth_below = -ground.signed_distance(xyz)
                labels_sub = _segment(
                    xyz, suv, frame, length, width, floor_z, depth_below, sigma_g, wall_sigma
                )
                local_pipes = candidates
                utilities = _utilities_from_pipes(local_pipes, frame, length, ground)
                _label_local_pipe_surfaces(xyz, labels_sub, local_pipes)
    t1 = _tick("utilities", t1)

    # Geometry
    geom = _measure_geometry(
        xyz, suv, labels_sub, frame, length, width, floor_z, ground, config, wall_sigma
    )
    t1 = _tick("geometry", t1)

    # Map labels back to full cloud
    labels_full = np.full(len(cloud), Label.UNCLASSIFIED, dtype=np.uint8)
    labels_full[idx_keep] = labels_sub
    if config.outlier_k > 0:
        # Points dropped by downsampling or outlier removal are labelled noise.
        is_outlier = np.ones(len(cloud), dtype=bool)
        is_outlier[idx_keep] = False
        labels_full[is_outlier] = Label.NOISE
    if local_pipes:
        _label_local_pipe_surfaces(xyz_local, labels_full, local_pipes)

    cloud_summary = _cloud_summary(cloud, n_used)
    t1 = _tick("cloud_summary", t1)

    qa = _run_qa(
        geom,
        utilities,
        cloud_summary,
        config.qa,
        footprint_conflict is not None and not local_pipes,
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
    if local_pipes:
        qa.append(
            QACheck(
                "utilities.partial",
                "Partial pipe search",
                Status.WARN,
                float(len(local_pipes)),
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
    )
