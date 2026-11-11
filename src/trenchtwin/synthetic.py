"""Synthetic ground-truth trench scenes, scanned the way a hand-held phone would see them.

Scene model (local trench frame: ``u`` along the trench axis, ``v`` lateral, ``z`` up, origin at the
centre of the trench at ground level)::

    ground  : plane z = tan(tilt) * (cos(az) * u + sin(az) * v)     (``az`` = TILT_AZIMUTH_DEG)
    trench  : |u| <= length/2, |v| <= width/2, vertical walls, horizontal floor at z = -depth
    pipes   : horizontal cylinders parallel to the axis, each (radius, lateral offset, axis z)
              spanning the full trench length; ``z`` is relative to the ground height at the trench
              centre (so a pipe resting on the floor has ``z = -depth + radius``)

The ground tilts but the floor stays horizontal at ``-depth`` (as the module contract states), so
the depth varies along the rim while the *centre* depth, the *mean* depth and the excavated
volume are exactly ``depth`` / ``width * length * depth`` (the tilt term integrates to zero over
the centred rectangle).

Only surfaces a phone sees from above are generated: the ground, the inner side of the walls,
the floor (except where a pipe is overhead) and the upper half of every pipe. Points are
sampled uniformly by area at ``density`` points/m^2, perturbed along the surface normal with
Gaussian noise, then a seeded fraction of random outliers is added.

The local frame is then rotated by ``yaw_deg`` about +z and shifted by a seeded random
translation (including z), so the trench never sits at the origin or along +x.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .model import PointCloud

__all__ = [
    "LABEL_FLOOR",
    "LABEL_GROUND",
    "LABEL_OUTLIER",
    "LABEL_PIPE_BASE",
    "LABEL_WALL",
    "TILT_AZIMUTH_DEG",
    "default_scene",
    "generate_trench",
    "generate_trench_labeled",
    "to_trench_frame",
]

#: Per-point label values returned by :func:`generate_trench_labeled`.
LABEL_OUTLIER = -1
LABEL_GROUND = 0
LABEL_WALL = 1
LABEL_FLOOR = 2
LABEL_PIPE_BASE = 10  # pipe ``i`` (index in the ``pipes`` argument) has label LABEL_PIPE_BASE + i

#: Direction of steepest ground ascent in the trench frame, measured from the +u axis. It is
#: neither along nor across the trench so a tilt exercises both components.
TILT_AZIMUTH_DEG = 35.0

_DN110_RADIUS = 0.055
_EPS = 1e-9


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------
def _normalise_pipes(
    pipes: list[dict] | None,
    width: float,
    depth: float,
    ground_min: float,
) -> list[tuple[float, float, float]]:
    """Validate the pipe list and return it as ``[(radius, offset, z), ...]``.

    ``ground_min`` is the lowest ground height over the trench rim; every pipe must fit below it.
    """
    if pipes is None:
        pipes = [{"radius": _DN110_RADIUS, "offset": 0.0, "z": -depth + _DN110_RADIUS}]
    out: list[tuple[float, float, float]] = []
    for i, p in enumerate(pipes):
        try:
            r, off, zc = float(p["radius"]), float(p["offset"]), float(p["z"])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"pipe {i} must be a dict with keys 'radius', 'offset', 'z' (got {p!r})"
            ) from exc
        if not (r > 0.0 and math.isfinite(r) and math.isfinite(off) and math.isfinite(zc)):
            raise ValueError(f"pipe {i}: radius must be > 0 and all values finite")
        if abs(off) + r > width / 2.0 + _EPS:
            raise ValueError(f"pipe {i} (offset {off}, radius {r}) does not fit in width {width}")
        if zc - r < -depth - _EPS:
            raise ValueError(f"pipe {i} (z {zc}, radius {r}) penetrates the floor at -{depth}")
        if zc + r > ground_min + _EPS:
            raise ValueError(f"pipe {i} (z {zc}, radius {r}) sticks out of the ground")
        out.append((r, off, zc))
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            ri, oi, zi = out[i]
            rj, oj, zj = out[j]
            if math.hypot(oi - oj, zi - zj) < ri + rj - _EPS:
                raise ValueError(f"pipes {i} and {j} intersect")
    return out


# --------------------------------------------------------------------------------------
# Sampling helpers (all in the local trench frame)
# --------------------------------------------------------------------------------------
def _sample_trapezoid(
    rng: np.random.Generator, n: int, x0: float, x1: float, h0: float, h1: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample ``n`` points uniformly by area in ``{x0 <= x <= x1, 0 <= h <= h(x)}``.

    ``h(x)`` varies linearly from ``h0`` at ``x0`` to ``h1`` at ``x1`` (both >= 0).
    Returns ``(x, h)``.
    """
    span = x1 - x0
    area = span * (h0 + h1) / 2.0
    s = (h1 - h0) / span
    q = rng.uniform(0.0, 1.0, n)
    # Inverse CDF of the pdf proportional to h(x); stable as s -> 0.
    denom = np.maximum(h0 + np.sqrt(h0 * h0 + 2.0 * s * q * area), 1e-300)
    w = 2.0 * q * area / denom
    h = rng.uniform(0.0, 1.0, n) * (h0 + s * w)
    return x0 + w, h


def _hidden_by_pipes(
    v: np.ndarray,
    z: np.ndarray,
    pipes: list[tuple[float, float, float]],
    skip: int | None = None,
) -> np.ndarray:
    """True where a vertical ray going up from ``(v, z)`` hits a pipe (``skip`` is ignored)."""
    hidden = np.zeros(v.shape, dtype=bool)
    for j, (r, off, zc) in enumerate(pipes):
        if j == skip:
            continue
        dv = v - off
        inside = np.abs(dv) < r
        top = zc + np.sqrt(np.maximum(r * r - dv * dv, 0.0))
        hidden |= inside & (z < top - _EPS)
    return hidden


def _inside_pipe_circle(
    v: np.ndarray, z: np.ndarray, pipes: list[tuple[float, float, float]]
) -> np.ndarray:
    """True where ``(v, z)`` lies inside the cross-section circle of any pipe."""
    inside = np.zeros(v.shape, dtype=bool)
    for r, off, zc in pipes:
        inside |= (v - off) ** 2 + (z - zc) ** 2 < r * r
    return inside


def _surface_profile_area(
    width: float, depth: float, pipes: list[tuple[float, float, float]]
) -> float:
    """Area (m^2) between ground level z=0 and the top-down visible surface, in cross-section."""
    v = np.linspace(-width / 2.0, width / 2.0, 200001)
    top = np.full_like(v, -depth)
    for r, off, zc in pipes:
        dv = v - off
        pipe_top = np.where(np.abs(dv) < r, zc + np.sqrt(np.maximum(r * r - dv * dv, 0.0)), -np.inf)
        top = np.maximum(top, pipe_top)
    y = -top
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(v)))  # trapezoid rule


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def generate_trench_labeled(
    length: float = 12.0,
    width: float = 1.0,
    depth: float = 1.6,
    pipes: list[dict] | None = None,
    ground_extent: float = 3.0,
    density: float = 1500.0,
    noise_std: float = 0.003,
    outlier_fraction: float = 0.002,
    tilt_deg: float = 0.0,
    yaw_deg: float = 0.0,
    seed: int = 0,
) -> tuple[PointCloud, np.ndarray, dict]:
    """Like :func:`generate_trench` but also returns a per-point label array.

    Returns ``(cloud, labels, truth)`` where ``labels`` is an ``(N,)`` int array aligned with
    ``cloud.xyz`` using ``LABEL_OUTLIER``, ``LABEL_GROUND``, ``LABEL_WALL``, ``LABEL_FLOOR``
    and ``LABEL_PIPE_BASE + i`` for pipe ``i``. Points are shuffled, so order carries no
    information.
    """
    if not (length > 0 and width > 0 and depth > 0):
        raise ValueError("length, width and depth must be > 0")
    if ground_extent < 0 or density <= 0 or noise_std < 0:
        raise ValueError("ground_extent and noise_std must be >= 0, density > 0")
    if not 0.0 <= outlier_fraction < 1.0:
        raise ValueError("outlier_fraction must be in [0, 1)")
    if abs(tilt_deg) >= 30.0:
        raise ValueError("|tilt_deg| must be < 30")

    half_l, half_w = length / 2.0, width / 2.0
    az = math.radians(TILT_AZIMUTH_DEG)
    slope = math.tan(math.radians(tilt_deg))
    gu, gv = slope * math.cos(az), slope * math.sin(az)  # ground gradient in the trench frame
    corner_rise = abs(gu) * half_l + abs(gv) * half_w
    if depth - corner_rise <= 0.01:
        raise ValueError("tilt too steep for this depth: ground dips below the trench floor")
    plan_to_surface = math.sqrt(1.0 + slope * slope)  # true plane area / projected area

    pipe_list = _normalise_pipes(pipes, width, depth, -corner_rise)

    rng = np.random.default_rng(seed)
    # Drawn first so the placement depends on the seed only, not on density/noise/etc.
    translation = np.array([*rng.uniform(-50.0, 50.0, 2), rng.uniform(-2.0, 2.0)])

    parts: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    def add(points: np.ndarray, normals: np.ndarray, label: int) -> None:
        if len(points) == 0:
            return
        if noise_std > 0.0:
            points = points + normals * rng.normal(0.0, noise_std, (len(points), 1))
        parts.append(points)
        labels.append(np.full(len(points), label, dtype=np.int64))

    def count(area: float) -> int:
        return round(area * density)

    # ---- ground: four rectangles around the trench opening --------------------------------
    ge = ground_extent
    ground_normal = np.array([-gu, -gv, 1.0]) / plan_to_surface
    if ge > 0.0:
        rects = [
            (-half_l - ge, half_l + ge, half_w, half_w + ge),
            (-half_l - ge, half_l + ge, -half_w - ge, -half_w),
            (half_l, half_l + ge, -half_w, half_w),
            (-half_l - ge, -half_l, -half_w, half_w),
        ]
        for u0, u1, v0, v1 in rects:
            n = count((u1 - u0) * (v1 - v0) * plan_to_surface)
            u = rng.uniform(u0, u1, n)
            v = rng.uniform(v0, v1, n)
            pts = np.column_stack([u, v, gu * u + gv * v])
            add(pts, np.broadcast_to(ground_normal, pts.shape), LABEL_GROUND)

    # ---- floor, minus the footprint of the pipes (hidden from above) ------------------------
    n = count(length * width)
    u = rng.uniform(-half_l, half_l, n)
    v = rng.uniform(-half_w, half_w, n)
    z = np.full(n, -depth)
    keep = ~_hidden_by_pipes(v, z, pipe_list)
    pts = np.column_stack([u, v, z])[keep]
    add(pts, np.broadcast_to(np.array([0.0, 0.0, 1.0]), pts.shape), LABEL_FLOOR)

    # ---- side walls (v = +-width/2), top edge follows the tilted ground ----------------------
    for sign in (1.0, -1.0):
        h0 = depth + gu * -half_l + gv * sign * half_w
        h1 = depth + gu * half_l + gv * sign * half_w
        n = count(length * (h0 + h1) / 2.0)
        u, h = _sample_trapezoid(rng, n, -half_l, half_l, h0, h1)
        pts = np.column_stack([u, np.full(n, sign * half_w), -depth + h])
        add(pts, np.broadcast_to(np.array([0.0, -sign, 0.0]), pts.shape), LABEL_WALL)

    # ---- end walls (u = +-length/2); pipes leave a round hole where they pass through ----------
    for sign in (1.0, -1.0):
        h0 = depth + gu * sign * half_l + gv * -half_w
        h1 = depth + gu * sign * half_l + gv * half_w
        n = count(width * (h0 + h1) / 2.0)
        v, h = _sample_trapezoid(rng, n, -half_w, half_w, h0, h1)
        z = -depth + h
        keep = ~_inside_pipe_circle(v, z, pipe_list)
        pts = np.column_stack([np.full(n, sign * half_l), v, z])[keep]
        add(pts, np.broadcast_to(np.array([-sign, 0.0, 0.0]), pts.shape), LABEL_WALL)

    # ---- pipes: upper half only, minus whatever lies below another pipe ----------------------
    for i, (r, off, zc) in enumerate(pipe_list):
        n = count(math.pi * r * length)
        u = rng.uniform(-half_l, half_l, n)
        phi = rng.uniform(0.0, math.pi, n)  # 0..pi -> upper half of the circle
        v = off + r * np.cos(phi)
        z = zc + r * np.sin(phi)
        keep = ~_hidden_by_pipes(v, z, pipe_list, skip=i)
        normals = np.column_stack([np.zeros(n), np.cos(phi), np.sin(phi)])[keep]
        pts = np.column_stack([u, v, z])[keep]
        add(pts, normals, LABEL_PIPE_BASE + i)

    # ---- outliers: uniform in a box around the scene ------------------------------------------
    n_clean = int(sum(len(p) for p in parts))
    n_out = round(outlier_fraction * n_clean)
    if n_out > 0:
        out = np.column_stack(
            [
                rng.uniform(-half_l - ge, half_l + ge, n_out),
                rng.uniform(-half_w - ge, half_w + ge, n_out),
                rng.uniform(-depth - 0.5, 1.5, n_out),
            ]
        )
        parts.append(out)
        labels.append(np.full(n_out, LABEL_OUTLIER, dtype=np.int64))

    local = np.vstack(parts)
    lab = np.concatenate(labels)
    perm = rng.permutation(len(local))
    local, lab = local[perm], lab[perm]

    # ---- rigid transform to the world frame --------------------------------------------------
    yaw = math.radians(yaw_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rot = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    world = local @ rot.T + translation

    axis = rot @ np.array([1.0, 0.0, 0.0])
    lateral = rot @ np.array([0.0, 1.0, 0.0])
    centre = translation.copy()  # trench centre at ground level (plane passes through it)
    truth_pipes = []
    for r, off, zc in pipe_list:
        mid = rot @ np.array([0.0, off, zc]) + translation
        truth_pipes.append(
            {
                "radius": float(r),
                "axis_point": mid,
                "direction": axis.copy(),
                "start": mid - axis * half_l,
                "end": mid + axis * half_l,
            }
        )
    pipe_volume = sum(math.pi * r * r * length for r, _, _ in pipe_list)
    truth: dict[str, Any] = {
        "ground_z": float(centre[2]),
        "floor_z": float(centre[2] - depth),
        "depth": float(depth),
        "width": float(width),
        "length": float(length),
        "volume_m3": float(width * length * depth - pipe_volume),
        "pipes": truth_pipes,
        # ---- extras beyond the contract -------------------------------------------------------
        "volume_surface_m3": float(length * _surface_profile_area(width, depth, pipe_list)),
        "max_depth_m": float(depth + corner_rise),
        "yaw_deg": float(yaw_deg),
        "tilt_deg": float(tilt_deg),
        "centre": centre,
        "axis": axis,
        "lateral": lateral,
        "ground_normal": rot @ (np.array([-gu, -gv, 1.0]) / plan_to_surface),
        "n_outliers": n_out,
    }
    rgb = _soil_colours(local, lab, gu, gv, seed)
    return PointCloud(xyz=world, rgb=rgb), lab, truth


_TOPSOIL = np.array([92.0, 72.0, 52.0])
_SUBSOIL = np.array([158.0, 124.0, 84.0])
_SURFACE = np.array([118.0, 104.0, 86.0])
_SAND = np.array([198.0, 176.0, 132.0])
# Service colours of common pipes: sewer (orange), water (blue), telecom (green), gas (yellow).
_PIPE_COLOURS = np.array(
    [[214.0, 104.0, 44.0], [46.0, 98.0, 176.0], [64.0, 140.0, 72.0], [222.0, 184.0, 48.0]]
)


def _soil_colours(
    local: np.ndarray, lab: np.ndarray, gu: float, gv: float, seed: int
) -> np.ndarray:
    """Photo-like RGB for a synthetic scene, from its labels and trench-frame positions.

    Layered soil on the walls (dark topsoil over lighter subsoil), sand bedding on the
    floor and service colours on the pipes, with seamless mottling and grain. A separate
    random stream keeps the geometry identical to the uncoloured scene. The analysis
    never reads RGB, so colours cannot leak the labels into it.
    """
    u, v, z = local.T
    below = gu * u + gv * v - z  # depth under the local ground surface
    topsoil = np.clip((below - 0.3) / 0.15, 0.0, 1.0)[:, None]
    base = np.where(lab[:, None] == LABEL_WALL, _TOPSOIL + topsoil * (_SUBSOIL - _TOPSOIL), 128.0)
    base[lab == LABEL_WALL] += 8.0 * np.sin(23.0 * below[lab == LABEL_WALL])[:, None]
    base[lab == LABEL_GROUND] = _SURFACE
    base[lab == LABEL_FLOOR] = _SAND
    pipe = lab >= LABEL_PIPE_BASE
    base[pipe] = _PIPE_COLOURS[(lab[pipe] - LABEL_PIPE_BASE) % len(_PIPE_COLOURS)]

    rng = np.random.default_rng([seed, 0x5011])
    mottle = np.sin(1.7 * u + 0.6 * v + 2.1 * z) * np.sin(0.9 * u - 1.3 * z + 0.4)
    mottle += 0.5 * np.sin(4.3 * u + 3.1 * v - 2.7 * z)
    grain = np.where(pipe, 4.0, 9.0) * rng.standard_normal(len(lab))
    rgb = base * (1.0 + 0.06 * mottle)[:, None] + grain[:, None]
    rgb += 3.0 * rng.standard_normal((len(lab), 3))
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def generate_trench(
    length: float = 12.0,
    width: float = 1.0,
    depth: float = 1.6,
    pipes: list[dict] | None = None,
    ground_extent: float = 3.0,
    density: float = 1500.0,
    noise_std: float = 0.003,
    outlier_fraction: float = 0.002,
    tilt_deg: float = 0.0,
    yaw_deg: float = 0.0,
    seed: int = 0,
) -> tuple[PointCloud, dict]:
    """Generate a synthetic phone scan of an open trench and its exact ground truth.

    Args:
        length, width, depth: trench size in metres (``depth`` is the centre depth below ground).
        pipes: list of ``{"radius", "offset", "z"}``; ``offset`` is the signed lateral distance of
            the axis from the trench centre line (positive to the left of the axis direction) and
            ``z`` the axis height relative to the ground at the trench centre. ``None`` gives one
            DN110 pipe (radius 0.055) lying on the floor; ``[]`` gives an empty trench.
        ground_extent: width of the ground margin scanned around the trench opening.
        density: points per m^2 of visible surface.
        noise_std: Gaussian noise (m) along the surface normal.
        outlier_fraction: random outliers as a fraction of the number of surface points.
        tilt_deg: ground slope in degrees (steepest ascent at ``TILT_AZIMUTH_DEG`` from the axis);
            the trench floor stays horizontal.
        yaw_deg: rotation of the trench axis about +z in the world frame.
        seed: seed for all randomness (placement, sampling, noise, outliers, point order).

    Returns:
        ``(cloud, truth)``. ``truth`` has ``ground_z``, ``floor_z``, ``depth``, ``width``,
        ``length``, ``volume_m3`` (``width*length*depth`` minus pipe volume) and ``pipes`` (each
        ``radius``, ``axis_point``, ``direction``, ``start``, ``end`` in world coordinates).
        Extras: ``volume_surface_m3`` (volume under ground and above the top-down visible
        surface, i.e. what a surface integration should return), ``max_depth_m``, ``yaw_deg``,
        ``tilt_deg``, ``centre``, ``axis``, ``lateral``, ``ground_normal`` and ``n_outliers``.
    """
    cloud, _, truth = generate_trench_labeled(
        length=length,
        width=width,
        depth=depth,
        pipes=pipes,
        ground_extent=ground_extent,
        density=density,
        noise_std=noise_std,
        outlier_fraction=outlier_fraction,
        tilt_deg=tilt_deg,
        yaw_deg=yaw_deg,
        seed=seed,
    )
    return cloud, truth


def default_scene(seed: int = 0) -> tuple[PointCloud, dict]:
    """The demo scene: 10 m trench, two pipes (DN110 and DN160), 17 deg yaw, 2 deg ground tilt."""
    depth = 1.5
    pipes = [
        {"radius": 0.055, "offset": -0.28, "z": -depth + 0.055},
        {"radius": 0.080, "offset": 0.25, "z": -depth + 0.080},
    ]
    return generate_trench(
        length=10.0,
        width=1.2,
        depth=depth,
        pipes=pipes,
        tilt_deg=2.0,
        yaw_deg=17.0,
        seed=seed,
    )


def to_trench_frame(points: np.ndarray, truth: dict) -> np.ndarray:
    """Express world points in the trench frame of ``truth``.

    Returns ``(N, 3)`` columns ``(u, v, z)``: ``u`` along the axis and ``v`` lateral (both from the
    trench centre), ``z`` relative to the ground height at the trench centre.
    """
    rel = np.asarray(points, dtype=float) - truth["centre"]
    return np.column_stack([rel @ truth["axis"], rel @ truth["lateral"], rel[:, 2]])
