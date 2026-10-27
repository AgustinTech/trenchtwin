"""Tests for trenchtwin.measure on hand-built trenches with analytically known geometry.

The scenes are built here (no dependency on the synthetic generator): a box (or trapezoidal)
trench cut into a plane, optionally yawed, translated, tilted, noisy and holding pipes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from trenchtwin.measure import compute_measurements
from trenchtwin.models import Pipe, PointCloud, Trench

TOL = 0.03
GROUND, FLOOR, WALL, PIPE = 0, 1, 2, 3


@dataclass
class Scene:
    cloud: PointCloud
    trench: Trench
    pipes: list[Pipe]
    length: float
    width: float  # footprint (top) width
    depth: float
    volume: float


def _line(lo: float, hi: float, step: float) -> np.ndarray:
    return np.linspace(lo, hi, max(round((hi - lo) / step), 1) + 1)


def build_scene(
    length: float = 10.0,
    width: float = 1.0,
    depth: float = 1.5,
    *,
    yaw_deg: float = 0.0,
    slope: tuple[float, float] = (0.0, 0.0),
    floor_parallel: bool = True,
    wall_run: float = 0.0,
    walls_in_mask: bool = True,
    pipe_specs: tuple[dict, ...] = (),
    noise: float = 0.0,
    outliers: int = 0,
    spacing: float = 0.03,
    margin: float = 2.5,
    seed: int = 0,
    origin: tuple[float, float, float] = (12.3, -4.5, 0.7),
) -> Scene:
    """Trench of bottom width ``width`` with side walls leaning out by ``wall_run`` each."""
    rng = np.random.default_rng(seed)
    top = width + 2.0 * wall_run
    psi = np.radians(yaw_deg)
    cos_p, sin_p = np.cos(psi), np.sin(psi)
    ox, oy, oz = origin
    gx, gy = slope

    def world_xy(s: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return ox + s * cos_p - t * sin_p, oy + s * sin_p + t * cos_p

    def ground_at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return oz + gx * (x - ox) + gy * (y - oy)

    def floor_at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return ground_at(x, y) - depth if floor_parallel else np.full_like(x, oz - depth)

    s_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    z_parts: list[np.ndarray] = []
    kinds: list[np.ndarray] = []

    def add(s: np.ndarray, t: np.ndarray, z_spec, kind: int) -> None:
        """z_spec: "ground", "floor", ("wall", u) or ("pipe", height above floor)."""
        s_parts.append(s)
        t_parts.append(t)
        z_parts.append(z_spec)
        kinds.append(np.full(len(s), kind))

    # Ground around the trench (coarser sampling, it only anchors the plane).
    gs = _line(-length / 2 - margin, length / 2 + margin, 2 * spacing)
    gt = _line(-top / 2 - margin, top / 2 + margin, 2 * spacing)
    ss, tt = np.meshgrid(gs, gt, indexing="ij")
    ss, tt = ss.ravel(), tt.ravel()
    outside = ~((np.abs(ss) <= length / 2) & (np.abs(tt) <= top / 2))
    ss, tt = ss[outside], tt[outside]
    add(ss, tt, "ground", GROUND)

    # Floor, minus the strips hidden under pipes.
    fs, ft = np.meshgrid(_line(-length / 2, length / 2, spacing),
                         _line(-width / 2, width / 2, spacing), indexing="ij")
    fs, ft = fs.ravel(), ft.ravel()
    visible = np.ones(len(fs), dtype=bool)
    for spec in pipe_specs:
        visible &= np.abs(ft - spec["offset"]) > spec["radius"]
    add(fs[visible], ft[visible], "floor", FLOOR)

    # Side walls: u runs from the floor edge (0) to the ground edge (1).
    slant = float(np.hypot(wall_run, depth))
    us, ws = np.meshgrid(_line(0.0, 1.0, spacing / slant), _line(-length / 2, length / 2, spacing),
                         indexing="ij")
    us, ws = us.ravel(), ws.ravel()
    for sign in (-1.0, 1.0):
        add(ws, sign * (width / 2 + us * wall_run), ("wall", us), WALL)
    # End walls (full height, bottom width only).
    eu, et = np.meshgrid(_line(0.0, 1.0, spacing / depth), _line(-width / 2, width / 2, spacing),
                         indexing="ij")
    eu, et = eu.ravel(), et.ravel()
    for sign in (-1.0, 1.0):
        add(np.full(len(eu), sign * length / 2), et, ("wall", eu), WALL)

    # Upper half of each pipe.
    for spec in pipe_specs:
        r, off, gap = spec["radius"], spec["offset"], spec.get("gap", 0.0)
        n_arc = max(int(np.ceil(np.pi * r / spacing)), 2) + 1
        theta = np.linspace(0.0, np.pi, n_arc)
        ps, pth = np.meshgrid(_line(-length / 2, length / 2, spacing), theta, indexing="ij")
        ps, pth = ps.ravel(), pth.ravel()
        add(ps, off + r * np.cos(pth), ("pipe", r + gap + r * np.sin(pth)), PIPE)

    # Resolve heights in world coordinates.
    xs, ys, zs = [], [], []
    for s, t, z_spec in zip(s_parts, t_parts, z_parts):
        x, y = world_xy(s, t)
        if z_spec == "ground":
            z = ground_at(x, y)
        elif z_spec == "floor":
            z = floor_at(x, y)
        elif z_spec[0] == "wall":
            z = floor_at(x, y) + z_spec[1] * (ground_at(x, y) - floor_at(x, y))
        else:
            z = floor_at(x, y) + z_spec[1]
        xs.append(x)
        ys.append(y)
        zs.append(z)
    kind = np.concatenate(kinds)
    points = np.column_stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)])

    in_mask = (kind == FLOOR) | (kind == PIPE) | ((kind == WALL) & walls_in_mask)
    if noise > 0:
        points = points + rng.normal(0.0, noise, points.shape)
    if outliers:
        ground_idx = np.flatnonzero(kind == GROUND)
        bad = rng.choice(ground_idx, outliers, replace=False)
        points[bad, 2] += rng.uniform(0.2, 1.0, outliers) * rng.choice([-1.0, 1.0], outliers)

    cl_s = np.linspace(-length / 2, length / 2, 41)
    cl_x, cl_y = world_xy(cl_s, np.zeros_like(cl_s))
    centre_line = np.column_stack([cl_x, cl_y, floor_at(cl_x, cl_y)])
    trench = Trench(
        ground_z=oz, floor_z=oz - depth, width=top, length=length, centre_line=centre_line,
        mask=in_mask, depth=depth,
    )

    pipes: list[Pipe] = []
    for spec in sorted(pipe_specs, key=lambda sp: sp["offset"]):
        r, off, gap = spec["radius"], spec["offset"], spec.get("gap", 0.0)
        ends = []
        for s in (-length / 2, length / 2):
            x, y = world_xy(np.array([s]), np.array([off]))
            ends.append(np.array([x[0], y[0], float(floor_at(x, y)[0]) + r + gap]))
        direction = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
        pipes.append(Pipe(axis_point=0.5 * (ends[0] + ends[1]), direction=direction, radius=r,
                          start=ends[0], end=ends[1]))

    return Scene(PointCloud(points=points), trench, pipes, length, top, depth,
                 volume=length * depth * (width + wall_run))


def _check(scene: Scene, tol: float = TOL, volume: float | None = None) -> None:
    m = compute_measurements(scene.cloud, scene.trench, scene.pipes)
    assert m.length_m == pytest.approx(scene.length, rel=tol)
    assert m.mean_width_m == pytest.approx(scene.width, rel=tol)
    assert m.max_depth_m == pytest.approx(scene.depth, rel=tol)
    assert m.mean_depth_m == pytest.approx(scene.volume / (scene.length * scene.width), rel=tol)
    assert m.volume_m3 == pytest.approx(scene.volume if volume is None else volume, rel=tol)
    assert m.point_count == len(scene.cloud)
    assert m.n_pipes == len(scene.pipes)


@pytest.mark.parametrize("walls_in_mask", [True, False])
@pytest.mark.parametrize("spacing", [0.03, 0.06])
def test_axis_aligned_box(walls_in_mask: bool, spacing: float) -> None:
    scene = build_scene(walls_in_mask=walls_in_mask, spacing=spacing)
    assert scene.volume == pytest.approx(15.0)
    _check(scene)


def test_yawed_translated_noisy_box_with_outliers() -> None:
    scene = build_scene(yaw_deg=37.0, noise=0.003, outliers=60, seed=1)
    _check(scene)


@pytest.mark.parametrize("yaw_deg", [0.0, 123.0])
def test_tilted_ground_with_parallel_floor(yaw_deg: float) -> None:
    # Without the slope correction the depth would drift by +-0.4 m along the trench.
    scene = build_scene(yaw_deg=yaw_deg, slope=(0.05, -0.03), noise=0.003, seed=2)
    _check(scene)


def test_tilted_ground_with_horizontal_floor() -> None:
    yaw = 35.0
    scene = build_scene(yaw_deg=yaw, slope=(0.05, 0.0), floor_parallel=False, noise=0.002, seed=3)
    psi = np.radians(yaw)
    along = abs(0.05 * np.cos(psi))
    across = abs(0.05 * np.sin(psi))
    m = compute_measurements(scene.cloud, scene.trench, scene.pipes)
    # Depth varies linearly: the mean stays at the centre value, the maximum sits at a corner.
    assert m.mean_depth_m == pytest.approx(1.5, rel=TOL)
    assert m.max_depth_m == pytest.approx(1.5 + along * 5.0 + across * 0.5, rel=TOL)
    assert m.volume_m3 == pytest.approx(15.0, rel=TOL)


def test_pipes_count_as_excavated_void() -> None:
    # The DN500 pipe alone would remove ~4% of the volume if its surface were integrated.
    specs = (
        {"radius": 0.25, "offset": 0.3},
        {"radius": 0.055, "offset": -0.4, "gap": 0.05},
    )
    scene = build_scene(length=8.0, width=1.4, depth=1.6, yaw_deg=-20.0, pipe_specs=specs,
                        noise=0.003, seed=4)
    assert scene.volume == pytest.approx(8.0 * 1.4 * 1.6)
    _check(scene)
    m = compute_measurements(scene.cloud, scene.trench, scene.pipes)
    assert m.n_pipes == 2
    assert m.pipe_diameters_mm == [110.0, 500.0]


def test_sloped_walls() -> None:
    scene = build_scene(width=0.8, wall_run=0.3, noise=0.003, seed=5)
    assert scene.width == pytest.approx(1.4)
    assert scene.volume == pytest.approx(16.5)
    _check(scene)


def test_dimensions_fall_back_to_mask_when_trench_reports_none() -> None:
    scene = build_scene(yaw_deg=61.0, noise=0.002, seed=6)
    scene.trench.length = 0.0
    scene.trench.width = 0.0
    m = compute_measurements(scene.cloud, scene.trench, scene.pipes)
    assert m.length_m == pytest.approx(10.0, rel=0.04)
    assert m.mean_width_m == pytest.approx(1.0, rel=0.06)
    assert m.volume_m3 == pytest.approx(15.0, rel=0.06)


def test_result_is_deterministic() -> None:
    scene = build_scene(yaw_deg=10.0, slope=(0.02, 0.01), noise=0.003, outliers=20, seed=7)
    first = compute_measurements(scene.cloud, scene.trench, scene.pipes)
    second = compute_measurements(scene.cloud, scene.trench, scene.pipes)
    assert first == second


def test_invalid_masks_raise() -> None:
    scene = build_scene(spacing=0.1)
    with pytest.raises(ValueError):
        compute_measurements(scene.cloud, Trench(**{**scene.trench.__dict__,
                                                    "mask": scene.trench.mask[:-1]}), [])
    with pytest.raises(ValueError):
        compute_measurements(scene.cloud, Trench(**{**scene.trench.__dict__,
                                                    "mask": np.zeros(len(scene.cloud), bool)}), [])
