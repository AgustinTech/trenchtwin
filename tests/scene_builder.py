"""Trench scenes with battered or rough walls, independent of ``trenchtwin.synthetic``.

The project generator builds vertical walls only. These scenes cover the wall shapes it
cannot, with exact ground truth, sampled the way a phone scan sees a trench: points per m^2 of
surface, Gaussian noise, a few outliers, any heading and a UTM-like offset. Nothing here is
shared with the analysis code.

Local frame: ``u`` along the axis, ``v`` across it (+v left), ``z`` up with the ground at
``z = ground_slope * u`` (0 at the trench centre) and the floor at
``z = -depth + floor_slope * u``. Pipes rest on the floor along the axis.
"""

from __future__ import annotations

import math

import numpy as np

from trenchtwin.model import PointCloud


def shaped_trench(
    *,
    length: float = 6.0,
    width: float = 1.0,
    depth: float = 1.2,
    batter_l_deg: float = 0.0,
    batter_r_deg: float = 0.0,
    relief: float = 0.0,
    relief_wavelength: float = 1.2,
    ground_slope: float = 0.0,
    floor_slope: float = 0.0,
    pipes: tuple[tuple[float, float], ...] = (),
    density: float = 1500.0,
    noise: float = 0.005,
    outliers: float = 0.002,
    yaw_deg: float = 0.0,
    seed: int = 0,
) -> tuple[PointCloud, dict]:
    """A trench with walls battered ``batter_*_deg`` from vertical and an optional wavy relief.

    ``relief`` is the amplitude (m) of a sinusoidal bulge of each side wall along the axis
    (wavelength ``relief_wavelength``, random phase per wall); the walls' mean surfaces are the
    planar ones, so the truth widths are those of the planes. ``pipes`` are ``(radius,
    lateral offset)`` pairs. Returns ``(cloud, truth)`` with ``width_bottom``, ``width_top``
    (at the trench centre), ``depth``, ``volume`` and the wall angles from horizontal.
    """
    rng = np.random.default_rng(seed)
    half_l = length / 2.0
    tan_l = math.tan(math.radians(batter_l_deg))
    tan_r = math.tan(math.radians(batter_r_deg))
    phase = rng.uniform(0.0, 2.0 * math.pi, 2)

    def floor_z(u: np.ndarray | float) -> np.ndarray:
        return np.asarray(-depth + floor_slope * np.asarray(u))

    def wall_v(side: float, u: np.ndarray, z: np.ndarray) -> np.ndarray:
        tan_b, ph = (tan_l, phase[0]) if side > 0 else (tan_r, phase[1])
        bulge = relief * np.sin(2.0 * math.pi * u / relief_wavelength + ph)
        return side * (width / 2.0 + tan_b * (z - floor_z(u)) + bulge)

    def wall_height(u: np.ndarray | float) -> np.ndarray:
        return np.asarray(ground_slope * np.asarray(u) - floor_z(u))

    def count(area: float) -> int:
        return int(rng.poisson(max(area, 0.0) * density))

    parts: list[np.ndarray] = []
    # floor, minus the strips hidden under the pipes
    n = count(length * width)
    u, v = rng.uniform(-half_l, half_l, n), rng.uniform(-width / 2, width / 2, n)
    hidden = np.zeros(n, dtype=bool)
    for r, off in pipes:
        hidden |= np.abs(v - off) < r
    parts.append(np.column_stack([u, v, floor_z(u)])[~hidden])
    # side walls from the floor to the ground
    for side, tan_b in ((1.0, tan_l), (-1.0, tan_r)):
        n = count(length * depth * math.hypot(1.0, tan_b))
        u = rng.uniform(-half_l, half_l, n)
        z = floor_z(u) + rng.uniform(0.0, 1.0, n) * wall_height(u)
        parts.append(np.column_stack([u, wall_v(side, u, z), z]))
    # end walls, between the side walls at every height
    top_w = width + depth * (tan_l + tan_r)
    for end in (-1.0, 1.0):
        u_end = end * half_l
        n = count(0.5 * (width + top_w) * float(wall_height(u_end)))
        z = floor_z(u_end) + rng.uniform(0.0, 1.0, n) * wall_height(u_end)
        uu = np.full(n, u_end)
        lo, hi = wall_v(-1.0, uu, z), wall_v(1.0, uu, z)
        parts.append(np.column_stack([uu, lo + rng.uniform(0.0, 1.0, n) * (hi - lo), z]))
    # pipes: the upper half of each cylinder, seen from above
    for r, off in pipes:
        n = count(math.pi * r * length)
        u, phi = rng.uniform(-half_l, half_l, n), rng.uniform(0.0, math.pi, n)
        z = floor_z(u) + r + r * np.sin(phi)
        parts.append(np.column_stack([u, off + r * np.cos(phi), z]))
    # ground around the opening
    margin = 1.5
    v_lo = -(width / 2 + depth * tan_r + relief) - margin
    v_hi = width / 2 + depth * tan_l + relief + margin
    n = count((length + 2 * margin) * (v_hi - v_lo))
    u = rng.uniform(-half_l - margin, half_l + margin, n)
    v = rng.uniform(v_lo, v_hi, n)
    z = ground_slope * u
    opening = (np.abs(u) < half_l) & (v < wall_v(1.0, u, z)) & (v > wall_v(-1.0, u, z))
    parts.append(np.column_stack([u, v, z])[~opening])

    local = np.vstack(parts)
    local += rng.normal(0.0, noise, local.shape)
    n_out = round(outliers * len(local))
    lo_box, hi_box = local.min(axis=0), local.max(axis=0)
    local = np.vstack([local, rng.uniform(lo_box, hi_box, (n_out, 3))])
    local = local[rng.permutation(len(local))]

    yaw = math.radians(yaw_deg)
    rot = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]]
    )
    world = local @ rot.T + np.array([*rng.uniform(-50.0, 50.0, 2), rng.uniform(-2.0, 2.0)])
    # cross-section area at station u (ground over a planar-walled trapezoid), integrated
    us = np.linspace(-half_l, half_l, 2001)
    d_u = wall_height(us)
    area = d_u * (width + 0.5 * d_u * (tan_l + tan_r))
    truth = {
        "length": length,
        "width_bottom": width,
        "width_top": top_w,
        "depth": depth,
        "floor_slope_pct": 100.0 * floor_slope,
        "volume": float(np.trapezoid(area, us)),
        "wall_angle_left_deg": 90.0 - batter_l_deg,
        "wall_angle_right_deg": 90.0 - batter_r_deg,
        "axis": rot @ np.array([1.0, 0.0, 0.0]),
    }
    return PointCloud(xyz=world), truth
