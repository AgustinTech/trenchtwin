"""Trench scenes with battered or rough walls, independent of ``trenchtwin.synthetic``.

The project generator builds vertical walls only. These scenes cover the wall shapes it
cannot, with exact ground truth, sampled the way a phone scan sees a trench: points per m^2 of
surface, Gaussian noise, a few outliers, any heading and a UTM-like offset. Nothing here is
shared with the analysis code.

Local frame: ``u`` along the axis, ``v`` across it (+v left), ``z`` up with the ground at
``z = ground_slope * u`` (0 at the trench centre) and the floor at
``z = -depth + floor_slope * u + floor_cross_slope * v``. Pipes run along the axis, resting on
the floor or bedded into it.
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
    ground_cross_slope: float = 0.0,
    floor_slope: float = 0.0,
    floor_wave: float = 0.0,
    floor_wavelength: float = 1.0,
    floor_noise: float = 0.0,
    floor_cross_slope: float = 0.0,
    floor_step: float = 0.0,
    floor_step_at: float = 0.0,
    floor_ramp: float = 0.0,
    ground_relief: float = 0.0,
    curve_radius: float = 0.0,
    pipes: tuple[tuple[float, ...], ...] = (),
    pipe_gradient: float | None = None,
    density: float = 1500.0,
    visibility: float = 1.0,
    pipe_arc_below_deg: float = 0.0,
    pipes_bend: bool = False,
    noise: float = 0.005,
    noise_vertical: bool = False,
    warp: float = 0.0,
    warp_length: float = 0.3,
    outliers: float = 0.002,
    yaw_deg: float = 0.0,
    seed: int = 0,
) -> tuple[PointCloud, dict]:
    """A trench with walls battered ``batter_*_deg`` from vertical and an optional wavy relief.

    The ground is the plane ``z = ground_slope * u + ground_cross_slope * v``. ``relief`` is
    the amplitude (m) of a sinusoidal bulge of each side wall along the axis (wavelength
    ``relief_wavelength``, random phase per wall); the walls' mean surfaces are the planar
    ones, and the truth is that of the planes. ``pipes`` are ``(radius, lateral offset)``
    pairs, or ``(radius, lateral offset, bed)`` for a pipe whose bottom lies ``bed`` (m) below
    the floor (negative: lifted above it), or ``(radius, lateral offset, bed, angle_deg)`` for
    one crossing the axis at ``angle_deg`` in plan (through ``(0, offset)``); only its part
    above the floor and inside the trench is seen. The pipes run parallel to the floor, or
    with the gradient ``pipe_gradient`` along their axis (resting on the floor at ``u = 0``,
    lifted off it on one side and sunk into it on the other when the floor slopes otherwise).
    ``visibility`` scales the density of the floor and the side and end walls: a phone sees the
    bottom of a narrow, deep trench at grazing angles, while the crown of a pipe faces it, so
    there the pipes are scanned denser than the surfaces around them (1.0: all alike).
    ``pipe_arc_below_deg`` extends the seen arc of each pipe below its equator (a scan from
    an angle sees a little of the flank under it). ``noise_vertical`` puts the noise along a
    vertical line of sight (``noise`` in z plus a third of it in every direction), as a scan
    from above has it, instead of isotropic noise.
    Returns ``(cloud, truth)``: ``width_bottom``, ``width_top`` (at the trench centre, between
    the two rim points), ``depth`` (on the centre line of the bottom), ``volume``,
    ``floor_slope_pct`` and the wall angles from horizontal.

    ``floor_wave`` undulates the floor along the axis (amplitude in m, ``floor_wavelength``;
    the walls reach down to it and the pipes rest straight on its crests, or bend with it when
    ``pipes_bend``, as a flexible duct does), ``floor_noise`` adds
    vertical noise to the floor points only (a floor rougher than the rest of the scan), and
    ``ground_relief`` lets the ground around the opening rise and fall (amplitude in m over
    wavelengths of 7 m along and 5 m across the axis) while the trench stays as built.
    ``curve_radius`` bends the whole trench in plan into an arc of that radius (0: straight);
    the truth is measured across the curved axis.

    ``floor_cross_slope`` lets the floor fall across the trench (``dz/dv``; the walls reach
    down to it and the pipes rest on it at their offset); the depth stays the one on the centre
    line of the bottom. ``warp`` adds scan noise correlated in space, as a phone scan has it: a
    smooth vertical displacement field of that sigma (m) with a correlation length of about
    ``warp_length`` (m), on top of the white ``noise``. ``floor_step`` drops the floor by that
    much (m) beyond ``u = floor_step_at``, with a vertical face between the walls there; with
    ``floor_ramp`` (m) the drop is a straight ramp of that length centred there instead.
    """
    rng = np.random.default_rng(seed)
    half_l = length / 2.0
    tans = {1.0: math.tan(math.radians(batter_l_deg)), -1.0: math.tan(math.radians(batter_r_deg))}
    phase = dict(zip((1.0, -1.0), rng.uniform(0.0, 2.0 * math.pi, 2), strict=True))

    # drawn only for a wavy floor, so that every other scene keeps its random stream
    wave_phase = float(rng.uniform(0.0, 2.0 * math.pi)) if floor_wave else 0.0

    def floor_z(u: np.ndarray | float) -> np.ndarray:
        ua = np.asarray(u)
        wave = floor_wave * np.sin(2.0 * math.pi * ua / floor_wavelength + wave_phase)
        if floor_ramp > 0:
            step = floor_step * np.clip((ua - floor_step_at) / floor_ramp + 0.5, 0.0, 1.0)
        else:
            step = floor_step * (ua > floor_step_at)
        return np.asarray(-depth + floor_slope * ua + wave - step)

    def ground_z(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.asarray(ground_slope * u + ground_cross_slope * v)

    def foot_z(side: float, u: np.ndarray | float) -> np.ndarray:
        """Height of the floor at the foot of a side wall."""
        return np.asarray(floor_z(u) + floor_cross_slope * side * width / 2.0)

    def wall_v(side: float, u: np.ndarray, z: np.ndarray, bulge: bool = True) -> np.ndarray:
        wave = relief * np.sin(2.0 * math.pi * u / relief_wavelength + phase[side]) if bulge else 0
        return side * (width / 2.0 + tans[side] * (z - foot_z(side, u)) + wave)

    def rim_z(side: float, u: np.ndarray) -> np.ndarray:
        """Height where the planar wall meets the ground."""
        t, zf = tans[side], foot_z(side, u)
        return np.asarray(
            (ground_slope * u + ground_cross_slope * side * (width / 2.0 - t * zf))
            / (1.0 - ground_cross_slope * side * t)
        )

    def count(area: float, factor: float = 1.0) -> int:
        return int(rng.poisson(max(area, 0.0) * density * factor))

    parts: list[np.ndarray] = []
    # floor, minus the strips hidden under the pipes
    n = count(length * width, visibility)
    u, v = rng.uniform(-half_l, half_l, n), rng.uniform(-width / 2, width / 2, n)
    hidden = np.zeros(n, dtype=bool)
    for r, off, *rest in pipes:
        bed = float(rest[0]) if rest else 0.0
        a = math.radians(float(rest[1])) if len(rest) > 1 else 0.0
        under = np.abs(-math.sin(a) * u + math.cos(a) * (v - off)) < r
        if pipe_gradient is not None:  # hidden only where the axis is above the floor
            t = math.cos(a) * u + math.sin(a) * (v - off)
            under &= -depth + pipe_gradient * t + r - bed > floor_z(u)
        hidden |= under
    zf = floor_z(u) + floor_cross_slope * v
    zf = zf + (rng.normal(0.0, floor_noise, n) if floor_noise > 0 else 0.0)
    parts.append(np.column_stack([u, v, zf])[~hidden])
    if floor_step > 0 and floor_ramp <= 0:
        # the face of the step, between the walls (drawn only for a step: other scenes keep
        # their random stream)
        n = count(width * floor_step, visibility)
        v = rng.uniform(-width / 2, width / 2, n)
        top = float(floor_z(floor_step_at))
        z = top - rng.uniform(0.0, floor_step, n) + floor_cross_slope * v
        parts.append(np.column_stack([np.full(n, floor_step_at), v, z]))
    # side walls from the floor to the ground
    for side in (1.0, -1.0):
        u = rng.uniform(-half_l, half_l, 2001)
        mean_h = float(np.mean(rim_z(side, u) - foot_z(side, u)))
        n = count(length * mean_h * math.hypot(1.0, tans[side]), visibility)
        u = rng.uniform(-half_l, half_l, n)
        z = foot_z(side, u) + rng.uniform(0.0, 1.0, n) * (rim_z(side, u) - foot_z(side, u))
        parts.append(np.column_stack([u, wall_v(side, u, z), z]))
    # end walls: the cross-section between the side walls and under the ground
    for end in (-1.0, 1.0):
        u_end = np.array(end * half_l)
        z_top = float(max(rim_z(1.0, u_end), rim_z(-1.0, u_end)))
        v_lo, v_hi = (
            float(wall_v(-1.0, u_end, z_top, False)),
            float(wall_v(1.0, u_end, z_top, False)),
        )
        z_low = float(min(foot_z(1.0, u_end), foot_z(-1.0, u_end)))
        n = count((v_hi - v_lo) * (z_top - z_low), visibility)
        z = rng.uniform(z_low, z_top, n)
        v = rng.uniform(v_lo, v_hi, n)
        uu = np.full(n, float(u_end))
        inside = (v < wall_v(1.0, uu, z)) & (v > wall_v(-1.0, uu, z)) & (z < ground_z(uu, v))
        inside &= z > floor_z(uu) + floor_cross_slope * v
        parts.append(np.column_stack([uu, v, z])[inside])
    # pipes: the upper half of each cylinder, seen from above
    for r, off, *rest in pipes:
        bed = float(rest[0]) if rest else 0.0
        a = math.radians(float(rest[1])) if len(rest) > 1 else 0.0
        reach = half_l / max(math.cos(a), 0.05)
        n = count(math.pi * r * 2.0 * reach)
        below = math.radians(pipe_arc_below_deg)
        n = round(n * (math.pi + 2.0 * below) / math.pi)
        t, phi = rng.uniform(-reach, reach, n), rng.uniform(-below, math.pi + below, n)
        u = t * math.cos(a) - r * np.cos(phi) * math.sin(a)
        v = off + t * math.sin(a) + r * np.cos(phi) * math.cos(a)
        # an oblique pipe on a sloping floor runs level with the floor along its own axis
        # a straight pipe on an undulating floor rests on its crests, a bending one follows it
        wave = (
            floor_z(t * math.cos(a)) + depth - floor_slope * t * math.cos(a)
            if pipes_bend
            else floor_wave
        )
        flat = -depth + floor_slope * t * math.cos(a) + wave + floor_cross_slope * off
        base = flat if pipe_gradient is None else -depth + pipe_gradient * t
        z = base + r - bed + r * np.sin(phi)
        seen = (
            (z > floor_z(u) + floor_cross_slope * v)
            & (np.abs(u) < half_l)
            & (v < wall_v(1.0, u, z))
            & (v > wall_v(-1.0, u, z))
        )
        parts.append(np.column_stack([u, v, z])[seen])
    # ground around the opening
    margin = 1.5
    reach = width / 2 + 2.0 * depth * max(tans.values()) + relief + margin
    n = count((length + 2 * margin) * 2 * reach)
    u = rng.uniform(-half_l - margin, half_l + margin, n)
    v = rng.uniform(-reach, reach, n)
    z = ground_z(u, v)
    opening = (np.abs(u) < half_l) & (v < wall_v(1.0, u, z)) & (v > wall_v(-1.0, u, z))
    if ground_relief > 0:
        phases = rng.uniform(0.0, 2.0 * math.pi, 2)
        z = z + ground_relief * np.sin(2.0 * math.pi * u / 7.0 + phases[0]) * np.cos(
            2.0 * math.pi * v / 5.0 + phases[1]
        )
    parts.append(np.column_stack([u, v, z])[~opening])

    local = np.vstack(parts)
    if warp > 0:
        # a sum of random plane waves: a smooth Gaussian field of sigma ``warp``
        n_waves = 24
        k = rng.normal(0.0, 1.0 / warp_length, (n_waves, 3))
        shift = rng.uniform(0.0, 2.0 * math.pi, n_waves)
        local[:, 2] += warp * math.sqrt(2.0 / n_waves) * np.cos(local @ k.T + shift).sum(axis=1)
    if noise_vertical:
        local[:, 2] += rng.normal(0.0, noise, len(local))
        local += rng.normal(0.0, noise / 3.0, local.shape)
    else:
        local += rng.normal(0.0, noise, local.shape)
    n_out = round(outliers * len(local))
    lo_box, hi_box = local.min(axis=0), local.max(axis=0)
    local = np.vstack([local, rng.uniform(lo_box, hi_box, (n_out, 3))])
    local = local[rng.permutation(len(local))]
    if curve_radius > 0:
        # bend the axis into an arc (+v towards the centre of the curve)
        theta = local[:, 0] / curve_radius
        radial = curve_radius - local[:, 1]
        local = np.column_stack(
            [radial * np.sin(theta), curve_radius - radial * np.cos(theta), local[:, 2]]
        )

    yaw = math.radians(yaw_deg)
    rot = np.array(
        [[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]]
    )
    world = local @ rot.T + np.array([*rng.uniform(-50.0, 50.0, 2), rng.uniform(-2.0, 2.0)])
    # cross-section: the quadrilateral of the wall feet and the rim points, integrated
    us = np.linspace(-half_l, half_l, 2001)
    zf, zl, zr = floor_z(us), rim_z(1.0, us), rim_z(-1.0, us)
    fl, fr = foot_z(1.0, us), foot_z(-1.0, us)
    quad = [
        (wall_v(-1.0, us, fr, False), fr),
        (wall_v(1.0, us, fl, False), fl),
        (wall_v(1.0, us, zl, False), zl),
        (wall_v(-1.0, us, zr, False), zr),
    ]
    area = 0.5 * sum(
        x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(quad, quad[1:] + quad[:1], strict=True)
    )
    u0 = np.array(0.0)
    truth = {
        "length": length,
        "width_bottom": width,
        "width_top": float(
            wall_v(1.0, u0, rim_z(1.0, u0), False) - wall_v(-1.0, u0, rim_z(-1.0, u0), False)
        ),
        "depth": float(np.mean(ground_slope * us - zf)),
        "floor_slope_pct": 100.0 * floor_slope,
        "volume": float(np.trapezoid(area, us)),
        "wall_angle_left_deg": 90.0 - batter_l_deg,
        "wall_angle_right_deg": 90.0 - batter_r_deg,
        "axis": rot @ np.array([1.0, 0.0, 0.0]),
    }
    return PointCloud(xyz=world), truth
