"""Synthetic trench scan generator (for demos and tests)."""
from __future__ import annotations

import numpy as np


def make_trench(
    length: float = 20.0,
    width: float = 1.2,
    depth: float = 1.5,
    density: float = 400.0,
    noise: float = 0.005,
    pipes: tuple[dict, ...] = (
        {"x": 6.0, "z": -1.1, "radius": 0.15, "kind": "water"},
        {"x": 14.0, "z": -0.9, "radius": 0.10, "kind": "gas"},
    ),
    seed: int = 0,
) -> np.ndarray:
    """Return an (N,3) cloud: ground surface, trench walls/floor and buried
    pipes crossing the trench along Y. X runs along the trench, Y across, Z up."""
    rng = np.random.default_rng(seed)
    hw = width / 2
    parts = []

    def n(area: float) -> int:
        return max(int(area * density), 10)

    # ground on both sides
    for sign in (-1, 1):
        k = n(length * 1.5)
        parts.append(np.c_[rng.uniform(0, length, k), sign * rng.uniform(hw, hw + 1.5, k), np.zeros(k)])
    # floor
    k = n(length * width)
    parts.append(np.c_[rng.uniform(0, length, k), rng.uniform(-hw, hw, k), np.full(k, -depth)])
    # walls
    for sign in (-1, 1):
        k = n(length * depth)
        parts.append(np.c_[rng.uniform(0, length, k), np.full(k, sign * hw), rng.uniform(-depth, 0, k)])
    # pipes (cylinders along Y)
    for p in pipes:
        k = n(2 * np.pi * p["radius"] * width)
        theta = rng.uniform(0, 2 * np.pi, k)
        parts.append(np.c_[
            p["x"] + p["radius"] * np.cos(theta),
            rng.uniform(-hw, hw, k),
            p["z"] + p["radius"] * np.sin(theta),
        ])
    pts = np.vstack(parts)
    return pts + rng.normal(0, noise, pts.shape)
