"""Trench geometry: dimensions, volume, floor slope, cross-sections."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class TrenchMetrics:
    length: float
    width: float
    depth: float
    ground_z: float
    floor_z: float
    volume: float
    floor_slope_pct: float

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}


def _robust_levels(z: np.ndarray) -> tuple[float, float]:
    """Ground = mode of upper values, floor = mode of lower values (histogram peaks)."""
    hist, edges = np.histogram(z, bins=max(int((z.max() - z.min()) / 0.02), 10))
    centers = (edges[:-1] + edges[1:]) / 2
    mid = (z.min() + z.max()) / 2
    up, lo = centers >= mid, centers < mid
    ground = centers[up][np.argmax(hist[up])]
    floor = centers[lo][np.argmax(hist[lo])]
    return float(ground), float(floor)


def compute_metrics(points: np.ndarray, cell: float = 0.1) -> TrenchMetrics:
    pts = np.asarray(points, float)
    ground_z, floor_z = _robust_levels(pts[:, 2])
    depth = ground_z - floor_z
    inside = pts[pts[:, 2] < ground_z - 0.5 * depth]
    floor = pts[np.abs(pts[:, 2] - floor_z) < 0.15 * depth]
    length = float(np.ptp(inside[:, 0]))
    width = float(np.ptp(inside[:, 1]))
    # volume: grid the XY footprint, depth below ground per occupied cell
    ij = np.floor((floor[:, :2] - floor[:, :2].min(0)) / cell).astype(int)
    cells = len({(a, b) for a, b in ij})
    volume = cells * cell * cell * depth
    slope = 0.0
    if len(floor) > 10 and length > 0:
        a = np.polyfit(floor[:, 0], floor[:, 2], 1)[0]
        slope = float(a * 100)
    return TrenchMetrics(length, width, depth, ground_z, floor_z, volume, slope)


def cross_section(points: np.ndarray, x: float, tol: float = 0.05) -> np.ndarray:
    """Points within +-tol of plane X=x, as (y,z) sorted by y."""
    pts = np.asarray(points, float)
    sl = pts[np.abs(pts[:, 0] - x) <= tol][:, 1:]
    return sl[np.argsort(sl[:, 0])]
