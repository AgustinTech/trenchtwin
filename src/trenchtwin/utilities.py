"""Detect buried utilities (pipes) crossing the trench as circles in YZ slices."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .geometry import _robust_levels


@dataclass
class Pipe:
    x: float
    z: float
    radius: float
    cover: float  # depth from ground to pipe crown
    inliers: int

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) if k != "inliers" else int(v) for k, v in asdict(self).items()}


def fit_circle(yz: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle fit. Returns (cy, cz, r)."""
    y, z = yz[:, 0], yz[:, 1]
    A = np.c_[2 * y, 2 * z, np.ones(len(y))]
    b = y**2 + z**2
    (cy, cz, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    return float(cy), float(cz), float(np.sqrt(max(c + cy**2 + cz**2, 0)))


def detect_pipes(points: np.ndarray, min_points: int = 50, bin_size: float = 0.05) -> list[Pipe]:
    """Pipes are points that are neither ground, floor nor wall: bin them along X,
    cluster contiguous bins, fit a circle in each cluster's XZ footprint."""
    pts = np.asarray(points, float)
    ground, floor = _robust_levels(pts[:, 2])
    depth = ground - floor
    ymid = np.median(pts[pts[:, 2] < ground - 0.5 * depth][:, 1])
    hw = np.ptp(pts[pts[:, 2] < ground - 0.5 * depth][:, 1]) / 2
    cand = pts[
        (pts[:, 2] < ground - 0.05)
        & (pts[:, 2] > floor + 0.05)
        & (np.abs(pts[:, 1] - ymid) < hw - 0.05)
    ]
    if len(cand) < min_points:
        return []
    order = np.argsort(cand[:, 0])
    cand = cand[order]
    breaks = np.where(np.diff(cand[:, 0]) > bin_size * 2)[0] + 1
    pipes = []
    for grp in np.split(cand, breaks):
        if len(grp) < min_points:
            continue
        cx, cz, r = fit_circle(grp[:, [0, 2]])
        if not (0.02 < r < 1.0):
            continue
        pipes.append(Pipe(cx, cz, r, ground - (cz + r), len(grp)))
    return pipes
