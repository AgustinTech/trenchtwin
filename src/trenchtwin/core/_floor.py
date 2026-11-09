"""Shared floor-level estimator for the straight and local-run analysis paths."""

import math

import numpy as np


def find_floor(z: np.ndarray, sigma: float) -> float:
    """Find the lowest well-supported layer of floor elevations."""
    z = z[np.isfinite(z)]
    if z.size < 10:
        return float("nan")
    lo, hi = float(np.percentile(z, 0.1)), float(np.percentile(z, 99.9))
    if hi - lo < 1e-6:
        return float(np.median(z))
    bw = max(0.01, (hi - lo) / 2000.0)
    n_bins = math.ceil((hi - lo) / bw) + 1
    hist, edges = np.histogram(z, bins=n_bins, range=(lo, hi + bw))
    first = int(np.argmax(hist >= max(6.0, 0.30 * hist.max())))
    m = float(edges[first] + 0.5 * bw)
    win = max(0.03, 4.0 * sigma)
    for _ in range(40):
        sel = z[np.abs(z - m) < win]
        if sel.size < 5:
            break
        new = float(np.median(sel))
        if abs(new - m) < 2e-4:
            return new
        m = new
    return m
