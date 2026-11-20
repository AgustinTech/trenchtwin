"""Pipes fitted to the utility points of the learned segmentation that no fitted pipe explains.

The pipe search fits cylinders among all trench points and finds about a quarter of the
annotated utility points of the OpenTrench3D captures; the segmentation network marks most of
them. Here each connected group of marked points (2 cm voxels) left after the search's pipes is
fitted with cylinders, one after the other, and a fit is kept only when it looks like a pipe:
enough points on a tight surface, a run longer than its diameter and an arc of at least 90°.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from trenchtwin.core._legacy.models import Pipe as LegacyPipe
from trenchtwin.core._legacy.pipes import _GATE_SCHEDULE, _make_pipe, _refine_cylinder, _residuals

#: Marked voxels this close belong to one group (2 cm voxels: a gap of one missing voxel).
_LINK_M = 0.045
#: Fits per group: touching pipes form one group and are fitted one after the other.
_MAX_FITS = 4
#: Arc a pipe's points must span around its axis (12 sectors of 30°).
_MIN_SECTORS = 3
#: Share of a group's points the first cylinder must explain to be kept.
_MIN_SHARE = 0.4
_MAX_RMS_M = 0.020
#: A run this short needs this many points: on the OpenTrench3D development captures used to
#: train the network, short runs on few points were most of the fits away from annotated pipes.
_SHORT_RUN_M = 0.4
_SHORT_RUN_MIN_POINTS = 150


def _frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, principal axis, and the horizontal and upward directions across it."""
    centre = points.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((points - centre).T))
    axis = vecs[:, -1]
    lateral = np.cross([0.0, 0.0, 1.0], axis)
    if np.linalg.norm(lateral) < 0.3:  # a steep run: any horizontal direction across it
        lateral = np.cross([1.0, 0.0, 0.0], axis)
    lateral /= np.linalg.norm(lateral)
    up = np.cross(axis, lateral)
    if up[2] < 0:
        lateral, up = -lateral, -up
    return centre, axis, lateral, up


def _circle(q: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) circle through 2-D points: a start for the gated fit."""
    a = np.column_stack([q, np.ones(len(q))])
    sol = np.linalg.lstsq(a, -(q**2).sum(axis=1), rcond=None)[0]
    cx, cy = -sol[0] / 2, -sol[1] / 2
    return float(cx), float(cy), float(np.sqrt(max(cx**2 + cy**2 - sol[2], 1e-6)))


def _fit(
    points: np.ndarray, tol: float, r_bounds: tuple[float, float], min_points: int
) -> tuple[LegacyPipe, np.ndarray] | None:
    """The cylinder of a group of points and its inlier mask, or None if it is no pipe."""
    centre, axis, lateral, up = _frame(points)
    rel = points - centre
    u = rel @ axis
    q = np.column_stack([rel @ lateral, rel @ up])
    # starts from the circle of the whole group and of each half across it: touching pipes form
    # one group, and the whole group's circle alone settles on one cylinder around both
    best: tuple[int, np.ndarray] | None = None
    for part in (
        np.ones(len(q), dtype=bool),
        q[:, 0] < np.median(q[:, 0]),
        q[:, 0] >= np.median(q[:, 0]),
        q[:, 1] < np.median(q[:, 1]),
        q[:, 1] >= np.median(q[:, 1]),
    ):
        cx, cy, r = _circle(q[part])
        start = (cx, cy, float(np.clip(r, *r_bounds)))
        x_try = _refine_cylinder(q, u, start, tol, r_bounds, 0.0, _GATE_SCHEDULE)
        if x_try is not None:
            n = int((np.abs(_residuals(x_try, q, u)) < tol).sum())
            if best is None or n > best[0]:
                best = (n, x_try)
    if best is None:
        return None
    x = best[1]
    res = _residuals(x, q, u)
    inl = np.abs(res) < tol
    if inl.sum() < min_points or float(np.sqrt(np.mean(res[inl] ** 2))) > _MAX_RMS_M:
        return None
    radius = float(x[2])
    run = float(np.ptp(u[inl]))
    if run < max(0.25, 2.0 * radius) or (run < _SHORT_RUN_M and inl.sum() < _SHORT_RUN_MIN_POINTS):
        return None
    angle = np.arctan2(q[inl, 1] - x[1] - x[4] * u[inl], q[inl, 0] - x[0] - x[3] * u[inl])
    sectors = np.bincount(((angle + np.pi) / (np.pi / 6)).astype(int) % 12, minlength=12)
    if (sectors >= max(3, 0.02 * inl.sum())).sum() < _MIN_SECTORS:
        return None
    _, pipe = _make_pipe(
        x, q[inl], u[inl], (centre, axis, lateral, up), (float(u.min()), float(u.max()))
    )
    pipe.n_inliers = int(inl.sum())
    return pipe, inl


def _overlaps(pipe: LegacyPipe, others: list[LegacyPipe]) -> bool:
    """True when ``pipe``'s axis passes inside another pipe (closer than the two radii)."""
    start, end = np.asarray(pipe.start), np.asarray(pipe.end)
    samples = start + np.linspace(0.0, 1.0, 21)[:, None] * (end - start)
    for other in others:
        a, b = np.asarray(other.start), np.asarray(other.end)
        run = b - a
        t = np.clip((samples - a) @ run / max(float(run @ run), 1e-12), 0.0, 1.0)
        gap = np.linalg.norm(samples - (a + t[:, None] * run), axis=1)
        if np.any(gap < 0.8 * (pipe.radius + other.radius)):
            return True
    return False


def segmented_pipes(
    points: np.ndarray,
    found: list[LegacyPipe],
    noise: float,
    min_points: int,
    r_bounds: tuple[float, float],
) -> list[LegacyPipe]:
    """Cylinders fitted to marked utility points (2 cm voxels) away from the ``found`` pipes."""
    tol = max(0.01, 2.5 * noise)
    band = max(0.02, 3.0 * noise)
    free = np.ones(len(points), dtype=bool)
    for pipe in found:
        start, end = np.asarray(pipe.start), np.asarray(pipe.end)
        run = end - start
        t = np.clip((points - start) @ run / max(float(run @ run), 1e-12), 0.0, 1.0)
        free &= np.linalg.norm(points - (start + t[:, None] * run), axis=1) > pipe.radius + band
    pts = points[free]
    if len(pts) < min_points:
        return []
    pairs = cKDTree(pts).query_pairs(_LINK_M, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2)
    _, group = connected_components(graph, directed=False)
    sizes = np.bincount(group)
    out: list[LegacyPipe] = []
    for g in np.argsort(-sizes):
        if sizes[g] < min_points:
            break
        members = pts[group == g]
        for k in range(_MAX_FITS):
            if len(members) < min_points:
                break
            fit = _fit(members, tol, r_bounds, min_points)
            if fit is None:
                break
            pipe, inl = fit
            if k == 0 and inl.mean() < _MIN_SHARE:
                break
            if not _overlaps(pipe, found + out):
                out.append(pipe)
            members = members[~inl]
    return out
