"""Pipes fitted to the utility points of the learned segmentation that no fitted pipe explains.

The pipe search fits cylinders among all trench points and finds about a quarter of the
annotated utility points of the OpenTrench3D captures; the segmentation network marks most of
them. Here each connected group of marked points (2 cm voxels) left after the search's pipes is
fitted with cylinders, one after the other, and a fit is kept only when it looks like a pipe:
60 voxels within 1 cm of its surface that cover a quarter of it over their arc and run, a run
longer than its diameter and an arc of at least 90°.
Each cylinder is the better of two fits: one from the principal axis of the points left, and one
from two-point hypotheses with their surface normals (RANSAC, as in Schnabel et al. 2007), which
finds the pipes of a group that holds several side by side. A cylinder that passes inside other
pipes replaces them when the marked points support it better, and is dropped otherwise; then
only its points on those pipes are explained, and the rest (a pipe that runs on past them) are
fitted again. The marked points no pipe explains yet are then grouped and fitted again, up
to three times. Each pipe is then fitted again to the marked points near its surface, which
corrects the pipes the search fitted to all points. Last, each pipe is cut into pieces of at
most half a metre and replaced by them when a piece fitted again to the marked points near it
fits them better: a sagging or bending pipe or cable is no straight cylinder over its run.
Each pipe is then followed past its ends, a piece at a time, while the marked points there
form a pipe that carries it on and that no other pipe explains, and its run is carried on over
the marked points on its surface that still see it around. Before that, each pipe's axis follows
its marked points in short windows and is carried on past its ends a step at a time; after it,
the marked points left that form long thin tubes (a curved cable) are traced piece by piece. The
pieces that were not fitted again and still continue one another on one cylinder are then
reported as one pipe."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from trenchtwin.core._detection.models import Pipe as DetectedPipe
from trenchtwin.core._detection.pipes import (
    _GATE_SCHEDULE,
    _make_pipe,
    _refine_cylinder,
    _residuals,
)

#: Marked voxels this close belong to one group (2 cm voxels: a gap of one missing voxel).
_LINK_M = 0.045
#: Fits per group: pipes side by side form one group and are fitted one after the other.
_MAX_FITS = 16
#: A group is left after this many fits in a row that are no pipe (10, with 64 fits, covered
#: 0.14 points less of the held-out development captures' annotated pipe points).
_MAX_MISSES = 3
#: Passes over the marked voxels no pipe explains yet (within 3 cm of its surface), regrouped,
#: after the first: a group of a pipe and of what no pipe explains is fitted badly as a whole. On
#: the held-out development captures 1 pass covered 2.92 points more of the annotated pipe points
#: (precision -0.09), 3 passes 3.56 (precision -0.20).
_PASSES = 3
#: Arc a pipe's points must span around its axis (12 sectors of 30°).
_MIN_SECTORS = 3
#: Inlier distance to a cylinder's surface. The voxel centroids average the scan's noise away: on
#: the held-out development captures 1 cm beat 0.75, 1.5 and 2 cm and 2.5 noise sigmas (3.4 cm).
_TOL_M = 0.01
#: Neighbours of a voxel its surface normal is estimated from.
_NORMAL_K = 12
#: RANSAC: hypotheses per fit, partner voxels within this distance, the points each is scored on,
#: and how close a supporting voxel's normal is to the hypothesis' radial direction.
_HYPOTHESES = 300
_PARTNER_M = 0.25
_SCORE_POINTS = 3000
_NORMAL_COS = math.cos(math.radians(35.0))
#: Inliers a pipe needs: 0.024 m² of its surface in 2 cm voxels. Over four analysis seeds of the
#: held-out development captures, 60 instead of 100 covers 1.1-1.2 points more of the annotated
#: pipe points at no lower precision; 16 empty synthetic trenches marked as utility throughout
#: and a real excavation without pipes still give none.
_MIN_VOXELS = 60
#: Share of the surface over its arc and run a pipe's inlier voxels must cover: a cylinder fitted
#: through several thin pipes has a few dense strips on a large surface.
_VOXEL_M = 0.02
_MIN_FILL = 0.25
#: Inliers further apart than this along the axis are separate runs; the largest is kept.
_RUN_GAP_M = 0.3
#: A cylinder that passes inside other pipes replaces them when this many times as many marked
#: voxels lie on its surface as on each of theirs, and is dropped otherwise.
_REPLACE_GAIN = 1.5
#: Each pipe, the search's included, is fitted again to the marked voxels within this distance of
#: its surface along its run, and replaced by that fit when it overlaps the pipe and this many
#: times as many marked voxels lie on its surface.
_REFIT_BAND_M = 0.10
_REFIT_GAIN = 1.1
#: Points this close to the surface of a pipe that beat a fit are explained by that pipe.
_EXPLAINED_M = 0.03
#: Pieces a pipe is cut into at the end, and how many times as many marked voxels a piece fitted
#: again needs on its surface to replace the piece (on the held-out development captures 0.5 m
#: beat 1 and 2 m, and 1.15 beat 1.0 and 1.05).
_PIECE_M = 0.5
_PIECE_GAIN = 1.15
#: A piece of a pipe is not wider than the pipe by more than this: a wider fit is a bend in it.
_PIECE_MAX_WIDER = 1.15
#: Pieces a pipe is followed past each of its ends, at most.
_MAX_STEPS = 10
#: Length at each end of a piece that follows a pipe over which it may touch other pipes.
_JOIN_M = 0.05
#: Last, a pipe's run is carried on past its ends over the marked voxels on its surface, in steps
#: that see the surface over an arc of 120° (4 sectors of 30° with 2 voxels each), for at most
#: 0.5 m, and not into another pipe. On the held-out development captures, carrying it on over
#: every continuing voxel (gaps under 0.3 m) covered 87.3% of the annotated pipe points at 81.6%
#: precision; these steps cover 80.7% at 86.7% (79.7% at 86.7% without).
_EXTEND_STEP_M = 0.1
_EXTEND_STEPS = 5
_EXTEND_SECTORS = 4
#: A pipe's axis then follows its marked voxels: in windows of 15 cm along its run, the circle of
#: its radius moves onto the voxels within 8 cm of its surface, twice over, and the pipe is replaced
#: by the polyline through those centres (straight within 2 cm) when more voxels lie on it.
_FOLLOW_M = 0.15
_FOLLOW_PASSES = 2
_FOLLOW_BAND_M = 0.08
_FOLLOW_MIN_VOXELS = 25
#: The polyline must put this many times as many marked voxels on the surface: without a margin it
#: also moves pipes the marked voxels say nothing about (a network that marks every point).
_FOLLOW_GAIN = 1.02
#: Moving a circle: voxels within a gate that narrows from 5 to 4 cm, at least this many of them.
_CENTRE_MIN_VOXELS = 15
_CENTRE_GATES_M = (0.05, 0.04)
_POLYLINE_M = 0.02
#: A pipe is carried on past its ends in steps of 20 cm while the circle moved onto the voxels
#: ahead shifts under 4 cm and they span 4 sectors of 30°, up to the next pipe.
_TRACK_M = 0.2
_TRACK_STEPS = 15
_TRACK_SHIFT_M = 0.04
_TRACK_SECTORS = 4
#: Half the voxels within 10 cm outside the circle must be on it: a slab touching a pipe past its
#: end also fills a few sectors of the circle, but most of it lies off the circle.
_TRACK_AROUND_M = 0.10
_TRACK_SHARE = 0.5
#: Marked voxels no pipe explains are split along their principal axis until each piece is a
#: tube: 85% of it within 2 cm of a circle over 4 sectors, at least 12 cm and 1.5 radii long. Only
#: tubes off every pipe, in chains (ends within 8 cm, under 60° apart) of at least 30 cm, are kept.
#: A chain's farthest ends must be half its length apart: over the 40 held-out development
#: captures chains span 0.55 to 1 of their length, a zigzag over a flat object in a phone scan of
#: a room 0.41.
_TUBE_MIN_VOXELS = 30
_TUBE_SHARE = 0.85
_TUBE_SECTORS = 4
_TUBE_MIN_M = 0.12
_TUBE_MAX_RADIUS_M = 0.25
_TUBE_SPLITS = 7
#: A tube's sections may bow this far off a straight line (see :func:`_bow`).
_TUBE_BOW_M = 0.01
_CHAIN_MIN_M = 0.3
_CHAIN_SPAN = 0.5
_CHAIN_GAP_M = 0.08
_CHAIN_COS = 0.5
#: pipes whose radii and axes differ by less than this lie on the same cylinder (see :func:`_join`)
_SAME_M = 1e-6
#: A run this short needs this many points: on the OpenTrench3D development captures used to
#: train the network, short runs on few points were most of the fits away from annotated pipes.
_SHORT_RUN_M = 0.4
_SHORT_RUN_MIN_POINTS = 150


def _frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centroid, principal axis, and the horizontal and upward directions across it."""
    centre = points.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov((points - centre).T))
    return _across(centre, vecs[:, -1])


def _across(
    centre: np.ndarray, axis: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``centre``, ``axis``, and the horizontal and upward directions across ``axis``."""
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


def _normals(points: np.ndarray) -> np.ndarray:
    """Unit surface normal of every point, from the covariance of its nearest neighbours."""
    k = min(_NORMAL_K, len(points))
    nb = points[cKDTree(points).query(points, k=k)[1]]
    nb = nb - nb.mean(axis=1, keepdims=True)
    normals: np.ndarray = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))[1][:, :, 0]
    return normals


def _gate(
    x: np.ndarray,
    points: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tol: float,
    min_points: int,
) -> tuple[DetectedPipe | None, np.ndarray]:
    """The pipe of cylinder ``x`` in ``frame`` if it looks like one, and its inliers (the largest
    run of them along the axis)."""
    centre, axis, lateral, up = frame
    rel = points - centre
    u = rel @ axis
    q = np.column_stack([rel @ lateral, rel @ up])
    res = _residuals(x, q, u)
    inl = np.abs(res) < tol
    min_points = max(min_points, _MIN_VOXELS)
    if inl.sum() < min_points:
        return None, inl
    order = np.flatnonzero(inl)[np.argsort(u[inl])]
    runs = np.split(order, np.flatnonzero(np.diff(u[order]) > _RUN_GAP_M) + 1)
    inl = np.zeros(len(points), dtype=bool)
    inl[max(runs, key=len)] = True
    if inl.sum() < min_points:
        return None, inl
    radius = float(x[2])
    run = float(np.ptp(u[inl]))
    if run < max(0.25, 2.0 * radius) or (run < _SHORT_RUN_M and inl.sum() < _SHORT_RUN_MIN_POINTS):
        return None, inl
    angle = np.arctan2(q[inl, 1] - x[1] - x[4] * u[inl], q[inl, 0] - x[0] - x[3] * u[inl])
    sectors = np.bincount(((angle + np.pi) / (np.pi / 6)).astype(int) % 12, minlength=12)
    occupied = int((sectors >= max(3, 0.02 * inl.sum())).sum())
    if occupied < _MIN_SECTORS:
        return None, inl
    if inl.sum() * _VOXEL_M**2 < _MIN_FILL * occupied * (np.pi / 6) * radius * run:
        return None, inl
    _, pipe = _make_pipe(x, q[inl], u[inl], frame, (float(u.min()), float(u.max())))
    pipe.n_inliers = int(inl.sum())
    return pipe, inl


def _fit(
    points: np.ndarray, tol: float, r_bounds: tuple[float, float], min_points: int
) -> tuple[DetectedPipe | None, np.ndarray]:
    """The cylinder along the principal axis of ``points``: its pipe (None if it is no pipe) and
    inlier mask."""
    frame = _frame(points)
    centre, axis, lateral, up = frame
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
        return None, np.zeros(len(points), dtype=bool)
    return _gate(best[1], points, frame, tol, min_points)


def _ransac_fit(
    points: np.ndarray,
    normals: np.ndarray,
    tol: float,
    r_bounds: tuple[float, float],
    min_points: int,
    rng: np.random.Generator,
) -> tuple[DetectedPipe | None, np.ndarray] | None:
    """The best supported two-point cylinder hypothesis, refined: its pipe (None if it is no
    pipe) and inlier mask; None when no hypothesis has ``min_points`` supporting points."""
    n = len(points)
    first = rng.integers(n, size=_HYPOTHESES)
    near = cKDTree(points).query_ball_point(points[first], _PARTNER_M)
    second = np.array([nb[rng.integers(len(nb))] for nb in near])
    ni, nj = normals[first], normals[second]
    d = np.cross(ni, nj)
    sin = np.linalg.norm(d, axis=1)
    ok = sin > 0.25  # normals 15° apart or more: the axis is well defined
    d = d[ok] / sin[ok, None]
    pi, ni, nj = points[first[ok]], ni[ok], nj[ok]
    delta = points[second[ok]] - pi
    delta -= np.einsum("ij,ij->i", delta, d)[:, None] * d
    c = np.einsum("ij,ij->i", ni, nj)
    a, b = np.einsum("ij,ij->i", ni, delta), np.einsum("ij,ij->i", nj, delta)
    t = (a - c * b) / (1.0 - c**2)
    s = c * t - b
    r1, r2 = np.abs(t), np.abs(s)
    radius = 0.5 * (r1 + r2)
    ok = (
        (np.abs(r1 - r2) < np.maximum(tol, 0.15 * radius))
        & (radius >= r_bounds[0])
        & (radius <= r_bounds[1])
    )
    if not ok.any():
        return None
    axes, centres, radius = d[ok], pi[ok] + t[ok, None] * ni[ok], radius[ok]
    sample = rng.choice(n, size=min(n, _SCORE_POINTS), replace=False)
    sp, sn = points[sample], normals[sample]
    rel = sp[None] - centres[:, None]
    radial = rel - np.einsum("hpi,hi->hp", rel, axes)[..., None] * axes[:, None]
    dist = np.linalg.norm(radial, axis=2)
    facing = np.abs(np.einsum("hpi,pi->hp", radial, sn)) > _NORMAL_COS * np.maximum(dist, 1e-9)
    support = ((np.abs(dist - radius[:, None]) < tol) & facing).sum(axis=1)
    best = int(np.argmax(support))
    if support[best] * n / len(sample) < min_points:
        return None
    frame = _across(centres[best], axes[best])
    rel = points - frame[0]
    u = rel @ frame[1]
    q = np.column_stack([rel @ frame[2], rel @ frame[3]])
    x = _refine_cylinder(q, u, (0.0, 0.0, float(radius[best])), tol, r_bounds, 0.0, _GATE_SCHEDULE)
    if x is None:
        return None, np.abs(
            np.linalg.norm(rel - np.outer(u, frame[1]), axis=1) - radius[best]
        ) < tol
    return _gate(x, points, frame, tol, min_points)


def _overlaps(pipe: DetectedPipe, others: list[DetectedPipe]) -> bool:
    """True when ``pipe``'s axis passes inside another pipe (closer than the two radii, within
    the other's run: a pipe that continues where another ends does not overlap it)."""
    start, end = np.asarray(pipe.start), np.asarray(pipe.end)
    samples = start + np.linspace(0.0, 1.0, 21)[:, None] * (end - start)
    for other in others:
        a, b = np.asarray(other.start), np.asarray(other.end)
        run = b - a
        t = (samples - a) @ run / max(float(run @ run), 1e-12)
        gap = np.linalg.norm(samples - (a + t[:, None] * run), axis=1)
        if np.any((t >= 0.0) & (t <= 1.0) & (gap < 0.8 * (pipe.radius + other.radius))):
            return True
    return False


def _near(pipe: DetectedPipe, points: np.ndarray, tol: float) -> np.ndarray:
    """Mask of the points within ``tol`` of ``pipe``'s surface, along its run."""
    start, end = np.asarray(pipe.start), np.asarray(pipe.end)
    run = end - start
    t = (points - start) @ run / max(float(run @ run), 1e-12)
    radial = np.linalg.norm(points - (start + t[:, None] * run), axis=1)
    near: np.ndarray = (t >= 0.0) & (t <= 1.0) & (np.abs(radial - pipe.radius) < tol)
    return near


def _support(pipe: DetectedPipe, points: np.ndarray, tol: float) -> int:
    """Points within ``tol`` of ``pipe``'s surface, along its run."""
    return int(_near(pipe, points, tol).sum())


def segmented_pipes(
    points: np.ndarray,
    found: list[DetectedPipe],
    noise: float,
    min_points: int,
    r_bounds: tuple[float, float],
    keep: Callable[[DetectedPipe], bool] | None = None,
) -> tuple[list[DetectedPipe], list[int]]:
    """Cylinders fitted to marked utility points (2 cm voxels) away from the ``found`` pipes, and
    the indices of the ``found`` pipes they replace. A fit (before it is cut into pieces) is
    dropped when ``keep`` rejects it."""
    tol = _TOL_M
    band = max(0.02, 3.0 * noise)
    free = np.ones(len(points), dtype=bool)
    for pipe in found:
        start, end = np.asarray(pipe.start), np.asarray(pipe.end)
        run = end - start
        t = np.clip((points - start) @ run / max(float(run @ run), 1e-12), 0.0, 1.0)
        free &= np.linalg.norm(points - (start + t[:, None] * run), axis=1) > pipe.radius + band
    pts = points[free]
    rng = np.random.default_rng(0)
    pool, alive, support = list(found), [True] * len(found), [-1] * len(found)
    if len(pts) >= min_points:
        _fit_groups(pts, points, min_points, r_bounds, rng, pool, alive, support, keep)
    if len(points) >= _NORMAL_K:
        normals = _normals(points)
        for i in range(len(pool)):
            near = _near(pool[i], points, _REFIT_BAND_M)
            if not alive[i] or near.sum() < _MIN_VOXELS:
                continue
            fits = [_fit(points[near], tol, r_bounds, min_points)]
            hypothesis = _ransac_fit(points[near], normals[near], tol, r_bounds, min_points, rng)
            if hypothesis is not None:
                fits.append(hypothesis)
            refits = [f[0] for f in fits if f[0] is not None and _overlaps(f[0], [pool[i]])]
            if not refits:
                continue
            if support[i] < 0:
                support[i] = _support(pool[i], points, tol)
            mine = [_support(f, points, tol) for f in refits]
            refit = refits[int(np.argmax(mine))]
            if max(mine) > _REFIT_GAIN * support[i] and (keep is None or keep(refit)):
                alive[i] = False
                pool.append(refit)
                alive.append(True)
                support.append(max(mine))
        for _ in range(_PASSES):
            left = np.ones(len(points), dtype=bool)
            for pipe, kept in zip(pool, alive, strict=True):
                if kept:
                    left &= ~_near(pipe, points, _EXPLAINED_M)
            n = len(pool)
            if left.sum() >= min_points:
                _fit_groups(
                    points[left], points, min_points, r_bounds, rng, pool, alive, support, keep
                )
            if len(pool) == n:
                break
        _fit_pieces(points, normals, r_bounds, min_points, rng, pool, alive)
        _grow(points, normals, r_bounds, min_points, rng, pool, alive)
        for _ in range(_FOLLOW_PASSES):
            _follow(points, pool, alive)
        _extend(points, pool, alive)
        _track(points, pool, alive)
        _tubes(points, pool, alive, r_bounds)
        _join(pool, alive)
    added = [p for p, a in zip(pool[len(found) :], alive[len(found) :], strict=True) if a]
    return added, [i for i in range(len(found)) if not alive[i]]


def _fit_groups(
    pts: np.ndarray,
    points: np.ndarray,
    min_points: int,
    r_bounds: tuple[float, float],
    rng: np.random.Generator,
    pool: list[DetectedPipe],
    alive: list[bool],
    support: list[int],
    keep: Callable[[DetectedPipe], bool] | None,
) -> None:
    """Fit the connected groups of ``pts`` one cylinder after the other, adding each to ``pool``
    unless it overlaps a better supported pipe there (whose ``alive`` flag it clears otherwise).
    ``support`` caches each pipe's marked voxels (``points``) on its surface, -1 until needed."""
    tol = _TOL_M
    pairs = cKDTree(pts).query_pairs(_LINK_M, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(pts),) * 2)
    _, group = connected_components(graph, directed=False)
    sizes = np.bincount(group)
    normals = _normals(pts)
    for g in np.argsort(-sizes):
        if sizes[g] < min_points:
            break
        left = np.flatnonzero(group == g)
        misses = 0
        for _ in range(_MAX_FITS):
            if len(left) < min_points or misses >= _MAX_MISSES:
                break
            fits = [_fit(pts[left], tol, r_bounds, min_points)]
            hypothesis = _ransac_fit(pts[left], normals[left], tol, r_bounds, min_points, rng)
            if hypothesis is not None:
                fits.append(hypothesis)
            pipes = [f for f in fits if f[0] is not None]
            if not pipes:
                if hypothesis is None or not hypothesis[1].any():
                    break
                misses += 1
                left = left[~hypothesis[1]]  # explained by something that is no pipe
                continue
            fitted, inl = max(pipes, key=lambda f: int(f[1].sum()))
            assert fitted is not None
            misses = 0
            hits = [i for i, other in enumerate(pool) if alive[i] and _overlaps(fitted, [other])]
            mine = _support(fitted, points, tol) if hits else 0
            for i in hits:
                if support[i] < 0:
                    support[i] = _support(pool[i], points, tol)
            better = [i for i in hits if not mine > _REPLACE_GAIN * support[i]]
            if not better:
                if keep is None or keep(fitted):
                    for i in hits:
                        alive[i] = False
                    pool.append(fitted)
                    alive.append(True)
                    support.append(mine if hits else -1)
            else:
                explained = np.zeros(len(left), dtype=bool)
                for i in better:
                    explained |= _near(pool[i], pts[left], _EXPLAINED_M)
                if (inl & explained).any():
                    inl = explained
            left = left[~inl]


def _piece(pipe: DetectedPipe, start: np.ndarray, end: np.ndarray) -> DetectedPipe:
    """The part of ``pipe`` between ``start`` and ``end`` on its axis."""
    return DetectedPipe(
        axis_point=(start + end) / 2,
        direction=(end - start) / np.linalg.norm(end - start),
        radius=pipe.radius,
        start=start,
        end=end,
        n_inliers=pipe.n_inliers,
        rms_error=pipe.rms_error,
    )


def _fit_pieces(
    points: np.ndarray,
    normals: np.ndarray,
    r_bounds: tuple[float, float],
    min_points: int,
    rng: np.random.Generator,
    pool: list[DetectedPipe],
    alive: list[bool],
) -> None:
    """Replace each pipe of ``pool`` by its pieces (at most :data:`_PIECE_M` long) when one of
    them, fitted again to the marked voxels near it, fits them better."""
    tol = _TOL_M
    for i in range(len(pool)):
        if not alive[i]:
            continue
        start = np.asarray(pool[i].start, dtype=np.float64)
        end = np.asarray(pool[i].end, dtype=np.float64)
        n = math.ceil(float(np.linalg.norm(end - start)) / _PIECE_M)
        if n < 2:
            continue
        pieces: list[DetectedPipe] = []
        again: list[bool] = []
        refitted = False
        for k in range(n):
            piece = _piece(
                pool[i], start + (end - start) * k / n, start + (end - start) * (k + 1) / n
            )
            best, best_support = piece, _support(piece, points, tol)
            near = _near(piece, points, _REFIT_BAND_M)
            if near.sum() >= _MIN_VOXELS:
                fits = [_fit(points[near], tol, r_bounds, min_points)]
                hypothesis = _ransac_fit(
                    points[near], normals[near], tol, r_bounds, min_points, rng
                )
                if hypothesis is not None:
                    fits.append(hypothesis)
                for fit, _ in fits:
                    if (
                        fit is not None
                        and fit.radius <= _PIECE_MAX_WIDER * pool[i].radius
                        and _overlaps(fit, [piece])
                    ):
                        mine = _support(fit, points, tol)
                        if mine > _PIECE_GAIN * best_support:
                            best, best_support, refitted = fit, mine, True
            pieces.append(best)
            again.append(best is not piece)
        if refitted:
            if 2 * sum(again) >= len(pieces):  # the pieces left keep the width of the others
                width = float(
                    np.median([p.radius for p, a in zip(pieces, again, strict=True) if a])
                )
                pieces = [
                    p if a else replace(p, radius=width) for p, a in zip(pieces, again, strict=True)
                ]
            alive[i] = False
            pool.extend(pieces)
            alive.extend([True] * len(pieces))


def _grow(
    points: np.ndarray,
    normals: np.ndarray,
    r_bounds: tuple[float, float],
    min_points: int,
    rng: np.random.Generator,
    pool: list[DetectedPipe],
    alive: list[bool],
) -> None:
    """Follow each pipe of ``pool`` past both ends: a pipe fitted to the marked voxels near its
    surface carried on for :data:`_PIECE_M` is added when it continues it (passes inside that
    carried-on piece) and overlaps no pipe of ``pool``; the next piece starts where it ends."""
    tol = _TOL_M
    for i in range(len(pool)):
        if not alive[i]:
            continue
        for sign in (1.0, -1.0):
            tip = pool[i]
            heading = sign * (
                np.asarray(tip.end, dtype=np.float64) - np.asarray(tip.start, dtype=np.float64)
            )
            for _ in range(_MAX_STEPS):
                ends = (
                    np.asarray(tip.start, dtype=np.float64),
                    np.asarray(tip.end, dtype=np.float64),
                )
                axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
                axis = axis if float(axis @ heading) >= 0.0 else -axis
                front = max(ends, key=lambda e: float(e @ axis))
                ahead = _piece(tip, front, front + _PIECE_M * axis)
                near = _near(ahead, points, _REFIT_BAND_M)
                if near.sum() < _MIN_VOXELS:
                    break
                fits = [_fit(points[near], tol, r_bounds, min_points)]
                hypothesis = _ransac_fit(
                    points[near], normals[near], tol, r_bounds, min_points, rng
                )
                if hypothesis is not None:
                    fits.append(hypothesis)
                grown = [
                    f
                    for f, _ in fits
                    if f is not None
                    and _overlaps(f, [ahead])
                    and not any(
                        a and _overlaps(_trimmed(f), [other])
                        for other, a in zip(pool, alive, strict=True)
                    )
                ]
                if not grown:
                    break
                tip = max(grown, key=lambda f: f.n_inliers)
                heading = axis
                pool.append(tip)
                alive.append(True)


def _trimmed(pipe: DetectedPipe) -> DetectedPipe:
    """``pipe`` without :data:`_JOIN_M` at each end (where it may touch the pipe it follows)."""
    start, end = np.asarray(pipe.start, dtype=np.float64), np.asarray(pipe.end, dtype=np.float64)
    length = float(np.linalg.norm(end - start))
    cut = min(_JOIN_M, length / 4) / length
    return _piece(pipe, start + cut * (end - start), end - cut * (end - start))


def _centre_on(q: np.ndarray, radius: float) -> np.ndarray | None:
    """Where a circle of ``radius`` starting at the origin settles on the 2-D points ``q``; ``None``
    when too few points stay near it or it leaves :data:`_FOLLOW_BAND_M`."""
    centre = np.zeros(2)
    gate, floor = _CENTRE_GATES_M
    for _ in range(12):
        d = q - centre
        r = np.linalg.norm(d, axis=1) + 1e-9
        res = r - radius
        ok = np.abs(res) < gate
        if ok.sum() < _CENTRE_MIN_VOXELS:
            return None
        j = d[ok] / r[ok, None]
        step = np.linalg.solve(j.T @ j + 0.01 * int(ok.sum()) * np.eye(2), j.T @ res[ok])
        centre += step
        gate = max(floor, gate * 0.85)
        if np.linalg.norm(step) < 1e-4:
            break
    return centre if np.linalg.norm(centre) < _FOLLOW_BAND_M else None


def _polyline(pipe: DetectedPipe, along: np.ndarray, path: np.ndarray) -> list[DetectedPipe]:
    """Pieces of ``pipe`` along ``path`` (stations ``along``), dropping the vertices within
    :data:`_POLYLINE_M` of the line between their neighbours (Douglas-Peucker)."""
    keep, stack = [0, len(path) - 1], [(0, len(path) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        t = (along[a + 1 : b] - along[a]) / (along[b] - along[a])
        off = np.linalg.norm(path[a + 1 : b] - (path[a] + t[:, None] * (path[b] - path[a])), axis=1)
        worst = int(np.argmax(off))
        if off[worst] > _POLYLINE_M:
            m = a + 1 + worst
            keep.append(m)
            stack += [(a, m), (m, b)]
    keep.sort()
    return [
        _piece(pipe, path[a], path[b])
        for a, b in itertools.pairwise(keep)
        if np.linalg.norm(path[b] - path[a]) > 1e-3
    ]


def _follow(points: np.ndarray, pool: list[DetectedPipe], alive: list[bool]) -> None:
    """Replace each pipe of ``pool`` by a polyline through the centres of its marked voxels, in
    windows of :data:`_FOLLOW_M`, when more of them lie on it."""
    for i in range(len(pool)):
        if not alive[i]:
            continue
        pipe = pool[i]
        start = np.asarray(pipe.start, dtype=np.float64)
        end = np.asarray(pipe.end, dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        if length < 1e-3:
            continue
        axis = (end - start) / length
        _, _, lateral, up = _across(start, axis)
        rel = points - start
        u = rel @ axis
        q = np.column_stack([rel @ lateral, rel @ up])
        near = (
            (u >= -0.02)
            & (u <= length + 0.02)
            & (np.abs(np.linalg.norm(q, axis=1) - pipe.radius) < _FOLLOW_BAND_M)
        )
        if near.sum() < _FOLLOW_MIN_VOXELS:
            continue
        edges = np.linspace(0.0, length, max(1, round(length / _FOLLOW_M)) + 1)
        stations: list[float] = []
        centres: list[np.ndarray] = []
        for lo, hi in itertools.pairwise(edges):
            window = near & (u >= lo) & (u < hi)
            if window.sum() < _FOLLOW_MIN_VOXELS:
                continue
            centre = _centre_on(q[window], pipe.radius)
            if centre is not None:
                stations.append(float(lo + hi) / 2)
                centres.append(centre)
        if not centres:
            continue
        along = np.r_[0.0, stations, length]
        offset = np.vstack([centres[0], *centres, centres[-1]])
        path = start + along[:, None] * axis + offset[:, :1] * lateral + offset[:, 1:] * up
        pieces = _polyline(pipe, along, path)
        hit = np.zeros(len(points), dtype=bool)
        for piece in pieces:
            hit |= _near(piece, points, _EXPLAINED_M)
        if pieces and hit.sum() > _FOLLOW_GAIN * _near(pipe, points, _EXPLAINED_M).sum():
            alive[i] = False
            pool.extend(pieces)
            alive.extend([True] * len(pieces))


def _track_step(
    points: np.ndarray,
    left: np.ndarray,
    tip: DetectedPipe,
    heading: np.ndarray,
    others: list[DetectedPipe],
) -> tuple[DetectedPipe | None, bool]:
    """The next piece past ``tip`` along ``heading`` and whether tracking goes on after it. A
    piece must explain some of the voxels ``left``: it would only double a pipe otherwise."""
    ends = (np.asarray(tip.start, dtype=np.float64), np.asarray(tip.end, dtype=np.float64))
    axis = (ends[1] - ends[0]) / np.linalg.norm(ends[1] - ends[0])
    axis = axis if float(axis @ heading) >= 0.0 else -axis
    front = max(ends, key=lambda e: float(e @ axis))
    _, _, lateral, up = _across(front, axis)
    rel = points - front
    u = rel @ axis
    window = (u >= 0.0) & (u < _TRACK_M)
    if window.sum() < _FOLLOW_MIN_VOXELS:
        return None, False
    q = np.column_stack([rel[window] @ lateral, rel[window] @ up])
    on = np.abs(np.linalg.norm(q, axis=1) - tip.radius) < 0.05
    if on.sum() < _FOLLOW_MIN_VOXELS:
        return None, False
    centre = _centre_on(q[on], tip.radius)
    if centre is None or np.linalg.norm(centre) > _TRACK_SHIFT_M:
        return None, False
    d = q[on] - centre
    close = np.abs(np.linalg.norm(d, axis=1) - tip.radius) < 0.02
    around = np.linalg.norm(q, axis=1) < tip.radius + _TRACK_AROUND_M
    if close.sum() < _FOLLOW_MIN_VOXELS or close.sum() < _TRACK_SHARE * around.sum():
        return None, False
    angle = np.arctan2(d[close, 1], d[close, 0])
    sectors = np.bincount(((angle + np.pi) / (np.pi / 6)).astype(int) % 12, minlength=12)
    if int((sectors >= 2).sum()) < _TRACK_SECTORS:
        return None, False
    stop = front + _TRACK_M * axis + centre[0] * lateral + centre[1] * up
    piece = _piece(tip, front, stop)
    if not _overlaps(_trimmed(piece), others):
        enough = _near(piece, left, _EXPLAINED_M).sum() >= _CENTRE_MIN_VOXELS
        return (piece, True) if enough else (None, False)
    for share in (0.75, 0.5):  # up to the pipe ahead, 10 cm at least
        short = _piece(tip, front, front + share * (stop - front))
        if not _overlaps(_trimmed(short), others):
            enough = _near(short, left, _EXPLAINED_M).sum() >= _CENTRE_MIN_VOXELS
            return (short if enough else None), False
    return None, False


def _track(points: np.ndarray, pool: list[DetectedPipe], alive: list[bool]) -> None:
    """Carry each pipe of ``pool`` on past both ends over the marked voxels there, a step at a
    time (see :data:`_TRACK_M`), and add what it gained as a polyline."""
    explained = np.zeros(len(points), dtype=bool)
    for pipe, kept in zip(pool, alive, strict=True):
        if kept:
            explained |= _near(pipe, points, _EXPLAINED_M)
    for i in range(len(pool)):
        if not alive[i]:
            continue
        for sign in (1.0, -1.0):
            tip = pool[i]
            left = points[~explained]
            heading = sign * (np.asarray(tip.end, float) - np.asarray(tip.start, float))
            others = [o for j, (o, a) in enumerate(zip(pool, alive, strict=True)) if a and j != i]
            grown: list[DetectedPipe] = []
            for _ in range(_TRACK_STEPS):
                piece, more = _track_step(points, left, tip, heading, others)
                if piece is not None:
                    grown.append(piece)
                    tip = piece
                    heading = np.asarray(piece.end, float) - np.asarray(piece.start, float)
                if not more:
                    break
            if grown:
                path = np.array([grown[0].start, *(g.end for g in grown)], dtype=np.float64)
                along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
                pieces = _polyline(pool[i], along, path)
                for piece in pieces:
                    explained |= _near(piece, points, _EXPLAINED_M)
                pool.extend(pieces)
                alive.extend([True] * len(pieces))


def _free_circle(q: np.ndarray, r_bounds: tuple[float, float]) -> tuple[np.ndarray, float] | None:
    """Centre and radius of the circle through the 2-D points ``q``, gated, or ``None``."""
    low, high = r_bounds[0], min(r_bounds[1], _TUBE_MAX_RADIUS_M)
    cx, cy, r0 = _circle(q)
    centre = np.array([cx, cy], dtype=np.float64)
    radius = float(np.clip(r0, low, high))
    gate = 0.05
    for _ in range(12):
        d = q - centre
        r = np.linalg.norm(d, axis=1) + 1e-9
        res = r - radius
        ok = np.abs(res) < gate
        if ok.sum() < 12:
            return None
        a = np.column_stack([d[ok] / r[ok, None], np.ones(int(ok.sum()))])
        step = np.linalg.solve(a.T @ a + 1e-3 * int(ok.sum()) * np.eye(3), a.T @ res[ok])
        centre += step[:2]
        radius = float(np.clip(radius + step[2], low, high))
        gate = max(0.025, gate * 0.85)
        if np.linalg.norm(step) < 1e-4:
            break
    return centre, radius


def _bow(u: np.ndarray, q: np.ndarray) -> float:
    """How far the middle third of the 2-D sections ``q`` along ``u`` lies off the line between
    the outer two: a bent thin cable also fits one wide circle, but its sections wander."""
    third = np.digitize(u, np.quantile(u, [1 / 3, 2 / 3]))
    if len(np.unique(third)) < 3:
        return 0.0
    first, middle, last = (q[third == k].mean(axis=0) for k in range(3))
    return float(np.linalg.norm(middle - (first + last) / 2))


def _tube_pieces(
    points: np.ndarray,
    idx: np.ndarray,
    r_bounds: tuple[float, float],
    out: list[DetectedPipe],
    depth: int = 0,
) -> None:
    """Append to ``out`` the tubes of the voxels ``idx``, halving them along their principal axis
    until each piece is one (see :data:`_TUBE_SHARE`)."""
    if len(idx) < _TUBE_MIN_VOXELS or depth > _TUBE_SPLITS:
        return
    x = points[idx]
    middle = x.mean(axis=0)
    vecs = np.linalg.eigh(np.cov((x - middle).T))[1]
    axis, a, b = vecs[:, 2], vecs[:, 1], vecs[:, 0]
    rel = x - middle
    u = rel @ axis
    span = float(np.ptp(u))
    q = np.column_stack([rel @ a, rel @ b])
    circle = _free_circle(q, r_bounds)
    if circle is not None:
        centre, radius = circle
        d = q - centre
        res = np.linalg.norm(d, axis=1) - radius
        close = np.abs(res) < 0.02
        angle = np.arctan2(d[close, 1], d[close, 0])
        sectors = np.bincount(((angle + np.pi) / (np.pi / 6)).astype(int) % 12, minlength=12)
        if (
            close.mean() >= _TUBE_SHARE
            and _bow(u, q) < _TUBE_BOW_M
            and int((sectors >= 2).sum()) >= _TUBE_SECTORS
            and span >= max(_TUBE_MIN_M, 1.5 * radius)
        ):
            base = middle + centre[0] * a + centre[1] * b
            lo, hi = np.percentile(u[close], [1, 99])
            start, end = base + lo * axis, base + hi * axis
            out.append(
                DetectedPipe(
                    axis_point=(start + end) / 2,
                    direction=(end - start) / np.linalg.norm(end - start),
                    radius=radius,
                    start=start,
                    end=end,
                    n_inliers=int(close.sum()),
                    rms_error=float(np.sqrt(np.mean(res[close] ** 2))),
                )
            )
            return
    if span > _TUBE_MIN_M:
        half = np.median(u)
        _tube_pieces(points, idx[u < half], r_bounds, out, depth + 1)
        _tube_pieces(points, idx[u >= half], r_bounds, out, depth + 1)


def _on_a_pipe(tube: DetectedPipe, pipes: list[DetectedPipe]) -> bool:
    """True when the middle of ``tube`` lies inside a pipe or within 6 cm of its surface: the
    voxels there belong to that pipe, and a thin cylinder on them would report a pipe that is not
    there."""
    x = (np.asarray(tube.start, float) + np.asarray(tube.end, float)) / 2
    for other in pipes:
        a = np.asarray(other.start, float)
        run = np.asarray(other.end, float) - a
        squared = float(run @ run)
        if squared < 1e-9:
            continue
        t = float((x - a) @ run / squared)
        if -0.1 <= t <= 1.1 and np.linalg.norm(x - (a + t * run)) < other.radius + 0.06:
            return True
    return False


def _long_chains(tubes: list[DetectedPipe]) -> list[DetectedPipe]:
    """The ``tubes`` in chains at least :data:`_CHAIN_MIN_M` long that run somewhere (see
    :data:`_CHAIN_SPAN`)."""
    if not tubes:
        return []
    starts = np.array([t.start for t in tubes], dtype=np.float64)
    ends = np.array([t.end for t in tubes], dtype=np.float64)
    lengths = np.linalg.norm(ends - starts, axis=1)
    dirs = (ends - starts) / lengths[:, None]
    gap = np.stack(
        [cdist(starts, starts), cdist(starts, ends), cdist(ends, starts), cdist(ends, ends)]
    ).min(axis=0)
    linked = (np.abs(dirs @ dirs.T) >= _CHAIN_COS) & (gap < _CHAIN_GAP_M)
    _, group = connected_components(coo_matrix(linked), directed=False)
    total = np.bincount(group, lengths)
    tips = np.vstack([starts, ends])
    of_tip = np.tile(group, 2)
    span = [float(cdist(tips[of_tip == g], tips[of_tip == g]).max()) for g in range(len(total))]
    return [
        t
        for t, g in zip(tubes, group, strict=True)
        if total[g] >= _CHAIN_MIN_M and span[g] >= _CHAIN_SPAN * total[g]
    ]


def _tubes(
    points: np.ndarray,
    pool: list[DetectedPipe],
    alive: list[bool],
    r_bounds: tuple[float, float],
) -> None:
    """Add to ``pool`` the long thin tubes among the marked voxels no pipe explains."""
    left = np.ones(len(points), dtype=bool)
    pipes = [p for p, a in zip(pool, alive, strict=True) if a]
    for pipe in pipes:
        left &= ~_near(pipe, points, _EXPLAINED_M)
    idx = np.flatnonzero(left)
    if len(idx) < _TUBE_MIN_VOXELS:
        return
    pairs = cKDTree(points[idx]).query_pairs(_LINK_M, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx),) * 2)
    _, group = connected_components(graph, directed=False)
    tubes: list[DetectedPipe] = []
    for g in np.flatnonzero(np.bincount(group) >= _TUBE_MIN_VOXELS):
        _tube_pieces(points, idx[group == g], r_bounds, tubes)
    kept = _long_chains([t for t in tubes if not _on_a_pipe(t, pipes)])
    pool.extend(kept)
    alive.extend([True] * len(kept))


def _extend(points: np.ndarray, pool: list[DetectedPipe], alive: list[bool]) -> None:
    """Replace each pipe of ``pool`` by itself with its run carried on past its ends (see
    :data:`_EXTEND_STEP_M`) where the marked voxels on its surface allow."""
    reach = _EXTEND_STEP_M * _EXTEND_STEPS
    for i in range(len(pool)):
        if not alive[i]:
            continue
        pipe = pool[i]
        start = np.asarray(pipe.start, dtype=np.float64)
        end = np.asarray(pipe.end, dtype=np.float64)
        length = float(np.linalg.norm(end - start))
        axis = (end - start) / length
        rel = points - start
        u = rel @ axis
        radial = rel - np.outer(u, axis)
        on = (np.abs(np.linalg.norm(radial, axis=1) - pipe.radius) < _TOL_M) & (
            ((u < 0.0) & (u >= -reach)) | ((u > length) & (u <= length + reach))
        )
        if not on.any():
            continue
        others = [other for j, other in enumerate(pool) if j != i and alive[j]]
        across = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
        across /= np.linalg.norm(across)
        angle = np.arctan2(radial[on] @ np.cross(axis, across), radial[on] @ across)
        sector = ((angle + np.pi) / (np.pi / 6)).astype(int) % 12
        along = u[on]
        lo, hi = 0.0, length
        for _ in range(_EXTEND_STEPS):
            ahead = _piece(pipe, start + hi * axis, start + (hi + _EXTEND_STEP_M) * axis)
            if not _seen(along, sector, hi, hi + _EXTEND_STEP_M) or _overlaps(ahead, others):
                break
            hi += _EXTEND_STEP_M
        for _ in range(_EXTEND_STEPS):
            ahead = _piece(pipe, start + (lo - _EXTEND_STEP_M) * axis, start + lo * axis)
            if not _seen(along, sector, lo - _EXTEND_STEP_M, lo) or _overlaps(ahead, others):
                break
            lo -= _EXTEND_STEP_M
        if lo < 0.0 or hi > length:
            alive[i] = False
            pool.append(_piece(pipe, start + lo * axis, start + hi * axis))
            alive.append(True)


def _join(pool: list[DetectedPipe], alive: list[bool]) -> None:
    """Replace the pipes of ``pool`` that continue one another on the same cylinder (the
    pieces of a pipe that were not fitted again, see :func:`_fit_pieces`) by one pipe each:
    the surface they cover is the same."""
    joined = True
    while joined:
        joined = False
        for i, j in itertools.combinations(range(len(pool)), 2):
            if alive[i] and alive[j] and (run := _continued(pool[i], pool[j])) is not None:
                alive[i] = alive[j] = False
                pool.append(run)
                alive.append(True)
                joined = True
                break


def _continued(a: DetectedPipe, b: DetectedPipe) -> DetectedPipe | None:
    """``a`` carried on over ``b`` when ``b`` lies on the cylinder of ``a`` and their runs
    touch or overlap; ``None`` otherwise."""
    start = np.asarray(a.start, dtype=np.float64)
    run = np.asarray(a.end, dtype=np.float64) - start
    length = float(np.linalg.norm(run))
    axis = run / length
    ends = np.array([b.start, b.end], dtype=np.float64) - start
    u = ends @ axis
    off = float(np.max(np.linalg.norm(ends - np.outer(u, axis), axis=1)))
    lo, hi = float(np.min(u)), float(np.max(u))
    if abs(a.radius - b.radius) > _SAME_M or off > _SAME_M:
        return None
    if lo > length + _SAME_M or hi < -_SAME_M:
        return None
    return _piece(a, start + min(0.0, lo) * axis, start + max(length, hi) * axis)


def _seen(along: np.ndarray, sector: np.ndarray, lo: float, hi: float) -> bool:
    """True when the surface voxels between ``lo`` and ``hi`` along a pipe fill
    :data:`_EXTEND_SECTORS` sectors with 2 voxels each."""
    step = (along >= lo) & (along < hi)
    return int((np.bincount(sector[step], minlength=12) >= 2).sum()) >= _EXTEND_SECTORS
