"""Utility parts: the points the segmentation network is sure are utility and that no reported
pipe explains, reported as boxes with a vertical axis.

A cylinder cannot represent everything annotated as utility in a trench: fittings, valve bodies,
covers and other structures on or beside the pipes, or a pipe stretch no cylinder fits. The
points the network gives at least :data:`_SURE` utility probability and that lie farther than
3 cm from every reported pipe's surface (or beyond its run) are grouped (2 cm voxels, 4.5 cm
links); each group of at least :data:`_MIN_VOXELS` voxels gets a box, vertical axis, yawed along
its voxels' principal direction in plan. A box is halved across its longest side while less than
:data:`_MIN_FILL` of its 2 cm cells hold a voxel or less than :data:`_MIN_SURE_SHARE` of the scan
points within 3 cm of it are sure ones; a box still under that share, or whose points there have
a median probability under :data:`_MIN_MEDIAN_PROB`, is dropped. A second round does the same
with :data:`_ALSO` in place of :data:`_SURE` for the points neither a pipe nor a first-round box
explains, so it only adds boxes. When these rules were chosen, on the 40 held-out OpenTrench3D
development captures (the 36,000-step model trained without them) the boxes (1,821, a median of
25.5 per capture) brought the annotated utility points within 3 cm of a reported pipe or box from
85.25 % to 95.62 % at 90.63 % precision, 96.3 % of the points they added being utility. The second
round's 104 boxes added 0.33 points of that recall at the same pooled precision; no capture's
recall got lower, and 7 captures' precision got lower by at most 0.3 points
(``docs/OPENTRENCH3D.md`` has the figures with the current analysis).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_SURE = 0.9  # utility probability a point needs to be part of a box
_ALSO = 0.7  # second round: points this sure that no pipe or first-round box explains
_VOXEL_M = 0.02
_LINK_M = 0.045  # voxels closer than this belong to one group
_MIN_VOXELS = 10
_MIN_FILL = 0.3
_MIN_SURE_SHARE = 0.95
_MIN_MEDIAN_PROB = 0.95  # of the points within 3 cm of a box
_NEAR_M = 0.03  # points this close to a box count as within it

#: centre, axes (rows: along, across, up), size and the number of points a box was built from
Box = tuple[np.ndarray, np.ndarray, np.ndarray, int]


def part_boxes(xyz: np.ndarray, prob: np.ndarray, explained: np.ndarray) -> list[Box]:
    """Boxes around the points of ``xyz`` (N, 3) with utility probability ``prob`` of at least
    :data:`_SURE` that ``explained`` (a mask of the points near a reported pipe, for every point
    of at least :data:`_ALSO`) leaves out; then, with :data:`_ALSO` in place of :data:`_SURE`,
    boxes around the points neither a pipe nor those boxes explain (the first boxes stay)."""
    boxes = _boxes(xyz, prob, explained, _SURE)
    rest = np.flatnonzero((prob >= _ALSO) & ~explained)
    covered = explained.copy()
    covered[rest[_within(xyz[rest], boxes)]] = True
    return boxes + _boxes(xyz, prob, covered, _ALSO)


def _within(xyz: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Mask of the points within 3 cm of any of ``boxes``."""
    out = np.zeros(len(xyz), dtype=bool)
    if not boxes or not len(xyz):
        return out
    # only the points in the ball around a box can be within 3 cm of it
    reach = [float(np.linalg.norm(size / 2 + _NEAR_M)) for _, _, size, _ in boxes]
    balls = cKDTree(xyz).query_ball_point(np.array([b[0] for b in boxes]), reach)
    for (centre, axes, size, _), ball in zip(boxes, balls, strict=True):
        near = np.asarray(ball, dtype=np.int64)
        out[near[np.all(np.abs((xyz[near] - centre) @ axes.T) <= size / 2 + _NEAR_M, axis=1)]] = (
            True
        )
    return out


def _boxes(xyz: np.ndarray, prob: np.ndarray, explained: np.ndarray, sure_at: float) -> list[Box]:
    """One round of :func:`part_boxes`: points count as sure from ``sure_at``."""
    sure = prob >= sure_at
    left = sure & ~explained
    if left.sum() < _MIN_VOXELS:
        return []
    pts = xyz[left]
    key = np.floor((pts - pts.min(axis=0)) / _VOXEL_M).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    vox = np.stack([np.bincount(inv, pts[:, i]) for i in range(3)], axis=1) / cnt[:, None]
    vox = np.column_stack([vox, cnt])  # the voxel's point count rides along
    pairs = cKDTree(vox[:, :3]).query_pairs(_LINK_M, output_type="ndarray")
    group = connected_components(
        coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(vox),) * 2),
        directed=False,
    )[1]
    order = np.argsort(xyz[:, 0], kind="stable")
    xs = xyz[order, 0]
    boxes: list[Box] = []
    for k in np.unique(group):
        members = vox[group == k]
        if len(members) < _MIN_VOXELS:
            continue
        lo, hi = members[:, :3].min(axis=0), members[:, :3].max(axis=0)
        # a yawed box of these voxels reaches past their plan extent by up to half the other
        # side (a triangle's box at 45 degrees), 0.1 m more covers its padding and 3 cm
        pad = 0.1 + np.r_[(hi - lo)[1::-1] / 2, 0.0]
        lo, hi = lo - pad, hi + pad
        near = order[np.searchsorted(xs, lo[0]) : np.searchsorted(xs, hi[0], side="right")]
        near = near[np.all((xyz[near, 1:] >= lo[1:]) & (xyz[near, 1:] <= hi[1:]), axis=1)]
        boxes += _split(members, xyz[near], prob[near], sure_at)
    return boxes


def _split(vox: np.ndarray, xyz: np.ndarray, prob: np.ndarray, sure_at: float) -> list[Box]:
    """Boxes of one group of voxels (rows: centre, point count; see :func:`part_boxes`); ``xyz``
    and ``prob`` are the scan points around it and their utility probability."""
    sure = prob >= sure_at
    tree = cKDTree(xyz)
    out: list[Box] = []
    stack = [vox]
    while stack:
        v = stack.pop()
        axes = _axes(v[:, :3])
        q = v[:, :3] @ axes.T
        lo, hi = q.min(axis=0) - _VOXEL_M / 2, q.max(axis=0) + _VOXEL_M / 2
        cells = float(np.prod(np.maximum((hi - lo) / _VOXEL_M, 1.0)))
        # the points within 3 cm of the box, among those in the ball around it
        reach = float(np.linalg.norm((hi - lo) / 2 + _NEAR_M))
        ball = np.asarray(tree.query_ball_point(axes.T @ ((lo + hi) / 2), reach), dtype=np.int64)
        qq = xyz[ball] @ axes.T
        within = ball[np.all((qq >= lo - _NEAR_M) & (qq <= hi + _NEAR_M), axis=1)]
        share = float(sure[within].mean()) if len(within) else 0.0
        if (len(v) / cells < _MIN_FILL or share < _MIN_SURE_SHARE) and len(v) >= 2 * _MIN_VOXELS:
            k = int(np.argmax(hi - lo))
            first = q[:, k] <= np.median(q[:, k])
            if 0 < first.sum() < len(v):
                stack += [v[first], v[~first]]
                continue
        if share >= _MIN_SURE_SHARE and np.median(prob[within]) >= _MIN_MEDIAN_PROB:
            out.append((axes.T @ ((lo + hi) / 2), axes, hi - lo, int(v[:, 3].sum())))
    return out


def _axes(v: np.ndarray) -> np.ndarray:
    """Rows: the voxels' principal direction in plan (x >= 0), the horizontal one across it, up."""
    along = np.array([1.0, 0.0])
    if len(v) > 2:
        along = np.linalg.eigh(np.cov((v[:, :2] - v[:, :2].mean(axis=0)).T))[1][:, 1]
    if along[0] < 0 or (along[0] == 0 and along[1] < 0):
        along = -along
    return np.array([[along[0], along[1], 0.0], [-along[1], along[0], 0.0], [0.0, 0.0, 1.0]])
