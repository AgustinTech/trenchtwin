"""Ground around a trench: a plane plus a smooth height field, so non-flat ground is followed.

A phone scan frames the trench closely, and the ground around it is seldom one plane: one bank
lies decimetres above the other, the surface bends, a heap rises beside the rim. In such scans the
ground scattered 48-92 mm about one fitted plane against 9-22 mm of scan noise, and points were
taken for ground or for trench wrongly.

:class:`GroundSurface` is a least-squares plane plus a height field above it on a regular grid,
smoothed by its bending energy (a thin-plate penalty on second differences). Bending energy is
zero for a plane, so a planar ground is kept planar, and where there is no ground (over the
trench) the field is filled smoothly from the ground around it. Before the trench is known, the
ground is sought on the upper surface of the scan closed over 2 m, which spans a trench at the
height of its rims however much of the scan it fills (:func:`envelope_ground`). Every fit is a
linear solve on the points as given: no random sampling, so the same cloud always gives the same
ground.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve

__all__ = ["GroundSurface", "envelope_ground", "fit_ground"]

#: Side (m) of the height-field cells; enlarged when the grid would exceed _MAX_CELLS.
_FIELD_CELL_M = 0.2
_MAX_CELLS = 10_000
#: The upper surface is read in finer cells, with about this many points each (their side
#: clipped to _FINE_CELL_M), so a wall or the face of a bank is told from the ground beside it.
_FINE_CELL_POINTS = 12.0
_FINE_CELL_M = (0.05, 0.25)
#: A fine cell whose heights span more than this (m, 10-90 %) holds a wall or a steep face,
#: not ground: its top lies above most of its points.
_FACE_SPREAD_M = 0.15
#: Bending length (m): ground relief over shorter distances is smoothed out.
_BEND_M = 0.1
#: Points a cell needs to hold a ground height.
_MIN_CELL_POINTS = 3
#: Upper surface of a cell: this quantile of its heights (the floor of a cell on a wall, the
#: ground of a cell on the rim).
_TOP_QUANTILE = 0.9
#: A cell this far (m) below the upper envelope is not ground, or this fraction of the depth
#: of the deepest cells when that is more (a lower bank beside a high one stays ground).
_ENVELOPE_DROP_M = 0.3
_ENVELOPE_DROP_DEPTH = 0.25
_DEEP_QUANTILE = 98.0
_ENVELOPE_ITERS = 4
#: The first plane is fitted to the upper surface closed over a disk of this radius (m): a
#: trench, a bench or a pit narrower than about twice this is spanned at the height of its rims,
#: however much of the scan it fills.
_UPPER_RADIUS_M = 2.0
#: The height field is kept only when the ground scatters about the plane by this factor more
#: than about the field: on a planar ground (synthetic scenes) the two agree and the plane is
#: kept exactly.
_RELIEF_RATIO = 1.25


def _mad_sigma(x: np.ndarray) -> float:
    """Robust standard deviation (1.4826 * MAD); 0 for an empty array."""
    if x.size == 0:
        return 0.0
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


@dataclass(frozen=True, slots=True)
class GroundSurface:
    """Ground height ``z = a x + b y + c + field(x, y)``.

    ``grid`` holds the field at the cell centres ``(x0 + (i + 0.5) cell, y0 + (j + 0.5) cell)``
    and is interpolated bilinearly (held constant beyond the outer centres); ``None`` is a
    plane.
    """

    a: float
    b: float
    c: float
    x0: float = 0.0
    y0: float = 0.0
    cell: float = 1.0
    grid: np.ndarray | None = None

    @property
    def is_plane(self) -> bool:
        """True when the surface is the plane alone."""
        return self.grid is None

    def plane_z(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Height of the plane part at ``(x, y)``."""
        return np.asarray(self.a * np.asarray(x) + self.b * np.asarray(y) + self.c)

    def field(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Height of the surface above its plane at ``(x, y)``."""
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if self.grid is None:
            return np.zeros(np.broadcast(x, y).shape)
        g = self.grid
        nx, ny = g.shape
        fx = np.clip((x - self.x0) / self.cell - 0.5, 0.0, nx - 1.0)
        fy = np.clip((y - self.y0) / self.cell - 0.5, 0.0, ny - 1.0)
        i0 = np.minimum(fx.astype(np.intp), max(nx - 2, 0))
        j0 = np.minimum(fy.astype(np.intp), max(ny - 2, 0))
        i1, j1 = np.minimum(i0 + 1, nx - 1), np.minimum(j0 + 1, ny - 1)
        tx, ty = fx - i0, fy - j0
        return np.asarray(
            (1 - tx) * ((1 - ty) * g[i0, j0] + ty * g[i0, j1])
            + tx * ((1 - ty) * g[i1, j0] + ty * g[i1, j1])
        )

    def z_at(self, x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        """Ground height at ``(x, y)``."""
        z = self.plane_z(x, y)
        return z if self.grid is None else np.asarray(z + self.field(x, y))

    def depth(self, xyz: np.ndarray) -> np.ndarray:
        """Depth of points below the ground, measured square to its plane (positive below).

        For a plane this is minus the signed distance to it.
        """
        p = np.asarray(xyz, dtype=np.float64)
        return np.asarray(
            (self.z_at(p[:, 0], p[:, 1]) - p[:, 2]) / math.sqrt(1.0 + self.a**2 + self.b**2)
        )

    def shifted(self, offset: np.ndarray) -> GroundSurface:
        """The same surface in coordinates moved by ``offset`` (``new = old + offset``)."""
        ox, oy, oz = (float(v) for v in offset)
        return GroundSurface(
            a=self.a,
            b=self.b,
            c=self.c + oz - self.a * ox - self.b * oy,
            x0=self.x0 + ox,
            y0=self.y0 + oy,
            cell=self.cell,
            grid=self.grid,
        )


@dataclass(frozen=True, slots=True)
class _Grid:
    x0: float
    y0: float
    cell: float
    nx: int
    ny: int

    @classmethod
    def around(cls, xy: np.ndarray, *, fine: bool = False) -> _Grid:
        """The field grid over ``xy``, or with ``fine`` the density-adaptive finer one."""
        lo = xy.min(axis=0)
        span = xy.max(axis=0) - lo
        cell = max(_FIELD_CELL_M, math.sqrt(float(span[0] * span[1]) / _MAX_CELLS) + 1e-9)
        if fine:
            # never coarser than the field (a cloud in the wrong units is sparse at any scale)
            probe = cell
            ij = np.floor((xy - lo) / probe).astype(np.int64)
            occupied = np.unique(ij[:, 0] * (int(ij[:, 1].max()) + 1) + ij[:, 1]).size
            density = len(xy) / (occupied * probe * probe)
            hi = max(_FINE_CELL_M[1], cell)
            cell = float(np.clip(math.sqrt(_FINE_CELL_POINTS / density), _FINE_CELL_M[0], hi))
        return cls(
            float(lo[0]), float(lo[1]), cell, int(span[0] / cell) + 1, int(span[1] / cell) + 1
        )

    def ids(self, xy: np.ndarray) -> np.ndarray:
        i = np.clip(((xy[:, 0] - self.x0) / self.cell).astype(np.intp), 0, self.nx - 1)
        j = np.clip(((xy[:, 1] - self.y0) / self.cell).astype(np.intp), 0, self.ny - 1)
        return np.asarray(i * self.ny + j)

    def centres(self, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.x0 + (ids // self.ny + 0.5) * self.cell,
            self.y0 + (ids % self.ny + 0.5) * self.cell,
        )

    def surface(self, plane: tuple[float, float, float], grid: np.ndarray | None) -> GroundSurface:
        return GroundSurface(*plane, x0=self.x0, y0=self.y0, cell=self.cell, grid=grid)


def _cell_quantiles(
    ids: np.ndarray, values: np.ndarray, qs: tuple[float, ...], min_count: int = _MIN_CELL_POINTS
) -> tuple[np.ndarray, list[np.ndarray]]:
    """``(cells, [quantile q of values per cell for q in qs])`` for cells with enough points."""
    lo = float(values.min())
    # one sort on cell, then value (the key keeps both exactly: values span less than one cell)
    order = np.argsort(ids * (float(values.max()) - lo + 1.0) + (values - lo))
    cells, start, count = np.unique(ids[order], return_index=True, return_counts=True)
    ok = count >= min_count
    picked = values[order]
    out = [picked[start[ok] + np.floor(q * (count[ok] - 1)).astype(np.intp)] for q in qs]
    return cells[ok], out


def _difference(n: int, order: int) -> sparse.csr_matrix:
    """Forward difference operator of ``order`` 1 or 2 on ``n`` samples."""
    if n <= order:
        return sparse.csr_matrix((0, n))
    coef = [-1.0, 1.0] if order == 1 else [1.0, -2.0, 1.0]
    return sparse.diags(coef, list(range(order + 1)), shape=(n - order, n), format="csr")


def _bending(nx: int, ny: int) -> sparse.csr_matrix:
    """Thin-plate bending energy ``g' K g`` of a grid ``g`` (x-major), zero for a plane."""
    ix, iy = sparse.identity(nx, format="csr"), sparse.identity(ny, format="csr")
    dxx = sparse.kron(_difference(nx, 2), iy)
    dyy = sparse.kron(ix, _difference(ny, 2))
    dxy = sparse.kron(_difference(nx, 1), _difference(ny, 1))
    return sparse.csr_matrix(dxx.T @ dxx + dyy.T @ dyy + 2.0 * (dxy.T @ dxy))


def _smooth_field(grid: _Grid, cells: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Field on the whole grid through ``values`` at ``cells``, smoothed by bending energy."""
    n = grid.nx * grid.ny
    w = np.zeros(n)
    w[cells] = 1.0
    rhs = np.zeros(n)
    rhs[cells] = values
    lam = (_BEND_M / grid.cell) ** 4
    # the tiny ridge only fixes the field far from all data (it keeps the plane there)
    a = sparse.diags(w + 1e-9) + lam * _bending(grid.nx, grid.ny)
    return np.asarray(spsolve(sparse.csc_matrix(a), rhs)).reshape(grid.nx, grid.ny)


def _plane(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """Least-squares plane ``z = a x + b y + c`` (coordinates recentred for conditioning)."""
    mx, my, mz = float(x.mean()), float(y.mean()), float(z.mean())
    dx, dy, dz = x - mx, y - my, z - mz
    m = np.array([[dx @ dx, dx @ dy], [dx @ dy, dy @ dy]])
    if abs(float(np.linalg.det(m))) < 1e-12:
        return 0.0, 0.0, mz
    a, b = np.linalg.solve(m, np.array([dx @ dz, dy @ dz]))
    return float(a), float(b), float(mz - a * mx - b * my)


def _upper(grid: _Grid, x: np.ndarray, y: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Mask of the cells (centres ``x``, ``y``, upper heights ``top``) within
    :data:`_ENVELOPE_DROP_M` of the upper surface: the highest top in each cell of ``grid``,
    closed (dilated, then eroded) with a disk of radius :data:`_UPPER_RADIUS_M`. A closing keeps
    planes, steps and rises and fills the depressions narrower than the disk."""
    ids = grid.ids(np.column_stack([x, y]))
    heights = np.full(grid.nx * grid.ny, -np.inf)
    np.maximum.at(heights, ids, top)
    r = max(1, round(_UPPER_RADIUS_M / grid.cell))
    i, j = np.mgrid[-r : r + 1, -r : r + 1]
    disk = i**2 + j**2 <= r * r
    grown = ndimage.maximum_filter(
        heights.reshape(grid.nx, grid.ny), footprint=disk, mode="constant", cval=-np.inf
    )
    grown[~np.isfinite(grown)] = np.inf  # no cell within reach: no bound there
    closed = ndimage.minimum_filter(grown, footprint=disk, mode="constant", cval=np.inf)
    return np.asarray(top >= closed.ravel()[ids] - _ENVELOPE_DROP_M)


def envelope_ground(p: np.ndarray, *, planar: bool = False) -> tuple[GroundSurface, float]:
    """Ground of a scan before the trench is known: the upper surface without the trench.

    The upper surface of small cells (:data:`_TOP_QUANTILE` of their heights; cells spanning
    over :data:`_FACE_SPREAD_M` in height hold a wall or the face of a bank, not ground) is
    fitted with a plane, then with the smooth field; cells deeper below the fit than
    :data:`_ENVELOPE_DROP_M`, or :data:`_ENVELOPE_DROP_DEPTH` of the depth of the deepest cells
    (a floor), are dropped and the fit repeated, so the trench is bridged by the ground on
    either side of it, whichever is higher. The first plane is fitted to the cells near the
    upper surface closed over :data:`_UPPER_RADIUS_M` (:func:`_upper`): in a scan mostly of the
    trench, or with a bench seen to the edge of the scan, the cells of the floor or the bench
    outnumber those of the rims and tilted it through the trench. ``planar`` stops at the plane.
    Returns the surface and the robust noise of the points about it.

    Raises:
        ValueError: fewer than three cells hold enough points.
    """
    fine = _Grid.around(p[:, :2], fine=True)
    ids = fine.ids(p[:, :2])
    cells, (top, bottom) = _cell_quantiles(ids, p[:, 2], (_TOP_QUANTILE, 1.0 - _TOP_QUANTILE))
    if len(cells) < 3:
        raise ValueError("no ground found: too few occupied cells")
    flat = top - bottom <= _FACE_SPREAD_M
    if int(flat.sum()) < 0.5 * len(flat):  # no surface to tell walls from: use every cell
        flat[:] = True
    cx, cy = fine.centres(cells)
    coarse = _Grid.around(p[:, :2])
    cid = coarse.ids(np.column_stack([cx, cy]))
    keep = flat.copy()
    upper = _upper(coarse, cx[flat], cy[flat], top[flat])
    if int(upper.sum()) >= 3:
        keep[np.flatnonzero(flat)[~upper]] = False
    plane = _plane(cx[keep], cy[keep], top[keep])
    drop = _ENVELOPE_DROP_M
    for _ in range(_ENVELOPE_ITERS):
        below = (plane[0] * cx + plane[1] * cy + plane[2]) - top
        drop = max(
            _ENVELOPE_DROP_M, _ENVELOPE_DROP_DEPTH * float(np.percentile(below, _DEEP_QUANTILE))
        )
        new = (below <= drop) & flat
        if np.array_equal(new, keep) or int(new.sum()) < 3:
            break
        keep = new
        plane = _plane(cx[keep], cy[keep], top[keep])
    surface = coarse.surface(plane, None)
    rel = top - surface.plane_z(cx, cy)
    for _ in range(0 if planar else _ENVELOPE_ITERS):
        data, (value,) = _cell_quantiles(cid[keep], rel[keep], (0.5,), 1)
        surface = coarse.surface(plane, _smooth_field(coarse, data, value))
        new = keep & (top - surface.z_at(cx, cy) >= -drop)
        if np.array_equal(new, keep) or int(new.sum()) < 3:
            break
        keep = new
    res = p[:, 2] - surface.z_at(p[:, 0], p[:, 1])
    near = np.abs(res) < 0.12
    return surface, max(_mad_sigma(res[near]), 1e-4)


def fit_ground(
    p: np.ndarray, ground: np.ndarray, *, planar: bool = False
) -> tuple[GroundSurface, float]:
    """Ground surface through the ground points ``p[ground]`` (the rim around a trench).

    A least-squares plane, plus the smooth field of the cell medians about it when the ground
    scatters about the plane by over :data:`_RELIEF_RATIO` times more than about the field
    (never with ``planar``).
    Returns the surface and the robust spread of the ground points about the plane: relief
    included, so it still tells a rough site from a smooth one.
    """
    g = p[ground]
    plane = _plane(g[:, 0], g[:, 1], g[:, 2])
    surface = GroundSurface(*plane)
    res = g[:, 2] - surface.plane_z(g[:, 0], g[:, 1])
    sigma_plane = max(_mad_sigma(res), 1e-4)
    grid = _Grid.around(p[:, :2])
    ids = grid.ids(g[:, :2])
    cells, (med,) = _cell_quantiles(ids, res, (0.5,))
    if planar or len(cells) < 3:
        return surface, sigma_plane
    curved = grid.surface(plane, _smooth_field(grid, cells, med))
    sigma_field = max(_mad_sigma(g[:, 2] - curved.z_at(g[:, 0], g[:, 1])), 1e-4)
    return (curved if sigma_plane > _RELIEF_RATIO * sigma_field else surface), sigma_plane
