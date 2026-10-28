"""Georeferencing: fit and apply a local-to-map transform from surveyed control points.

TrenchTwin works in the scan's own local frame (metres, z up).  A :class:`Georef` places that
frame on a projected map grid (for example ETRS89 / UTM zone 32N, ``EPSG:25832``) with a rotation
about the vertical axis, an isotropic scale (1.0 for a metric scan) and a translation::

    E = origin_e + scale * (cos(t) * x - sin(t) * y)
    N = origin_n + scale * (sin(t) * x + cos(t) * y)
    H = origin_z + scale * z

``t = rotation_deg`` is the angle of the local +x axis measured counter-clockwise from grid east
(map +E).  This is the convention of the ``origin`` / ``rotation_deg`` arguments of
:func:`trenchtwin.export.export_dxf` and :func:`trenchtwin.export.export_geojson`, so
``export_dxf(result, path, **georef.export_kwargs())`` places the plan view on the map.

:func:`fit_similarity_2d` estimates the transform from two or more control points (the same
physical points measured in the local frame and on the map) with the Umeyama (1991) least-squares
solution restricted to proper rotations, so a mirrored (left-handed) fit is never returned.
By default the scale is held at 1.0 because phone LiDAR scans are metric; with the scale fixed,
the residual of two control points is a genuine check of their measured distance.

Only numpy and pydantic are used: no ``pyproj``.  There is no datum shift, no map projection and
no geoid model here; see ``docs/GEOREFERENCING.md`` for what that means in practice.  All
functions are pure and deterministic.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict, Field, field_validator

__all__ = [
    "DEFAULT_CRS",
    "ControlPoints",
    "Georef",
    "fit_similarity_2d",
    "load_control_points",
    "map_twin_arrays",
]

#: Label used when the caller does not name a CRS; matches the default of the exporters.
DEFAULT_CRS = "EPSG:25832"

# A scale within this relative distance of 1.0 is treated as "rigid" (1e-9 of 100 m is 0.1 um).
_RIGID_TOL = 1e-9

# Upper bound on rows read from a control-point file (a site has a handful, not thousands).
_MAX_CONTROL_POINTS = 1000

_QUARTER_TURNS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))


def _cos_sin(rotation_deg: float) -> tuple[float, float]:
    """cos and sin of an angle in degrees, exact at multiples of 90 degrees."""
    reduced = math.fmod(rotation_deg, 360.0)  # exact, keeps the argument small
    quarter = reduced / 90.0
    if quarter == round(quarter):
        return _QUARTER_TURNS[int(round(quarter)) % 4]
    angle = math.radians(reduced)
    return math.cos(angle), math.sin(angle)


def _positions(values: ArrayLike, name: str) -> np.ndarray:
    """Float64 array whose last axis holds (x, y) or (x, y, z); never aliases the input."""
    arr = np.array(values, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] not in (2, 3):
        raise ValueError(
            f"{name} must have a last axis of length 2 (x, y) or 3 (x, y, z), got shape {arr.shape}"
        )
    return arr


class Georef(BaseModel):
    """Local-to-map similarity transform (rotation about z, isotropic scale, translation).

    Attributes:
        crs: Free-text label of the map coordinate system, e.g. ``"EPSG:25832"``.  It is only
            carried along; nothing here reprojects or validates it.
        origin_e: Map easting of local ``(0, 0)`` in metres.
        origin_n: Map northing of local ``(0, 0)`` in metres.
        origin_z: Map height of local ``z = 0`` in metres, in whatever vertical datum the
            control heights used.  No geoid conversion is applied.
        rotation_deg: Angle of the local +x axis counter-clockwise from grid east, in degrees.
        scale: Isotropic scale local -> map (applies to x, y and z); 1.0 for a metric scan.
        n_control_points: Number of control points used by the fit (None for a hand-built one).
        residual_rms_m: Horizontal RMS of the control-point residuals ``map - to_map(local)``.
        residual_max_m: Largest horizontal residual of a single control point.
        height_rms_m: RMS disagreement of the control heights (None if no heights were given).
        scale_estimate: Free (unconstrained) Umeyama scale of the fit, a scale diagnostic that is
            reported even when the transform itself uses ``scale = 1``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    crs: str = DEFAULT_CRS
    origin_e: float = Field(allow_inf_nan=False)
    origin_n: float = Field(allow_inf_nan=False)
    origin_z: float = Field(default=0.0, allow_inf_nan=False)
    rotation_deg: float = Field(default=0.0, allow_inf_nan=False)
    scale: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    n_control_points: int | None = Field(default=None, ge=0)
    residual_rms_m: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    residual_max_m: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    height_rms_m: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    scale_estimate: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)

    @field_validator("crs")
    @classmethod
    def _crs_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("crs must be a non-empty label such as 'EPSG:25832'")
        return value

    # ------------------------------------------------------------------ derived quantities
    @property
    def is_rigid(self) -> bool:
        """Whether the scale is 1 (within 1e-9), i.e. the exporters can represent the transform."""
        return abs(self.scale - 1.0) <= _RIGID_TOL

    @property
    def local_x_azimuth_deg(self) -> float:
        """Grid azimuth of the local +x axis in [0, 360): clockwise from grid north (map +N).

        This is a grid bearing (relative to the map grid), not a true-north or magnetic one.
        """
        return (90.0 - self.rotation_deg) % 360.0

    def rotation_matrix(self) -> np.ndarray:
        """The 2x2 matrix ``[[c, -s], [s, c]]`` for ``rotation_deg`` (no scale)."""
        c, s = _cos_sin(self.rotation_deg)
        return np.array([[c, -s], [s, c]])

    # ------------------------------------------------------------------ point transforms
    def to_map(self, points: ArrayLike) -> np.ndarray:
        """Transform local positions to map coordinates.

        Args:
            points: Array whose last axis is ``(x, y)`` or ``(x, y, z)``, any leading shape.
                Converted to float64 before the origin is added, so float32 input does not
                cost precision at UTM magnitudes.

        Returns:
            New float64 array of the same shape.  With a third column the height becomes
            ``origin_z + scale * z``; with two columns only the plan position is returned.
        """
        arr = _positions(points, "points")
        c, s = _cos_sin(self.rotation_deg)
        x, y = arr[..., 0], arr[..., 1]
        out = np.empty_like(arr)
        out[..., 0] = self.origin_e + self.scale * (c * x - s * y)
        out[..., 1] = self.origin_n + self.scale * (s * x + c * y)
        if arr.shape[-1] == 3:
            out[..., 2] = self.origin_z + self.scale * arr[..., 2]
        return out

    def to_local(self, points: ArrayLike) -> np.ndarray:
        """Inverse of :meth:`to_map`: map ``(E, N[, H])`` positions to the local frame."""
        arr = _positions(points, "points")
        c, s = _cos_sin(self.rotation_deg)
        # Subtract the origin first: both are large and close, so the difference is exact.
        dx = (arr[..., 0] - self.origin_e) / self.scale
        dy = (arr[..., 1] - self.origin_n) / self.scale
        out = np.empty_like(arr)
        out[..., 0] = c * dx + s * dy
        out[..., 1] = -s * dx + c * dy
        if arr.shape[-1] == 3:
            out[..., 2] = (arr[..., 2] - self.origin_z) / self.scale
        return out

    def directions_to_map(self, vectors: ArrayLike) -> np.ndarray:
        """Rotate direction vectors (e.g. pipe axes) into the map frame.

        Rotation about z only: no translation, and no scale so unit vectors stay unit vectors.
        The z component is unchanged.  Last axis is ``(dx, dy)`` or ``(dx, dy, dz)``.
        """
        arr = _positions(vectors, "vectors")
        c, s = _cos_sin(self.rotation_deg)
        out = arr.copy()
        out[..., 0] = c * arr[..., 0] - s * arr[..., 1]
        out[..., 1] = s * arr[..., 0] + c * arr[..., 1]
        return out

    def directions_to_local(self, vectors: ArrayLike) -> np.ndarray:
        """Inverse of :meth:`directions_to_map`."""
        arr = _positions(vectors, "vectors")
        c, s = _cos_sin(self.rotation_deg)
        out = arr.copy()
        out[..., 0] = c * arr[..., 0] + s * arr[..., 1]
        out[..., 1] = -s * arr[..., 0] + c * arr[..., 1]
        return out

    def height_to_map(self, z: ArrayLike) -> np.ndarray:
        """Local heights (scalar or array) to map heights: ``origin_z + scale * z``."""
        return self.origin_z + self.scale * np.asarray(z, dtype=np.float64)

    def height_to_local(self, h: ArrayLike) -> np.ndarray:
        """Map heights (scalar or array) to local heights."""
        return (np.asarray(h, dtype=np.float64) - self.origin_z) / self.scale

    def residuals(self, local_xy: ArrayLike, map_xy: ArrayLike) -> np.ndarray:
        """Vector residuals ``map_xy - to_map(local_xy)`` for check points.

        Use this on independent check points that were *not* used in the fit: their residual is
        an honest estimate of the placement error, unlike the fit's own ``residual_rms_m``.

        Args:
            local_xy: ``(n, 2)`` or ``(n, 3)`` local positions.
            map_xy: Map positions of the same points, same shape.

        Returns:
            ``(n, 2)`` or ``(n, 3)`` float64 residuals (E, N[, H]) in metres.
        """
        loc = _positions(local_xy, "local_xy")
        mp = _positions(map_xy, "map_xy")
        if loc.shape != mp.shape:
            raise ValueError(f"local_xy {loc.shape} and map_xy {mp.shape} must have the same shape")
        return mp - self.to_map(loc)

    # ------------------------------------------------------------------ exporter wiring
    def export_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``export_dxf``, ``export_geojson`` and ``cli.write_outputs``.

        Returns ``{"origin": (origin_e, origin_n), "rotation_deg": ..., "crs": ...}``.  The
        exporters apply a rigid XY transform (no scale, no height), so this raises ``ValueError``
        if :attr:`scale` is not 1; use :func:`map_twin_arrays` for non-rigid placement.
        """
        if not self.is_rigid:
            raise ValueError(
                f"scale {self.scale!r} is not 1: the DXF/GeoJSON exporters only apply a rigid "
                "transform. Refit with estimate_scale=False or map the arrays explicitly."
            )
        return {
            "origin": (self.origin_e, self.origin_n),
            "rotation_deg": self.rotation_deg,
            "crs": self.crs,
        }

    def describe(self) -> str:
        """One-line human-readable summary, e.g. for a DXF text entity or the PDF report."""
        parts = [
            f"{self.crs}: local (0,0) at E {self.origin_e:.3f} N {self.origin_n:.3f}",
            f"local +x {self.rotation_deg:.4f} deg CCW from grid east",
        ]
        if not self.is_rigid:
            parts.append(f"scale {self.scale:.6f}")
        if self.n_control_points is not None and self.residual_rms_m is not None:
            parts.append(
                f"{self.n_control_points} control points, horizontal RMS "
                f"{self.residual_rms_m:.3f} m"
            )
        if self.height_rms_m is not None:
            parts.append(f"H offset {self.origin_z:.3f} m, height RMS {self.height_rms_m:.3f} m")
        return "; ".join(parts)


# ----------------------------------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------------------------------
def _control_points(values: ArrayLike, name: str) -> np.ndarray:
    """Validate an (n, 2) or (n, 3) control-point array with finite x / y."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"{name} must have shape (n, 2) or (n, 3), got {arr.shape}")
    if not np.isfinite(arr[:, :2]).all():
        raise ValueError(f"{name} contains non-finite x/y values")
    return arr


def _extents(xy: np.ndarray) -> tuple[float, float]:
    """Extent of the points along their main direction and perpendicular to it (metres)."""
    centred = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    major = centred @ vt[0]
    minor = centred @ vt[1]
    return float(np.ptp(major)), float(np.ptp(minor))


def _check_geometry(
    xy: np.ndarray, name: str, min_baseline_m: float, collinear_tol_m: float, allow_collinear: bool
) -> None:
    """Reject coincident point sets (no heading) and, by default, collinear ones (no mirror check)."""
    # Work relative to the first point so that large UTM offsets cannot eat precision.
    major, minor = _extents(xy - xy[0])
    if major < min_baseline_m:
        raise ValueError(
            f"{name} control points span only {major:.3f} m (minimum {min_baseline_m:g} m): "
            "they are too close together to fix the heading"
        )
    if xy.shape[0] >= 3 and minor < collinear_tol_m and not allow_collinear:
        raise ValueError(
            f"{name} control points are collinear (all within {minor:.3f} m of one line, "
            f"limit {collinear_tol_m:g} m). Points on one line cannot reveal a mirrored data set "
            "(for example swapped E/N columns): it would fit with zero residual and put "
            "everything off the line on the wrong side. Add a point off the line, or pass "
            "allow_collinear=True"
        )


def fit_similarity_2d(
    local_xy: ArrayLike,
    map_xy: ArrayLike,
    *,
    crs: str = DEFAULT_CRS,
    estimate_scale: bool = False,
    min_baseline_m: float = 1.0,
    collinear_tol_m: float = 0.05,
    allow_collinear: bool = False,
    max_rms_m: float | None = None,
) -> Georef:
    """Fit the local-to-map transform from corresponding control points (Umeyama least squares).

    Minimises the sum of squared horizontal distances between ``map_xy`` and the transformed
    ``local_xy`` over the rotation about z, the translation and (optionally) the scale.  Only
    proper rotations are considered, so two points are enough and a mirrored data set shows up
    as a large residual instead of a silently flipped model.

    With exactly two points and the scale fixed (the default), the fit is exact up to the
    disagreement of the two measured distances: each point is left with a residual of half of
    that disagreement along the line joining them.  There is no redundancy to catch a wrong
    heading, so measure the points as far apart as the site allows and check a third point with
    :meth:`Georef.residuals`.

    Args:
        local_xy: ``(n, 2)`` positions of the control points in the local frame, metres.  An
            ``(n, 3)`` array adds heights (third column).
        map_xy: ``(n, 2)`` or ``(n, 3)`` map coordinates (E, N[, H]) of the same points, same
            order.  Heights are used only if both arrays have a third column; rows with a
            non-finite height in either array are skipped for the height offset.
        crs: Label stored in the result; not validated and not used in the computation.
        estimate_scale: If True also fit an isotropic scale; if False (default) the scale is 1.
            With two points a free scale makes the residual identically zero, so leave it off
            unless at least three well-spread points are available.
        min_baseline_m: Minimum extent of the control points (largest spread along their main
            direction) in both frames.  Rejects coincident or nearly coincident points.
        collinear_tol_m: With three or more points, minimum extent perpendicular to the main
            direction.  Points all within this distance of one line are rejected.
        allow_collinear: Accept three or more collinear points anyway.
        max_rms_m: If given, raise when the horizontal residual RMS exceeds this value.

    Returns:
        A :class:`Georef` carrying ``residual_rms_m``, ``residual_max_m``, ``n_control_points``,
        ``scale_estimate`` and, when heights were supplied, ``origin_z`` and ``height_rms_m``.

    Raises:
        ValueError: for fewer than two points, mismatched or malformed arrays, non-finite
            coordinates, coincident or (unless allowed) collinear points, heights supplied for
            only one of the arrays or without any usable pair, or a residual above ``max_rms_m``.
    """
    loc = _control_points(local_xy, "local_xy")
    mp = _control_points(map_xy, "map_xy")
    n = loc.shape[0]
    if mp.shape[0] != n:
        raise ValueError(f"local_xy has {n} points but map_xy has {mp.shape[0]}")
    if n < 2:
        raise ValueError("at least 2 control points are required")
    if (loc.shape[1] == 3) != (mp.shape[1] == 3):
        raise ValueError("heights must be given for both local_xy and map_xy, or for neither")

    _check_geometry(loc[:, :2], "local", min_baseline_m, collinear_tol_m, allow_collinear)
    _check_geometry(mp[:, :2], "map", min_baseline_m, collinear_tol_m, allow_collinear)

    # Umeyama on coordinates relative to the first point: exact subtraction of nearby values,
    # so metre-level UTM offsets (5.4e6 m) do not reduce the precision of the angle.
    l0, m0 = loc[0, :2], mp[0, :2]
    dl, dm = loc[:, :2] - l0, mp[:, :2] - m0
    cl, cm = dl.mean(axis=0), dm.mean(axis=0)
    xl, xm = dl - cl, dm - cm
    cross = xm.T @ xl / n  # 2x2 cross-covariance, map <- local
    u, d, vt = np.linalg.svd(cross)
    flip = 1.0 if np.linalg.det(u) * np.linalg.det(vt) > 0 else -1.0
    rot = u @ np.diag([1.0, flip]) @ vt
    var_local = float((xl**2).sum() / n)
    scale_free = float((d[0] + flip * d[1]) / var_local)
    scale = scale_free if estimate_scale else 1.0
    if not scale > 0.0:
        raise ValueError("control points are inconsistent: the fitted scale is not positive")

    rotation_deg = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
    c, s = _cos_sin(rotation_deg)
    rmat = np.array([[c, -s], [s, c]])
    # dm = scale * R @ dl + t'  =>  origin = m0 + t' - scale * R @ l0  (local (0, 0) on the map)
    origin = m0 + (cm - scale * (rmat @ cl)) - scale * (rmat @ l0)

    resid = xm - scale * (xl @ rmat.T)
    norms = np.linalg.norm(resid, axis=1)
    rms = float(math.sqrt(float((norms**2).mean())))
    if max_rms_m is not None and rms > max_rms_m:
        raise ValueError(
            f"control-point residual RMS {rms:.4f} m exceeds max_rms_m={max_rms_m:g} m "
            f"(worst point {float(norms.max()):.4f} m): check point order, units and axis swap"
        )

    origin_z, height_rms = 0.0, None
    if loc.shape[1] == 3:
        ok = np.isfinite(loc[:, 2]) & np.isfinite(mp[:, 2])
        if not ok.any():
            raise ValueError("heights were given but no control point has a finite height pair")
        dz = mp[ok, 2] - scale * loc[ok, 2]
        origin_z = float(dz[0] + (dz - dz[0]).mean())
        height_rms = float(math.sqrt(float(((dz - origin_z) ** 2).mean())))

    return Georef(
        crs=crs,
        origin_e=float(origin[0]),
        origin_n=float(origin[1]),
        origin_z=origin_z,
        rotation_deg=rotation_deg,
        scale=float(scale),
        n_control_points=n,
        residual_rms_m=rms,
        residual_max_m=float(norms.max()),
        height_rms_m=height_rms,
        scale_estimate=scale_free if scale_free > 0.0 else None,
    )


# ----------------------------------------------------------------------------------------------
# Control-point files
# ----------------------------------------------------------------------------------------------
class ControlPoints(NamedTuple):
    """Control points read by :func:`load_control_points`."""

    names: list[str]
    local: np.ndarray  # (n, 2) or (n, 3): x, y[, z]
    map: np.ndarray  # (n, 2) or (n, 3): E, N[, H]


def load_control_points(path: str | Path) -> ControlPoints:
    """Read control points from a small CSV file.

    The first non-comment line is a header with the columns ``x, y, e, n`` (local x / y and map
    easting / northing, metres), optionally ``z`` and ``h`` (local and map height, both or
    neither) and ``name``.  Column order is free and names are case-insensitive.  Fields are
    separated by ``,`` or ``;``; the decimal separator must be ``.``.  Lines starting with ``#``
    and blank lines are ignored.  An empty ``z`` / ``h`` field is read as NaN (that point is
    then skipped for the height offset).

    Args:
        path: CSV file path.

    Returns:
        :class:`ControlPoints` ready for ``fit_similarity_2d(cp.local, cp.map)``.

    Raises:
        ValueError: on a missing or unknown column, a non-numeric value, a missing x / y / e / n
            value, more than 1000 rows, or fewer than two points.
    """
    text = Path(path).read_text(encoding="utf-8-sig")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{path}: no header line")
    delimiter = ";" if lines[0].count(";") > lines[0].count(",") else ","
    rows = list(csv.reader(lines, delimiter=delimiter))
    header = [h.strip().lower() for h in rows[0]]
    allowed = {"name", "x", "y", "z", "e", "n", "h"}
    unknown = [h for h in header if h not in allowed]
    if unknown or len(set(header)) != len(header):
        raise ValueError(
            f"{path}: header must use the distinct columns name, x, y, z, e, n, h; got {rows[0]}"
        )
    missing = [h for h in ("x", "y", "e", "n") if h not in header]
    if missing:
        raise ValueError(f"{path}: missing column(s) {', '.join(missing)}")
    if ("z" in header) != ("h" in header):
        raise ValueError(f"{path}: give both z (local height) and h (map height), or neither")
    body = rows[1:]
    if len(body) > _MAX_CONTROL_POINTS:
        raise ValueError(f"{path}: more than {_MAX_CONTROL_POINTS} control points")
    if len(body) < 2:
        raise ValueError(f"{path}: at least 2 control points are required, got {len(body)}")

    col = {h: i for i, h in enumerate(header)}
    plan_keys = (("x", "y"), ("e", "n"))
    height_keys = ("z", "h") if "z" in col else (None, None)
    names: list[str] = []
    frames: tuple[list[list[float]], list[list[float]]] = ([], [])
    for row_no, row in enumerate(body, start=1):
        where = f"{path}: data row {row_no}"
        if len(row) != len(header):
            raise ValueError(f"{where} has {len(row)} fields, expected {len(header)}")
        names.append(row[col["name"]].strip() if "name" in col else f"P{row_no}")
        for out, keys, hkey in zip(frames, plan_keys, height_keys):
            values = [_parse_coordinate(row[col[k]], f"{where}, column {k}") for k in keys]
            if hkey is not None:
                values.append(_parse_coordinate(row[col[hkey]], f"{where}, column {hkey}",
                                                optional=True))
            out.append(values)
    return ControlPoints(names, np.array(frames[0]), np.array(frames[1]))


def _parse_coordinate(raw: str, where: str, optional: bool = False) -> float:
    """Parse one CSV coordinate; an empty optional field is NaN, anything else must be finite."""
    raw = raw.strip()
    if not raw and optional:
        return math.nan
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"{where}: {raw!r} is not a number (use '.' as the decimal separator)"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(f"{where}: {raw!r} is not a finite number")
    return value


# ----------------------------------------------------------------------------------------------
# Raw-array helper for the exporters
# ----------------------------------------------------------------------------------------------
def map_twin_arrays(
    georef: Georef,
    *,
    points: ArrayLike | None = None,
    centre_line: ArrayLike | None = None,
    pipe_starts: ArrayLike | None = None,
    pipe_ends: ArrayLike | None = None,
    pipe_axis_points: ArrayLike | None = None,
    pipe_directions: ArrayLike | None = None,
    ground_z: float | None = None,
    floor_z: float | None = None,
) -> dict[str, Any]:
    """Map the arrays of a ``TwinResult`` (passed as raw numpy arrays) into the map frame.

    Position arrays (``points`` = ``result.cloud.points``, ``centre_line`` =
    ``result.trench.centre_line``, ``pipe_starts`` / ``pipe_ends`` / ``pipe_axis_points`` stacked
    from the pipes' ``start`` / ``end`` / ``axis_point``) go through :meth:`Georef.to_map`.
    ``pipe_directions`` are only rotated.  ``ground_z`` and ``floor_z`` become map heights.

    Only the arguments that are given appear in the returned dict, under the same names.  Scalar
    lengths (pipe radius, trench width and length, measurements) are not touched: multiply them by
    ``georef.scale`` yourself if it differs from 1.  Do not store the result as float32: at
    UTM magnitudes (5.4e6 m) float32 resolves only 0.5 m.

    Args:
        georef: The transform to apply.
        points: ``(N, 3)`` or ``(N, 2)`` cloud points.
        centre_line: ``(M, 3)`` or ``(M, 2)`` trench centre line.
        pipe_starts: ``(P, 3)`` pipe start points (or a single ``(3,)`` point).
        pipe_ends: ``(P, 3)`` pipe end points.
        pipe_axis_points: ``(P, 3)`` points on the pipe axes.
        pipe_directions: ``(P, 3)`` unit direction vectors.
        ground_z: Local ground height at the trench centre.
        floor_z: Local trench floor height.

    Returns:
        ``dict`` of float64 arrays (floats for the two heights) keyed like the arguments.
    """
    out: dict[str, Any] = {}
    positions = {
        "points": points,
        "centre_line": centre_line,
        "pipe_starts": pipe_starts,
        "pipe_ends": pipe_ends,
        "pipe_axis_points": pipe_axis_points,
    }
    for key, value in positions.items():
        if value is not None:
            out[key] = georef.to_map(value)
    if pipe_directions is not None:
        out["pipe_directions"] = georef.directions_to_map(pipe_directions)
    if ground_z is not None:
        out["ground_z"] = float(georef.height_to_map(ground_z))
    if floor_z is not None:
        out["floor_z"] = float(georef.height_to_map(floor_z))
    return out
