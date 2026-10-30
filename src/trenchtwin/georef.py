"""Georeferencing of local scans (e.g. smartphone LiDAR) into a projected CRS.

A phone scan lives in an arbitrary local frame: metric and gravity-aligned (z up),
but with an unknown heading and origin. Placing it on a map therefore needs a
rotation about z, a translation and, optionally, a scale factor::

    world = scale * Rz(rotation) @ local + translation

``rotation_deg`` is the angle of the local +x axis measured counter-clockwise from
grid east (map +E); the scale applies to heights too.

Control points
--------------
:func:`fit_control_points` estimates the transform from two or more control points
measured in both frames (GNSS or total-station points on marks that are visible in
the scan). The plan part is the closed-form least-squares solution of Umeyama (1991)
restricted to proper rotations about z (a 2D Helmert / similarity transform with 3
parameters, or 4 with ``estimate_scale``); the height offset is the mean of the
height differences of the points that have heights in both frames. The result,
:class:`GeorefFit`, carries per-point residuals, horizontal and vertical RMS,
leave-one-out (cross-validated) residuals and an outlier flag, and turns into QA
checks with :meth:`GeorefFit.qa_checks`.

Every sum is formed on coordinates relative to the first control point, so the
million-metre magnitudes of UTM coordinates never enter a product and a noise-free
transform is recovered to float64 precision.

:func:`georeference_cloud` moves a :class:`~trenchtwin.model.PointCloud` into the
target CRS *before* the analysis, so every world-coordinate output
(``analysis.json``, DXF, GeoJSON, classified clouds) is in map coordinates.
Translations do not change the analysis (the cloud keeps small local coordinates
relative to a precision offset). A rotation changes it as much as scanning with a
different heading would, because the voxel grid of the downsampling is
axis-aligned: sub-millimetre to about 1 mm on the benchmark scenes (see
``docs/GEOREFERENCING.md``). :func:`attach_georef` records the fit on the
:class:`~trenchtwin.model.Analysis`.

There is no datum shift, map projection or geoid model here: control points must
already be in the target projected CRS. See ``docs/GEOREFERENCING.md``.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

from trenchtwin.model import Analysis, FloatArray, PointCloud, QACheck, Status

#: Default tolerance for control-point residuals (horizontal and vertical), m. RTK
#: GNSS (about 2 cm) plus picking a mark in a phone scan (1 to 2 cm) stays below it.
DEFAULT_TOLERANCE_M = 0.05
#: Default minimum plan extent of the control points, m.
DEFAULT_MIN_BASELINE_M = 1.0
#: Default minimum distance of the control points from a common line, m (three or
#: more points). Below it a mirrored data set (swapped E/N columns) fits as well as
#: the right one, so the residuals could not reveal it.
DEFAULT_MIN_OFFSET_M = 0.2
#: Most control points read or fitted at once (a site has a handful).
MAX_CONTROL_POINTS = 100
#: Longest accepted control-point name (names end up in reports and drawings).
MAX_NAME_LENGTH = 32

_QUARTER_TURNS = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
_COINCIDENT_M = 1e-6


def _cos_sin(rotation_deg: float) -> tuple[float, float]:
    """cos and sin of an angle in degrees, exact at multiples of 90 degrees."""
    reduced = math.fmod(rotation_deg, 360.0)
    quarter = reduced / 90.0
    if quarter == round(quarter):
        return _QUARTER_TURNS[round(quarter) % 4]
    angle = math.radians(reduced)
    return math.cos(angle), math.sin(angle)


@dataclass(frozen=True, slots=True)
class Georeference:
    """Similarity transform from a local frame to a projected CRS (rotation about z only)."""

    #: Counter-clockwise rotation about +z, degrees (angle of local +x from grid east).
    rotation_deg: float = 0.0
    #: World coordinates of the local origin (x, y, z).
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Uniform scale factor (1.0 for metric phone scans).
    scale: float = 1.0
    #: Target CRS, e.g. ``"EPSG:25832"``.
    crs: str | None = None
    #: RMS 3D residual of the control points, m (``None`` when not estimated).
    rmse_m: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.rotation_deg):
            raise ValueError("rotation_deg must be finite")
        if len(self.translation) != 3 or not np.all(np.isfinite(self.translation)):
            raise ValueError("translation must be three finite numbers")
        if not (np.isfinite(self.scale) and self.scale > 0):
            raise ValueError("scale must be a positive finite number")

    @property
    def matrix(self) -> FloatArray:
        """3x3 linear part ``scale * Rz(rotation)`` (exact at quarter turns)."""
        c, s = _cos_sin(self.rotation_deg)
        return self.scale * np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def apply(self, local_xyz: NDArray[np.floating]) -> FloatArray:
        """Transform local (N, 3) coordinates to world coordinates."""
        xyz = np.asarray(local_xyz, dtype=np.float64)
        return xyz @ self.matrix.T + np.asarray(self.translation)

    def inverse(self, world_xyz: NDArray[np.floating]) -> FloatArray:
        """Transform world (N, 3) coordinates back to the local frame."""
        xyz = np.asarray(world_xyz, dtype=np.float64)
        return (xyz - np.asarray(self.translation)) @ np.linalg.inv(self.matrix).T

    def apply_to_cloud(self, cloud: PointCloud) -> PointCloud:
        """Return ``cloud`` moved into the target CRS (with a fresh precision offset)."""
        return PointCloud.from_world(
            self.apply(cloud.world),
            crs=self.crs if self.crs is not None else cloud.crs,
            intensity=cloud.intensity,
            rgb=cloud.rgb,
        )

    def describe(self) -> str:
        """One line: CRS, rotation, scale and the map position of the local origin."""
        e, n, h = self.translation
        scale = "1" if self.scale == 1.0 else f"{self.scale:.6f}"
        return (
            f"{self.crs or 'unspecified CRS'}: rotation {self.rotation_deg:.4f} deg, "
            f"scale {scale}, local origin at E {e:.3f} N {n:.3f} H {h:.3f}"
        )


# ---------------------------------------------------------------------------
# Control points
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ControlPoints:
    """Control points measured in the scan's local frame and in the target CRS.

    ``local`` is in TrenchTwin's z-up frame, i.e. the coordinates of the cloud as
    :func:`trenchtwin.io.read_cloud` returns it (for z-up files: the file's own
    coordinates). A height that is not known is NaN; it only removes that point
    from the height fit.
    """

    names: tuple[str, ...]
    #: (N, 3) local x, y, z (z may be NaN).
    local: FloatArray
    #: (N, 3) map easting, northing, height (height may be NaN).
    world: FloatArray

    def __post_init__(self) -> None:
        local = np.array(self.local, dtype=np.float64)
        world = np.array(self.world, dtype=np.float64)
        if local.ndim != 2 or local.shape[1] != 3 or local.shape != world.shape:
            raise ValueError(
                "control points must be two (N, 3) arrays of equal shape, got "
                f"{local.shape} and {world.shape}"
            )
        if len(self.names) != len(local):
            raise ValueError(f"{len(self.names)} names for {len(local)} control points")
        if len(set(self.names)) != len(self.names):
            raise ValueError("control point names must be unique")
        if not all(
            0 < len(str(name)) <= MAX_NAME_LENGTH and str(name).isprintable() for name in self.names
        ):
            raise ValueError(
                f"control point names must be 1 to {MAX_NAME_LENGTH} printable characters"
            )
        if not (np.isfinite(local[:, :2]).all() and np.isfinite(world[:, :2]).all()):
            raise ValueError("control point plan coordinates contain NaN or infinite values")
        if np.isinf(local[:, 2]).any() or np.isinf(world[:, 2]).any():
            raise ValueError("control point heights must be finite or NaN (unknown)")
        local.setflags(write=False)
        world.setflags(write=False)
        object.__setattr__(self, "names", tuple(str(name) for name in self.names))
        object.__setattr__(self, "local", local)
        object.__setattr__(self, "world", world)

    def __len__(self) -> int:
        return len(self.names)

    @classmethod
    def from_arrays(
        cls, local: ArrayLike, world: ArrayLike, names: Sequence[str] | None = None
    ) -> ControlPoints:
        """Build from (N, 2) or (N, 3) arrays; missing heights become NaN."""
        loc, wor = _as_xyz(local, "local"), _as_xyz(world, "world")
        if names is None:
            names = [f"P{i}" for i in range(1, len(loc) + 1)]
        return cls(tuple(names), loc, wor)


def _as_xyz(values: ArrayLike, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(f"{name} control points must have shape (N, 2) or (N, 3), got {arr.shape}")
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.full(len(arr), np.nan)])
    return arr


_COLUMN_ALIASES = {
    "name": "name",
    "id": "name",
    "point": "name",
    "x": "x",
    "y": "y",
    "z": "z",
    "e": "e",
    "east": "e",
    "easting": "e",
    "n": "n",
    "north": "n",
    "northing": "n",
    "h": "h",
    "height": "h",
    "elevation": "h",
}


def parse_control_points(text: str, *, source: str = "control points") -> ControlPoints:
    """Parse control points from CSV text.

    The first line that is neither blank nor a ``#`` comment is a header naming the
    columns ``x, y, e, n`` (local x / y, map easting / northing, metres), optionally
    ``z`` and ``h`` (local and map height) and ``name``; column order is free, case is
    ignored and ``east``/``north``/``height`` etc. are accepted. Fields are separated
    by ``,``, ``;`` or tabs; the decimal separator is ``.``. An empty ``z`` or ``h``
    field means the height is unknown.

    Args:
        text: The CSV content.
        source: How messages refer to the input (never a server path).

    Raises:
        ValueError: with a message naming the row and column of the problem.
    """
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError(f"{source}: no header line")
    first = lines[0]
    delimiter = max((",", ";", "\t"), key=first.count)
    rows = list(csv.reader(lines, delimiter=delimiter))
    raw_header = [h.strip().lower() for h in rows[0]]
    unknown = [h for h in raw_header if h not in _COLUMN_ALIASES]
    header = [_COLUMN_ALIASES.get(h, h) for h in raw_header]
    if unknown or len(set(header)) != len(header):
        raise ValueError(
            f"{source}: the header must name distinct columns from name, x, y, z, e, n, h; "
            f"got {_clip(', '.join(rows[0]))}"
        )
    missing = [c for c in ("x", "y", "e", "n") if c not in header]
    if missing:
        raise ValueError(f"{source}: missing column(s) {', '.join(missing)}")
    body = rows[1:]
    if len(body) > MAX_CONTROL_POINTS:
        raise ValueError(f"{source}: more than {MAX_CONTROL_POINTS} control points")
    if len(body) < 2:
        raise ValueError(f"{source}: at least two control points are needed, got {len(body)}")

    col = {h: i for i, h in enumerate(header)}
    names: list[str] = []
    local = np.full((len(body), 3), np.nan)
    world = np.full((len(body), 3), np.nan)
    for i, row in enumerate(body):
        where = f"{source}, data row {i + 1}"
        if len(row) != len(header):
            raise ValueError(f"{where}: {len(row)} fields, expected {len(header)}")
        name = row[col["name"]].strip() if "name" in col else ""
        if len(name) > MAX_NAME_LENGTH or not name.isprintable():
            raise ValueError(
                f"{where}, column name: {_clip(name)!r} is not a point name "
                f"(at most {MAX_NAME_LENGTH} printable characters)"
            )
        names.append(name or f"P{i + 1}")
        for out, keys in ((local, ("x", "y", "z")), (world, ("e", "n", "h"))):
            for j, key in enumerate(keys):
                if key in col:
                    out[i, j] = _parse_number(row[col[key]], f"{where}, column {key}", j == 2)
    if len(set(names)) != len(names):
        duplicates = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"{source}: duplicate point name(s) {', '.join(duplicates)}")
    return ControlPoints(tuple(names), local, world)


def load_control_points(path: str | Path) -> ControlPoints:
    """Read a control-point CSV file (format: :func:`parse_control_points`).

    Messages name the file by its name only, never by its full path.
    """
    path = Path(path)
    return parse_control_points(path.read_text(encoding="utf-8-sig"), source=path.name)


def _parse_number(raw: str, where: str, optional: bool) -> float:
    raw = raw.strip()
    if not raw and optional:
        return math.nan
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(
            f"{where}: {_clip(raw)!r} is not a number (use '.' as the decimal separator)"
        ) from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: {_clip(raw)!r} is not a finite number")
    return value


def _clip(text: str, limit: int = 40) -> str:
    """``text`` shortened for an error message (input is echoed, never in full)."""
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Fit results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ControlPointResidual:
    """One control point of a fit and how well the fitted transform reproduces it."""

    name: str
    #: Local x, y, z as given (z ``None`` when unknown).
    local: tuple[float, float, float | None]
    #: Map E, N, H as given (H ``None`` when unknown).
    world: tuple[float, float, float | None]
    #: Residual ``world - transform(local)``, m.
    d_east: float
    d_north: float
    #: Vertical residual, m; ``None`` without a height in both frames.
    d_up: float | None
    #: Horizontal / vertical residual of this point under a fit to the *other* used
    #: points (leave-one-out): an honest check-point error. ``None`` when the other
    #: points cannot determine a transform (or a height offset).
    loo_horizontal_m: float | None
    loo_vertical_m: float | None
    #: Whether the point took part in the final fit.
    used: bool
    #: Whether the point was identified as an outlier.
    outlier: bool

    @property
    def horizontal_m(self) -> float:
        """Horizontal residual distance, m."""
        return math.hypot(self.d_east, self.d_north)

    @property
    def status(self) -> str:
        """``"ok"``, ``"outlier"`` or ``"outlier, excluded"``."""
        if self.outlier:
            return "outlier" if self.used else "outlier, excluded"
        return "ok"

    def exceeds(self, tolerance_m: float) -> bool:
        """Whether the horizontal or vertical residual is larger than ``tolerance_m``."""
        return self.horizontal_m > tolerance_m or abs(self.d_up or 0.0) > tolerance_m

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (no NaN: unknown values are ``None``)."""
        return {
            "name": self.name,
            "local": list(self.local),
            "world": list(self.world),
            "residual": [self.d_east, self.d_north, self.d_up],
            "horizontal_m": self.horizontal_m,
            "loo_horizontal_m": self.loo_horizontal_m,
            "loo_vertical_m": self.loo_vertical_m,
            "used": self.used,
            "outlier": self.outlier,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ControlPointResidual:
        """Inverse of :meth:`to_dict`."""
        lx, ly, lz = data["local"]
        wx, wy, wz = data["world"]
        de, dn, du = data["residual"]
        return cls(
            name=str(data["name"]),
            local=(float(lx), float(ly), _opt(lz)),
            world=(float(wx), float(wy), _opt(wz)),
            d_east=float(de),
            d_north=float(dn),
            d_up=_opt(du),
            loo_horizontal_m=_opt(data.get("loo_horizontal_m")),
            loo_vertical_m=_opt(data.get("loo_vertical_m")),
            used=bool(data["used"]),
            outlier=bool(data["outlier"]),
        )


def _opt(value: Any) -> float | None:
    """``None`` for missing / NaN values, else a float."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


@dataclass(frozen=True, slots=True)
class GeorefFit:
    """A control-point georeferencing: the transform and how well the points support it."""

    transform: Georeference
    control_points: tuple[ControlPointResidual, ...]
    #: Whether the scale was estimated (4-parameter plan fit) or fixed at 1.
    estimate_scale: bool
    #: Residual tolerance used for the QA checks and the outlier test, m.
    tolerance_m: float
    #: RMS / largest residual of the used points, m (vertical: ``None`` without heights).
    rms_horizontal_m: float
    rms_vertical_m: float | None
    max_horizontal_m: float
    max_vertical_m: float | None
    #: RMS of the leave-one-out residuals of the used points, m (``None`` if unavailable).
    loo_rms_horizontal_m: float | None
    loo_rms_vertical_m: float | None
    #: Observations minus unknowns of the plan and height fits (0: residuals prove nothing).
    redundancy_horizontal: int
    redundancy_vertical: int
    #: Human-readable notes on weaknesses of the fit (also copied to the analysis).
    warnings: tuple[str, ...] = ()

    # ── derived ──────────────────────────────────────────────────────────────

    @property
    def crs(self) -> str | None:
        """Label of the target CRS (``None`` when not specified)."""
        return self.transform.crs

    @property
    def n_used(self) -> int:
        """Number of control points that took part in the final fit."""
        return sum(cp.used for cp in self.control_points)

    @property
    def heights_fitted(self) -> bool:
        """Whether the height offset was fitted (otherwise map heights = scale * local z)."""
        return self.rms_vertical_m is not None

    @property
    def outliers(self) -> tuple[str, ...]:
        """Names of the control points identified as outliers."""
        return tuple(cp.name for cp in self.control_points if cp.outlier)

    @property
    def consistent(self) -> bool:
        """Whether every used point is within the tolerance (horizontally and vertically)."""
        return self.max_horizontal_m <= self.tolerance_m and (
            self.max_vertical_m is None or self.max_vertical_m <= self.tolerance_m
        )

    # ── presentation (shared by the CLI, the HTML report and the PDF) ────────

    def describe(self) -> str:
        """One-line summary, e.g. for a drawing note or the CLI."""
        t = self.transform
        e, n, h = t.translation
        scale = f"scale {t.scale:.6f} (fitted)" if self.estimate_scale else "scale 1 (fixed)"
        parts = [
            f"{t.crs or 'unspecified CRS'}",
            f"{self.n_used} of {len(self.control_points)} control points",
            f"rotation {t.rotation_deg:.4f} deg",
            scale,
            f"local origin E {e:.3f} N {n:.3f}" + (f" H {h:.3f}" if self.heights_fitted else ""),
            f"RMS {1000 * self.rms_horizontal_m:.1f} mm horizontal"
            + (
                f", {1000 * self.rms_vertical_m:.1f} mm vertical"
                if self.rms_vertical_m is not None
                else ", heights not georeferenced"
            ),
        ]
        if self.outliers:
            parts.append(f"outlier: {', '.join(self.outliers)}")
        return " · ".join(parts)

    def summary_rows(self) -> list[tuple[str, str]]:
        """(label, value) rows describing the fit, plain text with units."""
        t = self.transform
        e, n, h = t.translation
        excluded = len(self.control_points) - self.n_used
        return [
            ("Coordinate system", t.crs or "not specified"),
            (
                "Method",
                "2D similarity (rotation about z, translation"
                + (", scale" if self.estimate_scale else "")
                + ")"
                + (" + height offset" if self.heights_fitted else ""),
            ),
            ("Rotation", f"{t.rotation_deg:.4f}° (local +x from grid east, counter-clockwise)"),
            ("Scale", f"{t.scale:.6f} (fitted)" if self.estimate_scale else "1 (fixed)"),
            (
                "Local origin",
                f"E {e:.3f} m, N {n:.3f} m"
                + (f", H {h:.3f} m" if self.heights_fitted else ", heights local"),
            ),
            (
                "Control points",
                f"{self.n_used} used"
                + (f", {excluded} excluded" if excluded else "")
                + f" (redundancy {self.redundancy_horizontal} plan"
                + (f", {self.redundancy_vertical} height" if self.heights_fitted else "")
                + ")",
            ),
            ("Residual RMS", _pair_mm(self.rms_horizontal_m, self.rms_vertical_m)),
            ("Largest residual", _pair_mm(self.max_horizontal_m, self.max_vertical_m)),
            (
                "Leave-one-out RMS",
                _pair_mm(self.loo_rms_horizontal_m, self.loo_rms_vertical_m)
                if self.loo_rms_horizontal_m is not None
                else "not available (too few points)",
            ),
            ("Tolerance", f"{1000 * self.tolerance_m:.1f} mm"),
        ]

    #: Column headings of :meth:`residual_rows`.
    RESIDUAL_COLUMNS: ClassVar[tuple[str, ...]] = (
        "Point",
        "dE mm",
        "dN mm",
        "dH mm",
        "Horizontal mm",
        "Check mm",
        "Status",
    )

    def residual_rows(self) -> list[tuple[str, ...]]:
        """One row per control point (columns :attr:`RESIDUAL_COLUMNS`), plain text.

        "Check" is the horizontal leave-one-out residual: the error of the point when
        the transform is fitted without it. Status is :attr:`ControlPointResidual.status`,
        or ``"over tolerance"`` for a used point beyond :attr:`tolerance_m`.
        """
        return [
            (
                cp.name,
                _mm(cp.d_east),
                _mm(cp.d_north),
                _mm(cp.d_up),
                f"{1000 * cp.horizontal_m:.1f}",
                "—" if cp.loo_horizontal_m is None else f"{1000 * cp.loo_horizontal_m:.1f}",
                "over tolerance"
                if cp.status == "ok" and cp.exceeds(self.tolerance_m)
                else cp.status,
            )
            for cp in self.control_points
        ]

    def format_text(self) -> str:
        """Plain-text report (summary and residual table) as printed by the CLI."""
        rows = self.summary_rows()
        width = max(len(label) for label, _ in rows)
        lines = [f"{label:<{width}}  {value}" for label, value in rows]
        table = [self.RESIDUAL_COLUMNS, *self.residual_rows()]
        widths = [max(len(r[i]) for r in table) for i in range(len(self.RESIDUAL_COLUMNS))]
        lines.append("")
        for r in table:
            cells = [r[0].ljust(widths[0])]
            cells += [cell.rjust(w) for cell, w in zip(r[1:-1], widths[1:-1], strict=True)]
            cells.append(r[-1])
            lines.append("  ".join(cells).rstrip())
        lines += [f"Warning: {w}" for w in self.warnings]
        return "\n".join(lines)

    def qa_checks(self) -> list[QACheck]:
        """QA checks ``georef.residual_horizontal``, ``georef.residual_vertical`` and
        ``georef.control_points`` (WARN, never FAIL: a poor georeference does not
        invalidate the trench measurements, only their map placement)."""
        tol = self.tolerance_m
        limit = f"≤ {tol:.3f}"
        checks = [
            QACheck(
                "georef.residual_horizontal",
                "Control points: horizontal residual",
                Status.PASS if self.max_horizontal_m <= tol else Status.WARN,
                self.max_horizontal_m,
                limit,
                "m",
                f"Largest of {self.n_used}; RMS {1000 * self.rms_horizontal_m:.1f} mm.",
            )
        ]
        if self.max_vertical_m is not None and self.rms_vertical_m is not None:
            checks.append(
                QACheck(
                    "georef.residual_vertical",
                    "Control points: vertical residual",
                    Status.PASS if self.max_vertical_m <= tol else Status.WARN,
                    self.max_vertical_m,
                    limit,
                    "m",
                    f"RMS {1000 * self.rms_vertical_m:.1f} mm.",
                )
            )
        else:
            checks.append(
                QACheck(
                    "georef.residual_vertical",
                    "Control points: vertical residual",
                    Status.WARN,
                    None,
                    limit,
                    "m",
                    "No control heights: elevations are scan-local.",
                )
            )
        problems = []
        if self.outliers:
            problems.append(f"outlier {', '.join(self.outliers)}")
        elif not self.consistent:
            problems.append("inconsistent, no single outlier")
        if self.n_used < 3:
            problems.append("fewer than 3 points: a blunder cannot be located")
        message = "; ".join(problems)
        checks.append(
            QACheck(
                "georef.control_points",
                "Control points: geometry and outliers",
                Status.WARN if problems else Status.PASS,
                float(self.n_used),
                "≥ 3, no outliers",
                "pts",
                message[:1].upper() + message[1:] + "."
                if problems
                else "Redundant and consistent.",
            )
        )
        return checks

    # ── serialisation ────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (the ``georef`` member of ``analysis.json``)."""
        t = self.transform
        return {
            "crs": t.crs,
            "method": "similarity-2d+height" if self.heights_fitted else "similarity-2d",
            "rotation_deg": t.rotation_deg,
            "scale": t.scale,
            "estimate_scale": self.estimate_scale,
            "translation": list(t.translation),
            "heights_fitted": self.heights_fitted,
            "tolerance_m": self.tolerance_m,
            "rms_horizontal_m": self.rms_horizontal_m,
            "rms_vertical_m": self.rms_vertical_m,
            "rms_3d_m": t.rmse_m,
            "max_horizontal_m": self.max_horizontal_m,
            "max_vertical_m": self.max_vertical_m,
            "loo_rms_horizontal_m": self.loo_rms_horizontal_m,
            "loo_rms_vertical_m": self.loo_rms_vertical_m,
            "redundancy_horizontal": self.redundancy_horizontal,
            "redundancy_vertical": self.redundancy_vertical,
            "n_used": self.n_used,
            "outliers": list(self.outliers),
            "warnings": list(self.warnings),
            "control_points": [cp.to_dict() for cp in self.control_points],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GeorefFit:
        """Inverse of :meth:`to_dict`."""
        e, n, h = (float(v) for v in data["translation"])
        transform = Georeference(
            rotation_deg=float(data["rotation_deg"]),
            translation=(e, n, h),
            scale=float(data["scale"]),
            crs=data.get("crs"),
            rmse_m=_opt(data.get("rms_3d_m")),
        )
        return cls(
            transform=transform,
            control_points=tuple(
                ControlPointResidual.from_dict(cp) for cp in data["control_points"]
            ),
            estimate_scale=bool(data["estimate_scale"]),
            tolerance_m=float(data["tolerance_m"]),
            rms_horizontal_m=float(data["rms_horizontal_m"]),
            rms_vertical_m=_opt(data.get("rms_vertical_m")),
            max_horizontal_m=float(data["max_horizontal_m"]),
            max_vertical_m=_opt(data.get("max_vertical_m")),
            loo_rms_horizontal_m=_opt(data.get("loo_rms_horizontal_m")),
            loo_rms_vertical_m=_opt(data.get("loo_rms_vertical_m")),
            redundancy_horizontal=int(data["redundancy_horizontal"]),
            redundancy_vertical=int(data["redundancy_vertical"]),
            warnings=tuple(str(w) for w in data.get("warnings", ())),
        )


def _mm(value: float | None) -> str:
    return "—" if value is None else f"{1000 * value:+.1f}"


def _pair_mm(horizontal: float | None, vertical: float | None) -> str:
    text = "—" if horizontal is None else f"{1000 * horizontal:.1f} mm horizontal"
    if vertical is not None:
        text += f", {1000 * vertical:.1f} mm vertical"
    return text


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Solutions:
    """k transforms in anchor-relative form: ``dw = scale * R(angle) @ dl + t_rel``."""

    angle: FloatArray  # (k,) radians
    scale: FloatArray  # (k,)
    t_rel: FloatArray  # (k, 2)
    tz: FloatArray  # (k,) NaN without heights
    spread: FloatArray  # (k,) sum of squared centred local plan coordinates


def _solve(
    dl: FloatArray,
    dw: FloatArray,
    lz: FloatArray,
    wz: FloatArray,
    masks: NDArray[np.bool_],
    estimate_scale: bool,
) -> _Solutions:
    """Least-squares fits to the points selected by each row of ``masks`` (vectorised).

    ``dl`` / ``dw`` are (n, 2) plan coordinates relative to an anchor point, ``lz`` /
    ``wz`` (n,) heights (NaN when unknown). Centred two-pass sums keep the result
    exact for exact data.
    """
    m = masks.astype(np.float64)  # (k, n)
    count = m.sum(axis=1)
    cl = (m @ dl) / count[:, None]
    cw = (m @ dw) / count[:, None]
    xl = dl[None, :, :] - cl[:, None, :]
    xw = dw[None, :, :] - cw[:, None, :]
    spread = np.einsum("kn,kn->k", m, (xl * xl).sum(axis=2))
    dot = np.einsum("kn,kn->k", m, (xl * xw).sum(axis=2))
    cross = np.einsum("kn,kn->k", m, xl[..., 0] * xw[..., 1] - xl[..., 1] * xw[..., 0])
    angle = np.arctan2(cross, dot)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.hypot(dot, cross) / spread if estimate_scale else np.ones_like(spread)
    c, s = np.cos(angle), np.sin(angle)
    t_rel = cw - scale[:, None] * np.column_stack(
        [c * cl[:, 0] - s * cl[:, 1], s * cl[:, 0] + c * cl[:, 1]]
    )
    has_h = np.isfinite(lz) & np.isfinite(wz)
    mh = m * has_h
    dz = np.where(has_h, np.nan_to_num(wz), 0.0) - scale[:, None] * np.where(
        has_h, np.nan_to_num(lz), 0.0
    )
    nh = mh.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tz = np.where(nh > 0, (mh * dz).sum(axis=1) / nh, np.nan)
    return _Solutions(angle, scale, t_rel, tz, spread)


def _residuals(
    sol: _Solutions, dl: FloatArray, dw: FloatArray, lz: FloatArray, wz: FloatArray
) -> FloatArray:
    """(k, n, 3) residuals ``world - fit(local)`` of every point under every fit."""
    c, s, k = np.cos(sol.angle)[:, None], np.sin(sol.angle)[:, None], sol.scale[:, None]
    east = dw[None, :, 0] - (k * (c * dl[None, :, 0] - s * dl[None, :, 1]) + sol.t_rel[:, :1])
    north = dw[None, :, 1] - (k * (s * dl[None, :, 0] + c * dl[None, :, 1]) + sol.t_rel[:, 1:])
    up = wz[None, :] - (k * lz[None, :] + sol.tz[:, None])
    return np.stack([east, north, up], axis=-1)


def _geometry_problem(
    xy: FloatArray, frame: str, min_baseline_m: float, min_offset_m: float, allow_collinear: bool
) -> str | None:
    """Why a plan point set cannot fix a transform, or ``None`` when it can."""
    centred = xy - xy.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    along = centred @ vt[0]
    across = centred @ vt[1] if len(vt) > 1 else np.zeros(len(xy))
    major, minor = float(np.ptp(along)), float(np.ptp(across))
    if major < _COINCIDENT_M:
        return f"control points coincide in plan ({frame} frame): the heading cannot be determined"
    if major < min_baseline_m:
        return (
            f"control points span only {major:.3f} m in the {frame} frame "
            f"(minimum {min_baseline_m:g} m): too close together to fix the heading"
        )
    if len(xy) >= 3 and minor < min_offset_m and not allow_collinear:
        return (
            f"control points are collinear in the {frame} frame (all within {minor:.3f} m of "
            f"one line, minimum {min_offset_m:g} m). On one line a mirrored set, such as "
            "swapped E/N columns, fits as well as the right one; add a point off the line"
        )
    return None


def fit_control_points(
    points: ControlPoints,
    *,
    crs: str | None = None,
    estimate_scale: bool = False,
    tolerance_m: float = DEFAULT_TOLERANCE_M,
    exclude_outliers: bool = False,
    min_baseline_m: float = DEFAULT_MIN_BASELINE_M,
    min_offset_m: float = DEFAULT_MIN_OFFSET_M,
    allow_collinear: bool = False,
) -> GeorefFit:
    """Fit the local-to-map transform to control points and report its quality.

    The plan fit minimises the squared horizontal residuals over a proper rotation
    about z, a translation and (with ``estimate_scale``) a scale; the height offset is
    the mean height difference of the points with heights in both frames.

    Outliers: when some used point misses ``tolerance_m`` (horizontally or
    vertically) and there are at least four points, every point is left out in turn.
    If exactly one point is both off by more than the tolerance in the fit without it
    and leaves the others consistent, it is flagged as the outlier; otherwise the set
    is reported inconsistent without blaming a point. At most one outlier is
    identified; it stays in the fit unless ``exclude_outliers`` is set.

    Args:
        points: The control points.
        crs: Label of the target CRS stored on the transform (not used in the maths).
        estimate_scale: Also fit a uniform scale. Leave off for metric scans: with few,
            closely spaced points a free scale mostly absorbs noise.
        tolerance_m: Residual tolerance for consistency, outliers and QA, m.
        exclude_outliers: Refit without the identified outlier.
        min_baseline_m: Minimum plan extent of the points in both frames, m.
        min_offset_m: With three or more points, minimum extent across their main
            line, m (rejects collinear sets unless ``allow_collinear``).
        allow_collinear: Accept collinear sets of three or more points.

    Raises:
        ValueError: fewer than two or more than :data:`MAX_CONTROL_POINTS` points,
            coincident, too closely spaced or collinear points, or a bad tolerance.
    """
    n = len(points)
    if n < 2:
        raise ValueError("at least two control points are needed to fix heading and position")
    if n > MAX_CONTROL_POINTS:
        raise ValueError(f"at most {MAX_CONTROL_POINTS} control points are supported, got {n}")
    if not (math.isfinite(tolerance_m) and tolerance_m > 0):
        raise ValueError("tolerance_m must be a positive finite number")

    local, world = points.local, points.world
    # Anchor at the first point: subtracting nearby UTM coordinates is exact.
    dl = local[:, :2] - local[0, :2]
    dw = world[:, :2] - world[0, :2]
    lz, wz = local[:, 2], world[:, 2]
    geometry = (min_baseline_m, min_offset_m, allow_collinear)
    for xy, frame in ((dl, "local"), (dw, "map")):
        problem = _geometry_problem(xy, frame, *geometry)
        if problem is not None:
            raise ValueError(problem)

    def worst(res: FloatArray) -> FloatArray:
        """Per point: larger of horizontal and |vertical| residual (vertical NaN -> 0)."""
        return np.maximum(np.hypot(res[..., 0], res[..., 1]), np.nan_to_num(np.abs(res[..., 2])))

    everyone = np.ones(n, dtype=bool)
    leave_out = ~np.eye(n, dtype=bool)
    res_all = _residuals(_solve(dl, dw, lz, wz, everyone[None], estimate_scale), dl, dw, lz, wz)
    outlier: int | None = None
    if float(np.max(worst(res_all[0]))) > tolerance_m and n >= 4:
        with np.errstate(divide="ignore", invalid="ignore"):
            res_loo = _residuals(_solve(dl, dw, lz, wz, leave_out, estimate_scale), dl, dw, lz, wz)
        size = worst(res_loo)  # (n fits, n points)
        rest_ok = np.where(leave_out, size <= tolerance_m, True).all(axis=1)
        candidates = [
            i
            for i in np.flatnonzero(rest_ok & (np.diagonal(size) > tolerance_m))
            if all(_geometry_problem(xy[leave_out[i]], "", *geometry) is None for xy in (dl, dw))
        ]
        if len(candidates) == 1:
            outlier = int(candidates[0])

    used = everyone.copy()
    if outlier is not None and exclude_outliers:
        used[outlier] = False
    final = _solve(dl, dw, lz, wz, used[None], estimate_scale)
    res = _residuals(final, dl, dw, lz, wz)[0]

    # Leave-one-out residuals of the used points (excluded points: their residual).
    loo_masks = used[None, :] & leave_out
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = _residuals(_solve(dl, dw, lz, wz, loo_masks, estimate_scale), dl, dw, lz, wz)
    loo_h = np.hypot(np.diagonal(loo[..., 0]), np.diagonal(loo[..., 1]))
    loo_v = np.abs(np.diagonal(loo[..., 2]))
    for i in range(n):
        if not used[i]:
            loo_h[i], loo_v[i] = math.hypot(res[i, 0], res[i, 1]), abs(res[i, 2])
        elif loo_masks[i].sum() < 2 or any(
            _geometry_problem(xy[loo_masks[i]], "", 0.0, 0.0, True) is not None for xy in (dl, dw)
        ):
            loo_h[i] = np.nan

    has_h = np.isfinite(lz) & np.isfinite(wz)
    used_h = used & has_h
    horizontal = np.hypot(res[:, 0], res[:, 1])
    vertical = np.abs(res[:, 2])

    # Absolute parameters: world = scale * R @ (local - a_l) + t_rel + a_w.
    angle = float(final.angle[0])
    scale = float(final.scale[0])
    rotation_deg = math.degrees(angle)
    c, s = _cos_sin(rotation_deg)
    a_l, a_w = local[0, :2], world[0, :2]
    rot_anchor = scale * np.array([c * a_l[0] - s * a_l[1], s * a_l[0] + c * a_l[1]])
    t_xy = a_w + (final.t_rel[0] - rot_anchor)
    tz = float(final.tz[0]) if used_h.any() else 0.0

    rms_h = float(np.sqrt(np.mean(horizontal[used] ** 2)))
    rms_v = float(np.sqrt(np.mean(vertical[used_h] ** 2))) if used_h.any() else None
    rms_3d = float(np.sqrt(np.mean(horizontal[used] ** 2 + np.nan_to_num(vertical[used]) ** 2)))
    loo_used_h = loo_h[used][np.isfinite(loo_h[used])]
    loo_used_v = loo_v[used_h][np.isfinite(loo_v[used_h])]

    transform = Georeference(
        rotation_deg=rotation_deg,
        translation=(float(t_xy[0]), float(t_xy[1]), tz),
        scale=scale,
        crs=crs,
        rmse_m=rms_3d,
    )
    residuals = tuple(
        ControlPointResidual(
            name=points.names[i],
            local=(float(local[i, 0]), float(local[i, 1]), _opt(local[i, 2])),
            world=(float(world[i, 0]), float(world[i, 1]), _opt(world[i, 2])),
            d_east=float(res[i, 0]),
            d_north=float(res[i, 1]),
            d_up=_opt(res[i, 2]) if used_h.any() else None,
            loo_horizontal_m=_opt(loo_h[i]),
            loo_vertical_m=_opt(loo_v[i]),
            used=bool(used[i]),
            outlier=i == outlier,
        )
        for i in range(n)
    )
    n_used, n_used_h = int(used.sum()), int(used_h.sum())
    fit = GeorefFit(
        transform=transform,
        control_points=residuals,
        estimate_scale=estimate_scale,
        tolerance_m=tolerance_m,
        rms_horizontal_m=rms_h,
        rms_vertical_m=rms_v,
        max_horizontal_m=float(horizontal[used].max()),
        max_vertical_m=float(vertical[used_h].max()) if used_h.any() else None,
        loo_rms_horizontal_m=float(np.sqrt(np.mean(loo_used_h**2))) if loo_used_h.size else None,
        loo_rms_vertical_m=float(np.sqrt(np.mean(loo_used_v**2))) if loo_used_v.size else None,
        redundancy_horizontal=2 * n_used - (4 if estimate_scale else 3),
        redundancy_vertical=max(n_used_h - 1, 0),
    )
    return replace(fit, warnings=_warnings(fit, outlier is not None and not exclude_outliers))


def _warnings(fit: GeorefFit, outlier_kept: bool) -> tuple[str, ...]:
    tol_mm = 1000 * fit.tolerance_m
    notes: list[str] = []
    for cp in fit.control_points:
        if cp.outlier:
            off = cp.loo_horizontal_m if cp.used else cp.horizontal_m
            how = (
                "it is still used in the fit; fix it or exclude it"
                if outlier_kept
                else "it was excluded from the fit"
            )
            notes.append(
                f"Control point {cp.name} is an outlier "
                f"({1000 * (off or 0.0):.0f} mm from where the other points put it): {how}."
            )
    if not fit.outliers and not fit.consistent:
        reason = (
            "no single point explains it"
            if fit.n_used >= 4
            else "with fewer than four points the culprit cannot be located"
        )
        notes.append(
            f"Control points disagree by up to {1000 * fit.max_horizontal_m:.0f} mm in plan "
            f"(tolerance {tol_mm:.0f} mm) and {reason}; check point order, units and the "
            "E/N column order."
        )
    if fit.redundancy_horizontal == 0:
        notes.append(
            "Two control points with a fitted scale leave no redundancy: the residuals "
            "are zero by construction and prove nothing."
        )
    if not fit.heights_fitted:
        notes.append(
            "No control point has a height in both frames: elevations stay in the scan's "
            "local vertical frame."
        )
    return tuple(notes)


def estimate_georeference(
    local_points: NDArray[np.floating],
    world_points: NDArray[np.floating],
    *,
    crs: str | None = None,
    estimate_scale: bool = False,
) -> Georeference:
    """Fit a :class:`Georeference` to control points (least squares).

    Thin wrapper of :func:`fit_control_points` for (N, 3) arrays with complete
    heights; use that function for residuals, outliers and partial heights.

    Args:
        local_points: (N, 3) control point coordinates in the scan's local frame.
        world_points: (N, 3) the same points in the target CRS.
        crs: Target CRS label stored on the result.
        estimate_scale: Also estimate a uniform scale. Leave off for metric scans:
            with few, closely spaced control points a free scale mostly absorbs noise.

    Raises:
        ValueError: fewer than two points, mismatched shapes, non-finite values or
            control points that coincide, are too close together or are collinear.
    """
    local = np.asarray(local_points, dtype=np.float64)
    world = np.asarray(world_points, dtype=np.float64)
    if local.ndim != 2 or local.shape[1] != 3 or local.shape != world.shape:
        raise ValueError(
            f"control points must be two (N, 3) arrays of equal shape, got {local.shape} "
            f"and {world.shape}"
        )
    if len(local) < 2:
        raise ValueError("at least two control points are needed to fix heading and position")
    if not (np.all(np.isfinite(local)) and np.all(np.isfinite(world))):
        raise ValueError("control points contain NaN or infinite values")
    points = ControlPoints.from_arrays(local, world)
    return fit_control_points(points, crs=crs, estimate_scale=estimate_scale).transform


# ---------------------------------------------------------------------------
# Wiring into clouds and analyses
# ---------------------------------------------------------------------------


def georeference_cloud(cloud: PointCloud, fit: GeorefFit | Georeference) -> PointCloud:
    """Move ``cloud`` into the map frame of ``fit``; its CRS becomes the fit's CRS.

    Unlike :meth:`Georeference.apply_to_cloud` the source CRS is never kept: the
    coordinates no longer are in it.
    """
    transform = fit.transform if isinstance(fit, GeorefFit) else fit
    return PointCloud.from_world(
        transform.apply(cloud.world),
        crs=transform.crs,
        intensity=cloud.intensity,
        rgb=cloud.rgb,
    )


def attach_georef(analysis: Analysis, fit: GeorefFit) -> Analysis:
    """Return ``analysis`` with ``fit`` recorded, its QA checks appended and its warnings
    added. ``analysis`` must come from the cloud returned by :func:`georeference_cloud`."""
    return replace(
        analysis,
        georef=fit,
        qa=[*analysis.qa, *fit.qa_checks()],
        warnings=[*analysis.warnings, *fit.warnings],
    )


__all__ = [
    "DEFAULT_TOLERANCE_M",
    "MAX_CONTROL_POINTS",
    "MAX_NAME_LENGTH",
    "ControlPointResidual",
    "ControlPoints",
    "GeorefFit",
    "Georeference",
    "attach_georef",
    "estimate_georeference",
    "fit_control_points",
    "georeference_cloud",
    "load_control_points",
    "parse_control_points",
]
