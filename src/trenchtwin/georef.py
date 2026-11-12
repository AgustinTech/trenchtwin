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
axis-aligned: at most 2 mm (1 mm in a pipe diameter) on the benchmark scenes, and
up to a few millimetres on noisy or sparse scans (7.8 mm in a pipe diameter at
20 mm scan noise in an external harness; see ``docs/GEOREFERENCING.md``).
:func:`attach_georef` records the fit on the :class:`~trenchtwin.model.Analysis`.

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

#: Default tolerance for horizontal control-point residuals, m (QA check, consistency
#: and outlier search). Measured false-alarm and detection rates are tabulated in
#: ``docs/GEOREFERENCING.md`` (``scripts/georef_outlier_rates.py``): clean sets with
#: up to about 14 mm of noise per plan axis stay within it; noisier surveys should
#: raise it (``--georef-tolerance``).
DEFAULT_TOLERANCE_M = 0.05
#: Default tolerance for vertical control-point residuals, m. Heights are less precise
#: than plan positions: RTK GNSS height errors are typically 1.5 to 2 times the
#: horizontal ones, and the height of a mark is harder to pick in a scan. Clean sets
#: with up to about 30 mm of height noise stay within it.
DEFAULT_VERTICAL_TOLERANCE_M = 0.10
#: Significance levels of the tests that a suspected outlier stands out from the
#: scatter of the other control points, in plan and in height (see :func:`_stands_out`).
#: The height test is looser because it has few degrees of freedom (two with four
#: heights): at 1 % it would need a blunder of about ten times the height noise.
OUTLIER_SIGNIFICANCE_HORIZONTAL = 0.01
OUTLIER_SIGNIFICANCE_VERTICAL = 0.05
#: Default minimum plan extent of the control points, m.
DEFAULT_MIN_BASELINE_M = 1.0
#: Default minimum width of the band around the main line of the control points, m
#: (three or more points). In a narrower band a mirrored data set (swapped E/N columns)
#: fits as well as the right one, so the residuals could not reveal it.
DEFAULT_MIN_OFFSET_M = 0.2
#: Most control points read or fitted at once (a site has a handful).
MAX_CONTROL_POINTS = 100
#: Largest accepted control-point file, bytes (100 points need about 6 KB).
MAX_CONTROL_POINTS_BYTES = 64 * 1024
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
    rows: list[list[str]] = []
    reader = csv.reader(lines, delimiter=delimiter)
    while True:
        try:
            row = next(reader, None)
        except csv.Error as exc:  # e.g. a field over the csv module's size limit
            where = f"data row {len(rows)}" if rows else "header"
            raise ValueError(f"{source}, {where}: {_clip(str(exc), 80)}") from None
        if row is None:
            break
        rows.append(row)
        if len(rows) > MAX_CONTROL_POINTS + 1:
            raise ValueError(f"{source}: more than {MAX_CONTROL_POINTS} control points")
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

    Raises:
        OSError: the file cannot be opened.
        ValueError: it is larger than :data:`MAX_CONTROL_POINTS_BYTES`, not UTF-8 text,
            or not a valid control-point file.
    """
    path = Path(path)
    with path.open("rb") as stream:
        raw = stream.read(MAX_CONTROL_POINTS_BYTES + 1)
    if len(raw) > MAX_CONTROL_POINTS_BYTES:
        raise ValueError(
            f"{path.name}: larger than {MAX_CONTROL_POINTS_BYTES // 1024} KB "
            "(a control-point file has a few short rows)"
        )
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{path.name}: not UTF-8 text") from None
    return parse_control_points(text, source=path.name)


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

    def exceeds(self, tolerance_m: float, vertical_tolerance_m: float | None = None) -> bool:
        """Whether the horizontal residual is larger than ``tolerance_m`` or the vertical
        one larger than ``vertical_tolerance_m`` (default: ``tolerance_m``)."""
        vertical = tolerance_m if vertical_tolerance_m is None else vertical_tolerance_m
        return self.horizontal_m > tolerance_m or abs(self.d_up or 0.0) > vertical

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
    #: Horizontal / vertical residual tolerance of the QA checks and the outlier test, m.
    tolerance_m: float
    vertical_tolerance_m: float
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
        """Whether every used point is within the horizontal and vertical tolerance."""
        return self.max_horizontal_m <= self.tolerance_m and (
            self.max_vertical_m is None or self.max_vertical_m <= self.vertical_tolerance_m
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
            (
                "Tolerance",
                f"{1000 * self.tolerance_m:.1f} mm horizontal, "
                f"{1000 * self.vertical_tolerance_m:.1f} mm vertical",
            ),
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
        or ``"over tolerance"`` for a used point beyond :attr:`tolerance_m` or
        :attr:`vertical_tolerance_m`.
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
                if cp.status == "ok" and cp.exceeds(self.tolerance_m, self.vertical_tolerance_m)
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
        invalidate the trench measurements, only their map placement).

        A residual check without redundancy (two points with a fitted scale in plan,
        a single control height) is a WARN without a value: its residuals are zero by
        construction, so an error in those points would go unnoticed.
        """
        tol, vtol = self.tolerance_m, self.vertical_tolerance_m
        horizontal_id, horizontal_name = (
            "georef.residual_horizontal",
            "Control points: horizontal residual",
        )
        if self.redundancy_horizontal > 0:
            horizontal = QACheck(
                horizontal_id,
                horizontal_name,
                Status.PASS if self.max_horizontal_m <= tol else Status.WARN,
                self.max_horizontal_m,
                f"≤ {tol:.3f} m",
                "m",
                f"Largest of {self.n_used}; RMS {1000 * self.rms_horizontal_m:.1f} mm.",
            )
        else:
            horizontal = QACheck(
                horizontal_id,
                horizontal_name,
                Status.WARN,
                None,
                f"≤ {tol:.3f} m",
                "m",
                "Two points and a fitted scale: the plan residuals are zero by construction "
                "and check nothing.",
            )
        vertical_id, vertical_name = "georef.residual_vertical", "Control points: vertical residual"
        if self.max_vertical_m is None or self.rms_vertical_m is None:
            vertical = QACheck(
                vertical_id,
                vertical_name,
                Status.WARN,
                None,
                f"≤ {vtol:.3f} m",
                "m",
                "No control heights: elevations are scan-local.",
            )
        elif self.redundancy_vertical == 0:
            vertical = QACheck(
                vertical_id,
                vertical_name,
                Status.WARN,
                None,
                f"≤ {vtol:.3f} m",
                "m",
                "One control height: the height offset rests on it alone and is unchecked.",
            )
        else:
            vertical = QACheck(
                vertical_id,
                vertical_name,
                Status.PASS if self.max_vertical_m <= vtol else Status.WARN,
                self.max_vertical_m,
                f"≤ {vtol:.3f} m",
                "m",
                f"Largest of {self.redundancy_vertical + 1}; "
                f"RMS {1000 * self.rms_vertical_m:.1f} mm.",
            )
        checks = [horizontal, vertical]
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
            "vertical_tolerance_m": self.vertical_tolerance_m,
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
            # Fits stored before the vertical tolerance existed used one tolerance.
            vertical_tolerance_m=float(data.get("vertical_tolerance_m", data["tolerance_m"])),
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
    """Why a plan point set cannot fix a transform, or ``None`` when it can.

    ``major`` is the extent of the points along their main (principal) direction and
    ``minor`` the width of the band they occupy across it: the distance between the two
    lines parallel to the main direction that enclose all points.
    """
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
            f"control points are collinear in the {frame} frame: they lie in a band "
            f"{minor:.3f} m wide along one line (minimum width {min_offset_m:g} m). Near one "
            "line a mirrored set, such as swapped E/N columns, fits as well as the right one; "
            "add a point off the line"
        )
    return None


def _stands_out(
    i: int,
    others: NDArray[np.bool_],
    dl: FloatArray,
    has_h: NDArray[np.bool_],
    angle: float,
    res: FloatArray,
    tolerances: tuple[float, float],
    estimate_scale: bool,
) -> bool:
    """Whether point ``i`` misses the fit to ``others`` by more than their scatter explains.

    ``res`` holds the (n, 3) residuals under the fit to ``others`` (``angle`` is its
    rotation). Each component in which point ``i`` misses its tolerance is tested on its
    own with an F-test (plan at :data:`OUTLIER_SIGNIFICANCE_HORIZONTAL`, height at
    :data:`OUTLIER_SIGNIFICANCE_VERTICAL`): the squared prediction error of point ``i``,
    divided by its variance factor under that fit, against the residual variance of the
    other points. The variance is estimated
    from those residuals, so no measurement precision is assumed. A component whose
    other points have no redundancy cannot be tested and does not count.

    Variance factors (unit noise per coordinate, ``k`` other points, ``d`` the distance
    of point ``i`` from their centroid, ``S`` their sum of squared distances from it):
    plan ``1 + 1/k`` radially and ``1 + 1/k + d²/S`` tangentially (the rotation moves
    a point across its radius; with a fitted scale, radially too); height ``1 + 1/m``
    for ``m`` other points with heights.
    """
    from scipy.stats import f as f_distribution

    tolerance, vertical_tolerance = tolerances
    k = int(others.sum())
    stands_out = False
    dof = 2 * k - (4 if estimate_scale else 3)
    if math.hypot(res[i, 0], res[i, 1]) > tolerance and dof > 0:
        centre = dl[others].mean(axis=0)
        spread = float(((dl[others] - centre) ** 2).sum())
        p = dl[i] - centre
        c, s = math.cos(angle), math.sin(angle)
        radial = np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]])
        length = math.hypot(radial[0], radial[1])
        u = radial / length if length > 0 else np.array([1.0, 0.0])
        e_radial = res[i, 0] * u[0] + res[i, 1] * u[1]
        e_tangential = -res[i, 0] * u[1] + res[i, 1] * u[0]
        lever = float(p @ p) / spread
        base = 1.0 + 1.0 / k
        quadratic = e_radial**2 / (base + (lever if estimate_scale else 0.0))
        quadratic += e_tangential**2 / (base + lever)
        variance = float((res[others, :2] ** 2).sum()) / dof
        statistic = quadratic / (2.0 * variance) if variance > 0 else math.inf
        stands_out = statistic > f_distribution.ppf(1.0 - OUTLIER_SIGNIFICANCE_HORIZONTAL, 2, dof)
    vertical = float(res[i, 2])
    with_height = others & has_h
    m = int(with_height.sum())
    if math.isfinite(vertical) and abs(vertical) > vertical_tolerance and m >= 2:
        variance = float((res[with_height, 2] ** 2).sum()) / (m - 1)
        statistic = vertical**2 / ((1.0 + 1.0 / m) * variance) if variance > 0 else math.inf
        stands_out |= statistic > f_distribution.ppf(1.0 - OUTLIER_SIGNIFICANCE_VERTICAL, 1, m - 1)
    return bool(stands_out)


def fit_control_points(
    points: ControlPoints,
    *,
    crs: str | None = None,
    estimate_scale: bool = False,
    tolerance_m: float = DEFAULT_TOLERANCE_M,
    vertical_tolerance_m: float = DEFAULT_VERTICAL_TOLERANCE_M,
    exclude_outliers: bool = False,
    min_baseline_m: float = DEFAULT_MIN_BASELINE_M,
    min_offset_m: float = DEFAULT_MIN_OFFSET_M,
    allow_collinear: bool = False,
) -> GeorefFit:
    """Fit the local-to-map transform to control points and report its quality.

    The plan fit minimises the squared horizontal residuals over a proper rotation
    about z, a translation and (with ``estimate_scale``) a scale; the height offset is
    the mean height difference of the points with heights in both frames.

    Outliers: when there are at least four points and some point misses its tolerance
    (``tolerance_m`` horizontally, ``vertical_tolerance_m`` vertically), every point is
    left out in turn. A point is flagged as the outlier only if it is the single point
    that (1) misses a tolerance when predicted by the fit to the other points, (2)
    leaves all other points within tolerance in that fit, which (3) has a valid
    geometry, and (4) misses by more than the scatter of the other points explains (an
    F-test, see :func:`_stands_out`). Otherwise the set
    is reported inconsistent without blaming a point. At most one outlier is
    identified; it stays in the fit unless ``exclude_outliers`` is set.

    Args:
        points: The control points.
        crs: Label of the target CRS stored on the transform (not used in the maths).
        estimate_scale: Also fit a uniform scale. Leave off for metric scans: with few,
            closely spaced points a free scale mostly absorbs noise.
        tolerance_m: Horizontal residual tolerance for consistency, outliers and QA, m.
        vertical_tolerance_m: Vertical residual tolerance, m.
        exclude_outliers: Refit without the identified outlier.
        min_baseline_m: Minimum plan extent of the points in both frames, m.
        min_offset_m: With three or more points, minimum width of the band the points
            occupy across their main line, m (narrower sets are rejected as collinear
            unless ``allow_collinear``).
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
    for label, value in (
        ("tolerance_m", tolerance_m),
        ("vertical_tolerance_m", vertical_tolerance_m),
    ):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{label} must be a positive finite number")

    local, world = points.local, points.world
    # Anchor at the first point: subtracting nearby UTM coordinates is exact.
    dl = local[:, :2] - local[0, :2]
    dw = world[:, :2] - world[0, :2]
    lz, wz = local[:, 2], world[:, 2]
    has_h = np.isfinite(lz) & np.isfinite(wz)
    geometry = (min_baseline_m, min_offset_m, allow_collinear)
    for xy, frame in ((dl, "local"), (dw, "map")):
        problem = _geometry_problem(xy, frame, *geometry)
        if problem is not None:
            raise ValueError(problem)

    def worst(res: FloatArray) -> FloatArray:
        """Per point: larger of horizontal / tolerance and |vertical| / vertical tolerance
        (an unknown vertical residual counts as 0); above 1 a tolerance is missed."""
        return np.maximum(
            np.hypot(res[..., 0], res[..., 1]) / tolerance_m,
            np.nan_to_num(np.abs(res[..., 2])) / vertical_tolerance_m,
        )

    everyone = np.ones(n, dtype=bool)
    leave_out = ~np.eye(n, dtype=bool)
    res_all = _residuals(_solve(dl, dw, lz, wz, everyone[None], estimate_scale), dl, dw, lz, wz)
    outlier: int | None = None
    if float(np.max(worst(res_all[0]))) > 1.0 and n >= 4:
        with np.errstate(divide="ignore", invalid="ignore"):
            sol_loo = _solve(dl, dw, lz, wz, leave_out, estimate_scale)
            res_loo = _residuals(sol_loo, dl, dw, lz, wz)
        size = worst(res_loo)  # (n fits, n points)
        rest_ok = np.where(leave_out, size <= 1.0, True).all(axis=1)
        tolerances = (tolerance_m, vertical_tolerance_m)
        candidates = [
            i
            for i in np.flatnonzero(rest_ok & (np.diagonal(size) > 1.0))
            if all(_geometry_problem(xy[leave_out[i]], "", *geometry) is None for xy in (dl, dw))
            and _stands_out(
                int(i),
                leave_out[i],
                dl,
                has_h,
                float(sol_loo.angle[i]),
                res_loo[i],
                tolerances,
                estimate_scale,
            )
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
        vertical_tolerance_m=vertical_tolerance_m,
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
    tol_mm, vtol_mm = 1000 * fit.tolerance_m, 1000 * fit.vertical_tolerance_m
    notes: list[str] = []
    for cp in fit.control_points:
        if cp.outlier:
            # Its miss against the fit to the other points (for an excluded point the
            # leave-one-out residuals are its residuals: the final fit is that fit).
            plan, height = cp.loo_horizontal_m or 0.0, cp.loo_vertical_m
            misses = []
            if plan > fit.tolerance_m:
                misses.append(f"{1000 * plan:.0f} mm in plan")
            if height is not None and height > fit.vertical_tolerance_m:
                misses.append(f"{1000 * height:.0f} mm in height")
            if not misses:  # defensive: a flagged point misses a tolerance by definition
                misses.append(f"{1000 * plan:.0f} mm in plan")
            how = (
                "it is still used in the fit; fix it or exclude it"
                if outlier_kept
                else "it was excluded from the fit"
            )
            notes.append(
                f"Control point {cp.name} is an outlier ({' and '.join(misses)} from where "
                f"the other points put it): {how}."
            )
    if not fit.outliers and not fit.consistent:
        miss = f"{1000 * fit.max_horizontal_m:.0f} mm in plan (tolerance {tol_mm:.0f} mm)"
        if fit.max_vertical_m is not None:
            miss += (
                f" and {1000 * fit.max_vertical_m:.0f} mm in height (tolerance {vtol_mm:.0f} mm)"
            )
        reason = (
            "no single point explains it: the survey or the picking of the marks is less "
            "precise than the tolerances allow, or the file has a systematic error"
            if fit.n_used >= 4
            else "with fewer than four points the culprit cannot be located"
        )
        notes.append(
            f"Control points disagree with the fit by up to {miss}, and {reason}; check point "
            "order, units and the E/N column order."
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
    elif fit.redundancy_vertical == 0:
        notes.append(
            "Only one control point has a height in both frames: the height offset rests on "
            "it alone, so an error in that height would shift the whole scan unnoticed."
        )
    if fit.crs is None:
        notes.append(
            "No coordinate reference system was given for the map coordinates: outputs "
            "carry them unlabelled, and the GeoJSON cannot convert them to WGS84 "
            "longitude/latitude."
        )
    return tuple(notes)


def estimate_georeference(
    local_points: NDArray[np.floating],
    world_points: NDArray[np.floating],
    *,
    crs: str | None = None,
    estimate_scale: bool = False,
    min_baseline_m: float = 0.0,
    min_offset_m: float = 0.0,
    allow_collinear: bool = True,
) -> Georeference:
    """Fit a :class:`Georeference` to control points (least squares).

    Thin wrapper of :func:`fit_control_points` for (N, 3) arrays with complete
    heights; use that function for residuals, outliers and partial heights.

    Unlike :func:`fit_control_points` it accepts by default every point set that the
    original version of this function accepted: any set whose points do not coincide
    in plan, however closely spaced or collinear. Pass ``min_baseline_m``,
    ``min_offset_m`` and ``allow_collinear=False`` for the stricter checks (the
    :data:`DEFAULT_MIN_BASELINE_M` and :data:`DEFAULT_MIN_OFFSET_M` of the control-point
    workflow).

    Args:
        local_points: (N, 3) control point coordinates in the scan's local frame.
        world_points: (N, 3) the same points in the target CRS.
        crs: Target CRS label stored on the result.
        estimate_scale: Also estimate a uniform scale. Leave off for metric scans:
            with few, closely spaced control points a free scale mostly absorbs noise.
        min_baseline_m, min_offset_m, allow_collinear: Geometry checks, as in
            :func:`fit_control_points` (off by default).

    Raises:
        ValueError: fewer than two points, mismatched shapes, non-finite values,
            control points that coincide in plan, or a set the requested geometry
            checks reject.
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
    return fit_control_points(
        points,
        crs=crs,
        estimate_scale=estimate_scale,
        min_baseline_m=min_baseline_m,
        min_offset_m=min_offset_m,
        allow_collinear=allow_collinear,
    ).transform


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
    "DEFAULT_VERTICAL_TOLERANCE_M",
    "MAX_CONTROL_POINTS",
    "MAX_CONTROL_POINTS_BYTES",
    "MAX_NAME_LENGTH",
    "OUTLIER_SIGNIFICANCE_HORIZONTAL",
    "OUTLIER_SIGNIFICANCE_VERTICAL",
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
