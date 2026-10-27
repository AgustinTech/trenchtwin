"""Exporters: as-built DXF, GeoJSON and the 3D viewer bundle for a :class:`TwinResult`.

All geometry is expressed in the local frame of the result (metres, z up) unless the explicit
``origin`` and ``rotation_deg`` map transform is given for GeoJSON or DXF.  The trench rectangle
is rebuilt from ``trench.centre_line``, ``trench.length`` and ``trench.width`` so the exports are
correct for any yaw of the trench axis.

Viewer bundle schema (``viewer_data.json``, version 1; coordinates in the local frame, not
re-centred -- subtract ``bounds.centre`` before building float32 buffers)::

    {
      "version": 1, "units": "m", "up_axis": "z",
      "n_points": int, "n_points_total": int,
      "points": [x0, y0, z0, x1, y1, z1, ...],   # flattened, len == 3 * n_points <= 3 * max_points
      "colors": [r0, g0, b0, ...] | null,         # uint8, same point order
      "bounds": {"min": [x, y, z], "max": [x, y, z], "centre": [x, y, z]},
      "trench": {"ground_z", "floor_z", "depth", "width", "length", "direction": [ux, uy, 0],
                 "centre_line": [[x, y, z], ...],
                 "outline": [[x, y, z], ...],          # closed ring at ground level
                 "floor_outline": [[x, y, z], ...]},   # closed ring at floor level
      "pipes": [{"id", "radius", "diameter_mm", "start", "end", "axis_point", "direction",
                 "length_m", "depth_m", "cover_m", "n_inliers", "rms_error"}, ...],
      "measurements": {...Measurements...}, "qa": {"passed": bool, "issues": [...]},
      "meta": {scalar entries of TwinResult.meta}
    }
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ezdxf
import numpy as np
from ezdxf import transform, units
from ezdxf.enums import TextEntityAlignment
from ezdxf.math import Matrix44

from trenchtwin.models import Pipe, Trench, TwinResult

__all__ = ["VIEWER_DATA_FILENAME", "export_dxf", "export_geojson", "export_viewer_bundle"]

PathLike = str | os.PathLike

VIEWER_DATA_FILENAME = "viewer_data.json"
VIEWER_BUNDLE_VERSION = 1

# DXF layer name -> (ACI colour, linetype)
_LAYERS: dict[str, tuple[int, str]] = {
    "TRENCH_OUTLINE": (7, "Continuous"),
    "PIPE_AXIS": (5, "CENTER"),
    "PIPE_OUTLINE": (30, "Continuous"),
    "DIMENSIONS": (3, "Continuous"),
    "TEXT": (2, "Continuous"),
}
_SECTION_BLOCK = "CROSS_SECTION"
_MAX_QA_LINES = 10
_MAX_CENTRE_LINE_POINTS = 512
_EPS = 1e-9


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Frame:
    """Plan-view rectangle of the trench: centre, axis ``u``, left normal ``n`` and half sizes."""

    centre: np.ndarray  # (2,)
    u: np.ndarray       # (2,) unit vector along the trench axis
    n: np.ndarray       # (2,) unit vector, u rotated +90 deg (left of travel)
    half_length: float
    half_width: float

    @property
    def right(self) -> np.ndarray:
        """Unit vector to the right of the direction of travel."""
        return -self.n

    def corners(self) -> np.ndarray:
        """(4,2) corners, counter-clockwise: (-L,-W), (+L,-W), (+L,+W), (-L,+W)."""
        c, u, n = self.centre, self.u, self.n
        hl, hw = self.half_length, self.half_width
        return np.array(
            [
                c - hl * u - hw * n,
                c + hl * u - hw * n,
                c + hl * u + hw * n,
                c - hl * u + hw * n,
            ]
        )


@dataclass(frozen=True)
class _MapTransform:
    """Manual local-to-map XY rigid transform, with angle positive counter-clockwise."""

    origin: tuple[float, float]
    rotation_deg: float
    crs: str

    @classmethod
    def parse(cls, origin: tuple[float, float], rotation_deg: float, crs: str) -> _MapTransform:
        """Validate caller-supplied transform metadata before writing any output."""
        try:
            values = tuple(float(v) for v in origin)
        except (TypeError, ValueError) as exc:
            raise ValueError("origin must be a pair of finite numbers (x, y)") from exc
        if len(values) != 2 or not all(math.isfinite(v) for v in values):
            raise ValueError("origin must be a pair of finite numbers (x, y)")
        try:
            angle = float(rotation_deg)
        except (TypeError, ValueError) as exc:
            raise ValueError("rotation_deg must be a finite angle in degrees") from exc
        if not math.isfinite(angle):
            raise ValueError("rotation_deg must be a finite angle in degrees")
        if not isinstance(crs, str) or not crs.strip():
            raise ValueError("crs must be a non-empty string such as 'EPSG:25832'")
        return cls((values[0], values[1]), angle, crs.strip())

    @property
    def is_identity(self) -> bool:
        """Whether map XY coincides with the local XY coordinates."""
        return self.origin == (0.0, 0.0) and self.rotation_deg == 0.0

    def xy(self, xy: np.ndarray) -> np.ndarray:
        """Apply map_xy = origin + R(rotation_deg) @ local_xy."""
        a = math.radians(self.rotation_deg)
        c, s = math.cos(a), math.sin(a)
        x, y = np.asarray(xy, dtype=float)[:2]
        return np.array([self.origin[0] + c * x - s * y,
                         self.origin[1] + s * x + c * y])


def _canonical_sign(u: np.ndarray) -> np.ndarray:
    """Flip ``u`` so that the result does not depend on the arbitrary sign of an eigenvector."""
    if u[0] < -_EPS or (abs(u[0]) <= _EPS and u[1] < 0):
        return -u
    return u


def _principal_direction(xy: np.ndarray) -> np.ndarray | None:
    """First principal direction of (M,2) points, signed first->last; None if degenerate."""
    if xy.shape[0] < 2:
        return None
    centred = xy - xy.mean(axis=0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    if s[0] <= _EPS:
        return None
    u = vt[0] / np.linalg.norm(vt[0])
    along = float(np.dot(xy[-1] - xy[0], u))
    if abs(along) > _EPS:
        return u if along > 0 else -u
    return _canonical_sign(u)


def _finite_rows(arr: Any, width: int) -> np.ndarray:
    """Return ``arr`` as an (M,width) float array without non-finite rows (empty if malformed)."""
    a = np.asarray(arr, dtype=float)
    if a.ndim != 2 or a.shape[1] < width:
        return np.empty((0, width))
    a = a[:, :width]
    return a[np.isfinite(a).all(axis=1)]


def _trench_frame(result: TwinResult) -> _Frame:
    """Build the plan-view rectangle of the trench, for any yaw of the trench axis."""
    trench = result.trench
    width = float(trench.width)
    length = float(trench.length)
    if not math.isfinite(width) or width <= 0:
        raise ValueError(f"cannot export a trench with non-positive width ({width!r})")

    centre_line = _finite_rows(trench.centre_line, 2)
    pipe_dirs = [
        np.asarray(p.direction, dtype=float)[:2]
        for p in result.pipes
        if np.linalg.norm(np.asarray(p.direction, dtype=float)[:2]) > _EPS
    ]
    mask_pts = np.empty((0, 2))
    try:
        mask = np.asarray(trench.mask, dtype=bool)
        pts = np.asarray(result.cloud.points, dtype=float)
        if mask.ndim == 1 and mask.shape[0] == pts.shape[0]:
            mask_pts = _finite_rows(pts[mask], 2)
    except (TypeError, ValueError):
        mask_pts = np.empty((0, 2))

    # Axis direction: centre line > pipes > trench-interior points > +x.
    u = _principal_direction(centre_line) if centre_line.shape[0] >= 2 else None
    if u is None and pipe_dirs:
        ref = pipe_dirs[0] / np.linalg.norm(pipe_dirs[0])
        acc = np.zeros(2)
        for d in pipe_dirs:
            d = d / np.linalg.norm(d)
            acc += d if float(np.dot(d, ref)) >= 0 else -d
        u = _canonical_sign(acc / np.linalg.norm(acc)) if np.linalg.norm(acc) > _EPS else None
    if u is None and mask_pts.shape[0] >= 3:
        u = _principal_direction(mask_pts)
        if u is not None:
            u = _canonical_sign(u)
    if u is None:
        u = np.array([1.0, 0.0])
    n = np.array([-u[1], u[0]])

    # Centre and extent along the axis.
    extent = 0.0
    if centre_line.shape[0] >= 1:
        mean = centre_line[:, :2].mean(axis=0)
        t = (centre_line[:, :2] - mean) @ u
        centre = mean + u * float((t.min() + t.max()) / 2.0)
        extent = float(t.max() - t.min())
    elif result.pipes:
        mids = np.array(
            [(np.asarray(p.start)[:2] + np.asarray(p.end)[:2]) / 2 for p in result.pipes]
        )
        centre = mids.mean(axis=0)
    elif mask_pts.shape[0]:
        centre = mask_pts.mean(axis=0)
    else:
        centre = np.zeros(2)

    if math.isfinite(length) and length > 0:
        half_length = length / 2.0
    elif extent > _EPS:
        half_length = extent / 2.0
    else:
        raise ValueError(f"cannot export a trench with non-positive length ({length!r})")
    return _Frame(centre=centre, u=u, n=n, half_length=half_length, half_width=width / 2.0)


def _pipe_info(trench: Trench, pipe: Pipe, index: int) -> dict[str, Any]:
    """Derived per-pipe attributes. depth_m = axis below ground, cover_m = crown below ground."""
    start = np.asarray(pipe.start, dtype=float)
    end = np.asarray(pipe.end, dtype=float)
    mid = (start + end) / 2.0
    radius = float(pipe.radius)
    depth = float(trench.ground_z) - float(mid[2])
    return {
        "id": index + 1,
        "radius": radius,
        "diameter_mm": round(2000.0 * radius, 1),
        "start": start,
        "end": end,
        "mid": mid,
        "length_m": float(np.linalg.norm(end - start)),
        "depth_m": depth,
        "cover_m": depth - radius,
    }


def _ring_closed(corners: np.ndarray) -> np.ndarray:
    return np.vstack([corners, corners[:1]])


# --------------------------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------------------------
def _jsonable(obj: Any) -> Any:
    """Convert numpy / pydantic-ish values to strict-JSON-safe Python values (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return _jsonable(obj.item())
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def _write_json(path: Path, obj: Any, indent: int | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    separators = None if indent else (",", ":")
    text = json.dumps(_jsonable(obj), indent=indent, separators=separators, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def _xyz(p: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.asarray(p, dtype=float)[:3]]


# --------------------------------------------------------------------------------------------
# DXF
# --------------------------------------------------------------------------------------------
def _clean_text(text: str, limit: int = 120) -> str:
    """Single-line, printable DXF text."""
    out = " ".join(str(text).split())
    out = re.sub(r"[\x00-\x1f\x7f]", "", out)
    return out if len(out) <= limit else out[: limit - 3] + "..."


def _add_text(
    layout: Any,
    text: str,
    xy: tuple[float, float],
    height: float,
    rotation: float = 0.0,
    align: TextEntityAlignment = TextEntityAlignment.LEFT,
) -> None:
    entity = layout.add_text(
        _clean_text(text), height=height, rotation=rotation, dxfattribs={"layer": "TEXT"}
    )
    entity.set_placement((float(xy[0]), float(xy[1])), align=align)


def _readable_angle_deg(vec: np.ndarray) -> float:
    """Text rotation (degrees) along ``vec`` that never reads upside down."""
    ang = math.degrees(math.atan2(vec[1], vec[0]))
    if ang > 90.0 + 1e-9:
        ang -= 180.0
    elif ang <= -90.0 + 1e-9:
        ang += 180.0
    return ang


def _dim_override(th: float) -> dict[str, float]:
    return {
        "dimtxt": th,
        "dimasz": 0.8 * th,
        "dimexe": 0.5 * th,
        "dimexo": 0.3 * th,
        "dimgap": 0.3 * th,
        "dimdec": 2,
    }


def _build_section_block(doc: Any, result: TwinResult, frame: _Frame, th: float) -> float:
    """Create the CROSS_SECTION block (x = to the right looking along the axis, y = z - ground).

    Returns the half extent of the block in x (used to place the INSERT).
    """
    trench = result.trench
    width = 2.0 * frame.half_width
    depth = max(float(trench.ground_z - trench.floor_z), 0.0)
    ext = max(0.4, 0.5 * width)
    x_left = -(width / 2.0 + ext)
    x_right = width / 2.0 + ext
    blk = doc.blocks.new(name=_SECTION_BLOCK)

    blk.add_lwpolyline(
        [
            (x_left, 0.0),
            (-width / 2.0, 0.0),
            (-width / 2.0, -depth),
            (width / 2.0, -depth),
            (width / 2.0, 0.0),
            (x_right, 0.0),
        ],
        dxfattribs={"layer": "TRENCH_OUTLINE"},
    )

    infos = [_pipe_info(trench, p, i) for i, p in enumerate(result.pipes)]
    for info in infos:
        lateral = float(np.dot(info["mid"][:2] - frame.centre, frame.right))
        zc = float(info["mid"][2] - trench.ground_z)
        blk.add_circle((lateral, zc), info["radius"], dxfattribs={"layer": "PIPE_OUTLINE"})
        _add_text(blk, f"P{info['id']}", (lateral, zc + info["radius"] + 0.4 * th), th)

    blk.add_linear_dim(
        base=(0.0, 3.0 * th),
        p1=(-width / 2.0, 0.0),
        p2=(width / 2.0, 0.0),
        angle=0,
        dimstyle="EZDXF",
        override=_dim_override(th),
        text="<> m",
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()
    if depth > _EPS:
        blk.add_linear_dim(
            base=(x_right + 3.0 * th, -depth / 2.0),
            p1=(width / 2.0, 0.0),
            p2=(width / 2.0, -depth),
            angle=90,
            dimstyle="EZDXF",
            override=_dim_override(th),
            text="<> m",
            dxfattribs={"layer": "DIMENSIONS"},
        ).render()

    _add_text(blk, "SECTION (looking along trench axis)", (x_left, 7.0 * th), th)
    y = -depth - 2.5 * th
    for info in infos:
        lateral = float(np.dot(info["mid"][:2] - frame.centre, frame.right))
        line = (
            f"P{info['id']}: dia {info['diameter_mm']:.0f} mm, depth {info['depth_m']:.2f} m, "
            f"cover {info['cover_m']:.2f} m, offset {lateral:+.2f} m"
        )
        _add_text(blk, line, (x_left, y), th)
        y -= 1.7 * th
    return x_right + 6.0 * th


def export_dxf(
    result: TwinResult,
    path: PathLike,
    origin: tuple[float, float] = (0.0, 0.0),
    rotation_deg: float = 0.0,
    crs: str = "EPSG:25832",
) -> None:
    """Write an as-built DXF (ezdxf, R2018, metres).

    Modelspace holds the plan view (local frame by default, z = 0): one closed ``LWPOLYLINE`` on
    ``TRENCH_OUTLINE``, per pipe one ``LINE`` on ``PIPE_AXIS`` and one closed ``LWPOLYLINE``
    (``CIRCLE`` for vertical pipes) on ``PIPE_OUTLINE``, aligned dimensions on ``DIMENSIONS`` and
    labels / a QA summary on ``TEXT``.  A ``CROSS_SECTION`` block (also using those layers) is
    inserted to the right of the plan view. ``origin`` and ``rotation_deg`` apply the same manual
    rigid XY transform to every modelspace entity; ``crs`` is a user-supplied label in the summary,
    not a DXF coordinate-system definition or a reprojection.

    Raises:
        ValueError: if the transform is malformed or the trench has a non-positive width or length.
    """
    map_transform = _MapTransform.parse(origin, rotation_deg, crs)
    frame = _trench_frame(result)
    trench = result.trench
    corners = frame.corners()

    doc = ezdxf.new("R2018", setup=True)
    doc.units = units.M
    doc.header["$MEASUREMENT"] = 1
    for name, (color, linetype) in _LAYERS.items():
        doc.layers.add(name, color=color, linetype=linetype)
    msp = doc.modelspace()

    # Extents of everything in the plan, to size text and place the section / summary.
    plan_pts = [corners]
    infos = [_pipe_info(trench, p, i) for i, p in enumerate(result.pipes)]
    for info in infos:
        plan_pts.append(np.array([info["start"][:2], info["end"][:2]]))
    allp = np.vstack(plan_pts)
    bmin, bmax = allp.min(axis=0), allp.max(axis=0)
    th = float(np.clip(0.015 * max(bmax - bmin), 0.08, 0.4))
    margin = max(1.5, 8.0 * th)

    # Trench outline.
    msp.add_lwpolyline(
        [(float(x), float(y)) for x, y in corners],
        close=True,
        dxfattribs={"layer": "TRENCH_OUTLINE"},
    )

    # Pipes.
    for info in infos:
        s2, e2 = info["start"][:2], info["end"][:2]
        d = e2 - s2
        if np.linalg.norm(d) <= _EPS:
            d = np.asarray(result.pipes[info["id"] - 1].direction, dtype=float)[:2]
        msp.add_line(
            (float(s2[0]), float(s2[1]), 0.0),
            (float(e2[0]), float(e2[1]), 0.0),
            dxfattribs={"layer": "PIPE_AXIS"},
        )
        dn = float(np.linalg.norm(d))
        if dn > _EPS:
            d = d / dn
            nrm = np.array([-d[1], d[0]]) * info["radius"]
            rect = [s2 + nrm, e2 + nrm, e2 - nrm, s2 - nrm]
            msp.add_lwpolyline(
                [(float(x), float(y)) for x, y in rect],
                close=True,
                dxfattribs={"layer": "PIPE_OUTLINE"},
            )
            label_pos = (s2 + e2) / 2.0 + np.array([-d[1], d[0]]) * (info["radius"] + 0.8 * th)
            _add_text(
                msp,
                f"P{info['id']} dia {info['diameter_mm']:.0f} mm",
                (float(label_pos[0]), float(label_pos[1])),
                th,
                rotation=_readable_angle_deg(d),
                align=TextEntityAlignment.MIDDLE_CENTER,
            )
        else:
            msp.add_circle(
                (float(s2[0]), float(s2[1])), info["radius"], dxfattribs={"layer": "PIPE_OUTLINE"}
            )
            _add_text(
                msp,
                f"P{info['id']} dia {info['diameter_mm']:.0f} mm",
                (float(s2[0]), float(s2[1]) + info["radius"] + th),
                th,
            )

    # Plan dimensions (outside the rectangle: negative distance = right of the p1->p2 direction).
    dim_dist = -3.0 * th
    msp.add_aligned_dim(
        p1=tuple(corners[0]),
        p2=tuple(corners[1]),
        distance=dim_dist,
        dimstyle="EZDXF",
        override=_dim_override(th),
        text="<> m",
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()
    msp.add_aligned_dim(
        p1=tuple(corners[1]),
        p2=tuple(corners[2]),
        distance=dim_dist,
        dimstyle="EZDXF",
        override=_dim_override(th),
        text="<> m",
        dxfattribs={"layer": "DIMENSIONS"},
    ).render()

    # Cross-section block to the right of the plan view.
    half_x = _build_section_block(doc, result, frame, 0.6 * th)
    msp.add_blockref(
        _SECTION_BLOCK,
        (float(bmax[0] + margin + half_x), float((bmin[1] + bmax[1]) / 2.0)),
        dxfattribs={"layer": "0"},
    )

    # Summary below the plan view.
    m = result.measurements
    diameters = ", ".join(f"{d:.0f}" for d in m.pipe_diameters_mm) or "-"
    n_err = sum(1 for i in result.qa.issues if i.severity == "error")
    n_warn = sum(1 for i in result.qa.issues if i.severity == "warning")
    coordinate_note = (
        f"map XY, metres; caller CRS label {map_transform.crs}"
        if not map_transform.is_identity else "local frame, metres"
    )
    lines = [
        f"TRENCHTWIN AS-BUILT - PLAN VIEW ({coordinate_note})",
        (
            f"Length {m.length_m:.2f} m | mean width {m.mean_width_m:.2f} m | "
            f"max depth {m.max_depth_m:.2f} m | volume {m.volume_m3:.2f} m3"
        ),
        f"Pipes: {m.n_pipes} (dia mm: {diameters}) | points: {m.point_count}",
        (
            f"QA: {'PASSED' if result.qa.passed else 'FAILED'} "
            f"({n_err} error(s), {n_warn} warning(s))"
        ),
    ]
    for issue in result.qa.issues[:_MAX_QA_LINES]:
        lines.append(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
    if len(result.qa.issues) > _MAX_QA_LINES:
        lines.append(f"  ... +{len(result.qa.issues) - _MAX_QA_LINES} more")
    y = float(bmin[1]) - margin
    for line in lines:
        _add_text(msp, line, (float(bmin[0]), y), th)
        y -= 1.7 * th

    if not map_transform.is_identity:
        matrix = Matrix44.chain(
            Matrix44.z_rotate(math.radians(map_transform.rotation_deg)),
            Matrix44.translate(*map_transform.origin, 0.0),
        )
        log = transform.inplace(msp, matrix)
        if len(log):
            raise ValueError("DXF coordinate transform failed for one or more entities")

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(out))


# --------------------------------------------------------------------------------------------
# GeoJSON
# --------------------------------------------------------------------------------------------
def _crs_member(crs: str) -> dict[str, Any]:
    """Legacy GeoJSON named-CRS member (still read by GDAL / QGIS)."""
    match = re.fullmatch(r"EPSG:(\d+)", crs.strip(), flags=re.IGNORECASE)
    name = f"urn:ogc:def:crs:EPSG::{match.group(1)}" if match else crs.strip()
    return {"type": "name", "properties": {"name": name}}


def export_geojson(
    result: TwinResult,
    path: PathLike,
    origin: tuple[float, float] = (0.0, 0.0),
    crs: str = "EPSG:25832",
    rotation_deg: float = 0.0,
) -> None:
    """Write a GeoJSON FeatureCollection: the trench polygon and one LineString per pipe.

    Local x / y are rotated counter-clockwise by ``rotation_deg`` around local (0, 0), then shifted
    by ``origin`` (map easting / northing of local (0, 0)). Positions have 0.1 mm resolution.
    ``crs`` is recorded as a legacy named-CRS member supplied by the caller; this does not
    reproject coordinates. Pipe ``depth_m`` is the depth of the pipe axis below ground, ``cover_m``
    the depth of the pipe crown below ground. The trench ring is closed and counter-clockwise.

    Raises:
        ValueError: for a malformed transform or a degenerate trench.
    """
    map_transform = _MapTransform.parse(origin, rotation_deg, crs)
    frame = _trench_frame(result)
    trench = result.trench
    m = result.measurements

    def pos(xy: np.ndarray) -> list[float]:
        p = map_transform.xy(xy)
        return [round(float(p[0]), 4), round(float(p[1]), 4)]

    ring = [pos(c) for c in _ring_closed(frame.corners())]
    features: list[dict[str, Any]] = [
        {
            "type": "Feature",
            "id": "trench",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "kind": "trench",
                "length_m": m.length_m,
                "mean_width_m": m.mean_width_m,
                "max_depth_m": m.max_depth_m,
                "mean_depth_m": m.mean_depth_m,
                "volume_m3": m.volume_m3,
                "n_pipes": m.n_pipes,
                "ground_z_m": float(trench.ground_z),
                "floor_z_m": float(trench.floor_z),
                "qa_passed": bool(result.qa.passed),
                "qa_issue_codes": [i.code for i in result.qa.issues],
            },
        }
    ]
    all_pos = list(ring)
    for i, pipe in enumerate(result.pipes):
        info = _pipe_info(trench, pipe, i)
        coords = [pos(info["start"]), pos(info["end"])]
        all_pos.extend(coords)
        features.append(
            {
                "type": "Feature",
                "id": f"pipe-{info['id']}",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "kind": "pipe",
                    "pipe_id": info["id"],
                    "diameter_mm": info["diameter_mm"],
                    "depth_m": round(info["depth_m"], 4),
                    "cover_m": round(info["cover_m"], 4),
                    "length_m": round(info["length_m"], 4),
                    "n_inliers": int(pipe.n_inliers),
                    "rms_error_m": float(pipe.rms_error),
                },
            }
        )

    arr = np.array(all_pos)
    collection = {
        "type": "FeatureCollection",
        "crs": _crs_member(map_transform.crs),
        "bbox": [
            float(arr[:, 0].min()),
            float(arr[:, 1].min()),
            float(arr[:, 0].max()),
            float(arr[:, 1].max()),
        ],
        "metadata": {
            "generator": "trenchtwin",
            "crs": map_transform.crs,
            "origin": list(map_transform.origin),
            "rotation_deg": map_transform.rotation_deg,
            "units": "m",
            "depth_m": "pipe axis below ground",
            "cover_m": "pipe crown below ground",
        },
        "features": features,
    }
    _write_json(Path(path), collection, indent=2)


# --------------------------------------------------------------------------------------------
# Viewer bundle
# --------------------------------------------------------------------------------------------
def _sample_indices(n: int, k: int) -> np.ndarray:
    """Deterministic uniform subsample of ``k`` of ``n`` indices (sorted); all if k >= n."""
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(n, size=k, replace=False))


def _decimate(arr: np.ndarray, limit: int) -> np.ndarray:
    if arr.shape[0] <= limit:
        return arr
    idx = np.unique(np.linspace(0, arr.shape[0] - 1, limit).round().astype(int))
    return arr[idx]


def export_viewer_bundle(result: TwinResult, out_dir: PathLike, max_points: int = 250000) -> None:
    """Write ``viewer_data.json`` (schema in the module docstring) into ``out_dir``.

    The cloud is deterministically sub-sampled to at most ``max_points`` points (non-finite points
    are dropped) and written as flattened ``[x0, y0, z0, x1, ...]`` floats rounded to 1 mm.

    Raises:
        ValueError: if ``max_points`` is negative or the trench is degenerate.
    """
    if max_points < 0:
        raise ValueError("max_points must be >= 0")
    frame = _trench_frame(result)
    trench = result.trench

    pts = np.asarray(result.cloud.points, dtype=float).reshape(-1, 3)
    finite = np.isfinite(pts).all(axis=1)
    pts_f = pts[finite]
    colors = result.cloud.colors
    cols_f = None
    if colors is not None:
        carr = np.asarray(colors)
        if carr.ndim == 2 and carr.shape[0] == pts.shape[0] and carr.shape[1] >= 3:
            cols_f = carr[finite][:, :3]
    idx = _sample_indices(pts_f.shape[0], int(max_points))
    pts_s = pts_f[idx]

    corners = frame.corners()
    outline = [[*map(float, c), float(trench.ground_z)] for c in _ring_closed(corners)]
    floor_outline = [[*map(float, c), float(trench.floor_z)] for c in _ring_closed(corners)]
    centre_line = _decimate(_finite_rows(trench.centre_line, 3), _MAX_CENTRE_LINE_POINTS)

    pipes_out = []
    for i, pipe in enumerate(result.pipes):
        info = _pipe_info(trench, pipe, i)
        pipes_out.append(
            {
                "id": info["id"],
                "radius": info["radius"],
                "diameter_mm": info["diameter_mm"],
                "start": _xyz(info["start"]),
                "end": _xyz(info["end"]),
                "axis_point": _xyz(pipe.axis_point),
                "direction": _xyz(pipe.direction),
                "length_m": round(info["length_m"], 4),
                "depth_m": round(info["depth_m"], 4),
                "cover_m": round(info["cover_m"], 4),
                "n_inliers": int(pipe.n_inliers),
                "rms_error": float(pipe.rms_error),
            }
        )

    bound_src = [pts_s, np.array([[*c, trench.floor_z] for c in corners]),
                 np.array([[*c, trench.ground_z] for c in corners])]
    for p in pipes_out:
        bound_src.append(np.array([p["start"], p["end"]]))
    allb = np.vstack(bound_src)
    bmin, bmax = allb.min(axis=0), allb.max(axis=0)

    meta = {
        k: v
        for k, v in (result.meta or {}).items()
        if isinstance(v, (str, int, float, bool, np.generic)) or v is None
    }
    bundle = {
        "version": VIEWER_BUNDLE_VERSION,
        "units": "m",
        "up_axis": "z",
        "n_points": int(pts_s.shape[0]),
        "n_points_total": int(pts.shape[0]),
        "points": np.round(pts_s, 3).ravel().tolist(),
        "colors": None if cols_f is None else cols_f[idx].astype(int).ravel().tolist(),
        "bounds": {
            "min": _xyz(bmin),
            "max": _xyz(bmax),
            "centre": _xyz((bmin + bmax) / 2.0),
        },
        "trench": {
            "ground_z": float(trench.ground_z),
            "floor_z": float(trench.floor_z),
            "depth": float(trench.ground_z - trench.floor_z),
            "width": float(trench.width),
            "length": float(trench.length),
            "direction": [float(frame.u[0]), float(frame.u[1]), 0.0],
            "centre_line": [_xyz(p) for p in centre_line],
            "outline": [[round(v, 4) for v in p] for p in outline],
            "floor_outline": [[round(v, 4) for v in p] for p in floor_outline],
        },
        "pipes": pipes_out,
        "measurements": result.measurements.model_dump(),
        "qa": result.qa.model_dump(),
        "meta": meta,
    }
    _write_json(Path(out_dir) / VIEWER_DATA_FILENAME, bundle, indent=None)
