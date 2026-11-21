"""Shared data model: the contract between I/O, analysis, exports, report and API.

Coordinate conventions
----------------------
* ``PointCloud.xyz`` holds *local* coordinates in metres. World (projected CRS)
  coordinates are ``xyz + offset``. Large projected coordinates (UTM etc.) are
  shifted by an offset so float64 maths stays precise and numbers stay small.
* Every geometric quantity stored in :class:`Analysis` (frame, planes,
  centerline, outline, utility axes, utility part boxes) is in the same *local*
  coordinates.
  Exporters add ``Analysis.cloud.offset`` to get world coordinates.
* Z is up. Elevations are metres in the cloud's vertical datum.
* The trench frame is right-handed: ``u`` runs along the trench axis
  (stations increase along ``u``), ``v`` across it (left of ``u`` is +v) and
  ``w`` is up. ``station`` is the coordinate along ``u`` in metres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from trenchtwin.georef import GeorefFit

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]

#: Absolute XY coordinate above which a cloud is considered georeferenced and
#: gets shifted by an offset when built with :meth:`PointCloud.from_world`.
GEOREF_THRESHOLD = 1.0e4


class Label(IntEnum):
    """Per-point semantic class. Values are stable: they are written to files."""

    UNCLASSIFIED = 0
    GROUND = 1
    WALL = 2
    FLOOR = 3
    UTILITY = 4
    NOISE = 5


LABEL_NAMES: dict[Label, str] = {
    Label.UNCLASSIFIED: "Unclassified",
    Label.GROUND: "Ground",
    Label.WALL: "Wall",
    Label.FLOOR: "Floor",
    Label.UTILITY: "Utility",
    Label.NOISE: "Noise",
}

#: Display colours (sRGB hex) shared by the viewer, report and exports.
LABEL_COLORS: dict[Label, str] = {
    Label.UNCLASSIFIED: "#8E8E93",
    Label.GROUND: "#A2845E",
    Label.WALL: "#C7A27C",
    Label.FLOOR: "#00C3D0",
    Label.UTILITY: "#FF9F0A",
    Label.NOISE: "#FF453A",
}


def _as_vec3(value: object, name: str) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have 3 components, got shape {arr.shape}")
    return arr


@dataclass(slots=True)
class PointCloud:
    """A point cloud in local coordinates. World coordinates = ``xyz + offset``."""

    xyz: FloatArray
    offset: FloatArray = field(default_factory=lambda: np.zeros(3))
    crs: str | None = None
    intensity: NDArray[np.float32] | None = None
    rgb: UInt8Array | None = None

    def __post_init__(self) -> None:
        xyz = np.asarray(self.xyz, dtype=np.float64)
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"xyz must have shape (N, 3), got {xyz.shape}")
        if not np.all(np.isfinite(xyz)):
            raise ValueError("xyz contains NaN or infinite values")
        self.xyz = xyz
        self.offset = _as_vec3(self.offset, "offset")
        n = len(xyz)
        if self.intensity is not None:
            self.intensity = np.asarray(self.intensity, dtype=np.float32).reshape(-1)
            if len(self.intensity) != n:
                raise ValueError("intensity length does not match number of points")
        if self.rgb is not None:
            self.rgb = np.asarray(self.rgb, dtype=np.uint8)
            if self.rgb.shape != (n, 3):
                raise ValueError(f"rgb must have shape ({n}, 3), got {self.rgb.shape}")

    def __len__(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def world(self) -> FloatArray:
        """World coordinates (``xyz + offset``)."""
        return self.xyz + self.offset

    def subset(self, selector: NDArray[np.bool_] | NDArray[np.intp]) -> PointCloud:
        """Return a new cloud with the selected points (boolean mask or indices)."""
        return PointCloud(
            xyz=self.xyz[selector],
            offset=self.offset.copy(),
            crs=self.crs,
            intensity=None if self.intensity is None else self.intensity[selector],
            rgb=None if self.rgb is None else self.rgb[selector],
        )

    @classmethod
    def from_world(
        cls,
        world_xyz: NDArray[np.floating],
        *,
        crs: str | None = None,
        intensity: NDArray[np.floating] | None = None,
        rgb: NDArray[np.integer] | None = None,
    ) -> PointCloud:
        """Build a cloud from world coordinates, choosing an offset when needed.

        If any |x| or |y| exceeds :data:`GEOREF_THRESHOLD` the offset is
        ``(floor(min x), floor(min y), 0)``; otherwise it is zero. Z is never
        shifted so elevations stay readable.
        """
        world = np.asarray(world_xyz, dtype=np.float64)
        if world.ndim != 2 or world.shape[1] != 3:
            raise ValueError(f"world_xyz must have shape (N, 3), got {world.shape}")
        offset = np.zeros(3)
        if len(world) and np.abs(world[:, :2]).max() > GEOREF_THRESHOLD:
            offset[:2] = np.floor(world[:, :2].min(axis=0))
        return cls(
            xyz=world - offset,
            offset=offset,
            crs=crs,
            intensity=None if intensity is None else np.asarray(intensity, np.float32),
            rgb=None if rgb is None else np.asarray(rgb, np.uint8),
        )


@dataclass(slots=True)
class Plane:
    """Plane ``normal . p + d = 0`` with a unit normal pointing up (normal[2] >= 0)."""

    normal: FloatArray
    d: float

    def __post_init__(self) -> None:
        n = _as_vec3(self.normal, "normal")
        norm = float(np.linalg.norm(n))
        if norm == 0.0:
            raise ValueError("plane normal must be non-zero")
        n, d = n / norm, float(self.d) / norm
        if n[2] < 0:
            n, d = -n, -d
        self.normal, self.d = n, d

    def signed_distance(self, xyz: NDArray[np.floating]) -> FloatArray:
        """Signed distance of points to the plane (positive above)."""
        return np.asarray(xyz, dtype=np.float64) @ self.normal + self.d

    def z_at(self, x: NDArray[np.floating] | float, y: NDArray[np.floating] | float) -> FloatArray:
        """Elevation of the plane at (x, y). Requires a non-vertical plane."""
        a, b, c = self.normal
        if abs(c) < 1e-9:
            raise ValueError("vertical plane has no unique z")
        return np.asarray(-(a * np.asarray(x) + b * np.asarray(y) + self.d) / c, dtype=np.float64)


def _rotate_rows(cols: list[FloatArray], m: FloatArray, shape: tuple[int, ...]) -> FloatArray:
    """``out[..., i] = sum_k m[i, k] * cols[k]``: a 3x3 matrix applied to (..., 3) rows.

    Column by column: for millions of points this is several times faster than ``@`` with a
    3x3 matrix (which numpy does not hand to BLAS) and equal to it to rounding.
    """
    out = np.empty(shape, dtype=np.float64)
    for i in range(3):
        col = m[i, 0] * cols[0]
        col += m[i, 1] * cols[1]
        col += m[i, 2] * cols[2]
        out[..., i] = col
    return out


@dataclass(slots=True)
class TrenchFrame:
    """Local trench frame.

    ``origin`` is the point on the trench centerline at station 0, at ground
    level (local coords). ``to_frame`` therefore gives heights relative to the
    ground at the start of the trench.
    """

    origin: FloatArray
    u: FloatArray
    v: FloatArray
    w: FloatArray

    def __post_init__(self) -> None:
        self.origin = _as_vec3(self.origin, "origin")
        self.u = _as_vec3(self.u, "u")
        self.v = _as_vec3(self.v, "v")
        self.w = _as_vec3(self.w, "w")

    @property
    def basis(self) -> FloatArray:
        """3x3 matrix whose rows are u, v, w."""
        return np.vstack([self.u, self.v, self.w])

    def to_frame(self, xyz: NDArray[np.floating]) -> FloatArray:
        """Local xyz -> (station, offset_across, height) in the trench frame."""
        p = np.asarray(xyz, dtype=np.float64)
        rel = [p[..., k] - self.origin[k] for k in range(3)]
        return _rotate_rows(rel, self.basis, p.shape)

    def from_frame(self, suv: NDArray[np.floating]) -> FloatArray:
        """(station, offset_across, height) -> local xyz."""
        p = np.asarray(suv, dtype=np.float64)
        out = _rotate_rows([p[..., k] for k in range(3)], self.basis.T, p.shape)
        out += self.origin
        return out

    @classmethod
    def from_axis(cls, origin: NDArray[np.floating], axis_xy: NDArray[np.floating]) -> TrenchFrame:
        """Frame with ``w`` = +Z and ``u`` the horizontal direction of ``axis_xy``."""
        a = np.asarray(axis_xy, dtype=np.float64).reshape(-1)[:2]
        a = a / np.linalg.norm(a)
        u = np.array([a[0], a[1], 0.0])
        w = np.array([0.0, 0.0, 1.0])
        v = np.cross(w, u)
        return cls(origin=np.asarray(origin, np.float64), u=u, v=v, w=w)


@dataclass(slots=True)
class CrossSection:
    """Cross-section perpendicular to the trench axis at ``station``."""

    station: float
    #: (M, 2) array of (offset_across, z_local) for points within the slice.
    points: FloatArray
    ground_z: float
    floor_z: float
    top_width: float
    bottom_width: float
    depth: float


@dataclass(slots=True)
class LongProfile:
    """Longitudinal profile sampled along the axis. NaN where there is no data."""

    stations: FloatArray
    ground_z: FloatArray
    floor_z: FloatArray
    depth: FloatArray
    width_top: FloatArray
    width_bottom: FloatArray
    #: Per-station support before interpolation. None for older saved profiles.
    floor_observed: NDArray[np.bool_] | None = None


@dataclass(slots=True)
class TrenchGeometry:
    length: float
    width_top: float
    width_bottom: float
    depth_mean: float
    depth_min: float
    depth_max: float
    #: Excavated volume below the original ground surface, m3.
    volume: float
    #: Mean floor gradient along +u in percent (positive = rising with station).
    floor_slope_pct: float
    #: RMS deviation of the floor from its fitted longitudinal line, m.
    floor_roughness: float
    #: Wall inclination from horizontal in degrees (90 = vertical). +v side is "left".
    wall_angle_left_deg: float
    wall_angle_right_deg: float
    #: Fraction (0..1) of profile stations with floor data.
    floor_coverage: float
    ground_plane: Plane
    #: (K, 3) local xyz of the floor centerline (invert line), ordered by station.
    centerline: FloatArray
    #: (P, 3) local xyz closed polygon of the trench top edge (first == last).
    outline: FloatArray
    profile: LongProfile
    sections: list[CrossSection]


@dataclass(slots=True)
class Utility:
    """A buried utility (pipe/duct) fitted as a cylinder."""

    id: str
    kind: str
    #: (3,) local xyz of the axis point closest to the trench centerline.
    axis_point: FloatArray
    #: (3,) unit direction of the cylinder axis.
    direction: FloatArray
    radius: float
    #: Vertical distance from the crown to the fitted ground at the reported axis point, m.
    cover: float
    station: float
    #: Plan angle between utility and trench axis, 0..90 degrees (90 = perpendicular).
    crossing_angle_deg: float
    visible_length: float
    inliers: int
    #: RMS radial residual of the cylinder fit, m.
    rmse: float
    #: Heuristic 0..1 confidence of the detection.
    confidence: float

    @property
    def diameter_mm(self) -> float:
        return 2000.0 * self.radius

    @property
    def crown_z(self) -> float:
        return float(self.axis_point[2] + self.radius)


@dataclass(slots=True)
class UtilityPart:
    """Utility the segmentation network labels that no fitted pipe explains (a fitting, a valve
    body, a cover or a stretch no cylinder fits), as a box with a vertical axis."""

    id: str
    #: (3,) local xyz of the box centre.
    center: FloatArray
    #: (3,) horizontal unit direction of the box's length.
    direction: FloatArray
    #: (3,) length along ``direction``, width across it and height, m.
    size: FloatArray
    #: Vertical distance from the box top to the fitted ground above its centre, m.
    cover: float
    station: float
    #: Scan points the box was built from.
    points: int

    @property
    def corners(self) -> FloatArray:
        """(8, 3) local xyz of the box corners: the bottom four counter-clockwise in plan from
        the back left one, then the top four above them."""
        along = np.asarray(self.direction, dtype=np.float64)
        across = np.array([-along[1], along[0], 0.0])
        up = np.array([0.0, 0.0, 1.0])
        half = np.asarray(self.size, dtype=np.float64) / 2
        plan = [(-1, 1), (-1, -1), (1, -1), (1, 1)]
        return np.array(
            [
                np.asarray(self.center, dtype=np.float64)
                + a * half[0] * along
                + c * half[1] * across
                + z * half[2] * up
                for z in (-1, 1)
                for a, c in plan
            ]
        )


class Status(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


STATUS_RANK: dict[Status, int] = {Status.PASS: 0, Status.WARN: 1, Status.FAIL: 2}


@dataclass(slots=True)
class QACheck:
    #: Stable machine id, e.g. ``"depth.min"`` or ``"utility.U1.cover"``.
    id: str
    title: str
    status: Status
    value: float | None
    #: Human readable limit, e.g. ``"≥ 0.60 m"``.
    limit: str
    unit: str
    message: str


@dataclass(slots=True)
class CloudSummary:
    n_points: int
    #: Points used by the analysis after downsampling / outlier removal.
    n_used: int
    #: World coordinates.
    bounds_min: FloatArray
    bounds_max: FloatArray
    offset: FloatArray
    crs: str | None
    #: Points per square metre of plan area (input cloud).
    density_pts_m2: float
    #: Median nearest-neighbour spacing, m.
    spacing_m: float


@dataclass(slots=True)
class Analysis:
    version: str
    cloud: CloudSummary
    frame: TrenchFrame
    geometry: TrenchGeometry
    utilities: list[Utility]
    qa: list[QACheck]
    #: (N,) per-point labels aligned with the input cloud passed to ``analyze``.
    labels: UInt8Array
    warnings: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    #: Control-point georeferencing the cloud went through before the analysis, if
    #: any (:func:`trenchtwin.georef.attach_georef`). World coordinates are then map
    #: coordinates in ``georef.crs``.
    georef: GeorefFit | None = None
    #: Utility the learned segmentation labels outside every fitted pipe (empty without it).
    utility_parts: list[UtilityPart] = field(default_factory=list)

    @property
    def pipe_fitting_skipped(self) -> bool:
        """Whether geometry evidence prevented the pipe search from running."""
        return any(check.id == "utilities.detected" and check.value is None for check in self.qa)

    @property
    def status(self) -> Status:
        """Worst QA status (PASS when there are no checks)."""
        if not self.qa:
            return Status.PASS
        return max((c.status for c in self.qa), key=STATUS_RANK.__getitem__)

    @property
    def passed(self) -> bool:
        return self.status is not Status.FAIL
