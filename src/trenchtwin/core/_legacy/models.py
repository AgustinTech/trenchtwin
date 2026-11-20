"""Shared data contract. All modules exchange these types. Units: metres, local ENU frame (z up)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel

if TYPE_CHECKING:
    from .._ground import GroundSurface


@dataclass
class PointCloud:
    """points: (N,3) float64 metres. colors: optional (N,3) uint8."""

    points: np.ndarray
    colors: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.points.shape[0])


@dataclass
class Pipe:
    """Straight cylinder segment. axis_point is a point on the axis, direction is a unit vector."""

    axis_point: np.ndarray  # (3,)
    direction: np.ndarray  # (3,) unit
    radius: float  # metres
    start: np.ndarray  # (3,) axis endpoint
    end: np.ndarray  # (3,) axis endpoint
    n_inliers: int = 0
    rms_error: float = 0.0  # metres


@dataclass
class Trench:
    """Trench described in a trench-aligned frame, plus ground reference."""

    ground_z: float  # metres, fitted surrounding ground height at trench centre
    floor_z: float  # metres, trench bottom
    width: float  # metres (mean)
    length: float  # metres
    centre_line: np.ndarray  # (M,3) points along trench centre at floor level
    mask: np.ndarray  # (N,) bool, points belonging to trench interior
    depth: float = 0.0  # ground_z - floor_z
    #: ground plane ``z = a x + b y + c`` in the input coordinates (``None`` if unknown)
    ground_plane: tuple[float, float, float] | None = None
    #: the ground itself in the input coordinates: that plane plus a smooth field where the
    #: ground departs from it (``None`` if unknown)
    ground_surface: GroundSurface | None = None
    ground_sigma: float = 0.0  # robust spread of the ground about its plane, relief included (m)
    scan_sigma: float = 0.0  # robust scan noise: spread about local planes of that ground (m)
    wall_sigma: float = 0.0  # robust noise sigma of the side-wall fits (m)
    floor_slope: float = 0.0  # floor gradient dz/du along the centre line
    #: horizontal gradient ``(dz/dx, dz/dy)`` of the floor across the trench (its fall along
    #: the trench is in ``centre_line``)
    floor_cross: tuple[float, float] = (0.0, 0.0)


class Measurements(BaseModel):
    length_m: float
    mean_width_m: float
    max_depth_m: float
    mean_depth_m: float
    volume_m3: float
    n_pipes: int
    pipe_diameters_mm: list[float]
    point_count: int


class QAIssue(BaseModel):
    code: str  # e.g. MIN_COVER, PIPE_SEPARATION, SLOPE
    severity: str  # "info" | "warning" | "error"
    message: str
    value: float | None = None
    limit: float | None = None


class QAReport(BaseModel):
    passed: bool
    issues: list[QAIssue]


@dataclass
class TwinResult:
    cloud: PointCloud
    trench: Trench
    pipes: list[Pipe]
    measurements: Measurements
    qa: QAReport
    meta: dict = field(default_factory=dict)
