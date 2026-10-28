"""Georeferencing of local scans (e.g. smartphone LiDAR) into a projected CRS.

A phone scan lives in an arbitrary local frame: metric and gravity-aligned (z up),
but with an unknown heading and origin. Placing it on a map therefore needs a
rotation about z, a translation and, optionally, a scale factor::

    world = scale * Rz(rotation) @ local + translation

:func:`estimate_georeference` solves for these parameters from two or more control
points measured in both frames (for example GNSS points or surveyed marks visible in
the scan) with the closed-form least-squares solution of Umeyama (1991) restricted to
rotations about z. :meth:`Georeference.apply_to_cloud` then moves a whole
:class:`~trenchtwin.model.PointCloud` into the target CRS, after which every analysis
output (DXF, GeoJSON, report) is georeferenced consistently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from trenchtwin.model import FloatArray, PointCloud


@dataclass(frozen=True, slots=True)
class Georeference:
    """Similarity transform from a local frame to a projected CRS (rotation about z only)."""

    #: Counter-clockwise rotation about +z, degrees.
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
        """3x3 linear part ``scale * Rz(rotation)``."""
        a = np.deg2rad(self.rotation_deg)
        c, s = np.cos(a), np.sin(a)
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


def estimate_georeference(
    local_points: NDArray[np.floating],
    world_points: NDArray[np.floating],
    *,
    crs: str | None = None,
    estimate_scale: bool = False,
) -> Georeference:
    """Fit a :class:`Georeference` to control points (least squares).

    Args:
        local_points: (N, 3) control point coordinates in the scan's local frame.
        world_points: (N, 3) the same points in the target CRS.
        crs: Target CRS label stored on the result.
        estimate_scale: Also estimate a uniform scale. Leave off for metric scans:
            with few, closely spaced control points a free scale mostly absorbs noise.

    Raises:
        ValueError: fewer than two points, mismatched shapes, non-finite values or
            control points that coincide in plan (the heading is then undefined).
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

    # Centre both sets; the large world coordinates never enter the products below.
    lc, wc = local.mean(axis=0), world.mean(axis=0)
    lx, wx = local[:, :2] - lc[:2], world[:, :2] - wc[:2]
    spread = float(np.sum(lx**2))
    if spread < 1e-8:
        raise ValueError("control points coincide in plan; heading cannot be determined")

    # 2D Umeyama: the rotation maximising sum(w_i . R l_i) has angle atan2(cross, dot).
    dot = float(np.sum(lx[:, 0] * wx[:, 0] + lx[:, 1] * wx[:, 1]))
    cross = float(np.sum(lx[:, 0] * wx[:, 1] - lx[:, 1] * wx[:, 0]))
    angle = float(np.arctan2(cross, dot))
    scale = float(np.hypot(dot, cross) / spread) if estimate_scale else 1.0

    rot = Georeference(rotation_deg=np.rad2deg(angle), scale=scale).matrix
    translation = wc - rot @ lc
    geo = Georeference(
        rotation_deg=float(np.rad2deg(angle)),
        translation=(float(translation[0]), float(translation[1]), float(translation[2])),
        scale=scale,
        crs=crs,
    )
    residuals = geo.apply(local) - world
    rmse = float(np.sqrt(np.mean(np.sum(residuals**2, axis=1))))
    return Georeference(
        rotation_deg=geo.rotation_deg,
        translation=geo.translation,
        scale=scale,
        crs=crs,
        rmse_m=rmse,
    )


__all__ = ["Georeference", "estimate_georeference"]
