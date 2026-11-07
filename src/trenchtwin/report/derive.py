"""Quantities derived from an :class:`Analysis` that several report sections share."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from trenchtwin.model import Analysis, FloatArray


def finite_rows(values: ArrayLike, dims: int) -> FloatArray:
    """Rows of an (N, ≥dims) array whose first ``dims`` columns are finite.

    Malformed input (wrong rank or too few columns) yields an empty ``(0, dims)``.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < dims:
        return np.empty((0, dims))
    arr = arr[:, :dims]
    return arr[np.all(np.isfinite(arr), axis=1)]


def finite_values(values: ArrayLike) -> FloatArray:
    """Finite entries of a 1-D array (empty for malformed input)."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return arr[np.isfinite(arr)]


def elevation_offset(analysis: Analysis) -> float:
    """Value to add to local z to obtain world elevations."""
    offset = np.asarray(analysis.cloud.offset, dtype=np.float64).reshape(-1)
    return float(offset[2]) if offset.size >= 3 and math.isfinite(offset[2]) else 0.0


def station_extent(analysis: Analysis) -> tuple[float, float] | None:
    """First and last station covered by the trench data.

    Uses the profile and section stations and falls back to ``[0, length]``.
    """
    geometry = analysis.geometry
    stations = np.concatenate(
        [
            finite_values(geometry.profile.stations),
            finite_values([section.station for section in geometry.sections]),
        ]
    )
    if stations.size:
        return float(np.min(stations)), float(np.max(stations))
    if math.isfinite(geometry.length) and geometry.length > 0:
        return 0.0, float(geometry.length)
    return None


def centerline_in_frame(analysis: Analysis) -> tuple[FloatArray, FloatArray]:
    """Stations and across-axis offsets of the floor centerline, sorted by station."""
    points = finite_rows(analysis.geometry.centerline, 3)
    if not len(points):
        return np.empty(0), np.empty(0)
    suv = analysis.frame.to_frame(points)
    keep = np.all(np.isfinite(suv[:, :2]), axis=1)
    stations, offsets = suv[keep, 0], suv[keep, 1]
    order = np.argsort(stations, kind="stable")
    return stations[order], offsets[order]


def centerline_offset_at(analysis: Analysis, stations: ArrayLike) -> FloatArray:
    """Across-axis offset of the floor centerline at ``stations`` (0 when unknown)."""
    query = np.asarray(stations, dtype=np.float64).reshape(-1)
    known_s, known_v = centerline_in_frame(analysis)
    if not known_s.size:
        return np.zeros_like(query)
    return np.asarray(np.interp(query, known_s, known_v), dtype=np.float64)
