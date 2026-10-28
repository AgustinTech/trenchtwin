"""Point cloud file I/O. Public API: :func:`read_cloud`, :func:`write_cloud`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from trenchtwin.model import PointCloud

#: Lower-case suffixes accepted by :func:`read_cloud`.
READ_SUFFIXES: tuple[str, ...] = (".xyz", ".txt", ".csv", ".pts", ".ply", ".las", ".laz")
#: Lower-case suffixes accepted by :func:`write_cloud`.
WRITE_SUFFIXES: tuple[str, ...] = (".xyz", ".ply", ".las", ".laz")


def read_cloud(path: str | Path, *, crs: str | None = None) -> PointCloud:
    """Read a point cloud, inferring the format from the suffix."""
    raise NotImplementedError  # implemented by the io work package


def write_cloud(
    cloud: PointCloud, path: str | Path, *, labels: NDArray[np.uint8] | None = None
) -> None:
    """Write a point cloud (world coordinates), optionally with per-point labels."""
    raise NotImplementedError  # implemented by the io work package


__all__ = ["READ_SUFFIXES", "WRITE_SUFFIXES", "read_cloud", "write_cloud"]
