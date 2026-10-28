"""Analysis exports (JSON, GeoJSON, DXF, CSV)."""

from __future__ import annotations

from typing import Any

from trenchtwin.model import Analysis


def analysis_to_dict(analysis: Analysis, *, include_labels: bool = False) -> dict[str, Any]:
    """JSON-safe dict of the full analysis (world + local coordinates)."""
    raise NotImplementedError  # implemented by the export work package


def to_geojson(analysis: Analysis) -> dict[str, Any]:
    """RFC 7946 FeatureCollection (WGS84 when the CRS is known)."""
    raise NotImplementedError


def to_dxf(analysis: Analysis) -> str:
    """AutoCAD DXF (R12 ASCII) drawing in world coordinates."""
    raise NotImplementedError


def sections_csv(analysis: Analysis) -> str:
    raise NotImplementedError


def profile_csv(analysis: Analysis) -> str:
    raise NotImplementedError


def utilities_csv(analysis: Analysis) -> str:
    raise NotImplementedError


__all__ = [
    "analysis_to_dict",
    "profile_csv",
    "sections_csv",
    "to_dxf",
    "to_geojson",
    "utilities_csv",
]
