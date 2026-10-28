"""Export formats: PLY, XYZ, GeoJSON (utilities), JSON report, CSV cross-section."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .utilities import Pipe


def write_xyz(points: np.ndarray, path: str | Path) -> None:
    np.savetxt(path, points, fmt="%.4f")


def write_ply(points: np.ndarray, path: str | Path) -> None:
    pts = np.asarray(points, np.float32)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, pts, fmt="%.4f")


def pipes_geojson(pipes: list[Pipe], y_extent: tuple[float, float]) -> dict:
    """Pipes as LineStrings in local trench coordinates (X along, Y across)."""
    feats = [{
        "type": "Feature",
        "properties": {**p.to_dict(), "kind": "pipe"},
        "geometry": {"type": "LineString", "coordinates": [[p.x, y_extent[0], p.z], [p.x, y_extent[1], p.z]]},
    } for p in pipes]
    return {"type": "FeatureCollection", "features": feats}


def write_report(report: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(report, indent=2))


def write_section_csv(section: np.ndarray, path: str | Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "z"])
        w.writerows(np.round(section, 4).tolist())
