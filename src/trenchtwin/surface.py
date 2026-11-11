"""Build an optional, colourised presentation mesh for a completed RGB scan."""

from __future__ import annotations

import argparse
import math
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from trenchtwin.api import _store

_MAX_VERTICES = 400_000


def build_surface(scan_id: str, voxel_size: float = 0.008) -> tuple[Path, int, int]:
    """Triangulate nearby samples in the scan's local frame with Open3D ball pivoting."""
    if not math.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError("Voxel size must be finite and positive.")
    meta = _store.load_meta(scan_id) if _store.valid_id(scan_id) else None
    if not meta or meta.get("status") != "done":
        raise ValueError("Use the ID of a completed scan.")
    cloud = _store.load_cloud_npz(scan_id)
    if cloud is None or cloud.rgb is None or len(cloud) < 20:
        raise ValueError("Surface reconstruction requires a scan with RGB points.")

    o3d = import_module("open3d")
    points = o3d.geometry.PointCloud()
    points.points = o3d.utility.Vector3dVector(cloud.xyz.astype(np.float64))
    points.colors = o3d.utility.Vector3dVector(cloud.rgb.astype(np.float64) / 255.0)
    sampled = points.voxel_down_sample(voxel_size)
    while len(sampled.points) > _MAX_VERTICES:
        voxel_size *= 1.25
        sampled = points.voxel_down_sample(voxel_size)
    if len(sampled.points) < 20:
        raise ValueError("Too few samples at this voxel size.")
    # Size the pivots from the actual sample spacing: a cloud sparser than the
    # voxel would otherwise mesh as scattered triangles.
    spacing = max(voxel_size, float(np.median(sampled.compute_nearest_neighbor_distance())))
    sampled.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=spacing * 4, max_nn=24))
    sampled.orient_normals_consistent_tangent_plane(12)
    # Short pivots let discontinuities remain open rather than closing the excavation.
    radii = o3d.utility.DoubleVector([spacing * 1.5, spacing * 2.3, spacing * 3.5])
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(sampled, radii)
    # Ball pivoting leaves pinholes where samples are irregular; close those
    # (up to 6 cm), which is far below the width of any excavation.
    mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh).fill_holes(hole_size=0.06).to_legacy()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()
    n_vertices, n_faces = len(mesh.vertices), len(mesh.triangles)
    if not n_faces:
        raise ValueError("The sampled points did not form a surface.")

    target = _store.scan_dir(scan_id) / "surface.ply"
    with NamedTemporaryFile(dir=target.parent, suffix=".ply", delete=False) as output:
        temp = Path(output.name)
    try:
        ok = o3d.io.write_triangle_mesh(str(temp), mesh, write_vertex_normals=False)
        if not ok or not 0 < temp.stat().st_size <= _store.MAX_SURFACE_BYTES:
            raise ValueError("Could not write a surface within the size limit.")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target, n_vertices, n_faces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan_id")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--voxel-size", type=float, default=0.008, help="Initial spacing in metres."
    )
    args = parser.parse_args()
    if args.data_dir is not None:
        _store.set_data_dir(args.data_dir)
    try:
        path, vertices, faces = build_surface(args.scan_id, args.voxel_size)
    except ModuleNotFoundError as exc:
        if exc.name != "open3d":
            raise
        parser.exit(2, "Install the surface extra with pip install -e '.[surface]'.\n")
    except (RuntimeError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")
    print(f"{path} — {vertices:,} vertices and {faces:,} triangles")


if __name__ == "__main__":
    main()
