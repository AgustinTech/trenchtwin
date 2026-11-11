"""Surface reconstruction (optional open3d extra)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from trenchtwin.api import _store
from trenchtwin.model import PointCloud
from trenchtwin.surface import build_surface

o3d = pytest.importorskip("open3d")


def test_surface_closes_a_scan_sampled_more_sparsely_than_the_voxel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flat 2 m x 2 m patch at ~1.3 cm spacing (typical phone LiDAR) is meshed whole.

    The default 8 mm voxel is finer than the samples, so pivots sized from the
    voxel alone leave most of the patch open and the mesh reads as dots.
    """
    monkeypatch.setattr(_store, "_DATA_DIR", tmp_path)
    rng = np.random.default_rng(7)
    xy = rng.uniform(0.0, 2.0, size=(6000, 2))
    xyz = np.column_stack([xy, 0.002 * rng.standard_normal(len(xy))])
    rgb = rng.integers(90, 160, size=(len(xy), 3), dtype=np.uint8)
    scan_id = _store.new_id()
    _store.scan_dir(scan_id).mkdir(parents=True)
    _store.save_meta(scan_id, {"id": scan_id, "status": "done"})
    _store.save_cloud_npz(scan_id, PointCloud(xyz=xyz, rgb=rgb))

    path, _, faces = build_surface(scan_id)

    mesh = o3d.io.read_triangle_mesh(str(path))
    assert faces > 0
    # Voxel-sized pivots covered 17 % of it.
    assert mesh.get_surface_area() > 0.93 * 4.0
    # Watertight inside: only the outer rim stays open, no pinholes that read as dots.
    tris = np.asarray(mesh.triangles)
    edges = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1)
    _, uses = np.unique(edges, axis=0, return_counts=True)
    assert (uses == 1).mean() < 0.01
