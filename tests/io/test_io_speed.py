"""Read speed at one million points (deselect with ``-m 'not slow'``).

Measured on the development container (4 cores): XYZ ≈ 0.6 s, binary PLY
≈ 0.04 s, LAZ ≈ 0.25 s and a phone-app OBJ mesh (1 M vertices, 1 M normals,
2 M faces) ≈ 1.0 s. The budgets below are several times larger so that only a
real performance regression — such as a per-line Python loop — fails.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from trenchtwin.io import read_cloud, write_cloud
from trenchtwin.model import PointCloud

N_POINTS = 1_000_000
BUDGET_SECONDS = {".xyz": 5.0, ".ply": 1.0, ".laz": 3.0, ".obj": 6.0}


@pytest.mark.slow
def test_read_one_million_points(tmp_path, capsys) -> None:
    rng = np.random.default_rng(7)
    world = np.array([440000.0, 4474000.0, 650.0]) + rng.random((N_POINTS, 3)) * [20.0, 3.0, 2.0]
    cloud = PointCloud.from_world(
        world,
        crs="EPSG:25830",
        intensity=rng.integers(0, 65536, N_POINTS).astype(np.float32),
        rgb=rng.integers(0, 256, (N_POINTS, 3)),
    )
    tolerance = {".xyz": 5.001e-5, ".ply": 0.0, ".laz": 5.001e-4}
    seconds: dict[str, float] = {}
    for suffix, atol in tolerance.items():
        path = tmp_path / f"cloud{suffix}"
        write_cloud(cloud, path)
        start = time.perf_counter()
        back = read_cloud(path)
        seconds[suffix] = time.perf_counter() - start
        assert len(back) == N_POINTS
        np.testing.assert_allclose(back.world, cloud.world, rtol=0, atol=atol)
        np.testing.assert_array_equal(back.rgb, cloud.rgb)

    vertices = np.column_stack([rng.random((N_POINTS, 3)) * 5.0, rng.random((N_POINTS, 3))])
    text = ("v %.6f %.6f %.6f %.4f %.4f %.4f\n" * N_POINTS) % tuple(vertices.ravel().tolist())
    mesh = tmp_path / "scan.obj"
    mesh.write_text(
        "mtllib scan.mtl\no Scan\n"
        + text
        + "vn 0 1 0\n" * N_POINTS
        + "f 1/1/1 2/2/2 3/3/3\n" * (2 * N_POINTS)
    )
    start = time.perf_counter()
    back = read_cloud(mesh, up_axis="z")
    seconds[".obj"] = time.perf_counter() - start
    np.testing.assert_allclose(back.world, vertices[:, :3], rtol=0, atol=5e-7)

    with capsys.disabled():
        report = ", ".join(f"{suffix} {value:.2f} s" for suffix, value in seconds.items())
        print(f"\nread_cloud, 1 M points: {report}")
    for suffix, budget in BUDGET_SECONDS.items():
        assert seconds[suffix] < budget, f"{suffix}: {seconds[suffix]:.2f} s exceeds {budget} s"
