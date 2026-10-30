"""Phone LiDAR exports end to end: every way an app can write a scan measures the same trench.

One synthetic trench (z-up, metres) is written the ways 3D Scanner App,
Scaniverse, Polycam and CAD tools write scans: y-up (ARKit), millimetres or
centimetres, upside down, on its side, around an arbitrary session origin, as
point clouds and as meshes with faces, in PLY and OBJ. :func:`load_scan` with
automatic detection must recover a cloud that the pipeline measures exactly
like the original, and must say what it detected.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import Delaunay

from trenchtwin.core import analyze
from trenchtwin.io import load_scan, rotation_to_z, write_cloud
from trenchtwin.io._orient import axis_vector
from trenchtwin.model import Analysis, FloatArray, PointCloud
from trenchtwin.synthetic import generate_trench


@dataclass(frozen=True)
class Variant:
    name: str
    #: Up axis of the file and its unit.
    up: str
    unit: str
    suffix: str
    mesh: bool = False
    #: Translation (in metres, z-up frame) of the scan before conversion.
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)


VARIANTS = [
    Variant("ARKit y-up PLY", "y", "m", ".ply"),
    Variant("ARKit y-up OBJ mesh", "y", "m", ".obj", mesh=True),
    Variant("ARKit y-up OBJ mesh, session origin", "y", "m", ".obj", True, (37.25, -1.4, -12.8)),
    Variant("millimetre z-up PLY", "z", "mm", ".ply"),
    Variant("centimetre y-up PLY", "y", "cm", ".ply"),
    Variant("upside-down PLY", "-z", "m", ".ply"),
    Variant("-y-up PLY mesh", "-y", "m", ".ply", mesh=True),
    Variant("x-up millimetre XYZ", "x", "mm", ".xyz"),
    Variant(
        "y-up millimetre OBJ mesh, origin far away", "y", "mm", ".obj", True, (812.0, 95.5, 3.0)
    ),
]

_SCALE = {"m": 1.0, "cm": 100.0, "mm": 1000.0}


def _faces(world: FloatArray) -> np.ndarray:
    """Plan-view triangulation: a mesh like the apps', with long thin triangles on the walls."""
    return Delaunay(world[:, :2]).simplices


def _write_obj(path: Path, xyz: FloatArray, faces: np.ndarray) -> None:
    with path.open("w") as f:
        f.write("# Phone LiDAR export\nmtllib scan.mtl\no Scan\n")
        np.savetxt(f, xyz, fmt="v %.6f %.6f %.6f")
        f.write("vn 0 1 0\nusemtl material0\n")
        np.savetxt(f, faces + 1, fmt="f %d//1 %d//1 %d//1")


def _write_ply_mesh(path: Path, xyz: FloatArray, faces: np.ndarray) -> None:
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment phone LiDAR mesh\n"
        f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    records = np.zeros(len(faces), dtype=[("n", "u1"), ("i", "<i4", (3,))])
    records["n"], records["i"] = 3, faces
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        f.write(np.ascontiguousarray(xyz, dtype="<f4").tobytes())
        f.write(records.tobytes())


def write_variant(world: FloatArray, variant: Variant, directory: Path) -> Path:
    """Write the z-up metre ``world`` as ``variant`` describes it."""
    rotation = rotation_to_z(axis_vector(variant.up))  # file @ rotation.T = world
    file_xyz = ((world + np.asarray(variant.shift)) @ rotation) * _SCALE[variant.unit]
    path = directory / f"scan{variant.suffix}"
    if variant.suffix == ".obj":
        _write_obj(path, file_xyz, _faces(world))
    elif variant.mesh:
        _write_ply_mesh(path, file_xyz, _faces(world))
    else:
        write_cloud(PointCloud(file_xyz), path)
    return path


@pytest.fixture(scope="module")
def scene() -> tuple[FloatArray, Analysis]:
    cloud, _ = generate_trench(
        length=8.0, width=1.0, depth=1.3, density=900.0, tilt_deg=3.0, yaw_deg=25.0, seed=21
    )
    world = cloud.world
    # float32 (PLY meshes) and 1 µm (OBJ) storage must not matter: round like the files do.
    world = world.astype(np.float32).astype(np.float64)
    return world, analyze(PointCloud.from_world(world))


def _summary(result: Analysis) -> dict[str, float]:
    g = result.geometry
    return {
        "length": g.length,
        "depth_mean": g.depth_mean,
        "width_bottom": g.width_bottom,
        "width_top": g.width_top,
        "volume": g.volume,
    }


@pytest.mark.parametrize("variant", VARIANTS, ids=[v.name for v in VARIANTS])
def test_variant_measures_like_the_original(scene, variant: Variant, tmp_path: Path) -> None:
    world, reference = scene
    scan = load_scan(write_variant(world, variant, tmp_path))

    expected_up = "+" + variant.up if not variant.up.startswith("-") else variant.up
    assert scan.up.label == expected_up
    assert scan.up.method == "geometry"
    assert scan.up.confidence >= 0.8
    assert scan.units.unit == variant.unit
    assert scan.units.method == "geometry"
    assert scan.warnings == []
    # The cloud is the original, moved by the shift (the session origin is kept).
    np.testing.assert_allclose(
        scan.cloud.world,
        world + np.asarray(variant.shift),
        rtol=0,
        atol=2e-6 * _SCALE[variant.unit],
    )

    # Same measurements: only the voxel grid's alignment differs (shifted origins), which
    # moves results by well under a millimetre (measured: at most 0.1 L of volume).
    result = analyze(scan.cloud)
    got, want = _summary(result), _summary(reference)
    for key in ("length", "depth_mean", "width_bottom", "width_top"):
        assert got[key] == pytest.approx(want[key], abs=1e-3), key
    assert got["volume"] == pytest.approx(want["volume"], rel=1e-3)
    assert len(result.utilities) == len(reference.utilities) == 1
    for mine, theirs in zip(result.utilities, reference.utilities, strict=True):
        assert mine.diameter_mm == pytest.approx(theirs.diameter_mm, abs=1.0)
        assert mine.cover == pytest.approx(theirs.cover, abs=1e-3)


def test_explicit_options_override_detection(scene, tmp_path: Path) -> None:
    world, _ = scene
    path = write_variant(world, Variant("y-up mm", "y", "mm", ".ply"), tmp_path)
    scan = load_scan(path, up_axis="y", units="mm")
    assert (scan.up.method, scan.units.method) == ("explicit", "explicit")
    assert scan.describe() == "up +y (as given); units mm (as given)"
    np.testing.assert_allclose(scan.cloud.world, world, atol=2e-3)
    # Wrong explicit choices are applied as given: no silent second-guessing.
    wrong = load_scan(path, up_axis="z", units="m")
    np.testing.assert_allclose(wrong.cloud.world, write_cloud_coords(world, "y", 1000.0))


def write_cloud_coords(world: FloatArray, up: str, scale: float) -> FloatArray:
    return (world @ rotation_to_z(axis_vector(up))) * scale


def test_crs_means_z_up_metres_without_detection(scene, tmp_path: Path) -> None:
    world, _ = scene
    utm = world + np.array([440_000.0, 4_474_000.0, 650.0])
    path = tmp_path / "survey.ply"
    write_cloud(PointCloud.from_world(utm, crs="EPSG:25830"), path)
    scan = load_scan(path)
    assert (scan.up.method, scan.units.method) == ("crs", "crs")
    assert scan.describe() == "up +z (georeferenced); units m (georeferenced)"
    np.testing.assert_allclose(scan.cloud.world, utm, rtol=0, atol=1e-6)
