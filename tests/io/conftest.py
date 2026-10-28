"""Fixtures for the point cloud I/O tests: synthetic clouds and hand-written files."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from trenchtwin.model import FloatArray, PointCloud, UInt8Array

#: South-west corner of the synthetic UTM clouds (ETRS89 / UTM zone 30N, Madrid area).
UTM_ORIGIN = np.array([440000.0, 4474000.0, 650.0])


def build_cloud(
    n: int = 300,
    *,
    utm: bool = True,
    intensity: bool = True,
    rgb: bool = True,
    crs: str | None = "EPSG:25830",
    seed: int = 0,
) -> PointCloud:
    """A random 20 m x 3 m x 2 m cloud with millimetre-and-finer coordinates."""
    rng = np.random.default_rng(seed)
    origin = UTM_ORIGIN if utm else np.zeros(3)
    world = origin + rng.random((n, 3)) * np.array([20.0, 3.0, 2.0])
    return PointCloud.from_world(
        world,
        crs=crs,
        intensity=rng.integers(0, 65536, n).astype(np.float32) if intensity else None,
        rgb=rng.integers(0, 256, (n, 3)) if rgb else None,
    )


def build_labels(n: int, seed: int = 0) -> UInt8Array:
    """Random valid :class:`~trenchtwin.model.Label` values."""
    return np.random.default_rng(seed).integers(0, 6, n).astype(np.uint8)


@pytest.fixture
def make_cloud() -> Callable[..., PointCloud]:
    return build_cloud


@pytest.fixture
def make_labels() -> Callable[..., UInt8Array]:
    return build_labels


@pytest.fixture
def write_file(tmp_path: Path) -> Callable[[str, str | bytes], Path]:
    """Write text (UTF-8, newlines untouched) or bytes to ``tmp_path / name``."""

    def write(name: str, content: str | bytes) -> Path:
        path = tmp_path / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8", newline="")
        return path

    return write


@dataclass(frozen=True)
class PhoneScan:
    """A small y-up OBJ mesh as Polycam / 3D Scanner App / Scaniverse export it."""

    path: Path
    #: Vertex coordinates as written (y-up).
    y_up: FloatArray
    #: The same vertices converted to z-up: (x, y, z) -> (x, -z, y).
    z_up: FloatArray
    rgb: UInt8Array


@pytest.fixture
def phone_scan(tmp_path: Path) -> PhoneScan:
    """A 2 m x 1 m patch of ground with a 1.2 m deep, 0.6 m wide trench, in y-up metres.

    The file mixes every common OBJ statement (comments, ``mtllib``, ``o``,
    ``g``, ``usemtl``, ``s``, ``vt``, ``vn``, ``f``) and splits the vertices
    into two groups, like multi-part exports do.
    """
    across = np.linspace(-0.5, 0.5, 11)  # x: across the trench
    along = np.linspace(0.0, 2.0, 5)  # -z: along the trench (ARKit looks along -z)
    xs, zs = np.meshgrid(across, -along)
    ys = np.where(np.abs(xs) < 0.3, -1.2, 0.0)  # up: ground at 0, trench floor at -1.2
    y_up = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
    colors = np.where(ys.ravel()[:, None] < 0, [0.45, 0.33, 0.2], [0.3, 0.6, 0.25])
    lines = [
        "# Exported by a phone LiDAR app",
        "mtllib scan.mtl",
        "o Scan",
        "g part_1",
    ]
    half = len(y_up) // 2
    vertex_lines = [
        f"v {x:.6f} {y:.6f} {z:.6f} {r:.6f} {g:.6f} {b:.6f}"
        for (x, y, z), (r, g, b) in zip(y_up, colors, strict=True)
    ]
    lines += vertex_lines[:half]
    lines += ["vt 0.5 0.5", "vn 0 1 0", "usemtl material0", "s off", "f 1/1/1 2/1/1 12/1/1"]
    lines += ["g part_2"]
    lines += vertex_lines[half:]
    lines += ["vt 0.25 0.75", "vn 0 1 0", f"f {half + 1}/2/2 {half + 2}/2/2 {half + 12}/2/2"]
    path = tmp_path / "phone_scan.obj"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    z_up = np.column_stack([y_up[:, 0], -y_up[:, 2], y_up[:, 1]])
    return PhoneScan(path, y_up, z_up, np.rint(colors * 255).astype(np.uint8))
