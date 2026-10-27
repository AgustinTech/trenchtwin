"""Tests for trenchtwin.io: loaders for every supported format, save_ply, clean_cloud.

Deliberately independent of trenchtwin.synthetic: a small deterministic numpy scene is built here.
"""
from __future__ import annotations

from pathlib import Path

import laspy
import numpy as np
import pytest
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from trenchtwin.io import SUPPORTED_EXTENSIONS, clean_cloud, load_cloud, save_ply
from trenchtwin.models import PointCloud


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def random_cloud(n: int = 500, seed: int = 0, colors: bool = False) -> PointCloud:
    """Random points in a 10 x 6 x 3 m box, centred on a UTM-like offset."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform([0.0, 0.0, -2.0], [10.0, 6.0, 1.0], size=(n, 3))
    pts += np.array([450_000.0, 5_400_000.0, 100.0])
    cols = rng.integers(0, 256, size=(n, 3), dtype=np.uint8) if colors else None
    return PointCloud(points=pts, colors=cols)


def trench_scene(
    seed: int = 0, density: float = 1000.0, noise: float = 0.003
) -> np.ndarray:
    """Ground + trench walls + floor + upper half of a pipe, as a bare (N, 3) array.

    Trench: 12 m long (x), 1 m wide (y), 1.6 m deep, 3 m of ground each side, 5.5 cm pipe.
    """
    rng = np.random.default_rng(seed)
    length, width, depth, extent, r = 12.0, 1.0, 1.6, 3.0, 0.055
    parts = []
    for y0, y1 in [(width / 2, width / 2 + extent), (-width / 2 - extent, -width / 2)]:
        n = int(density * length * (y1 - y0))
        parts.append(np.column_stack(
            [rng.uniform(-length / 2, length / 2, n), rng.uniform(y0, y1, n), np.zeros(n)]))
    n = int(density * length * width)
    parts.append(np.column_stack([rng.uniform(-length / 2, length / 2, n),
                                  rng.uniform(-width / 2, width / 2, n), np.full(n, -depth)]))
    for y in (-width / 2, width / 2):
        n = int(density * length * depth)
        parts.append(np.column_stack(
            [rng.uniform(-length / 2, length / 2, n), np.full(n, y), rng.uniform(-depth, 0, n)]))
    n = int(density * length * np.pi * r)
    theta = rng.uniform(0.0, np.pi, n)
    parts.append(np.column_stack([rng.uniform(-length / 2, length / 2, n), r * np.cos(theta),
                                  -depth + r + r * np.sin(theta)]))
    pts = np.vstack(parts)
    return pts + rng.normal(0.0, noise, pts.shape)


def rows(pts: np.ndarray, sep: str = " ", prefix: str = "") -> str:
    """Lossless text rendering of points (repr of Python floats, never np.float64)."""
    return "\n".join(prefix + sep.join(repr(float(v)) for v in row) for row in pts) + "\n"


def write_ply(path: Path, pts: np.ndarray, *, fmt: str = "binary_little_endian",
              dtype: str = "f4", colors: np.ndarray | None = None,
              names: tuple[str, str, str] = ("red", "green", "blue"),
              color_dtype: str = "u1") -> None:
    fields = [("x", dtype), ("y", dtype), ("z", dtype)]
    if colors is not None:
        fields += [(names[0], color_dtype), (names[1], color_dtype), (names[2], color_dtype)]
    v = np.empty(len(pts), dtype=fields)
    v["x"], v["y"], v["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    if colors is not None:
        for i, name in enumerate(names):
            v[name] = colors[:, i]
    text = fmt == "ascii"
    order = ">" if fmt == "binary_big_endian" else "<"
    PlyData([PlyElement.describe(v, "vertex")], text=text, byte_order=order).write(str(path))


def write_las(path: Path, pts: np.ndarray, colors16: np.ndarray | None = None,
              point_format: int = 3) -> None:
    header = laspy.LasHeader(point_format=point_format, version="1.2")
    header.offsets = pts.min(axis=0)
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = pts[:, 0], pts[:, 1], pts[:, 2]
    if colors16 is not None:
        las.red, las.green, las.blue = colors16[:, 0], colors16[:, 1], colors16[:, 2]
    las.write(str(path))


# ---------------------------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("with_colors", [False, True])
def test_save_ply_roundtrip_is_lossless(tmp_path: Path, with_colors: bool) -> None:
    cloud = random_cloud(400, seed=1, colors=with_colors)
    path = tmp_path / "out.ply"
    save_ply(cloud, path)
    back = load_cloud(path)
    assert back.points.dtype == np.float64
    assert back.points.shape == (400, 3)
    np.testing.assert_array_equal(back.points, cloud.points)  # float64 + UTM-sized: exact
    if with_colors:
        assert back.colors is not None and back.colors.dtype == np.uint8
        np.testing.assert_array_equal(back.colors, cloud.colors)
    else:
        assert back.colors is None


def test_save_ply_writes_binary_little_endian_header(tmp_path: Path) -> None:
    path = tmp_path / "h.ply"
    save_ply(random_cloud(10), path)
    assert b"format binary_little_endian 1.0" in path.read_bytes()[:200]
    assert len(PlyData.read(str(path))["vertex"].data) == 10


def test_save_ply_creates_parent_dirs_and_accepts_str(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "c.ply"
    save_ply(random_cloud(5), str(target))
    assert load_cloud(str(target)).points.shape == (5, 3)


def test_save_ply_validates_shapes(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_ply(PointCloud(points=np.zeros((4, 2))), tmp_path / "bad.ply")
    with pytest.raises(ValueError):
        save_ply(PointCloud(points=np.zeros((4, 3)), colors=np.zeros((3, 3), np.uint8)),
                 tmp_path / "bad2.ply")


def test_save_ply_empty_cloud_is_written_but_not_loadable(tmp_path: Path) -> None:
    path = tmp_path / "empty.ply"
    save_ply(PointCloud(points=np.zeros((0, 3))), path)
    assert path.exists()
    with pytest.raises(ValueError, match="no points"):
        load_cloud(path)


@pytest.mark.parametrize("fmt", ["ascii", "binary_little_endian", "binary_big_endian"])
def test_load_ply_third_party_float32_with_colors(tmp_path: Path, fmt: str) -> None:
    rng = np.random.default_rng(3)
    pts = rng.uniform(-5, 5, (300, 3))
    cols = rng.integers(0, 256, (300, 3))
    path = tmp_path / f"{fmt}.ply"
    write_ply(path, pts, fmt=fmt, dtype="f4", colors=cols, color_dtype="u1")
    cloud = load_cloud(path)
    assert cloud.points.dtype == np.float64
    np.testing.assert_allclose(cloud.points, pts.astype(np.float32), atol=0)
    assert cloud.colors is not None and cloud.colors.dtype == np.uint8
    np.testing.assert_array_equal(cloud.colors, cols)


def test_load_ply_alternative_color_names_and_float_colors(tmp_path: Path) -> None:
    pts = np.random.default_rng(4).uniform(0, 1, (50, 3))
    cols = np.random.default_rng(5).uniform(0, 1, (50, 3))
    path = tmp_path / "f.ply"
    write_ply(path, pts, dtype="f8", colors=cols, names=("r", "g", "b"), color_dtype="f4")
    cloud = load_cloud(path)
    assert cloud.colors is not None
    np.testing.assert_array_equal(cloud.colors, np.rint(cols.astype(np.float32) * 255).astype(np.uint8))


def test_load_ply_ignores_faces(tmp_path: Path) -> None:
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=np.float32)
    verts = np.empty(4, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")])
    verts["x"], verts["y"], verts["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    faces = np.empty(2, dtype=[("vertex_indices", "i4", (3,))])
    faces["vertex_indices"] = [[0, 1, 2], [1, 2, 3]]
    path = tmp_path / "mesh.ply"
    PlyData([PlyElement.describe(verts, "vertex"), PlyElement.describe(faces, "face")]).write(
        str(path))
    cloud = load_cloud(path)
    np.testing.assert_array_equal(cloud.points, pts.astype(np.float64))


def test_load_ply_uppercase_extension(tmp_path: Path) -> None:
    path = tmp_path / "UP.PLY"
    save_ply(random_cloud(7), path)
    assert len(load_cloud(path)) == 7


def test_load_ply_errors(tmp_path: Path) -> None:
    garbage = tmp_path / "garbage.ply"
    garbage.write_bytes(b"this is not a ply file at all\n")
    with pytest.raises(ValueError):
        load_cloud(garbage)

    valid = tmp_path / "valid.ply"
    save_ply(random_cloud(1000), valid)
    data = valid.read_bytes()
    truncated = tmp_path / "truncated.ply"
    truncated.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError):
        load_cloud(truncated)

    no_z = tmp_path / "no_z.ply"
    v = np.zeros(3, dtype=[("x", "f4"), ("y", "f4")])
    PlyData([PlyElement.describe(v, "vertex")]).write(str(no_z))
    with pytest.raises(ValueError, match="x/y/z"):
        load_cloud(no_z)

    no_vertex = tmp_path / "no_vertex.ply"
    f = np.zeros(1, dtype=[("vertex_indices", "i4", (3,))])
    PlyData([PlyElement.describe(f, "face")]).write(str(no_vertex))
    with pytest.raises(ValueError, match="vertex"):
        load_cloud(no_vertex)


# ---------------------------------------------------------------------------------------------
# LAS / LAZ
# ---------------------------------------------------------------------------------------------
def test_load_las_with_colors(tmp_path: Path) -> None:
    cloud = random_cloud(300, seed=6)
    cols8 = np.random.default_rng(7).integers(0, 256, (300, 3))
    path = tmp_path / "scan.las"
    write_las(path, cloud.points, colors16=(cols8 * 257).astype(np.uint16), point_format=3)
    back = load_cloud(path)
    assert back.points.dtype == np.float64
    np.testing.assert_allclose(back.points, cloud.points, atol=1e-3)  # LAS quantisation 1 mm
    assert back.colors is not None and back.colors.dtype == np.uint8
    np.testing.assert_array_equal(back.colors, cols8)


def test_load_las_without_colors(tmp_path: Path) -> None:
    cloud = random_cloud(120, seed=8)
    path = tmp_path / "plain.las"
    write_las(path, cloud.points, point_format=1)
    back = load_cloud(path)
    assert back.colors is None
    np.testing.assert_allclose(back.points, cloud.points, atol=1e-3)


def test_load_las_unset_rgb_treated_as_no_colors(tmp_path: Path) -> None:
    cloud = random_cloud(50, seed=9)
    path = tmp_path / "zero_rgb.las"
    write_las(path, cloud.points, colors16=np.zeros((50, 3), np.uint16), point_format=2)
    assert load_cloud(path).colors is None


def test_load_las_8bit_values_in_16bit_fields_kept_as_is(tmp_path: Path) -> None:
    cloud = random_cloud(40, seed=10)
    cols8 = np.random.default_rng(11).integers(1, 256, (40, 3))
    path = tmp_path / "rgb8.las"
    write_las(path, cloud.points, colors16=cols8.astype(np.uint16), point_format=3)
    np.testing.assert_array_equal(load_cloud(path).colors, cols8)


def test_load_las_corrupt_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.las"
    path.write_bytes(b"LASF" + b"\x00" * 20)
    with pytest.raises(ValueError):
        load_cloud(path)


def test_load_laz(tmp_path: Path) -> None:
    cloud = random_cloud(200, seed=12)
    if not laspy.LazBackend.detect_available():
        # No LAZ backend installed: the loader must fail with a ValueError (not a laspy error).
        fake = tmp_path / "x.laz"
        fake.write_bytes(b"LASF" + b"\x00" * 300)
        with pytest.raises(ValueError):
            load_cloud(fake)
        pytest.skip("no LAZ backend (lazrs/laszip) installed")
    path = tmp_path / "scan.laz"
    write_las(path, cloud.points, point_format=1)
    np.testing.assert_allclose(load_cloud(path).points, cloud.points, atol=1e-3)


# ---------------------------------------------------------------------------------------------
# Text formats: .xyz / .txt / .csv
# ---------------------------------------------------------------------------------------------
def test_load_xyz_whitespace(tmp_path: Path) -> None:
    pts = np.random.default_rng(13).uniform(-3, 3, (200, 3))
    path = tmp_path / "a.xyz"
    path.write_text(rows(pts, sep="  \t"))
    cloud = load_cloud(path)
    assert cloud.colors is None
    np.testing.assert_array_equal(cloud.points, pts)


def test_load_csv_with_header_comma(tmp_path: Path) -> None:
    pts = np.random.default_rng(14).uniform(-3, 3, (100, 3))
    path = tmp_path / "a.csv"
    path.write_text("x,y,z\n" + rows(pts, sep=","))
    np.testing.assert_array_equal(load_cloud(path).points, pts)


def test_load_csv_semicolon_crlf_bom_and_quoted_header(tmp_path: Path) -> None:
    path = tmp_path / "eu.csv"
    path.write_bytes(b'\xef\xbb\xbf"x";"y";"z"\r\n1.5;2.5;3.5\r\n4;5;6\r\n')
    np.testing.assert_array_equal(load_cloud(path).points, [[1.5, 2.5, 3.5], [4, 5, 6]])


def test_load_txt_comments_blanks_and_scientific(tmp_path: Path) -> None:
    path = tmp_path / "c.txt"
    path.write_text("# exported by scanner\n// units: m\n\n1e0 2.5E-1 -3\n\n% another\n4 5 6\n")
    np.testing.assert_array_equal(load_cloud(path).points, [[1.0, 0.25, -3.0], [4, 5, 6]])


def test_load_text_single_point(tmp_path: Path) -> None:
    path = tmp_path / "one.xyz"
    path.write_text("1 2 3\n")
    assert load_cloud(path).points.shape == (1, 3)


def test_load_text_rgb_columns_become_colors(tmp_path: Path) -> None:
    path = tmp_path / "rgb.xyz"
    path.write_text("0 0 0 255 0 10\n1 1 1 0 128 255\n")
    cloud = load_cloud(path)
    np.testing.assert_array_equal(cloud.colors, [[255, 0, 10], [0, 128, 255]])
    np.testing.assert_array_equal(cloud.points, [[0, 0, 0], [1, 1, 1]])


def test_load_text_normals_or_intensity_are_not_colors(tmp_path: Path) -> None:
    normals = tmp_path / "normals.xyz"
    normals.write_text("0 0 0 0.1 0.2 0.97\n1 1 1 -0.5 0.5 0.7071\n")
    assert load_cloud(normals).colors is None
    intensity = tmp_path / "intensity.xyz"
    intensity.write_text("0 0 0 120\n1 1 1 200\n")
    cloud = load_cloud(intensity)
    assert cloud.colors is None and cloud.points.shape == (2, 3)


def test_load_text_drops_non_finite_rows_and_keeps_colors_aligned(tmp_path: Path) -> None:
    path = tmp_path / "nan.xyz"
    path.write_text("0 0 0 10 20 30\nnan 1 1 40 50 60\n2 2 2 70 80 90\n")
    cloud = load_cloud(path)
    np.testing.assert_array_equal(cloud.points, [[0, 0, 0], [2, 2, 2]])
    np.testing.assert_array_equal(cloud.colors, [[10, 20, 30], [70, 80, 90]])


@pytest.mark.parametrize(
    "content",
    ["", "\n\n", "# only a comment\n", "x,y,z\n", "1 2\n3 4\n", "1 2 3\n4 5\n", "1 2 3\n4 5 abc\n"],
)
def test_load_text_invalid_content_raises_value_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.xyz"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_cloud(path)


def test_load_text_binary_garbage_raises_value_error(tmp_path: Path) -> None:
    path = tmp_path / "bin.txt"
    path.write_bytes(bytes(range(128, 256)) * 4)
    with pytest.raises(ValueError):
        load_cloud(path)


# ---------------------------------------------------------------------------------------------
# OBJ
# ---------------------------------------------------------------------------------------------
def test_load_obj_vertex_lines_only(tmp_path: Path) -> None:
    path = tmp_path / "m.obj"
    path.write_text(
        "# a mesh\nmtllib m.mtl\no thing\n"
        "v 0.0 0.0 0.0\nv 1.0 0.0 0.0\nv 1.0 1.0 0.5\n"
        "vt 0.0 0.0\nvn 0.0 0.0 1.0\nusemtl x\n"
        "v 0.0 1.0 2.0 1.0\n"  # explicit w component is ignored
        "f 1/1/1 2/1/1 3/1/1\nf 1 3 4\n"
    )
    cloud = load_cloud(path)
    assert cloud.colors is None
    np.testing.assert_array_equal(
        cloud.points, [[0, 0, 0], [1, 0, 0], [1, 1, 0.5], [0, 1, 2]])


def test_load_obj_vertex_colors(tmp_path: Path) -> None:
    path = tmp_path / "c.obj"
    path.write_text("v 0 0 0 1.0 0.0 0.5\nv 1 1 1 0.0 1.0 0.0\n")
    cloud = load_cloud(path)
    np.testing.assert_array_equal(cloud.colors, [[255, 0, 128], [0, 255, 0]])


def test_load_obj_partially_coloured_drops_colors(tmp_path: Path) -> None:
    path = tmp_path / "p.obj"
    path.write_text("v 0 0 0 1 0 0\nv 1 1 1\n")
    cloud = load_cloud(path)
    assert cloud.colors is None and len(cloud) == 2


@pytest.mark.parametrize("content", ["", "# nothing\nf 1 2 3\n", "v 1 2\n", "v 1 2 abc\n"])
def test_load_obj_invalid_raises_value_error(tmp_path: Path, content: str) -> None:
    path = tmp_path / "bad.obj"
    path.write_text(content)
    with pytest.raises(ValueError):
        load_cloud(path)


# ---------------------------------------------------------------------------------------------
# load_cloud dispatch / errors
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["scan.e57", "scan.pcd", "scan", "scan.ply.bak", "archive.zip"])
def test_load_cloud_unsupported_extension(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="unsupported"):
        load_cloud(path)


def test_load_cloud_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cloud(tmp_path / "nope.ply")


def test_load_cloud_directory_is_rejected(tmp_path: Path) -> None:
    d = tmp_path / "dir.ply"
    d.mkdir()
    with pytest.raises(ValueError):
        load_cloud(d)


def test_supported_extensions_cover_the_contract() -> None:
    assert {".ply", ".las", ".laz", ".xyz", ".txt", ".csv", ".obj"} <= set(SUPPORTED_EXTENSIONS)


def test_every_format_roundtrips_the_same_points(tmp_path: Path) -> None:
    cloud = random_cloud(150, seed=21)
    pts = cloud.points
    paths = {
        "a.ply": lambda p: save_ply(cloud, p),
        "a.las": lambda p: write_las(p, pts, point_format=1),
        "a.xyz": lambda p: p.write_text(rows(pts)),
        "a.txt": lambda p: p.write_text(rows(pts)),
        "a.csv": lambda p: p.write_text("x,y,z\n" + rows(pts, sep=",")),
        "a.obj": lambda p: p.write_text(rows(pts, prefix="v ")),
    }
    for name, writer in paths.items():
        path = tmp_path / name
        writer(path)
        back = load_cloud(path)
        np.testing.assert_allclose(back.points, pts, atol=1e-3, err_msg=name)


# ---------------------------------------------------------------------------------------------
# clean_cloud
# ---------------------------------------------------------------------------------------------
def _scene_with_outliers(
    seed: int = 0, fraction: float = 0.002, offset: tuple[float, float, float] = (0, 0, 0)
) -> tuple[np.ndarray, np.ndarray]:
    true_pts = trench_scene(seed)
    rng = np.random.default_rng(1000 + seed)
    n_out = int(fraction * len(true_pts))
    lo, hi = true_pts.min(axis=0) - 1.0, true_pts.max(axis=0) + 1.0
    outliers = rng.uniform(lo, hi, size=(n_out, 3))
    off = np.asarray(offset)
    return true_pts + off, outliers + off


def _coverage(true_pts: np.ndarray, cleaned: np.ndarray, radius: float) -> float:
    """Fraction of true points that still have a cleaned point within ``radius``."""
    d, _ = cKDTree(cleaned).query(true_pts)
    return float((d <= radius).mean())


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_clean_cloud_removes_outliers_and_keeps_true_points(seed: int) -> None:
    voxel = 0.01
    true_pts, outliers = _scene_with_outliers(seed)
    cloud = PointCloud(points=np.vstack([true_pts, outliers]))
    cleaned = clean_cloud(cloud, voxel=voxel)

    assert 0 < len(cleaned) < len(cloud)
    # > 95 % of the true surface survives (a cleaned point within one voxel diagonal).
    assert _coverage(true_pts, cleaned.points, voxel * np.sqrt(3)) > 0.95
    # Outliers: every surviving point is close to the true surface ...
    d_to_truth, _ = cKDTree(true_pts).query(cleaned.points)
    assert d_to_truth.max() < 0.2
    # ... and the vast majority of the injected outliers is gone.
    d_out_to_truth, _ = cKDTree(true_pts).query(outliers)
    far = outliers[d_out_to_truth > 0.2]
    assert len(far) > 0.5 * len(outliers)
    d_far, _ = cKDTree(cleaned.points).query(far)
    assert (d_far > voxel * np.sqrt(3)).all()  # no far outlier (nor its voxel) survived
    n_surviving = int((d_to_truth > 0.03).sum())
    assert n_surviving <= 0.1 * len(outliers)


def test_clean_cloud_keeps_clean_scene_almost_intact() -> None:
    voxel = 0.01
    true_pts = trench_scene(seed=5)
    cleaned = clean_cloud(PointCloud(points=true_pts), voxel=voxel)
    assert _coverage(true_pts, cleaned.points, voxel * np.sqrt(3)) > 0.95
    assert len(cleaned) <= len(true_pts)


def test_clean_cloud_works_on_utm_sized_coordinates() -> None:
    voxel = 0.01
    true_pts, outliers = _scene_with_outliers(seed=3, offset=(450_000.0, 5_400_000.0, 312.0))
    cloud = PointCloud(points=np.vstack([true_pts, outliers]))
    cleaned = clean_cloud(cloud, voxel=voxel)
    assert _coverage(true_pts, cleaned.points, voxel * np.sqrt(3)) > 0.95
    d_to_truth, _ = cKDTree(true_pts).query(cleaned.points)
    assert d_to_truth.max() < 0.2


def test_clean_cloud_is_rotation_agnostic() -> None:
    """The trench axis may have any yaw; cleaning quality must not depend on it."""
    true_pts, outliers = _scene_with_outliers(seed=4)
    yaw = np.deg2rad(37.0)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    true_r, out_r = true_pts @ rot.T, outliers @ rot.T
    cleaned = clean_cloud(PointCloud(points=np.vstack([true_r, out_r])), voxel=0.01)
    assert _coverage(true_r, cleaned.points, 0.01 * np.sqrt(3)) > 0.95
    d_to_truth, _ = cKDTree(true_r).query(cleaned.points)
    assert d_to_truth.max() < 0.2


def test_clean_cloud_is_deterministic_and_does_not_mutate_input() -> None:
    true_pts, outliers = _scene_with_outliers(seed=6)
    cloud = PointCloud(points=np.vstack([true_pts, outliers]))
    before = cloud.points.copy()
    a = clean_cloud(cloud)
    b = clean_cloud(cloud)
    np.testing.assert_array_equal(cloud.points, before)
    np.testing.assert_array_equal(a.points, b.points)


def test_voxel_downsample_centroid_and_color_average() -> None:
    # Four points inside one 0.1 m voxel, one alone in another; SOR is disabled via huge ratio.
    pts = np.array([[0.01, 0.01, 0.01], [0.03, 0.01, 0.01], [0.01, 0.05, 0.01],
                    [0.03, 0.05, 0.05], [0.55, 0.55, 0.55]])
    cols = np.array([[10, 20, 30], [30, 40, 50], [50, 60, 70], [70, 80, 90], [200, 100, 0]],
                    dtype=np.uint8)
    out = clean_cloud(PointCloud(points=pts, colors=cols), voxel=0.1, nb_neighbors=1,
                      std_ratio=1e9)
    assert len(out) == 2
    order = np.argsort(out.points[:, 0])
    np.testing.assert_allclose(out.points[order[0]], pts[:4].mean(axis=0))
    np.testing.assert_allclose(out.points[order[1]], pts[4])
    assert out.colors is not None and out.colors.dtype == np.uint8
    np.testing.assert_array_equal(out.colors[order[0]], [40, 50, 60])
    np.testing.assert_array_equal(out.colors[order[1]], [200, 100, 0])


def test_voxel_downsample_reduces_duplicates() -> None:
    base = np.random.default_rng(7).uniform(0, 5, (2000, 3))
    jitter = np.random.default_rng(8).uniform(-1e-4, 1e-4, base.shape)
    cloud = PointCloud(points=np.vstack([base, base + jitter]))
    out = clean_cloud(cloud, voxel=0.01, std_ratio=1e9)
    # Only pairs straddling a voxel border (about 1.5 % here) survive as two points.
    assert 1900 <= len(out) <= 2100


def test_clean_cloud_voxel_zero_skips_downsampling_and_keeps_color_alignment() -> None:
    rng = np.random.default_rng(9)
    plane = np.column_stack([rng.uniform(0, 3, 4000), rng.uniform(0, 3, 4000), np.zeros(4000)])
    plane[:, 2] += rng.normal(0, 0.002, 4000)
    outliers = rng.uniform([-5, -5, 2], [8, 8, 6], (30, 3))
    pts = np.vstack([plane, outliers])
    # colour is a pure function of position, so any index mix-up would be detected
    cols = np.column_stack([np.floor(pts[:, 0] * 20) % 256, np.floor(pts[:, 1] * 20) % 256,
                            np.arange(len(pts)) % 2 * 255]).astype(np.uint8)
    cols[:, 2] = (np.floor(pts[:, 2] * 1000) % 256).astype(np.uint8)
    out = clean_cloud(PointCloud(points=pts, colors=cols), voxel=0.0)
    assert out.colors is not None and out.colors.shape == out.points.shape
    assert 3900 < len(out) <= 4000  # outliers removed, plane essentially preserved
    assert out.points[:, 2].max() < 0.1
    expected = np.column_stack([np.floor(out.points[:, 0] * 20) % 256,
                                np.floor(out.points[:, 1] * 20) % 256,
                                np.floor(out.points[:, 2] * 1000) % 256]).astype(np.uint8)
    np.testing.assert_array_equal(out.colors, expected)


def test_clean_cloud_voxel_zero_without_removal_returns_all_points_in_order() -> None:
    cloud = random_cloud(300, seed=10, colors=True)
    out = clean_cloud(cloud, voxel=0.0, std_ratio=1e9)
    np.testing.assert_array_equal(out.points, cloud.points)
    np.testing.assert_array_equal(out.colors, cloud.colors)


@pytest.mark.parametrize("n", [1, 2, 5, 16, 17])
def test_clean_cloud_tiny_clouds_do_not_crash(n: int) -> None:
    cloud = random_cloud(n, seed=11)
    out = clean_cloud(cloud, voxel=0.0)
    assert 1 <= len(out) <= n
    assert out.points.shape[1] == 3


def test_clean_cloud_empty_cloud() -> None:
    out = clean_cloud(PointCloud(points=np.zeros((0, 3))))
    assert len(out) == 0


def test_clean_cloud_drops_non_finite_points() -> None:
    pts = trench_scene(seed=12, density=300)
    bad = pts.copy()
    bad[5] = [np.nan, 0, 0]
    bad[9] = [0, np.inf, 0]
    out = clean_cloud(PointCloud(points=bad), voxel=0.0)
    assert np.isfinite(out.points).all()
    assert len(out) <= len(pts) - 2


def test_clean_cloud_extreme_extent_does_not_overflow() -> None:
    """A far-away outlier with a tiny voxel would overflow a naive int64 voxel key."""
    pts = np.vstack([trench_scene(seed=13, density=200),
                     [[1e9, -1e9, 1e9], [-2e9, 1e9, 3e9]]])
    out = clean_cloud(PointCloud(points=pts), voxel=1e-3)
    assert len(out) > 0
    assert np.abs(out.points).max() < 1e6  # the two absurd points were removed


def test_clean_cloud_parameter_validation() -> None:
    cloud = random_cloud(50)
    with pytest.raises(ValueError):
        clean_cloud(cloud, voxel=-0.01)
    with pytest.raises(ValueError):
        clean_cloud(cloud, nb_neighbors=0)
    with pytest.raises(ValueError):
        clean_cloud(cloud, std_ratio=-1.0)


def test_load_clean_save_pipeline(tmp_path: Path) -> None:
    true_pts, outliers = _scene_with_outliers(seed=14)
    src = tmp_path / "scan.xyz"
    all_pts = np.vstack([true_pts, outliers])
    src.write_text("\n".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in all_pts))
    cleaned = clean_cloud(load_cloud(src))
    out_path = tmp_path / "out" / "clean.ply"
    save_ply(cleaned, out_path)
    back = load_cloud(out_path)
    np.testing.assert_array_equal(back.points, cleaned.points)
    assert len(back) < len(all_pts)


def test_outlier_checks_are_discriminating_negative_control() -> None:
    """With the SOR threshold disabled the outliers stay, so the assertions above are not vacuous."""
    true_pts, outliers = _scene_with_outliers(seed=0)
    cloud = PointCloud(points=np.vstack([true_pts, outliers]))
    kept = clean_cloud(cloud, voxel=0.01, std_ratio=1e9)
    d_to_truth, _ = cKDTree(true_pts).query(kept.points)
    assert d_to_truth.max() > 1.0
    assert int((d_to_truth > 0.03).sum()) > 0.5 * len(outliers)
