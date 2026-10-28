"""PLY files: header parsing, ascii and binary data, meshes, round trips and errors."""

from __future__ import annotations

import itertools
import struct
from collections.abc import Sequence

import numpy as np
import pytest

import trenchtwin
from trenchtwin.io import CloudFormatError, read_cloud, read_labels, write_cloud
from trenchtwin.model import PointCloud

FORMATS = ("ascii", "binary_little_endian", "binary_big_endian")
_PLY_TYPE = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort"}
_PLY_TYPE |= {"i4": "int", "u4": "uint", "f4": "float", "f8": "double"}


def scalar_element(
    name: str, records: np.ndarray, fmt: str, *, type_names: dict[str, str] | None = None
) -> tuple[list[str], bytes]:
    """Header lines and data of an element with scalar properties only."""
    names = type_names or {}
    header = [f"element {name} {len(records)}"]
    for field in records.dtype.names:
        code = records.dtype[field].str[1:]
        header.append(f"property {names.get(field, _PLY_TYPE[code])} {field}")
    if fmt == "ascii":
        lines = [" ".join(repr(v) for v in row.tolist()) + "\n" for row in records]
        return header, "".join(lines).encode()
    order = "<" if fmt == "binary_little_endian" else ">"
    return header, records.astype(records.dtype.newbyteorder(order)).tobytes()


def face_element(
    faces: Sequence[Sequence[int]], fmt: str, *, texcoords: bool = False
) -> tuple[list[str], bytes]:
    """A ``face`` element with ``vertex_indices`` (and optional ``texcoord``) lists."""
    header = [f"element face {len(faces)}", "property list uchar int vertex_indices"]
    if texcoords:
        header.append("property list uchar float texcoord")
    if fmt == "ascii":
        rows = []
        for face in faces:
            row = [len(face), *face]
            if texcoords:
                row += [2 * len(face), *([0.25] * 2 * len(face))]
            rows.append(" ".join(map(str, row)) + "\n")
        return header, "".join(rows).encode()
    order = "<" if fmt == "binary_little_endian" else ">"
    data = b""
    for face in faces:
        data += struct.pack(f"{order}B{len(face)}i", len(face), *face)
        if texcoords:
            data += struct.pack(f"{order}B{2 * len(face)}f", 2 * len(face), *[0.25] * 2 * len(face))
    return header, data


def ply_bytes(fmt: str, *elements: tuple[list[str], bytes], comments: Sequence[str] = ()) -> bytes:
    """A complete PLY file from ``(header lines, data)`` elements."""
    lines = ["ply", f"format {fmt} 1.0", *(f"comment {c}" for c in comments)]
    for header, _ in elements:
        lines += header
    lines.append("end_header")
    return ("\n".join(lines) + "\n").encode() + b"".join(data for _, data in elements)


def vertex_ply(
    records: np.ndarray,
    fmt: str = "binary_little_endian",
    *,
    type_names: dict[str, str] | None = None,
) -> bytes:
    """A PLY file whose only element is the vertex element ``records``."""
    return ply_bytes(fmt, scalar_element("vertex", records, fmt, type_names=type_names))


#: Header lines of float x, y, z vertex properties.
XYZ = ("property float x", "property float y", "property float z")


def ascii_ply(*header: str, data: str = "") -> bytes:
    """An ASCII PLY file: magic, format line, ``header`` lines, ``end_header`` and ``data``."""
    lines = ["ply", "format ascii 1.0", *header, "end_header"]
    return ("\n".join(lines) + "\n" + (data + "\n" if data else "")).encode()


def vertices(n: int = 4, **extra: tuple[str, Sequence[float]]) -> np.ndarray:
    """Structured float32 x, y, z vertices plus ``name=(type_code, values)`` properties."""
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")] + [(k, v[0]) for k, v in extra.items()]
    records = np.zeros(n, dtype=dtype)
    records["x"] = np.arange(n) * 1.5
    records["y"] = np.arange(n) * -2.25
    records["z"] = np.arange(n) + 0.5
    for key, (_, values) in extra.items():
        records[key] = values
    return records


def expected_xyz(n: int = 4) -> np.ndarray:
    return np.column_stack([np.arange(n) * 1.5, np.arange(n) * -2.25, np.arange(n) + 0.5])


class TestRoundTrip:
    @pytest.mark.parametrize(
        ("intensity", "rgb", "labels", "utm"), list(itertools.product([False, True], repeat=4))
    )
    def test_exact(self, tmp_path, make_cloud, make_labels, intensity, rgb, labels, utm) -> None:
        cloud = make_cloud(intensity=intensity, rgb=rgb, utm=utm, crs="EPSG:25830" if utm else None)
        point_labels = make_labels(len(cloud)) if labels else None
        write_cloud(cloud, tmp_path / "scan.ply", labels=point_labels)
        back = read_cloud(tmp_path / "scan.ply")
        np.testing.assert_array_equal(back.world, cloud.world)
        assert back.crs == cloud.crs
        assert (back.intensity is None) == (not intensity)
        if intensity:
            np.testing.assert_array_equal(back.intensity, cloud.intensity)
        assert (back.rgb is None) == (not rgb)
        if rgb:
            np.testing.assert_array_equal(back.rgb, cloud.rgb)
        stored = read_labels(tmp_path / "scan.ply")
        if labels:
            np.testing.assert_array_equal(stored, point_labels)
        else:
            assert stored is None

    def test_header_written(self, tmp_path, make_cloud, make_labels) -> None:
        cloud = make_cloud(n=10)
        write_cloud(cloud, tmp_path / "scan.ply", labels=make_labels(10))
        data = (tmp_path / "scan.ply").read_bytes()
        header, _, body = data.partition(b"end_header\n")
        assert header.decode().splitlines() == [
            "ply",
            "format binary_little_endian 1.0",
            f"comment generated by TrenchTwin {trenchtwin.__version__}",
            "comment crs EPSG:25830",
            "element vertex 10",
            "property double x",
            "property double y",
            "property double z",
            "property float intensity",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property uchar label",
        ]
        assert len(body) == 10 * (3 * 8 + 4 + 3 + 1)

    def test_millimetres_survive_at_utm_scale(self, tmp_path) -> None:
        world = np.array([[440000.0005, 4474999.9995, 650.0001], [440000.001, 4474000.002, -0.003]])
        write_cloud(PointCloud.from_world(world), tmp_path / "a.ply")
        np.testing.assert_array_equal(read_cloud(tmp_path / "a.ply").world, world)


class TestFormats:
    @pytest.mark.parametrize("fmt", FORMATS)
    def test_all_properties(self, write_file, fmt) -> None:
        records = vertices(
            intensity=("f4", [0.5, 10, 200, 4000]),
            red=("u1", [255, 0, 1, 2]),
            green=("u1", [0, 255, 3, 4]),
            blue=("u1", [9, 8, 7, 6]),
            label=("u1", [0, 1, 4, 5]),
        )
        path = write_file("a.ply", vertex_ply(records, fmt))
        cloud = read_cloud(path)
        np.testing.assert_array_equal(cloud.world, expected_xyz())
        np.testing.assert_array_equal(cloud.intensity, [0.5, 10, 200, 4000])
        np.testing.assert_array_equal(cloud.rgb, [[255, 0, 9], [0, 255, 8], [1, 3, 7], [2, 4, 6]])
        np.testing.assert_array_equal(read_labels(path), [0, 1, 4, 5])
        assert cloud.crs is None

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_double_coordinates_at_utm_scale(self, write_file, fmt) -> None:
        world = np.array(
            [(440012.1234567, 4474003.7654321, 650.0001)],
            dtype=[("x", "f8"), ("y", "f8"), ("z", "f8")],
        )
        cloud = read_cloud(write_file("a.ply", vertex_ply(world, fmt)))
        np.testing.assert_array_equal(cloud.world, [[440012.1234567, 4474003.7654321, 650.0001]])
        np.testing.assert_array_equal(cloud.offset, [440012.0, 4474003.0, 0.0])

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_sized_type_names(self, write_file, fmt) -> None:
        records = vertices(
            red=("u1", [1, 2, 3, 4]), green=("u1", [5, 6, 7, 8]), blue=("u1", [9, 9, 9, 9])
        )
        records = records.astype(
            [("x", "f4"), ("y", "f8"), ("z", "i2"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
        )
        names = {
            "x": "float32",
            "y": "float64",
            "z": "int16",
            "red": "uint8",
            "green": "uint8",
            "blue": "uchar",
        }
        path = write_file("a.ply", vertex_ply(records, fmt, type_names=names))
        cloud = read_cloud(path)
        np.testing.assert_array_equal(
            cloud.world, np.column_stack([records["x"], records["y"], records["z"]])
        )
        np.testing.assert_array_equal(cloud.rgb[:, 0], [1, 2, 3, 4])

    @pytest.mark.parametrize("code", ["i1", "u1", "i2", "u2", "i4", "u4", "f4", "f8"])
    def test_every_scalar_type_for_coordinates(self, write_file, code) -> None:
        records = np.array([(1, 2, 3), (4, 5, 6)], dtype=[("x", code), ("y", code), ("z", code)])
        path = write_file(
            "a.ply",
            vertex_ply(records, "binary_big_endian"),
        )
        np.testing.assert_array_equal(read_cloud(path).world, [[1, 2, 3], [4, 5, 6]])

    def test_windows_line_endings_in_the_header(self, write_file) -> None:
        records = vertices(1)
        _, data = scalar_element("vertex", records, "binary_little_endian")
        header = b"ply\r\nformat binary_little_endian 1.0\r\nelement vertex 1\r\n"
        header += b"property float x\r\nproperty float y\r\nproperty float z\r\nend_header\r\n"
        np.testing.assert_array_equal(
            read_cloud(write_file("a.ply", header + data)).world, expected_xyz(1)
        )


class TestProperties:
    def test_alternative_names(self, write_file) -> None:
        records = vertices(
            scalar_Intensity=("f4", [1, 2, 3, 4]),
            r=("u1", [10, 20, 30, 40]),
            g=("u1", [1, 1, 1, 1]),
            b=("u1", [2, 2, 2, 2]),
            scalar_Classification=("f4", [2, 2, 3, 4]),
        )
        path = write_file(
            "a.ply",
            vertex_ply(records),
        )
        cloud = read_cloud(path)
        np.testing.assert_array_equal(cloud.intensity, [1, 2, 3, 4])
        np.testing.assert_array_equal(cloud.rgb[:, 0], [10, 20, 30, 40])
        np.testing.assert_array_equal(read_labels(path), [2, 2, 3, 4])

    def test_diffuse_colours_and_classification(self, write_file) -> None:
        records = vertices(
            diffuse_red=("u1", [1, 2, 3, 4]),
            diffuse_green=("u1", [5, 6, 7, 8]),
            diffuse_blue=("u1", [9, 10, 11, 12]),
            classification=("u1", [0, 1, 2, 3]),
        )
        path = write_file("a.ply", vertex_ply(records, "ascii"))
        np.testing.assert_array_equal(read_cloud(path).rgb[3], [4, 8, 12])
        np.testing.assert_array_equal(read_labels(path), [0, 1, 2, 3])

    def test_ushort_colours_are_scaled_to_8_bit(self, write_file) -> None:
        records = vertices(
            red=("u2", [65535, 32768, 256, 0]), green=("u2", [0] * 4), blue=("u2", [65280] * 4)
        )
        path = write_file(
            "a.ply",
            vertex_ply(records),
        )
        rgb = read_cloud(path).rgb
        np.testing.assert_array_equal(rgb[:, 0], [255, 128, 1, 0])
        np.testing.assert_array_equal(rgb[:, 2], [255] * 4)

    def test_8_bit_values_in_ushort_colours_are_kept(self, write_file) -> None:
        records = vertices(
            red=("u2", [255, 128, 1, 0]), green=("u2", [0] * 4), blue=("u2", [0] * 4)
        )
        path = write_file("a.ply", vertex_ply(records, "ascii"))
        np.testing.assert_array_equal(read_cloud(path).rgb[:, 0], [255, 128, 1, 0])

    def test_float_colours(self, write_file) -> None:
        records = vertices(
            red=("f4", [1.0, 0.5, 0.25, 0]), green=("f4", [0] * 4), blue=("f4", [0.2] * 4)
        )
        path = write_file(
            "a.ply",
            vertex_ply(records),
        )
        np.testing.assert_array_equal(read_cloud(path).rgb[:, 0], [255, 128, 64, 0])

    def test_incomplete_colours_are_ignored(self, write_file) -> None:
        records = vertices(red=("u1", [1, 2, 3, 4]), green=("u1", [1, 2, 3, 4]))
        path = write_file("a.ply", vertex_ply(records, "ascii"))
        assert read_cloud(path).rgb is None

    def test_fractional_labels_fail_only_read_labels(self, write_file) -> None:
        records = vertices(label=("f4", [0, 1.5, 2, 3]))
        path = write_file("a.ply", vertex_ply(records, "ascii"))
        assert len(read_cloud(path)) == 4
        with pytest.raises(CloudFormatError, match="whole numbers"):
            read_labels(path)

    @pytest.mark.parametrize(
        ("comment", "crs"),
        [
            ("crs EPSG:25830", "EPSG:25830"),
            ("CRS: 25831", "EPSG:25831"),
            ("crs=epsg:4326", "EPSG:4326"),
        ],
    )
    def test_crs_comment(self, write_file, comment, crs) -> None:
        data = ply_bytes(
            "ascii",
            scalar_element("vertex", vertices(), "ascii"),
            comments=["made by a scanner", comment, "another comment"],
        )
        data = data.replace(b"end_header", b"obj_info scanner v1\nend_header")
        assert read_cloud(write_file("a.ply", data)).crs == crs


class TestMeshes:
    @pytest.mark.parametrize("fmt", FORMATS)
    def test_phone_app_mesh_reads_as_vertices(self, write_file, fmt) -> None:
        # The layout Polycam / 3D Scanner App / Scaniverse export: vertex with normals,
        # RGBA colours and texture coordinates, then faces with index and texcoord lists.
        records = vertices(
            nx=("f4", [0, 0, 0, 0]),
            ny=("f4", [1, 1, 1, 1]),
            nz=("f4", [0, 0, 0, 0]),
            red=("u1", [200, 10, 20, 30]),
            green=("u1", [100, 10, 20, 30]),
            blue=("u1", [50, 10, 20, 30]),
            alpha=("u1", [255, 255, 255, 255]),
            s=("f4", [0, 0.5, 1, 1]),
            t=("f4", [0, 0.5, 0, 1]),
        )
        data = ply_bytes(
            fmt,
            scalar_element("vertex", records, fmt),
            face_element([[0, 1, 2], [1, 2, 3], [0, 2, 3, 1]], fmt, texcoords=True),
            comments=["Created by a phone LiDAR app"],
        )
        cloud = read_cloud(write_file("mesh.ply", data))
        np.testing.assert_array_equal(cloud.world, expected_xyz())
        np.testing.assert_array_equal(cloud.rgb[0], [200, 100, 50])
        assert cloud.intensity is None
        assert read_labels(write_file("mesh.ply", data)) is None

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_elements_before_the_vertex_are_skipped(self, write_file, fmt) -> None:
        camera = np.array(
            [(1.0, 2.0, 3.0, 7)],
            dtype=[("view_px", "f4"), ("view_py", "f8"), ("view_pz", "f4"), ("id", "i2")],
        )
        data = ply_bytes(
            fmt,
            scalar_element("camera", camera, fmt),
            face_element([[0, 1, 2], [3, 2, 1, 0], [1, 2, 3]], fmt, texcoords=True),
            scalar_element("vertex", vertices(), fmt),
            face_element([[0, 1, 2]], fmt),
        )
        np.testing.assert_array_equal(read_cloud(write_file("a.ply", data)).world, expected_xyz())

    @pytest.mark.parametrize("fmt", ["binary_little_endian", "binary_big_endian"])
    def test_list_element_with_scalar_properties_before_the_vertex(self, write_file, fmt) -> None:
        order = "<" if fmt == "binary_little_endian" else ">"
        header = [
            "element face 3",
            "property uchar flags",
            "property list ushort uint vertex_indices",
            "property double quality",
        ]
        faces = b"".join(struct.pack(f"{order}BH{n}Id", 1, n, *range(n), 0.5) for n in (3, 4, 0))
        data = ply_bytes(fmt, (header, faces), scalar_element("vertex", vertices(), fmt))
        np.testing.assert_array_equal(read_cloud(write_file("a.ply", data)).world, expected_xyz())

    def test_y_up_mesh_can_be_converted(self, write_file) -> None:
        data = vertex_ply(vertices())
        cloud = read_cloud(write_file("mesh.ply", data), up_axis="y")
        xyz = expected_xyz()
        np.testing.assert_array_equal(
            cloud.world, np.column_stack([xyz[:, 0], -xyz[:, 2], xyz[:, 1]])
        )


class TestErrors:
    @pytest.mark.parametrize(
        ("data", "message"),
        [
            (b"hello\nworld\n", r"^Not a PLY file: the first line must be 'ply'\.$"),
            (
                ascii_ply("element vertex 1", "property float x").replace(b"end_header\n", b""),
                r"'end_header' is missing",
            ),
            (
                b"ply\nformat binary_middle_endian 1.0\nend_header\n",
                r"Unsupported PLY format 'binary_middle_endian 1\.0'",
            ),
            (b"ply\nformat ascii\nend_header\n", r"Unsupported PLY format 'ascii'"),
            (
                ascii_ply("element vertex 1", "property half x"),
                r"Unknown PLY property type 'half' on header line 4",
            ),
            (
                ascii_ply("property float x"),
                r"header line 3: a property must follow an element",
            ),
            (
                ascii_ply("element vertex -3"),
                r"Invalid PLY header line 3: 'element vertex -3'",
            ),
            (ascii_ply("element vertex many"), r"Invalid PLY header line 3"),
            (ascii_ply("vertices 3"), r"Invalid PLY header line 3: 'vertices 3'"),
            (
                ascii_ply("element vertex 1", "property list float int x"),
                r"list lengths must have an integer type",
            ),
            (ascii_ply("element vertex 1", "property list uchar"), r"Invalid PLY header line 4"),
            (b"ply\nelement vertex 0\nend_header\n", r"has no 'format' line"),
            (
                ascii_ply(
                    "element face 1", "property list uchar int vertex_indices", data="3 0 1 2"
                ),
                r"no 'vertex' element",
            ),
            (ascii_ply("element vertex 1", *XYZ[:2], data="1 2"), r"no 'z' property"),
            (
                ascii_ply("element vertex 1", "property float a", data="1"),
                r"no 'x' or 'y' or 'z' property",
            ),
            (
                ascii_ply("element vertex 1", "property float x", "property float x"),
                r"defines the property 'x' twice",
            ),
            (
                ascii_ply("element vertex 1", "property list uchar float x"),
                r"list properties are not supported",
            ),
            (ascii_ply("element vertex 0", *XYZ), r"^The file contains no points\.$"),
            (
                ascii_ply("element vertex 0", *XYZ).replace(b"ascii", b"binary_little_endian"),
                r"^The file contains no points\.$",
            ),
        ],
    )
    def test_header_errors(self, write_file, data, message) -> None:
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(write_file("bad.ply", data))

    @pytest.mark.parametrize(
        ("fmt", "message"),
        [
            ("binary_little_endian", r"truncated: its header announces 4 vertices"),
            ("binary_big_endian", r"truncated: its header announces 4 vertices"),
            ("ascii", r"^Line 11: found 2 value\(s\)"),  # the cut leaves a partial line
        ],
    )
    def test_truncated_vertex_data(self, write_file, fmt, message) -> None:
        data = vertex_ply(vertices(), fmt)
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(write_file("cut.ply", data[:-7]))

    @pytest.mark.parametrize("kept", [0, 13, 20], ids=["no-data", "record-boundary", "mid-record"])
    def test_truncated_list_element_before_the_vertex(self, write_file, kept) -> None:
        fmt = "binary_little_endian"
        faces = face_element([[0, 1, 2]] * 3, fmt)  # 13 bytes per face
        data = ply_bytes(fmt, faces, scalar_element("vertex", vertices(), fmt))
        header_end = data.index(b"end_header\n") + len(b"end_header\n")
        with pytest.raises(CloudFormatError, match="truncated"):
            read_cloud(write_file("cut.ply", data[: header_end + kept]))

    def test_truncated_scalar_element_before_the_vertex(self, write_file) -> None:
        fmt = "binary_big_endian"
        camera = np.zeros(3, dtype=[("a", "f8"), ("b", "f8")])
        data = ply_bytes(
            fmt, scalar_element("camera", camera, fmt), scalar_element("vertex", vertices(), fmt)
        )
        header_end = data.index(b"end_header\n") + len(b"end_header\n")
        with pytest.raises(CloudFormatError, match="truncated"):
            read_cloud(write_file("cut.ply", data[: header_end + 40]))

    def test_corrupt_vertex_count_is_reported_not_allocated(self, write_file) -> None:
        data = vertex_ply(vertices())
        data = data.replace(b"element vertex 4", b"element vertex 99999999999999")
        with pytest.raises(CloudFormatError, match="truncated"):
            read_cloud(write_file("huge.ply", data))

    def test_negative_list_length(self, write_file) -> None:
        header = ["element face 1", "property list char int vertex_indices"]
        data = ply_bytes(
            "binary_little_endian",
            (header, struct.pack("<b", -1)),
            scalar_element("vertex", vertices(), "binary_little_endian"),
        )
        with pytest.raises(CloudFormatError, match="negative list length"):
            read_cloud(write_file("neg.ply", data))

    def test_ascii_value_error_names_the_line(self, write_file) -> None:
        data = ascii_ply(
            "element camera 1", "property float a", "element vertex 3", *XYZ,
            data="7\n1 2 3\n4 oops 6\n7 8 9",
        )  # fmt: skip
        with pytest.raises(
            CloudFormatError, match=r"^Line 12: 'oops' in column 2 is not a number\.$"
        ):
            read_cloud(write_file("bad.ply", data))

    def test_ascii_short_line_names_the_line(self, write_file) -> None:
        data = ascii_ply("element vertex 2", *XYZ, data="1 2 3\n4 5")
        with pytest.raises(CloudFormatError, match=r"^Line 9: found 2 value\(s\)"):
            read_cloud(write_file("bad.ply", data))

    @pytest.mark.parametrize("data", ["", "\n\n  \n", "7", "7\n\n"])
    def test_ascii_vertex_lines_absent(self, write_file, data) -> None:
        ply = ascii_ply("element camera 1", "property float a", "element vertex 2", *XYZ, data=data)
        with pytest.raises(CloudFormatError, match="announces 2 vertices but the data ends early"):
            read_cloud(write_file("bad.ply", ply))

    def test_ascii_missing_rows(self, write_file) -> None:
        data = ascii_ply("element vertex 3", *XYZ, data="1 2 3\n4 5 6")
        with pytest.raises(CloudFormatError, match="announces 3 vertices"):
            read_cloud(write_file("bad.ply", data))

    def test_header_too_long(self, write_file) -> None:
        data = b"ply\nformat ascii 1.0\n" + b"comment " + b"x" * (1 << 20) + b"\nend_header\n"
        with pytest.raises(CloudFormatError, match="longer than 1 MiB"):
            read_cloud(write_file("long.ply", data))

    @pytest.mark.parametrize(
        ("red", "message"),
        [(-5.0, "Colour values must lie within"), (np.nan, "Colour values must be finite numbers")],
    )
    def test_invalid_colours(self, write_file, red, message) -> None:
        records = vertices(red=("f4", [red, 0, 0, 0]), green=("f4", [0] * 4), blue=("f4", [0] * 4))
        fmt = "binary_little_endian"
        path = write_file("a.ply", vertex_ply(records, fmt))
        with pytest.raises(CloudFormatError, match=message):
            read_cloud(path)

    @pytest.mark.parametrize("fmt", FORMATS)
    def test_no_vertices_with_every_attribute(self, write_file, fmt) -> None:
        empty = vertices(
            0,
            intensity=("f4", []),
            red=("u1", []),
            green=("u1", []),
            blue=("u1", []),
            label=("u1", []),
        )
        path = write_file("empty.ply", vertex_ply(empty, fmt))
        with pytest.raises(CloudFormatError, match=r"^The file contains no points\.$"):
            read_cloud(path)
