"""Wavefront OBJ meshes from phone LiDAR apps, read as point clouds."""

from __future__ import annotations

import codecs

import numpy as np
import pytest

from trenchtwin.io import CloudFormatError, read_cloud, read_labels


def test_phone_scan_fixture(phone_scan) -> None:
    cloud = read_cloud(phone_scan.path)
    assert len(cloud) == len(phone_scan.y_up) == 55
    np.testing.assert_allclose(cloud.world, phone_scan.z_up, atol=1e-9)
    np.testing.assert_array_equal(cloud.rgb, phone_scan.rgb)
    assert cloud.intensity is None
    assert cloud.crs is None
    np.testing.assert_array_equal(cloud.offset, 0.0)
    # z-up and right-handed: the trench runs along +y, its floor is 1.2 m below the ground.
    assert cloud.world[:, 1].min() == pytest.approx(0.0)
    assert cloud.world[:, 1].max() == pytest.approx(2.0)
    floor = np.abs(cloud.world[:, 0]) < 0.3
    np.testing.assert_allclose(cloud.world[floor, 2], -1.2)
    np.testing.assert_allclose(cloud.world[~floor, 2], 0.0)


def test_crs_can_be_assigned(phone_scan) -> None:
    assert read_cloud(phone_scan.path, crs="EPSG:25830").crs == "EPSG:25830"


@pytest.mark.parametrize(
    ("lines", "rgb"),
    [
        (["v 0 0 0 1 0.5 0", "v 1 1 1 0 0 1"], [[255, 128, 0], [0, 0, 255]]),  # 0–1 floats
        (["v 0 0 0 1 1 1", "v 1 1 1 0 0 0"], [[255, 255, 255], [0, 0, 0]]),  # whole 0–1 floats
        (["v 0 0 0 255 128 0", "v 1 1 1 3 2 1"], [[255, 128, 0], [3, 2, 1]]),  # 0–255
        (
            ["v 0 0 0 0.2 0.4 0.6 1.0", "v 1 1 1 1 1 1 0.5"],
            [[51, 102, 153], [255, 255, 255]],
        ),  # RGBA
    ],
)
def test_vertex_colours(write_file, lines, rgb) -> None:
    cloud = read_cloud(write_file("a.obj", "\n".join(lines) + "\n"))
    np.testing.assert_array_equal(cloud.rgb, rgb)


@pytest.mark.parametrize(
    "lines",
    [
        ["v 0 0 0", "v 1 1 1"],
        ["v 0 0 0 1.0", "v 1 1 1 1.0"],  # homogeneous w
        ["v 0 0 0 0.5 0.5 0.5", "v 1 1 1"],  # colours on some vertices only
        ["v 0 0 0 -1 2 3", "v 1 1 1 0 0 0"],  # values that cannot be colours
    ],
)
def test_vertices_without_usable_colours(write_file, lines) -> None:
    cloud = read_cloud(write_file("a.obj", "\n".join(lines) + "\n"), up_axis="z")
    np.testing.assert_array_equal(cloud.world, [[0, 0, 0], [1, 1, 1]])
    assert cloud.rgb is None


def test_only_vertex_statements_are_read(write_file) -> None:
    content = (
        "# comment\nmtllib a.mtl\no object\ng group\nusemtl m\ns 1\n"
        "vt 0.5 0.5\nvn 0 0 1\nvp 0.2 0.3\n"
        "v 1 2 3  # inline comment\n"
        "f 1/1/1 1/1/1 1/1/1\nl 1 1\np 1\n"
        "v\t4\t5\t6\n"
        "cstype bezier\nvertex_like 7 8 9\n"
    )
    cloud = read_cloud(write_file("a.obj", content), up_axis="z")
    np.testing.assert_array_equal(cloud.world, [[1, 2, 3], [4, 5, 6]])


@pytest.mark.parametrize(
    "data",
    [
        b"v 1 2 3\r\nvn 0 1 0\r\nv 4 5 6\r\n",
        b"v 1 2 3\nv 4 5 6",
        codecs.BOM_UTF8 + b"v 1 2 3\nv 4 5 6\n",
        b"o a\nv 1 2 3\nf 1 1 1\no b\nv 4 5 6\nf 2 2 2\n",
        b"v 1 2 3\rvn 0 1 0\rv 4 5 6\rf 1 2 1\r",
        b"g indented\n  v 1 2 3\n\tvn 0 1 0\n\t v 4 5 6\n  f 1 2 1\n",
    ],
    ids=["crlf", "no-final-newline", "bom", "interleaved-groups", "classic-mac", "indented"],
)
def test_file_variants(write_file, data) -> None:
    cloud = read_cloud(write_file("a.obj", data), up_axis="z")
    np.testing.assert_array_equal(cloud.world, [[1, 2, 3], [4, 5, 6]])


def test_many_interleaved_runs_keep_their_order(write_file) -> None:
    lines = []
    for i in range(500):
        lines += [f"v {i} {2 * i} {3 * i}", "vn 0 0 1", f"f {i + 1} {i + 1} {i + 1}"]
    cloud = read_cloud(write_file("a.obj", "\n".join(lines)), up_axis="z")
    np.testing.assert_array_equal(cloud.world, np.arange(500)[:, None] * [1, 2, 3])


def test_obj_has_no_labels(phone_scan) -> None:
    assert read_labels(phone_scan.path) is None


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (
            "# no geometry\no empty\n",
            r"^The OBJ file has no vertices \('v x y z' lines\), so it holds no points\.$",
        ),
        ("vn 0 0 1\nf 1 2 3\n", r"has no vertices"),
        ("﻿", r"has no vertices"),  # only a byte order mark
        (
            "v 1 2 3\nv 4 5\nv 6 7 8\n",
            r"^Line 2: found 2 value\(s\), but each point needs at least 3",
        ),
        ("v 1 2 3\nvn 0 0 1\nv 4 five 6\n", r"^Line 3: 'five' in column 2 is not a number\.$"),
        ("v 1 2 nan\n", r"NaN or infinite"),
    ],
)
def test_errors(write_file, content, message) -> None:
    with pytest.raises(CloudFormatError, match=message):
        read_cloud(write_file("bad.obj", content))
