"""Public API of trenchtwin.io: dispatch, errors, CRS override, up axis and labels."""

from __future__ import annotations

import re

import numpy as np
import pytest

import trenchtwin.io as tio
from trenchtwin.io import (
    READ_SUFFIXES,
    WRITE_SUFFIXES,
    Y_UP_TO_Z_UP,
    CloudFormatError,
    read_cloud,
    read_labels,
    write_cloud,
)
from trenchtwin.model import GEOREF_THRESHOLD, PointCloud


def test_public_api() -> None:
    assert set(tio.__all__) == {
        "ASPRS_TO_LABEL",
        "LABEL_TO_ASPRS",
        "READ_SUFFIXES",
        "SETTLED_CONFIDENCE",
        "UNITS",
        "UP_AXES",
        "UP_AXIS_ALIASES",
        "WRITE_SUFFIXES",
        "Y_UP_TO_Z_UP",
        "AmbiguousScanError",
        "CloudFormatError",
        "Scan",
        "Units",
        "UnitsEstimate",
        "UpAxis",
        "UpEstimate",
        "canonical_units",
        "canonical_up_axis",
        "estimate_units",
        "estimate_up",
        "load_scan",
        "read_cloud",
        "read_labels",
        "rotation_to_z",
        "write_cloud",
    }
    assert issubclass(CloudFormatError, ValueError)
    assert issubclass(tio.AmbiguousScanError, CloudFormatError)  # shown to users as is
    assert READ_SUFFIXES == (".xyz", ".txt", ".csv", ".pts", ".ply", ".las", ".laz", ".obj")
    assert WRITE_SUFFIXES == (".xyz", ".ply", ".las", ".laz")
    assert all(s == s.lower() for s in READ_SUFFIXES + WRITE_SUFFIXES)


@pytest.mark.parametrize("name", ["scan.e57", "scan.XYZ.bak", "scan"])
def test_read_rejects_unsupported_types(tmp_path, name) -> None:
    path = tmp_path / name
    path.write_text("1 2 3\n")
    with pytest.raises(CloudFormatError, match=r"Cannot read files .*Supported types: \.xyz"):
        read_cloud(path)


@pytest.mark.parametrize("name", ["out.txt", "out.csv", "out.pts", "out.obj", "out.e57", "out"])
def test_write_rejects_unsupported_types(tmp_path, make_cloud, name) -> None:
    with pytest.raises(CloudFormatError, match=r"Cannot write .*\.xyz, \.ply, \.las, \.laz"):
        write_cloud(make_cloud(), tmp_path / name)
    assert not (tmp_path / name).exists()


def test_suffix_is_case_insensitive(tmp_path, make_cloud) -> None:
    cloud = make_cloud()
    write_cloud(cloud, tmp_path / "SCAN.PLY")
    np.testing.assert_array_equal(read_cloud(tmp_path / "SCAN.PLY").world, cloud.world)


@pytest.mark.parametrize("suffix", READ_SUFFIXES)
def test_empty_file(tmp_path, suffix) -> None:
    path = tmp_path / f"empty{suffix}"
    path.write_bytes(b"")
    with pytest.raises(CloudFormatError, match=r"^The file is empty\.$"):
        read_cloud(path)


def test_missing_file_is_an_os_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_cloud(tmp_path / "missing.xyz")


def test_messages_never_contain_paths(tmp_path, write_file) -> None:
    broken = [
        write_file("a.xyz", "x y\n1 2\n"),
        write_file("b.ply", "ply\nformat ascii 1.0\nend_header\n"),
        write_file("c.las", b"LASF" + b"\0" * 50),
        write_file("d.obj", "o empty\n"),
        write_file("e.xyz", ""),
    ]
    for path in broken:
        with pytest.raises(CloudFormatError) as info:
            read_cloud(path)
        assert str(tmp_path) not in str(info.value)
        assert path.name not in str(info.value)


def test_content_signature_wins_over_suffix(tmp_path, make_cloud) -> None:
    cloud = make_cloud()
    write_cloud(cloud, tmp_path / "scan.ply")
    disguised = (tmp_path / "scan.ply").rename(tmp_path / "scan.xyz")
    np.testing.assert_array_equal(read_cloud(disguised).world, cloud.world)
    write_cloud(cloud, tmp_path / "scan.las")
    disguised = (tmp_path / "scan.las").rename(tmp_path / "scan_las.ply")
    np.testing.assert_allclose(read_cloud(disguised).world, cloud.world, atol=5e-4)


def test_georeferenced_clouds_get_an_offset(write_file) -> None:
    utm = read_cloud(write_file("utm.xyz", "440010.25 4474020.5 650.125\n440012.75 4474021 651\n"))
    np.testing.assert_array_equal(utm.offset, [440010.0, 4474020.0, 0.0])
    np.testing.assert_array_equal(utm.xyz[0], [0.25, 0.5, 650.125])
    local = read_cloud(write_file("local.xyz", f"1 2 3\n{GEOREF_THRESHOLD / 2} 0 0\n"))
    np.testing.assert_array_equal(local.offset, 0.0)


def test_non_finite_coordinates_are_rejected(write_file) -> None:
    path = write_file("nan.xyz", "1 2 3\n4 nan 6\n7 8 inf\n")
    with pytest.raises(CloudFormatError, match=r"2 point\(s\) have NaN or infinite .*point 2\b"):
        read_cloud(path)
    with pytest.raises(CloudFormatError, match="NaN or infinite"):
        read_labels(path)


class TestCrsOverride:
    def test_override_replaces_the_file_crs(self, tmp_path, make_cloud) -> None:
        write_cloud(make_cloud(crs="EPSG:25830"), tmp_path / "scan.ply")
        assert read_cloud(tmp_path / "scan.ply").crs == "EPSG:25830"
        assert read_cloud(tmp_path / "scan.ply", crs="25831").crs == "EPSG:25831"
        assert read_cloud(tmp_path / "scan.ply", crs="  ").crs == "EPSG:25830"

    @pytest.mark.parametrize(
        ("given", "expected"),
        [
            ("EPSG:25830", "EPSG:25830"),
            ("epsg::25830", "EPSG:25830"),
            ("25830", "EPSG:25830"),
            ("urn:ogc:def:crs:EPSG::25830", "EPSG:25830"),
            ("ETRS89 / UTM zone 30N", "EPSG:25830"),
            ("EPSG:25830+5782", "EPSG:25830+5782"),
        ],
    )
    def test_override_is_normalised(self, write_file, given, expected) -> None:
        assert read_cloud(write_file("a.xyz", "1 2 3\n"), crs=given).crs == expected

    @pytest.mark.parametrize("given", ["not a crs", "EPSG:99999999"])
    def test_unknown_override_is_rejected_before_reading(self, tmp_path, given) -> None:
        with pytest.raises(CloudFormatError, match="Unknown coordinate reference system"):
            read_cloud(tmp_path / "does-not-exist.xyz", crs=given)


class TestUpAxis:
    def test_rotation_is_proper_and_maps_y_up_to_z_up(self) -> None:
        assert np.linalg.det(Y_UP_TO_Z_UP) == pytest.approx(1.0)
        np.testing.assert_array_equal(Y_UP_TO_Z_UP @ Y_UP_TO_Z_UP.T, np.eye(3))
        np.testing.assert_array_equal(Y_UP_TO_Z_UP @ [0, 1, 0], [0, 0, 1])  # up stays up
        np.testing.assert_array_equal(Y_UP_TO_Z_UP @ [3.0, 5.0, 7.0], [3.0, -7.0, 5.0])
        assert not Y_UP_TO_Z_UP.flags.writeable

    def test_handedness_is_preserved(self, write_file) -> None:
        # Unit vectors along x, y (up) and z of a y-up frame, as an OBJ file.
        path = write_file("axes.obj", "v 1 0 0\nv 0 1 0\nv 0 0 1\n")
        ex, ey, ez = read_cloud(path).world
        np.testing.assert_array_equal([ex, ey, ez], [[1, 0, 0], [0, 0, 1], [0, -1, 0]])
        np.testing.assert_array_equal(np.cross(ex, ey), ez)  # still right-handed

    def test_auto_converts_obj_files(self, phone_scan) -> None:
        cloud = read_cloud(phone_scan.path)
        np.testing.assert_allclose(cloud.world, phone_scan.z_up, atol=1e-9)
        assert set(np.round(cloud.world[:, 2], 6)) == {0.0, -1.2}  # ground and trench floor
        np.testing.assert_allclose(
            read_cloud(phone_scan.path, up_axis="y").world, phone_scan.z_up, atol=1e-9
        )

    def test_explicit_z_keeps_obj_coordinates(self, phone_scan) -> None:
        cloud = read_cloud(phone_scan.path, up_axis="z")
        np.testing.assert_allclose(cloud.world, phone_scan.y_up, atol=1e-9)

    @pytest.mark.parametrize("suffix", [".xyz", ".ply", ".las"])
    def test_auto_keeps_other_formats_and_y_converts_them(self, tmp_path, suffix) -> None:
        world = np.array([[1.0, 2.0, 3.0], [-4.0, 5.5, 0.25]])
        write_cloud(PointCloud.from_world(world), tmp_path / f"scan{suffix}")
        np.testing.assert_allclose(read_cloud(tmp_path / f"scan{suffix}").world, world)
        converted = read_cloud(tmp_path / f"scan{suffix}", up_axis="y").world
        np.testing.assert_allclose(converted, world @ Y_UP_TO_Z_UP.T)
        np.testing.assert_allclose(converted, [[1.0, -3.0, 2.0], [-4.0, -0.25, 5.5]])

    def test_conversion_happens_before_the_offset(self, write_file) -> None:
        cloud = read_cloud(write_file("utm.obj", "v 440000.5 10 -4474000.25\n"))
        np.testing.assert_array_equal(cloud.world, [[440000.5, 4474000.25, 10.0]])
        np.testing.assert_array_equal(cloud.offset, [440000.0, 4474000.0, 0.0])

    @pytest.mark.parametrize("bad", ["up", "Up", "+-z", "++y", "yz", ""])
    def test_unknown_up_axis(self, phone_scan, bad) -> None:
        # The message names the value as given, not as normalised.
        with pytest.raises(CloudFormatError, match=re.escape(f"Unknown up axis '{bad}'; use one")):
            read_cloud(phone_scan.path, up_axis=bad)

    @pytest.mark.parametrize("bad", ["auto", "km", "metre", "inch", ""])
    def test_unknown_units(self, phone_scan, bad) -> None:
        # read_cloud converts exactly as told; detection ("auto") is load_scan's job.
        with pytest.raises(CloudFormatError, match=rf"Unknown units '{bad}'"):
            read_cloud(phone_scan.path, units=bad)

    @pytest.mark.parametrize(
        ("given", "same_as"), [("+y", "y"), ("Y", "y"), (" -Z ", "-z"), ("+X", "x")]
    )
    def test_up_axis_spellings(self, phone_scan, given, same_as) -> None:
        # Scan.describe prints "+y": what the tool prints must be accepted back.
        expected = read_cloud(phone_scan.path, up_axis=same_as).world
        np.testing.assert_array_equal(read_cloud(phone_scan.path, up_axis=given).world, expected)
        assert tio.canonical_up_axis(given) == same_as

    @pytest.mark.parametrize(("given", "same_as"), [("MM", "mm"), (" cm", "cm"), ("M", "m")])
    def test_units_spellings(self, phone_scan, given, same_as) -> None:
        expected = read_cloud(phone_scan.path, units=same_as).world
        np.testing.assert_array_equal(read_cloud(phone_scan.path, units=given).world, expected)
        assert tio.canonical_units(given) == same_as

    @pytest.mark.parametrize(
        ("axis", "expected"),
        [
            ("z", [3.0, 5.0, 7.0]),
            ("-z", [3.0, -5.0, -7.0]),
            ("y", [3.0, -7.0, 5.0]),
            ("-y", [3.0, 7.0, -5.0]),
            ("x", [-7.0, 5.0, 3.0]),
            ("-x", [7.0, 5.0, -3.0]),
        ],
    )
    def test_every_signed_axis_becomes_up(self, write_file, axis, expected) -> None:
        # One point plus unit vectors: the named axis must end up as +z, and the
        # rotation must be proper (right-handed frames stay right-handed).
        path = write_file("p.xyz", "3 5 7\n1 0 0\n0 1 0\n0 0 1\n")
        world = read_cloud(path, up_axis=axis).world
        np.testing.assert_array_equal(world[0], expected)
        ex, ey, ez = world[1:]
        np.testing.assert_array_equal(np.cross(ex, ey), ez)
        sign = -1.0 if axis.startswith("-") else 1.0
        named = {"x": ex, "y": ey, "z": ez}[axis.lstrip("-")]
        np.testing.assert_array_equal(sign * named, [0.0, 0.0, 1.0])

    @pytest.mark.parametrize(("units", "scale"), [("m", 1.0), ("cm", 0.01), ("mm", 0.001)])
    def test_units_scale_to_metres(self, write_file, units, scale) -> None:
        path = write_file("p.xyz", "1500 -250 12.5\n")
        world = read_cloud(path, units=units).world
        np.testing.assert_allclose(world, [[1500 * scale, -250 * scale, 12.5 * scale]])


class TestLabels:
    @pytest.mark.parametrize("suffix", WRITE_SUFFIXES)
    def test_round_trip(self, tmp_path, make_cloud, make_labels, suffix) -> None:
        cloud = make_cloud()
        labels = make_labels(len(cloud))
        write_cloud(cloud, tmp_path / f"scan{suffix}", labels=labels)
        np.testing.assert_array_equal(read_labels(tmp_path / f"scan{suffix}"), labels)
        assert read_labels(tmp_path / f"scan{suffix}").dtype == np.uint8

    @pytest.mark.parametrize("suffix", WRITE_SUFFIXES)
    def test_absent_labels_read_as_none(self, tmp_path, make_cloud, suffix) -> None:
        write_cloud(make_cloud(), tmp_path / f"scan{suffix}")
        assert read_labels(tmp_path / f"scan{suffix}") is None

    def test_obj_has_no_labels(self, phone_scan) -> None:
        assert read_labels(phone_scan.path) is None

    def test_labels_accept_lists_integral_floats_and_booleans(self, tmp_path) -> None:
        cloud = PointCloud.from_world(np.zeros((3, 3)))
        write_cloud(cloud, tmp_path / "a.ply", labels=[0, 4, 5])  # type: ignore[arg-type]
        np.testing.assert_array_equal(read_labels(tmp_path / "a.ply"), [0, 4, 5])
        write_cloud(cloud, tmp_path / "b.xyz", labels=np.array([1.0, 2.0, 255.0]))
        np.testing.assert_array_equal(read_labels(tmp_path / "b.xyz"), [1, 2, 255])
        write_cloud(cloud, tmp_path / "c.las", labels=np.array([True, False, True]))
        np.testing.assert_array_equal(read_labels(tmp_path / "c.las"), [1, 0, 1])

    @pytest.mark.parametrize(
        ("labels", "message"),
        [
            (
                np.zeros(4, np.uint8),
                r"Got 4 labels for 3 points\. Pass exactly one label per point",
            ),
            (np.zeros(2, np.uint8), r"Got 2 labels for 3 points"),
            (np.zeros((3, 1), np.uint8), r"one-dimensional array; got an array of shape \(3, 1\)"),
            (np.array([0.0, 1.5, 2.0]), r"whole numbers within 0–255"),
            (np.array([0, -1, 2]), r"found values from -1 to 2"),
            (np.array([0, 256, 2]), r"found values from 0 to 256"),
            (np.array([0.0, np.nan, 1.0]), r"whole numbers"),
            (np.array(["a", "b", "c"]), r"whole numbers"),
        ],
    )
    def test_invalid_labels(self, tmp_path, labels, message) -> None:
        cloud = PointCloud.from_world(np.zeros((3, 3)))
        with pytest.raises(CloudFormatError, match=message):
            write_cloud(cloud, tmp_path / "scan.ply", labels=labels)
        assert not (tmp_path / "scan.ply").exists()

    def test_invalid_stored_labels_only_fail_read_labels(self, write_file) -> None:
        path = write_file("a.csv", "x,y,z,label\n1,2,3,1.5\n4,5,6,2\n")
        assert len(read_cloud(path)) == 2
        with pytest.raises(CloudFormatError, match="whole numbers"):
            read_labels(path)


@pytest.mark.parametrize("suffix", WRITE_SUFFIXES)
def test_empty_cloud_writes_a_valid_file_that_reads_as_empty(tmp_path, suffix) -> None:
    empty = PointCloud.from_world(np.zeros((0, 3)), crs="EPSG:25830")
    write_cloud(empty, tmp_path / f"empty{suffix}", labels=np.zeros(0, np.uint8))
    with pytest.raises(CloudFormatError, match="no points"):
        read_cloud(tmp_path / f"empty{suffix}")


@pytest.mark.parametrize("suffix", [".xyz", ".ply"])
def test_multiline_crs_is_written_on_one_line(tmp_path, suffix) -> None:
    wkt = 'LOCAL_CS["Site grid",\n    LOCAL_DATUM["site", 0],\n    UNIT["metre", 1]]'
    cloud = PointCloud.from_world(np.ones((2, 3)), crs=wkt)
    write_cloud(cloud, tmp_path / f"site{suffix}")
    assert read_cloud(tmp_path / f"site{suffix}").crs == " ".join(wkt.split())
