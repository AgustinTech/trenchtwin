"""LAS and LAZ files through laspy: round trips, layout, legacy files, errors, optional deps."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import laspy
import numpy as np
import pyproj
import pytest
from laspy.vlrs.known import GeoKeyDirectoryVlr, GeoKeyEntryStruct

import trenchtwin
from trenchtwin.io import (
    ASPRS_TO_LABEL,
    LABEL_TO_ASPRS,
    CloudFormatError,
    read_cloud,
    read_labels,
    write_cloud,
)
from trenchtwin.model import Label, PointCloud

HALF_MM = 0.0005 + 1e-9


def legacy_las(
    path: Path,
    world: np.ndarray,
    *,
    point_format: int = 3,
    crs: str | None = None,
    rgb: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
    classification: np.ndarray | None = None,
    geokeys: list[tuple[int, int]] | None = None,
) -> Path:
    """A LAS 1.2 file written by laspy itself, the way older software writes them."""
    header = laspy.LasHeader(point_format=point_format, version="1.2")
    header.scales = np.array([0.01, 0.01, 0.01])
    header.offsets = np.floor(world.min(axis=0))
    if crs is not None:
        header.add_crs(pyproj.CRS.from_user_input(crs))  # GeoTIFF keys for LAS 1.2
    if geokeys is not None:
        record = GeoKeyDirectoryVlr()
        record.geo_keys = [GeoKeyEntryStruct(key, 0, 1, value) for key, value in geokeys]
        record.geo_keys_header.number_of_keys = len(geokeys)
        header.vlrs.append(record)
    las = laspy.LasData(
        header=header, points=laspy.ScaleAwarePointRecord.zeros(len(world), header=header)
    )
    las.x, las.y, las.z = world[:, 0], world[:, 1], world[:, 2]
    if rgb is not None:
        las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    if intensity is not None:
        las.intensity = intensity
    if classification is not None:
        las.classification = classification
    las.write(path)
    return path


WORLD = np.array(
    [[440000.12, 4474000.5, 650.25], [440010.0, 4474002.0, 649.0], [440005.5, 4474001.25, 651.0]]
)


class TestRoundTrip:
    @pytest.mark.parametrize("suffix", [".las", ".laz"])
    @pytest.mark.parametrize(
        ("intensity", "rgb", "labels"), list(itertools.product([False, True], repeat=3))
    )
    def test_round_trip(
        self, tmp_path, make_cloud, make_labels, suffix, intensity, rgb, labels
    ) -> None:
        cloud = make_cloud(intensity=intensity, rgb=rgb)
        point_labels = make_labels(len(cloud)) if labels else None
        write_cloud(cloud, tmp_path / f"scan{suffix}", labels=point_labels)
        back = read_cloud(tmp_path / f"scan{suffix}")
        np.testing.assert_allclose(back.world, cloud.world, rtol=0, atol=HALF_MM)
        assert back.crs == "EPSG:25830"
        if intensity:
            np.testing.assert_array_equal(back.intensity, cloud.intensity)
        else:
            assert back.intensity is None
        if rgb:
            np.testing.assert_array_equal(back.rgb, cloud.rgb)
        else:
            assert back.rgb is None
        stored = read_labels(tmp_path / f"scan{suffix}")
        if labels:
            np.testing.assert_array_equal(stored, point_labels)
        else:
            assert stored is None

    def test_local_coordinates_without_crs(self, tmp_path) -> None:
        world = np.array([[-12.3456, 0.0004, -3.0], [7.0, -0.0006, 2.5]])
        write_cloud(PointCloud.from_world(world), tmp_path / "local.laz")
        back = read_cloud(tmp_path / "local.laz")
        np.testing.assert_allclose(back.world, world, rtol=0, atol=HALF_MM)
        assert back.crs is None

    def test_compound_crs(self, tmp_path) -> None:
        write_cloud(PointCloud.from_world(WORLD, crs="EPSG:25830+5782"), tmp_path / "a.las")
        assert read_cloud(tmp_path / "a.las").crs == "EPSG:25830+5782"

    def test_crs_without_wkt1_form(self, tmp_path) -> None:
        write_cloud(PointCloud.from_world(np.ones((2, 3)), crs="EPSG:4979"), tmp_path / "a.laz")
        assert read_cloud(tmp_path / "a.laz").crs == "EPSG:4979"

    def test_crs_given_as_wkt(self, tmp_path) -> None:
        wkt = pyproj.CRS.from_epsg(25830).to_wkt()
        write_cloud(PointCloud.from_world(WORLD, crs=wkt), tmp_path / "a.las")
        assert read_cloud(tmp_path / "a.las").crs == "EPSG:25830"


class TestLayout:
    @pytest.mark.parametrize(("rgb", "point_format"), [(True, 7), (False, 6)])
    def test_header_and_points(self, tmp_path, make_cloud, make_labels, rgb, point_format) -> None:
        cloud = make_cloud(n=50, rgb=rgb)
        write_cloud(cloud, tmp_path / "scan.las", labels=make_labels(50))
        las = laspy.read(tmp_path / "scan.las")
        assert str(las.header.version) == "1.4"
        assert las.header.point_format.id == point_format
        np.testing.assert_array_equal(las.header.scales, [0.001] * 3)
        np.testing.assert_array_equal(las.header.offsets, np.floor(cloud.world.min(axis=0)))
        assert las.header.generating_software == f"TrenchTwin {trenchtwin.__version__}"
        assert las.header.global_encoding.wkt
        assert las.header.parse_crs().to_epsg() == 25830
        assert np.all(las.return_number == 1)
        assert np.all(las.number_of_returns == 1)
        np.testing.assert_array_equal(
            las.X, np.rint((cloud.world[:, 0] - las.header.offsets[0]) * 1000)
        )
        if rgb:
            np.testing.assert_array_equal(las.red, cloud.rgb[:, 0].astype(np.uint16) * 257)

    def test_laz_is_compressed(self, tmp_path, make_cloud) -> None:
        write_cloud(make_cloud(), tmp_path / "scan.laz")
        write_cloud(make_cloud(), tmp_path / "scan.las")
        with laspy.open(tmp_path / "scan.laz") as reader:
            assert reader.header.are_points_compressed
        assert (tmp_path / "scan.laz").stat().st_size < (tmp_path / "scan.las").stat().st_size

    def test_labels_are_written_as_asprs_classes(self, tmp_path) -> None:
        labels = np.array(
            [Label.UNCLASSIFIED, Label.GROUND, Label.WALL, Label.FLOOR, Label.UTILITY, Label.NOISE],
            np.uint8,
        )
        world = np.column_stack([np.arange(6.0), np.zeros(6), np.zeros(6)])
        write_cloud(PointCloud.from_world(world), tmp_path / "a.las", labels=labels)
        np.testing.assert_array_equal(
            laspy.read(tmp_path / "a.las").classification, [1, 2, 64, 65, 66, 7]
        )

    def test_label_mapping_tables(self) -> None:
        assert dict(LABEL_TO_ASPRS) == {
            Label.UNCLASSIFIED: 1,
            Label.GROUND: 2,
            Label.WALL: 64,
            Label.FLOOR: 65,
            Label.UTILITY: 66,
            Label.NOISE: 7,
        }
        assert set(LABEL_TO_ASPRS) == set(Label)
        for label, code in LABEL_TO_ASPRS.items():
            assert ASPRS_TO_LABEL[code] is label
        assert ASPRS_TO_LABEL[0] is Label.UNCLASSIFIED
        assert ASPRS_TO_LABEL[18] is Label.NOISE
        with pytest.raises(TypeError):
            LABEL_TO_ASPRS[Label.GROUND] = 3  # type: ignore[index]


class TestLegacyFiles:
    def test_las_1_2_with_geotiff_crs_and_8_bit_colours(self, tmp_path) -> None:
        rgb = np.array([[255, 0, 10], [1, 2, 3], [100, 100, 100]], np.uint16)
        path = legacy_las(
            tmp_path / "old.las",
            WORLD,
            crs="EPSG:25830",
            rgb=rgb,
            intensity=np.array([0, 5, 9]),
            classification=np.array([2, 6, 18]),
        )
        cloud = read_cloud(path)
        assert cloud.crs == "EPSG:25830"
        np.testing.assert_allclose(cloud.world, WORLD, rtol=0, atol=0.005)
        np.testing.assert_array_equal(cloud.rgb, rgb)
        np.testing.assert_array_equal(cloud.intensity, [0, 5, 9])
        np.testing.assert_array_equal(
            read_labels(path), [Label.GROUND, Label.UNCLASSIFIED, Label.NOISE]
        )

    def test_16_bit_colours_are_scaled(self, tmp_path) -> None:
        rgb = np.array([[65535, 0, 256], [32768, 65280, 0], [1000, 2000, 3000]], np.uint16)
        cloud = read_cloud(legacy_las(tmp_path / "a.las", WORLD, rgb=rgb))
        np.testing.assert_array_equal(cloud.rgb, rgb >> 8)

    def test_placeholder_fields_are_dropped(self, tmp_path) -> None:
        path = legacy_las(tmp_path / "a.las", WORLD, rgb=np.zeros((3, 3), np.uint16))
        cloud = read_cloud(path)
        assert cloud.rgb is None
        assert cloud.intensity is None
        assert cloud.crs is None
        assert read_labels(path) is None

    def test_formats_without_colour(self, tmp_path) -> None:
        cloud = read_cloud(
            legacy_las(tmp_path / "a.las", WORLD, point_format=1, intensity=np.array([1, 2, 3]))
        )
        assert cloud.rgb is None
        np.testing.assert_array_equal(cloud.intensity, [1, 2, 3])

    def test_unmapped_classes_read_as_unclassified(self, tmp_path) -> None:
        path = legacy_las(tmp_path / "a.las", WORLD, classification=np.array([0, 5, 9]))
        np.testing.assert_array_equal(read_labels(path), [Label.UNCLASSIFIED] * 3)

    @pytest.mark.parametrize(
        ("geokeys", "crs"),
        [
            ([(1024, 1), (3072, 25830), (4096, 5782)], "EPSG:25830+5782"),
            ([(1024, 2), (2048, 4258)], "EPSG:4258"),
            ([(1024, 1), (3072, 32767), (2048, 4258)], "EPSG:4258"),
            ([(1024, 1), (3072, 25830), (4096, 32767)], "EPSG:25830"),
            ([(1024, 1), (3072, 32767)], None),
        ],
    )
    def test_geotiff_keys(self, tmp_path, geokeys, crs) -> None:
        path = legacy_las(tmp_path / "a.las", WORLD, geokeys=geokeys)
        assert read_cloud(path).crs == crs


class TestWriterConversions:
    @pytest.mark.parametrize(
        ("intensity", "stored"),
        [
            ([0.25, 0.5, 1.0, 0.0], [16384, 32768, 65535, 0]),  # normalised: scaled by 65535
            ([0.0, 1.0, 1.0, 0.0], [0, 1, 1, 0]),  # whole numbers: kept
            ([-5.0, 70000.0, np.nan, 12.4], [0, 65535, 0, 12]),  # clipped, NaN -> 0
            ([np.inf, -np.inf, 3.5, 65535.0], [65535, 0, 4, 65535]),
        ],
    )
    def test_intensity_to_16_bit(self, tmp_path, intensity, stored) -> None:
        cloud = PointCloud.from_world(np.zeros((4, 3)), intensity=np.array(intensity))
        write_cloud(cloud, tmp_path / "a.las")
        np.testing.assert_array_equal(laspy.read(tmp_path / "a.las").intensity, stored)

    def test_labels_without_asprs_class(self, tmp_path) -> None:
        cloud = PointCloud.from_world(np.zeros((4, 3)))
        with pytest.raises(
            CloudFormatError,
            match=r"Label value\(s\) 6, 200 have no ASPRS class.*0 \(unclassified\)",
        ):
            write_cloud(cloud, tmp_path / "a.las", labels=np.array([1, 6, 200, 6], np.uint8))

    def test_unknown_crs(self, tmp_path) -> None:
        cloud = PointCloud.from_world(np.zeros((1, 3)), crs="Local site grid")
        with pytest.raises(
            CloudFormatError, match=r"Unknown coordinate reference system 'Local site grid'"
        ):
            write_cloud(cloud, tmp_path / "a.las")

    def test_extent_beyond_millimetre_grid(self, tmp_path) -> None:
        cloud = PointCloud.from_world(np.array([[0.0, 0.0, 0.0], [3.0e6, 0.0, 0.0]]))
        with pytest.raises(
            CloudFormatError, match="too large for a LAS file at millimetre resolution"
        ):
            write_cloud(cloud, tmp_path / "a.las")


class TestDamagedFiles:
    def test_not_a_las_file(self, write_file) -> None:
        with pytest.raises(
            CloudFormatError, match=r"damaged or not a LAS/LAZ file \(Invalid file signature"
        ):
            read_cloud(write_file("a.las", b"hello world, this is not a point cloud at all" * 10))

    def test_header_only(self, tmp_path, make_cloud) -> None:
        write_cloud(make_cloud(n=100), tmp_path / "a.las")
        with laspy.open(tmp_path / "a.las") as reader:
            offset = reader.header.offset_to_point_data
        cut = tmp_path / "cut.las"
        cut.write_bytes((tmp_path / "a.las").read_bytes()[:offset])
        with pytest.raises(
            CloudFormatError, match="truncated: its header announces 100 points but it holds 0"
        ):
            read_cloud(cut)

    @pytest.mark.parametrize("suffix", [".las", ".laz"])
    def test_truncated_points(self, tmp_path, make_cloud, suffix) -> None:
        write_cloud(make_cloud(n=5000), tmp_path / f"a{suffix}")
        data = (tmp_path / f"a{suffix}").read_bytes()
        cut = tmp_path / f"cut{suffix}"
        cut.write_bytes(data[: len(data) * 2 // 3 + 1])
        with pytest.raises(CloudFormatError, match=r"damaged|truncated"):
            read_cloud(cut)

    def test_no_points(self, tmp_path) -> None:
        write_cloud(PointCloud.from_world(np.zeros((0, 3))), tmp_path / "a.laz")
        with pytest.raises(CloudFormatError, match="no points"):
            read_cloud(tmp_path / "a.laz")


class TestOptionalDependencies:
    def test_without_laspy(self, tmp_path, make_cloud, monkeypatch) -> None:
        write_cloud(make_cloud(), tmp_path / "a.las")
        monkeypatch.setitem(sys.modules, "laspy", None)
        for action in (
            lambda: read_cloud(tmp_path / "a.las"),
            lambda: write_cloud(make_cloud(), tmp_path / "b.laz"),
        ):
            with pytest.raises(
                CloudFormatError, match=r"optional laspy package.*pip install 'trenchtwin\[las\]'"
            ):
                action()

    def test_without_laz_backend(self, tmp_path, make_cloud, monkeypatch) -> None:
        write_cloud(make_cloud(), tmp_path / "a.laz")
        monkeypatch.setattr(laspy.LazBackend, "detect_available", lambda: ())
        with pytest.raises(CloudFormatError, match=r"LAZ files need the lazrs package"):
            read_cloud(tmp_path / "a.laz")
        with pytest.raises(CloudFormatError, match=r"LAZ files need the lazrs package"):
            write_cloud(make_cloud(), tmp_path / "b.laz")
        write_cloud(make_cloud(), tmp_path / "c.las")  # uncompressed LAS still works
        assert len(read_cloud(tmp_path / "c.las")) == len(make_cloud())

    def test_without_pyproj(self, tmp_path, make_cloud, monkeypatch) -> None:
        write_cloud(make_cloud(), tmp_path / "wkt.las")
        legacy_las(tmp_path / "geotiff.las", WORLD, crs="EPSG:25830")
        legacy_las(tmp_path / "compound.las", WORLD, geokeys=[(3072, 25830), (4096, 5782)])
        monkeypatch.setitem(sys.modules, "pyproj", None)
        assert read_cloud(tmp_path / "wkt.las").crs == "EPSG:25830"  # top-level WKT authority
        assert read_cloud(tmp_path / "geotiff.las").crs == "EPSG:25830"
        assert read_cloud(tmp_path / "compound.las").crs == "EPSG:25830+5782"
        with pytest.raises(
            CloudFormatError, match=r"requires pyproj.*pip install 'trenchtwin\[geo\]'"
        ):
            write_cloud(make_cloud(), tmp_path / "out.las")
        write_cloud(make_cloud(crs=None), tmp_path / "out.las")
        assert read_cloud(tmp_path / "out.las").crs is None
