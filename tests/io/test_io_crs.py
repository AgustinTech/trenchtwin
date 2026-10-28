"""CRS string normalisation, with and without pyproj."""

from __future__ import annotations

import pyproj
import pytest

from trenchtwin.io import CloudFormatError, _crs
from trenchtwin.io._crs import crs_from_comment, crs_to_wkt1, normalize_crs

WKT1 = pyproj.CRS.from_epsg(25830).to_wkt("WKT1_GDAL")
WKT2 = pyproj.CRS.from_epsg(25830).to_wkt()
COMPOUND_WKT1 = pyproj.CRS("EPSG:25830+5782").to_wkt("WKT1_GDAL")


@pytest.fixture
def without_pyproj(monkeypatch) -> None:
    monkeypatch.setattr(_crs, "optional_pyproj", lambda: None)


@pytest.mark.parametrize("value", [None, "", "   ", "\n\t"])
def test_blank_is_none(value) -> None:
    assert normalize_crs(value) is None
    assert normalize_crs(value, strict=True) is None


EPSG_SPELLINGS = [
    "EPSG:25830",
    "epsg:25830",
    "EPSG::25830",
    "EPSG 25830",
    " 25830 ",
    "urn:ogc:def:crs:EPSG::25830",
    "urn:ogc:def:crs:EPSG:6.3:25830",
    "http://www.opengis.net/def/crs/EPSG/0/25830",
    "https://www.opengis.net/def/crs/EPSG/9.8.15/25830",
]


@pytest.mark.parametrize("value", EPSG_SPELLINGS)
def test_epsg_spellings(value) -> None:
    assert normalize_crs(value) == "EPSG:25830"
    assert normalize_crs(value, strict=True) == "EPSG:25830"


@pytest.mark.parametrize("value", EPSG_SPELLINGS)
def test_epsg_spellings_without_pyproj(without_pyproj, value) -> None:
    assert normalize_crs(value, strict=True) == "EPSG:25830"


@pytest.mark.parametrize("value", ["EPSG:25830+5782", "epsg:25830 + epsg:5782", "25830+5782"])
def test_compound_codes(value) -> None:
    assert normalize_crs(value) == "EPSG:25830+5782"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (WKT1, "EPSG:25830"),
        (WKT2, "EPSG:25830"),
        (pyproj.CRS.from_epsg(25830).to_wkt(pretty=True), "EPSG:25830"),
        (COMPOUND_WKT1, "EPSG:25830+5782"),
        ("ETRS89 / UTM zone 30N", "EPSG:25830"),
        ("+proj=utm +zone=30 +ellps=GRS80 +units=m +no_defs", "EPSG:25830"),
    ],
)
def test_pyproj_identifies_epsg_codes(value, expected) -> None:
    assert normalize_crs(value) == expected


def test_crs_without_epsg_code_is_kept_with_collapsed_whitespace() -> None:
    proj = "+proj=tmerc +lat_0=0 +lon_0=-3.5   +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m"
    assert normalize_crs(proj, strict=True) == " ".join(proj.split())


@pytest.mark.parametrize("value", ["not a crs", "EPSG:99999999", "LOCAL_CS[broken"])
def test_unknown_crs(value) -> None:
    assert normalize_crs(value) == " ".join(value.split())
    with pytest.raises(
        CloudFormatError, match=r"Unknown coordinate reference system .*'EPSG:25830'"
    ):
        normalize_crs(value, strict=True)


class TestWithoutPyproj:
    @pytest.mark.parametrize("value", [WKT1, WKT2])
    def test_top_level_wkt_authority(self, without_pyproj, value) -> None:
        assert normalize_crs(value) == "EPSG:25830"

    def test_wkt_without_top_level_authority_is_kept(self, without_pyproj) -> None:
        wkt = (
            'GEOGCS["unknown",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
            'AUTHORITY["EPSG","7030"]]],PRIMEM["Greenwich",0]]'
        )
        assert normalize_crs(wkt) == wkt

    def test_unknown_crs_cannot_be_checked(self, without_pyproj) -> None:
        assert normalize_crs("ETRS89 / UTM zone 30N", strict=True) == "ETRS89 / UTM zone 30N"

    def test_wkt_for_las_needs_pyproj(self, without_pyproj) -> None:
        with pytest.raises(
            CloudFormatError,
            match=r"requires pyproj\. Install it with: pip install 'trenchtwin\[geo\]'",
        ):
            crs_to_wkt1("EPSG:25830")


@pytest.mark.parametrize(
    ("comment", "crs"),
    [
        ("crs EPSG:25830", "EPSG:25830"),
        ("CRS: 25830", "EPSG:25830"),
        ("crs=epsg::25830", "EPSG:25830"),
        ("  crs   EPSG:25830+5782 ", "EPSG:25830+5782"),
        ("crs_x crs_y", None),
        ("crs", None),
        ("generated with crs EPSG:25830", None),
        ("scanned 2024-05-01", None),
    ],
)
def test_crs_comments(comment, crs) -> None:
    assert crs_from_comment(comment) == crs


def test_compound_crs_without_epsg_components_is_kept() -> None:
    custom = pyproj.crs.CompoundCRS(
        name="Site grid + Alicante height",
        components=[pyproj.CRS("+proj=tmerc +lon_0=-3.5 +ellps=GRS80 +type=crs"), "EPSG:5782"],
    ).to_wkt()
    assert normalize_crs(custom) == custom


def test_wkt1_for_las() -> None:
    wkt = crs_to_wkt1("EPSG:25830")
    assert wkt.startswith('PROJCS["ETRS89 / UTM zone 30N"')
    assert wkt.endswith('AUTHORITY["EPSG","25830"]]')
    assert crs_to_wkt1("EPSG:25830+5782").startswith("COMPD_CS[")
    with pytest.raises(CloudFormatError, match="Unknown coordinate reference system 'nope'"):
        crs_to_wkt1("nope")


def test_wkt2_when_wkt1_cannot_express_the_crs() -> None:
    assert crs_to_wkt1("EPSG:4979").startswith('GEOGCRS["WGS 84"')  # 3D geographic
