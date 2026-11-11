"""Tests for the export package: JSON round-trip, GeoJSON, DXF fallback, CSVs."""

from __future__ import annotations

import builtins
import csv
import io
import json

import numpy as np
import pytest

from trenchtwin.core import analyze
from trenchtwin.export import (
    analysis_from_dict,
    analysis_to_dict,
    profile_csv,
    sections_csv,
    to_dxf,
    to_geojson,
    utilities_csv,
)
from trenchtwin.model import PointCloud, QACheck, Status
from trenchtwin.synthetic import LABEL_FLOOR, generate_trench_labeled

# ---------------------------------------------------------------------------
# JSON round-trip
# ---------------------------------------------------------------------------


def test_analysis_to_dict_is_json_serializable(sample_analysis) -> None:
    data = analysis_to_dict(sample_analysis, include_labels=True)
    # Must not raise
    json.dumps(data)


def test_roundtrip_full(sample_analysis) -> None:
    data = analysis_to_dict(sample_analysis, include_labels=True)
    restored = analysis_from_dict(data)

    assert restored.version == sample_analysis.version
    assert restored.cloud.n_points == sample_analysis.cloud.n_points
    assert restored.cloud.crs == sample_analysis.cloud.crs
    np.testing.assert_allclose(restored.cloud.offset, sample_analysis.cloud.offset)
    np.testing.assert_allclose(restored.cloud.bounds_min, sample_analysis.cloud.bounds_min)
    np.testing.assert_allclose(restored.cloud.bounds_max, sample_analysis.cloud.bounds_max)

    g, g0 = restored.geometry, sample_analysis.geometry
    assert g.length == pytest.approx(g0.length)
    assert g.volume == pytest.approx(g0.volume)
    assert g.depth_mean == pytest.approx(g0.depth_mean)
    np.testing.assert_allclose(restored.frame.u, sample_analysis.frame.u)
    # Local coordinates preserved (not world)
    np.testing.assert_allclose(g.centerline, g0.centerline, atol=1e-9)
    np.testing.assert_allclose(g.outline, g0.outline, atol=1e-9)
    np.testing.assert_allclose(restored.geometry.profile.stations, g0.profile.stations)

    assert len(restored.geometry.sections) == len(g0.sections)
    for s, s0 in zip(restored.geometry.sections, g0.sections, strict=True):
        assert s.station == pytest.approx(s0.station)
        np.testing.assert_allclose(s.points, s0.points, atol=1e-9)

    assert [u.id for u in restored.utilities] == ["U1", "U2"]
    for u, u0 in zip(restored.utilities, sample_analysis.utilities, strict=True):
        # axis_point stays in local coords after the round-trip
        np.testing.assert_allclose(u.axis_point, u0.axis_point, atol=1e-9)
        assert u.radius == pytest.approx(u0.radius)
        assert u.cover == pytest.approx(u0.cover)

    assert len(restored.qa) == len(sample_analysis.qa)
    for q, q0 in zip(restored.qa, sample_analysis.qa, strict=True):
        assert q.id == q0.id
        assert q.status is q0.status
        assert q.value == pytest.approx(q0.value)

    np.testing.assert_array_equal(restored.labels, sample_analysis.labels)


def test_roundtrip_without_labels_uses_zero_fill(sample_analysis) -> None:
    data = analysis_to_dict(sample_analysis, include_labels=False)
    assert "labels" not in data
    restored = analysis_from_dict(data)
    assert restored.labels.shape[0] == sample_analysis.cloud.n_points
    assert (restored.labels == 0).all()


def test_profile_preserves_observed_floor_separately_from_interpolation() -> None:
    # A stretch of floor missing from the scan: those stations are interpolated, not observed.
    cloud, labels, truth = generate_trench_labeled(length=6.0, pipes=[], seed=3)
    station = (cloud.xyz - truth["centre"]) @ truth["axis"]
    keep = (labels != LABEL_FLOOR) | (np.abs(station - 1.0) > 0.6)
    analysis = analyze(PointCloud(cloud.xyz[keep]))
    data = analysis_to_dict(analysis)
    profile = data["geometry"]["profile"]
    observed = profile["floor_observed"]

    assert len(observed) == len(profile["stations"])
    assert all(isinstance(value, bool) for value in observed)
    assert 0 < sum(observed) < len(observed)
    assert np.isfinite(profile["floor_z"]).all()
    assert analysis.geometry.floor_coverage == round(sum(observed) / len(observed), 4)
    np.testing.assert_array_equal(
        analysis_from_dict(data).geometry.profile.floor_observed, observed
    )

    del profile["floor_observed"]
    assert analysis_from_dict(data).geometry.profile.floor_observed is None


def test_to_dict_world_coords_add_offset(sample_analysis) -> None:
    data = analysis_to_dict(sample_analysis)
    offset = np.asarray(sample_analysis.cloud.offset)
    np.testing.assert_allclose(
        np.asarray(data["geometry"]["outline"][0]),
        np.asarray(data["geometry"]["outline_local"][0]) + offset,
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# GeoJSON
# ---------------------------------------------------------------------------


def test_geojson_with_known_crs(sample_analysis) -> None:
    gj = to_geojson(sample_analysis)
    assert gj["type"] == "FeatureCollection"
    assert gj["properties"]["crs"] == "EPSG:25830"
    assert gj["properties"]["wgs84"] is True
    assert len(gj["features"]) == 2 + 2 * len(sample_analysis.utilities)

    outline = next(f for f in gj["features"] if f["properties"]["type"] == "trench_outline")
    coords = outline["geometry"]["coordinates"][0]
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    # EPSG:25830 (UTM 30N) around x=440000, y=4470000 is near Madrid: ~(-3.7, 40.4)
    assert -4.5 < np.mean(lons) < -3.0
    assert 40.0 < np.mean(lats) < 41.0

    util = next(f for f in gj["features"] if f["properties"]["type"] == "utility")
    lon, lat = util["geometry"]["coordinates"][:2]
    assert -180 <= lon <= 180
    assert -90 <= lat <= 90


def test_geojson_without_crs_falls_back_to_raw_coords(sample_analysis) -> None:
    sample_analysis.cloud.crs = None
    gj = to_geojson(sample_analysis)
    assert gj["properties"]["crs"] is None
    assert gj["properties"]["wgs84"] is False  # not RFC 7946: the file says so
    outline = next(f for f in gj["features"] if f["properties"]["type"] == "trench_outline")
    coords = outline["geometry"]["coordinates"][0]
    # No transform applied: values are raw world coordinates
    assert coords[0][0] == pytest.approx(sample_analysis.cloud.offset[0], abs=1e-3)


# ---------------------------------------------------------------------------
# DXF
# ---------------------------------------------------------------------------


def _hide_ezdxf(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name: str, *args: object, **kwargs: object):
        if name == "ezdxf" or name.startswith("ezdxf."):
            raise ImportError("ezdxf hidden for test")
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_dxf_fallback_without_ezdxf(sample_analysis, monkeypatch: pytest.MonkeyPatch) -> None:
    _hide_ezdxf(monkeypatch)
    text = to_dxf(sample_analysis)
    # Minimal structural sanity: valid R12-style framing
    assert text.startswith("  0\nSECTION")
    assert "HEADER" in text
    assert "ENTITIES" in text
    assert text.rstrip().endswith("EOF")
    # Entities present
    assert "POLYLINE" in text
    assert "CIRCLE" in text
    assert "LINE" in text
    # Layers declared
    for layer in ("OUTLINE", "CENTERLINE", "UTILITIES"):
        assert layer in text
    # Circle radius of U1 (0.15 m) appears
    assert "0.1500" in text
    # World coordinates: first outline vertex = offset + (0, -0.6, 0)
    assert f"{sample_analysis.cloud.offset[0]:.4f}" in text


@pytest.mark.parametrize("fallback", [False, True])
def test_partial_fits_carry_qa_into_gis_and_cad(sample_analysis, monkeypatch, fallback) -> None:
    sample_analysis.qa.extend(
        [
            QACheck("geometry.footprint", "Footprint", Status.FAIL, None, "", "", "Approximate."),
            QACheck("utilities.partial", "Pipe search", Status.WARN, 2, "", "", "Partial."),
        ]
    )
    geojson = to_geojson(sample_analysis)
    assert geojson["properties"]["pipe_fitting"] == "partial"
    assert geojson["properties"]["qa_status"] == "fail"
    pipe = next(
        f["properties"] for f in geojson["features"] if f["properties"]["type"] == "utility"
    )
    assert pipe["id"] == "U1"
    assert pipe["fit_inliers"] == sample_analysis.utilities[0].inliers
    assert pipe["fit_rmse_m"] == pytest.approx(sample_analysis.utilities[0].rmse)
    if fallback:
        _hide_ezdxf(monkeypatch)
    assert "APPROXIMATE FOOTPRINT - REVIEW BEFORE USE" in to_dxf(sample_analysis)


def test_dxf_with_ezdxf_is_r2000(sample_analysis) -> None:
    pytest.importorskip("ezdxf")
    text = to_dxf(sample_analysis)
    assert "$ACADVER" in text


# ---------------------------------------------------------------------------
# CSVs
# ---------------------------------------------------------------------------


def test_sections_csv(sample_analysis) -> None:
    rows = list(csv.reader(io.StringIO(sections_csv(sample_analysis))))
    assert rows[0] == [
        "station_m",
        "ground_z_m",
        "floor_z_m",
        "depth_m",
        "top_width_m",
        "bottom_width_m",
    ]
    assert len(rows) == 1 + len(sample_analysis.geometry.sections)
    for row in rows[1:]:
        station, ground_z, floor_z, depth = (float(v) for v in row[:4])
        assert float(depth) == pytest.approx(1.5)
        assert float(ground_z) == pytest.approx(0.0)
        assert float(floor_z) == pytest.approx(-1.5)
        assert station >= 0.0
        assert len(row) == 6


def test_profile_csv(sample_analysis) -> None:
    prof = sample_analysis.geometry.profile
    rows = list(csv.reader(io.StringIO(profile_csv(sample_analysis))))
    assert len(rows) == 1 + len(prof.stations)
    assert len(rows[0]) == 6
    for i, row in enumerate(rows[1:]):
        assert float(row[0]) == pytest.approx(float(prof.stations[i]))
        assert float(row[3]) == pytest.approx(float(prof.depth[i]))


def test_utilities_csv(sample_analysis) -> None:
    rows = list(csv.reader(io.StringIO(utilities_csv(sample_analysis))))
    assert rows[0][0] == "id"
    assert rows[0][1] == "kind"
    assert len(rows) == 1 + 2
    by_id = {r[0]: r for r in rows[1:]}
    assert set(by_id) == {"U1", "U2"}
    u1 = by_id["U1"]
    assert u1[1] == "pipe"
    assert float(u1[3]) == pytest.approx(0.95)  # cover
    assert float(u1[4]) == pytest.approx(300.0)  # diameter mm
    assert 0.0 <= float(u1[7]) <= 1.0  # confidence


def test_status_values_are_lowercase_strings(sample_analysis) -> None:
    data = analysis_to_dict(sample_analysis)
    statuses = {q["status"] for q in data["qa"]}
    assert statuses == {"pass", "warn"}  # sample scene has no FAIL check
    assert data["status"] == sample_analysis.status.value


def test_analysis_from_dict_status_enum(sample_analysis) -> None:
    restored = analysis_from_dict(analysis_to_dict(sample_analysis))
    assert restored.status is sample_analysis.status
    assert restored.qa[2].status is Status.WARN
