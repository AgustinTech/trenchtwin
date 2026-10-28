"""End-to-end tests for the ``trenchtwin`` CLI demo exports."""

from __future__ import annotations

import csv
import json

import pytest

from trenchtwin.cli import main


def _has_laspy() -> bool:
    import importlib.util

    return importlib.util.find_spec("laspy") is not None


@pytest.fixture(scope="module")
def demo_out(tmp_path_factory: pytest.TempPathFactory) -> object:
    out = tmp_path_factory.mktemp("demo")
    main(["demo", "--out", str(out)])
    return out


def test_demo_writes_all_outputs(demo_out: object) -> None:
    expected = [
        "report.html",
        "analysis.json",
        "trench.geojson",
        "drawing.dxf",
        "sections.csv",
        "profile.csv",
        "utilities.csv",
        "classified.ply",
    ]
    if _has_laspy():
        expected.append("classified.las")
    for name in expected:
        assert (demo_out / name).exists(), f"missing export: {name}"  # type: ignore[attr-defined]


def test_analysis_json_world_and_local(demo_out: object) -> None:
    data = json.loads((demo_out / "analysis.json").read_text())  # type: ignore[attr-defined]
    assert data["cloud"]["n_points"] > 0
    assert len(data["geometry"]["centerline"]) == len(data["geometry"]["centerline_local"])
    assert len(data["geometry"]["outline"]) == len(data["geometry"]["outline_local"])
    assert data["frame"]["origin"] == pytest.approx(data["frame"]["origin_local"], abs=1e-6)


def test_geojson_feature_collection(demo_out: object) -> None:
    gj = json.loads((demo_out / "trench.geojson").read_text())  # type: ignore[attr-defined]
    assert gj["type"] == "FeatureCollection"
    assert gj["features"], "no features in GeoJSON"
    types = {f["geometry"]["type"] for f in gj["features"]}
    assert types <= {"Polygon", "LineString", "Point"}


def test_dxf_parses(demo_out: object) -> None:
    ezdxf = pytest.importorskip("ezdxf")
    doc = ezdxf.readfile(str(demo_out / "drawing.dxf"))  # type: ignore[attr-defined]
    assert doc.dxfversion == "AC1015"  # R2000
    types = {e.dxftype() for e in doc.modelspace()}
    assert "LINE" in types


def test_csv_consistency(demo_out: object) -> None:
    for name in ("sections.csv", "profile.csv", "utilities.csv"):
        rows = list(csv.reader((demo_out / name).open()))  # type: ignore[attr-defined]
        assert len(rows) >= 2, f"{name} has no data rows"
        assert all(len(r) == len(rows[0]) for r in rows), f"{name} ragged rows"
