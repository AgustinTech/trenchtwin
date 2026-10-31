"""Georeferencing end to end: analysis, analysis.json, DXF, GeoJSON, HTML report, CLI and API."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pytest

from trenchtwin.config import AnalysisConfig
from trenchtwin.core import analyze
from trenchtwin.export import analysis_from_dict, analysis_to_dict, to_dxf, to_geojson
from trenchtwin.georef import (
    ControlPoints,
    Georeference,
    attach_georef,
    fit_control_points,
    georeference_cloud,
)
from trenchtwin.io import write_cloud
from trenchtwin.model import Analysis, PointCloud, Status
from trenchtwin.report import render_html
from trenchtwin.synthetic import default_scene

#: The true placement of the demo scene used throughout (ETRS89 / UTM zone 32N).
SITE = Georeference(
    rotation_deg=128.30, translation=(456_912.400, 5_428_377.850, 114.600), crs="EPSG:25832"
)
_LOCAL_MARKS = np.array(
    [
        [8.903, -22.917, -1.937],
        [17.826, -20.294, -1.672],
        [18.416, -23.250, -1.741],
        [9.589, -25.845, -2.001],
        [13.0, -19.5, -1.70],
    ]
)


def _control_points(blunder_m: float = 0.0) -> ControlPoints:
    world = SITE.apply(_LOCAL_MARKS) + np.random.default_rng(0).normal(0.0, 0.003, (5, 3))
    world[2, 0] += blunder_m
    return ControlPoints.from_arrays(_LOCAL_MARKS, world, ["CP1", "CP2", "CP3", "CP4", "CP5"])


@pytest.fixture(scope="module")
def scene() -> PointCloud:
    return default_scene()[0]


@pytest.fixture(scope="module")
def local_analysis(scene: PointCloud) -> Analysis:
    return analyze(scene, AnalysisConfig())


@pytest.fixture(scope="module")
def georef_analysis(scene: PointCloud) -> Analysis:
    fit = fit_control_points(_control_points(), crs="EPSG:25832")
    return attach_georef(analyze(georeference_cloud(scene, fit), AnalysisConfig()), fit)


def test_measurements_do_not_change_when_georeferenced(
    local_analysis: Analysis, georef_analysis: Analysis
) -> None:
    a, b = local_analysis.geometry, georef_analysis.geometry
    for name in ("length", "width_top", "width_bottom", "depth_mean", "depth_max"):
        assert getattr(b, name) == pytest.approx(getattr(a, name), abs=0.002), name
    assert b.volume == pytest.approx(a.volume, rel=0.001)
    diameters_a = sorted(u.diameter_mm for u in local_analysis.utilities)
    diameters_b = sorted(u.diameter_mm for u in georef_analysis.utilities)
    np.testing.assert_allclose(diameters_b, diameters_a, atol=1.0)
    covers_a = sorted(u.cover for u in local_analysis.utilities)
    covers_b = sorted(u.cover for u in georef_analysis.utilities)
    np.testing.assert_allclose(covers_b, covers_a, atol=0.002)


def test_a_translation_to_utm_changes_nothing(scene: PointCloud, local_analysis: Analysis) -> None:
    """Seven-digit coordinates cost no precision (the cloud keeps a precision offset):
    a pure translation gives the same labels and the same measurements. Only a
    rotation can change them, through the axis-aligned voxel grid (test above)."""
    moved = georeference_cloud(scene, Georeference(translation=SITE.translation))
    assert moved.offset[1] > 5_000_000
    b = analyze(moved, AnalysisConfig())
    np.testing.assert_array_equal(b.labels, local_analysis.labels)
    for name in ("length", "width_top", "width_bottom", "depth_mean", "depth_max", "volume"):
        assert getattr(b.geometry, name) == getattr(local_analysis.geometry, name), name
    np.testing.assert_allclose(
        [u.diameter_mm for u in b.utilities],
        [u.diameter_mm for u in local_analysis.utilities],
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.slow
@pytest.mark.parametrize("scene_index", range(9))
def test_rotation_changes_measurements_no_more_than_a_new_heading(scene_index: int) -> None:
    """docs/GEOREFERENCING.md: georeferenced (rotated 37 and 128.3 deg and moved to
    UTM), every benchmark scene keeps its pipe count and changes length, widths,
    depths and covers by at most 2 mm, volume by 0.1 % and diameters by 1 mm."""
    import inspect

    from trenchtwin.bench import SCENES
    from trenchtwin.synthetic import generate_trench

    assert len(SCENES) == 9  # the document says "nine"
    scene = SCENES[scene_index]
    accepted = inspect.signature(generate_trench).parameters
    cloud, _ = generate_trench(**{k: v for k, v in scene.items() if k in accepted})
    base = analyze(cloud, AnalysisConfig())
    for rotation in (37.0, 128.3):
        placed = Georeference(rotation_deg=rotation, translation=SITE.translation)
        moved = analyze(georeference_cloud(cloud, placed), AnalysisConfig())
        for name in ("length", "width_top", "width_bottom", "depth_mean", "depth_max"):
            a, b = getattr(base.geometry, name), getattr(moved.geometry, name)
            assert b == pytest.approx(a, abs=0.002), (scene["name"], rotation, name)
        assert moved.geometry.volume == pytest.approx(base.geometry.volume, rel=0.001)
        assert len(moved.utilities) == len(base.utilities), (scene["name"], rotation)
        np.testing.assert_allclose(
            sorted(u.diameter_mm for u in moved.utilities),
            sorted(u.diameter_mm for u in base.utilities),
            atol=1.0,
        )
        np.testing.assert_allclose(
            sorted(u.cover for u in moved.utilities),
            sorted(u.cover for u in base.utilities),
            atol=0.002,
        )


def test_world_outputs_are_map_coordinates(
    local_analysis: Analysis, georef_analysis: Analysis
) -> None:
    """The georeferenced analysis puts the trench where the true site transform does."""
    offset_a, offset_b = local_analysis.cloud.offset, georef_analysis.cloud.offset
    expected = SITE.apply(local_analysis.geometry.centerline + offset_a)
    measured = georef_analysis.geometry.centerline + offset_b
    assert georef_analysis.cloud.crs == "EPSG:25832"
    # Same stations? Compare the mid point of each line (robust to end trimming).
    np.testing.assert_allclose(measured.mean(axis=0), expected.mean(axis=0), atol=0.02)


def test_dxf_is_in_map_coordinates(local_analysis: Analysis, georef_analysis: Analysis) -> None:
    """Layer-agnostic: the drawing's plan extents enclose the trench at its map
    position and nothing is left at scan-local coordinates."""
    ezdxf = pytest.importorskip("ezdxf")
    from ezdxf import bbox

    doc = ezdxf.read(io.StringIO(to_dxf(georef_analysis)))
    extents = bbox.extents(doc.modelspace())
    assert extents.has_data
    lo, hi = np.asarray(extents.extmin)[:2], np.asarray(extents.extmax)[:2]
    outline = SITE.apply(local_analysis.geometry.outline + local_analysis.cloud.offset)[:, :2]
    assert np.all(lo <= outline.min(axis=0) + 0.02)
    assert np.all(hi >= outline.max(axis=0) - 0.02)
    # Within 50 m of the trench: no entity at local (0, 0) or anywhere else off-site.
    assert np.all(lo > outline.min(axis=0) - 50.0)
    assert np.all(hi < outline.max(axis=0) + 50.0)


def test_geojson_is_wgs84_of_the_map_position(georef_analysis: Analysis) -> None:
    pyproj = pytest.importorskip("pyproj")
    gj = to_geojson(georef_analysis)
    to_utm = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True)
    line = next(f for f in gj["features"] if f["properties"]["type"] == "trench_centerline")
    lon, lat = np.array(line["geometry"]["coordinates"])[:, :2].T
    # docs/GEOREFERENCING.md: "around 8.41° E, 49.007° N"
    assert round(float(lon.mean()), 2) == 8.41
    assert round(float(lat.mean()), 3) == 49.007
    e, n = to_utm.transform(lon, lat)
    centre = georef_analysis.geometry.centerline + georef_analysis.cloud.offset
    np.testing.assert_allclose(np.c_[e, n], centre[:, :2], atol=0.002)  # 1e-8 deg ~ 1 mm
    control = [f for f in gj["features"] if f["properties"]["type"] == "control_point"]
    assert [f["properties"]["name"] for f in control] == ["CP1", "CP2", "CP3", "CP4", "CP5"]
    assert all(not f["properties"]["outlier"] for f in control)
    assert gj["properties"]["georef"].startswith("EPSG:25832")
    assert gj["properties"]["wgs84"] is True


def test_analysis_json_round_trips_the_fit(georef_analysis: Analysis) -> None:
    data = json.loads(json.dumps(analysis_to_dict(georef_analysis)))
    assert data["georef"]["crs"] == "EPSG:25832"
    assert data["georef"]["n_used"] == 5
    assert next(cp["name"] for cp in data["georef"]["control_points"]) == "CP1"
    assert data["cloud"]["bounds_min"][1] > 5_428_000
    back = analysis_from_dict(data)
    assert back.georef == georef_analysis.georef
    assert analysis_to_dict(back)["georef"] == data["georef"]


def test_local_analysis_has_null_georef(local_analysis: Analysis) -> None:
    data = analysis_to_dict(local_analysis)
    assert data["georef"] is None
    assert analysis_from_dict(data).georef is None
    gj = to_geojson(local_analysis)
    assert gj["properties"]["georef"] is None
    assert "Georeferencing" not in render_html(local_analysis)


def test_qa_and_report_show_the_fit(georef_analysis: Analysis) -> None:
    ids = {c.id: c for c in georef_analysis.qa}
    assert ids["georef.residual_horizontal"].status is Status.PASS
    assert ids["georef.residual_vertical"].status is Status.PASS
    assert ids["georef.control_points"].status is Status.PASS
    html = render_html(georef_analysis)
    assert "Georeferencing" in html
    assert "EPSG:25832" in html
    for name in ("CP1", "CP5"):
        assert f"<strong>{name}</strong>" in html


def test_outlier_makes_the_analysis_warn(scene: PointCloud, local_analysis: Analysis) -> None:
    fit = fit_control_points(_control_points(blunder_m=0.4), crs="EPSG:25832")
    assert fit.outliers == ("CP3",)
    analysis = attach_georef(local_analysis, fit)  # QA wiring only; geometry irrelevant here
    assert analysis.status is Status.WARN
    assert any("CP3 is an outlier" in w for w in analysis.warnings)
    html = render_html(analysis)
    assert "outlier" in html
    assert local_analysis.georef is None  # attach_georef does not mutate its input


# ── CLI ───────────────────────────────────────────────────────────────────────


def _write_scene_and_points(tmp_path: Path, scene: PointCloud, cps: ControlPoints) -> tuple:
    ply = tmp_path / "scan.ply"
    write_cloud(scene, ply)
    csv = tmp_path / "cp.csv"
    rows = ["name,x,y,z,e,n,h"]
    for name, lo, wo in zip(cps.names, cps.local, cps.world, strict=True):
        rows.append(",".join([name, *(f"{v:.4f}" for v in (*lo, *wo))]))
    csv.write_text("\n".join(rows) + "\n")
    return ply, csv


def test_cli_process_with_control_points(
    tmp_path: Path, scene: PointCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from trenchtwin.cli import main

    ply, csv = _write_scene_and_points(tmp_path, scene, _control_points(blunder_m=0.4))
    out = tmp_path / "out"
    main(
        [
            "process",
            str(ply),
            "--out",
            str(out),
            "--crs",
            "25832",
            "--control-points",
            str(csv),
            "--exclude-outliers",
        ]
    )
    printed = capsys.readouterr().out
    assert "Georeferencing:" in printed
    assert "outlier, excluded" in printed
    data = json.loads((out / "analysis.json").read_text())
    assert data["georef"]["crs"] == "EPSG:25832"
    assert data["georef"]["outliers"] == ["CP3"]
    assert data["georef"]["n_used"] == 4
    assert data["cloud"]["crs"] == "EPSG:25832"
    assert 5_428_000 < data["cloud"]["bounds_min"][1] < 5_429_000
    assert "Georeferencing" in (out / "report.html").read_text()
    from trenchtwin.io import read_cloud

    classified = read_cloud(out / "classified.ply")
    assert classified.crs == "EPSG:25832"
    np.testing.assert_allclose(
        classified.world.mean(axis=0)[:2], SITE.apply(scene.world).mean(axis=0)[:2], atol=0.05
    )


def test_cli_drops_the_input_crs_when_georeferencing_without_crs(
    tmp_path: Path, scene: PointCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    """A LAS file carries its own CRS; once moved to the control points' map frame
    that label is wrong, and without --crs nothing else is known."""
    pytest.importorskip("laspy")
    from dataclasses import replace

    from trenchtwin.cli import main
    from trenchtwin.io import read_cloud

    las = tmp_path / "scan.las"
    write_cloud(replace(scene, crs="EPSG:25830"), las)
    assert read_cloud(las).crs == "EPSG:25830"
    _, csv = _write_scene_and_points(tmp_path, scene, _control_points())
    out = tmp_path / "out"
    main(["process", str(las), "--out", str(out), "--control-points", str(csv)])
    assert "No coordinate reference system was given" in capsys.readouterr().out
    data = json.loads((out / "analysis.json").read_text())
    assert data["cloud"]["crs"] is None
    assert data["georef"]["crs"] is None
    assert read_cloud(out / "classified.las").crs is None
    gj = json.loads((out / "trench.geojson").read_text())
    assert gj["properties"]["crs"] is None
    assert gj["properties"]["wgs84"] is False  # map coordinates, not RFC 7946 lon/lat


def test_cli_sets_the_control_point_tolerances(
    tmp_path: Path, scene: PointCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from trenchtwin.cli import main

    ply, csv = _write_scene_and_points(tmp_path, scene, _control_points())
    out = tmp_path / "out"
    main(
        [
            "process",
            str(ply),
            "--out",
            str(out),
            "--crs",
            "EPSG:25832",
            "--control-points",
            str(csv),
            "--georef-tolerance",
            "0.004",
            "--georef-vertical-tolerance",
            "0.25",
        ]
    )
    assert "4.0 mm horizontal, 250.0 mm vertical" in capsys.readouterr().out
    data = json.loads((out / "analysis.json").read_text())
    assert (data["georef"]["tolerance_m"], data["georef"]["vertical_tolerance_m"]) == (0.004, 0.25)
    qa = {q["id"]: q for q in data["qa"]}
    assert qa["georef.residual_horizontal"]["status"] == "warn"  # 3 mm noise vs 4 mm
    assert qa["georef.residual_vertical"]["status"] == "pass"
    for bad in ("0", "-0.1", "nan", "inf", "5cm"):
        with pytest.raises(SystemExit) as info:
            main(["process", str(ply), "--control-points", str(csv), "--georef-tolerance", bad])
        assert info.value.code == 2
    assert "positive length in metres" in capsys.readouterr().err
    with pytest.raises(SystemExit) as info:
        main(["process", str(ply), "--out", str(out), "--georef-vertical-tolerance", "0.1"])
    assert info.value.code == 2


def test_cli_help_states_the_default_tolerances(capsys: pytest.CaptureFixture[str]) -> None:
    from trenchtwin.cli import main
    from trenchtwin.georef import DEFAULT_TOLERANCE_M, DEFAULT_VERTICAL_TOLERANCE_M

    with pytest.raises(SystemExit) as info:
        main(["process", "--help"])
    assert info.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert f"horizontal residual tolerance in metres (default {DEFAULT_TOLERANCE_M:.2f})" in text
    assert (
        f"vertical residual tolerance in metres (default {DEFAULT_VERTICAL_TOLERANCE_M:.2f})"
        in text
    )


def test_cli_reports_unreadable_control_point_files_without_traceback(
    tmp_path: Path, scene: PointCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from trenchtwin.cli import main

    ply, csv = _write_scene_and_points(tmp_path, scene, _control_points())
    for content, message in (
        (b"x,y,e,n\n0,0,1,1\n" + b'"' + b"9" * 200_000 + b'",0,6,1\n', "larger than 64 KB"),
        (b"x,y,e,n\n0,0,1,1\n5,0,6,\xff\n", "not UTF-8 text"),
    ):
        csv.write_bytes(content)
        with pytest.raises(SystemExit) as info:
            main(["process", str(ply), "--out", str(tmp_path / "o"), "--control-points", str(csv)])
        assert info.value.code == 1
        err = capsys.readouterr().err
        assert f"Error in control points: cp.csv: {message}" in err
        assert "Traceback" not in err


def test_cli_reports_bad_control_points_without_traceback(
    tmp_path: Path, scene: PointCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    from trenchtwin.cli import main

    ply, csv = _write_scene_and_points(tmp_path, scene, _control_points())
    csv.write_text("x,y,e,n\n0,0,1,1\n")
    with pytest.raises(SystemExit) as info:
        main(["process", str(ply), "--out", str(tmp_path / "o"), "--control-points", str(csv)])
    assert info.value.code == 1
    err = capsys.readouterr().err
    assert "Error in control points: cp.csv: at least two control points" in err
    assert str(tmp_path) not in err
    missing = tmp_path / "missing.csv"
    with pytest.raises(SystemExit):
        main(["process", str(ply), "--out", str(tmp_path / "o"), "--control-points", str(missing)])


def test_cli_rejects_fit_options_without_control_points(tmp_path: Path, scene: PointCloud) -> None:
    from trenchtwin.cli import main

    ply, _ = _write_scene_and_points(tmp_path, scene, _control_points())
    with pytest.raises(SystemExit) as info:
        main(["process", str(ply), "--out", str(tmp_path / "o"), "--fit-scale"])
    assert info.value.code == 2


# ── API ───────────────────────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from fastapi.testclient import TestClient

    from trenchtwin.api import _store as store
    from trenchtwin.api._app import create_app

    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    return TestClient(create_app())


def _upload(client, tmp_path: Path, scene: PointCloud, csv_text: str | None, **data: str):
    ply = tmp_path / "scan.ply"
    write_cloud(scene, ply)
    files = {"file": ("scan.ply", ply.read_bytes(), "application/octet-stream")}
    if csv_text is not None:
        files["control_points"] = ("cp.csv", csv_text.encode(), "text/csv")
    return client.post("/api/scans", files=files, data={"name": "Georef", **data})


def _csv_text(cps: ControlPoints) -> str:
    rows = ["name,x,y,z,e,n,h"]
    for name, lo, wo in zip(cps.names, cps.local, cps.world, strict=True):
        rows.append(",".join([name, *(f"{v:.4f}" for v in (*lo, *wo))]))
    return "\n".join(rows) + "\n"


def _wait_done(client, scan_id: str) -> dict:
    for _ in range(100):
        meta = client.get(f"/api/scans/{scan_id}").json()
        if meta["status"] in ("done", "failed"):
            return meta
        time.sleep(0.1)
    raise AssertionError("analysis did not finish")


def test_api_upload_with_control_points(client, tmp_path: Path, scene: PointCloud) -> None:
    r = _upload(client, tmp_path, scene, _csv_text(_control_points()), crs="EPSG:25832")
    assert r.status_code == 202, r.text
    meta = r.json()
    assert meta["crs"] == "EPSG:25832"
    assert meta["georef"]["n_used"] == 5
    done = _wait_done(client, meta["id"])
    assert done["status"] == "done", done.get("error")
    assert done["analysis"]["georef"]["crs"] == "EPSG:25832"
    assert any(q["id"] == "georef.residual_horizontal" for q in done["analysis"]["qa"])
    gj = client.get(f"/api/scans/{meta['id']}/exports/trench.geojson").json()
    lon, lat = gj["features"][0]["geometry"]["coordinates"][0][0][:2]
    assert 8.3 < lon < 8.5
    assert 48.9 < lat < 49.1
    report = client.get(f"/api/scans/{meta['id']}/exports/report.html").text
    assert "Georeferencing" in report
    # Re-analysis keeps the georeference.
    assert client.post(f"/api/scans/{meta['id']}/analyze", json={}).status_code == 202
    again = _wait_done(client, meta["id"])
    assert again["analysis"]["georef"]["n_used"] == 5


def test_api_control_points_as_text_field(client, tmp_path: Path, scene: PointCloud) -> None:
    ply = tmp_path / "scan.ply"
    write_cloud(scene, ply)
    r = client.post(
        "/api/scans",
        files={"file": ("scan.ply", ply.read_bytes(), "application/octet-stream")},
        data={"control_points": _csv_text(_control_points())},
    )
    assert r.status_code == 202, r.text
    assert r.json()["georef"]["crs"] is None
    assert r.json()["crs"] is None
    assert any("No coordinate reference system" in w for w in r.json()["georef"]["warnings"])
    done = _wait_done(client, r.json()["id"])
    gj = client.get(f"/api/scans/{done['id']}/exports/trench.geojson").json()
    assert gj["properties"]["wgs84"] is False
    assert gj["features"][0]["geometry"]["coordinates"][0][0][1] > 5_000_000  # northing


@pytest.mark.parametrize(
    ("csv_text", "message"),
    [
        ("x,y,e,n\n0,0,1,1\n5,0.0,6,1\n10,0,11,1\n", "collinear"),
        ("x,y,e,n\n0,0,1,1\n5,0,6,1x\n", "data row 2, column n: '1x' is not a number"),
    ],
)
def test_api_rejects_invalid_control_points_before_storing_anything(
    client, tmp_path: Path, scene: PointCloud, monkeypatch: pytest.MonkeyPatch, csv_text, message
) -> None:
    from trenchtwin.api import _store as store

    stored: list[str] = []
    monkeypatch.setattr(store, "save_source", lambda *args: stored.append("source"))
    r = _upload(client, tmp_path, scene, csv_text)
    assert r.status_code == 422
    error = r.json()["detail"]["error"]
    assert error["code"] == "invalid_control_points"
    assert message in error["message"]
    assert str(tmp_path) not in error["message"]
    assert stored == []  # rejected before the upload is written
    assert store.list_scans() == []


def test_api_sets_the_control_point_tolerances(client, tmp_path: Path, scene: PointCloud) -> None:
    csv_text = _csv_text(_control_points())
    r = _upload(
        client,
        tmp_path,
        scene,
        csv_text,
        crs="EPSG:25832",
        georef_tolerance="0.004",
        georef_vertical_tolerance="0.25",
    )
    assert r.status_code == 202, r.text
    georef = r.json()["georef"]
    assert (georef["tolerance_m"], georef["vertical_tolerance_m"]) == (0.004, 0.25)
    done = _wait_done(client, r.json()["id"])
    qa = {q["id"]: q for q in done["analysis"]["qa"]}
    assert qa["georef.residual_horizontal"]["status"] == "warn"
    for fields in (
        {"georef_tolerance": "0"},
        {"georef_tolerance": "abc"},
        {"georef_vertical_tolerance": "-1"},
        {"georef_vertical_tolerance": "nan"},
    ):
        r = _upload(client, tmp_path, scene, csv_text, **fields)
        assert r.status_code == 422
        error = r.json()["detail"]["error"]
        assert error["code"] == "invalid_control_points"
        assert "must be a positive number of metres" in error["message"]
    r = _upload(client, tmp_path, scene, None, georef_tolerance="0.1")
    assert r.status_code == 422
    assert "needs the 'control_points' field" in r.json()["detail"]["error"]["message"]
    r = _upload(client, tmp_path, scene, None, georef_tolerance="")  # empty: not given
    assert r.status_code == 202


def test_api_limits_control_point_size(client, tmp_path: Path, scene: PointCloud) -> None:
    r = _upload(client, tmp_path, scene, "x,y,e,n\n" + "0,0,0,0\n" * 10_000)
    assert r.status_code == 413
    assert r.json()["detail"]["error"]["code"] == "invalid_control_points"
    r = _upload(client, tmp_path, scene, None)
    assert r.status_code == 202
    assert "georef" not in r.json()


# ── docs/GEOREFERENCING.md: the worked example is executable ────────────────


def _fenced_block(markdown: str, marker: str) -> str:
    """Content of the code block that follows ``<!-- marker -->`` in the document."""
    start = markdown.index(f"<!-- {marker} -->")
    fence = markdown.index("```", start)
    body = markdown.index("\n", fence) + 1
    return markdown[body : markdown.index("```", body)]


def test_georeferencing_doc_grid_scale_figures() -> None:
    """The UTM scale factors quoted in docs/GEOREFERENCING.md (why s stays 1)."""
    pyproj = pytest.importorskip("pyproj")
    doc = (Path(__file__).resolve().parents[1] / "docs" / "GEOREFERENCING.md").read_text()
    utm32 = pyproj.Proj("+proj=utm +zone=32 +ellps=GRS80")

    def k(lon: float, lat: float) -> float:
        return float(utm32.get_factors(lon, lat).meridional_scale)

    assert k(9.0, 49.0) == pytest.approx(0.9996, abs=1e-9)  # central meridian
    assert round(k(12.0, 49.0), 4) == 1.0002  # zone edge at 49 N
    assert round(k(12.0, 0.0), 3) == 1.001  # zone edge at the equator
    lo_mm, hi_mm = (10_000 * (k(9.0, 0.0) - 1), 10_000 * (k(12.0, 0.0) - 1))
    assert (round(lo_mm), round(hi_mm)) == (-4, 10)
    assert "is 4 mm shorter to 10 mm longer than on the ground" in " ".join(doc.split())
    lon, lat = pyproj.Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True).transform(
        *SITE.translation[:2]
    )
    assert f"{1000 * (k(lon, lat) - 1):.2f} mm per metre at the example site".replace(
        "-", "−"
    ) in " ".join(doc.split())


def test_georeferencing_doc_example_is_reproduced_exactly() -> None:
    from trenchtwin.georef import load_control_points, parse_control_points

    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "GEOREFERENCING.md").read_text()
    csv_text = _fenced_block(doc, "example:csv")
    assert csv_text == (root / "docs" / "examples" / "control_points.csv").read_text()
    fit = fit_control_points(
        load_control_points(root / "docs" / "examples" / "control_points.csv"), crs="EPSG:25832"
    )
    assert _fenced_block(doc, "example:report") == fit.format_text() + "\n"
    # The blunder variant: CP3's easting off by 0.25 m.
    blunder = csv_text.replace(
        "CP3,18.416,-23.250,-1.741,456919.227", "CP3,18.416,-23.250,-1.741,456919.477"
    )
    assert blunder != csv_text
    bad = fit_control_points(parse_control_points(blunder), crs="EPSG:25832")
    assert bad.outliers == ("CP3",)
    assert _fenced_block(doc, "example:blunder") == bad.format_text() + "\n"
    # The true errors quoted in the text (the example was built from the known SITE transform).
    t = fit.transform
    origin_error = np.hypot(*np.subtract(t.translation[:2], SITE.translation[:2]))
    centroid = np.mean([cp.local[:2] for cp in fit.control_points], axis=0)
    world = default_scene()[0].world
    error = t.apply(world) - SITE.apply(world)
    plan = np.hypot(error[:, 0], error[:, 1])
    truth = (
        f"Rotation error {t.rotation_deg - SITE.rotation_deg:.4f} deg; local origin off by "
        f"{1000 * origin_error:.1f} mm, {np.hypot(*centroid):.1f} m from the control centroid\n"
        f"Placement error over the scan: plan mean {1000 * plan.mean():.1f} mm, "
        f"max {1000 * plan.max():.1f} mm; height {1000 * error[:, 2].mean():.1f} mm\n"
    )
    assert _fenced_block(doc, "example:truth") == truth
    assert f"{round(len(world), -3):,}".replace(",", " ") in doc  # "226 000 points"
    # The leave-one-out RMS is the honest (here: conservative) estimate of that error.
    assert fit.loo_rms_horizontal_m is not None
    assert plan.max() < fit.loo_rms_horizontal_m


@pytest.mark.slow
def test_georeferencing_doc_quotes_the_measured_outlier_rates() -> None:
    """docs/GEOREFERENCING.md quotes the output of scripts/georef_outlier_rates.py
    exactly, and the statements drawn from it hold."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "georef_outlier_rates", root / "scripts" / "georef_outlier_rates.py"
    )
    assert spec is not None
    assert spec.loader is not None
    rates = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rates)
    doc = " ".join((root / "docs" / "GEOREFERENCING.md").read_text().split())
    clean_table, blunders = rates.clean_rates(), rates.blunder_rates()
    assert " ".join(rates.markdown(clean_table, blunders).split()) in doc

    clean = dict(zip(rates.CLEAN, clean_table, strict=True))
    defaults = rates.DEFAULTS

    def named(row: tuple) -> float:
        return max(cell[0] for cell in clean[row])

    warned = [cell[1] for cell in clean[((0.020, 0.030), defaults)]]
    precise = [((0.007, 0.010), defaults), ((0.010, 0.020), defaults), ((0.014, 0.030), defaults)]
    assert max(named(row) for row in precise) == 0.006
    assert "name a clean point as an outlier in at most 0.6 % of sets" in doc
    assert (min(warned), max(warned)) == (0.038, 0.185)
    assert named(((0.020, 0.030), defaults)) == 0.055
    assert "3.8 to 18.5 % of clean sets get a QA warning, and up to 5.5 % name a good point" in doc
    raised = [row for row in rates.CLEAN if row[1] != defaults]
    assert raised
    assert all(max(max(cell) for cell in clean[row]) < 0.01 for row in raised)
    assert "brings false alarms below 1 %" in doc

    plan_100 = blunders[0]
    assert rates.BLUNDERS[0][:3] == ("plan", 0.10, (0.006, 0.010))
    assert round(plan_100[0][0], 2) == 0.87
    assert plan_100[2][0] == plan_100[3][0] == 1.0
    assert "a 100 mm plan blunder is found in 87 % of sets, with six or more points" in doc
    assert max(cell[1] for row in blunders for cell in row) == 0.002
    assert "No cell names the wrong point in more than 0.2 % of sets" in doc


# ── Phone scans (y-up, millimetres) with control points ──────────────────────


def _phone_file(tmp_path: Path, scene: PointCloud) -> Path:
    """The scene as an ARKit app writes it: y up, here in millimetres, no CRS."""
    from trenchtwin.io import axis_vector, rotation_to_z

    ply = tmp_path / "phone.ply"
    write_cloud(PointCloud(scene.world @ rotation_to_z(axis_vector("y")) * 1000.0), ply)
    return ply


def test_cli_detects_orientation_of_a_phone_scan_with_control_points(
    tmp_path: Path, scene: PointCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    """--crs names the control points' map frame, so it must not stop the scan's own
    up axis and units from being detected (control points are in the z-up metre frame)."""
    from trenchtwin.cli import main

    _, csv = _write_scene_and_points(tmp_path, scene, _control_points())
    out = tmp_path / "out"
    main(
        [
            "process",
            str(_phone_file(tmp_path, scene)),
            "--out",
            str(out),
            "--crs",
            "25832",
            "--control-points",
            str(csv),
        ]
    )
    printed = capsys.readouterr().out
    assert "up +y (detected" in printed
    assert "units mm (detected" in printed
    data = json.loads((out / "analysis.json").read_text())
    assert data["georef"]["n_used"] == 5
    assert data["georef"]["rms_horizontal_m"] < 0.01
    assert data["cloud"]["crs"] == "EPSG:25832"


def test_api_detects_orientation_of_a_phone_scan_with_control_points(
    client, tmp_path: Path, scene: PointCloud
) -> None:
    ply = _phone_file(tmp_path, scene)
    r = client.post(
        "/api/scans",
        files={
            "file": ("phone.ply", ply.read_bytes(), "application/octet-stream"),
            "control_points": ("cp.csv", _csv_text(_control_points()).encode(), "text/csv"),
        },
        data={"crs": "EPSG:25832"},
    )
    assert r.status_code == 202, r.text
    meta = r.json()
    assert (meta["input"]["up_axis"], meta["input"]["units"]) == ("+y", "mm")
    assert meta["georef"]["n_used"] == 5
    assert _wait_done(client, meta["id"])["status"] == "done"
