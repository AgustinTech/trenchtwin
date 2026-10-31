"""End-to-end tests for the ``trenchtwin`` CLI demo exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from trenchtwin.cli import main
from trenchtwin.model import QACheck, Status
from trenchtwin.report import render_html


def _has_laspy() -> bool:
    import importlib.util

    return importlib.util.find_spec("laspy") is not None


def _has_laz_backend() -> bool:
    if not _has_laspy():
        return False
    import laspy

    return bool(laspy.LazBackend.detect_available())


@pytest.fixture(scope="module")
def demo_out(tmp_path_factory: pytest.TempPathFactory) -> object:
    out = tmp_path_factory.mktemp("demo")
    main(["demo", "--out", str(out)])
    return out


def test_demo_writes_all_outputs(demo_out: object) -> None:
    expected = [
        "report.html",
        "report.pdf",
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
    if _has_laz_backend():
        expected.append("classified.laz")
    for name in expected:
        assert (demo_out / name).exists(), f"missing export: {name}"  # type: ignore[attr-defined]


def test_demo_laz_round_trips_labels(demo_out: object) -> None:
    if not _has_laz_backend():
        pytest.skip("laspy with a LAZ backend (lazrs) is not installed")
    from trenchtwin.io import read_labels

    las = read_labels(demo_out / "classified.las")  # type: ignore[attr-defined]
    laz = read_labels(demo_out / "classified.laz")  # type: ignore[attr-defined]
    assert laz is not None
    assert las is not None
    assert (laz == las).all()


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
    assert doc.dxfversion == "AC1032"  # R2018
    types = {e.dxftype() for e in doc.modelspace()}
    assert "LINE" in types


def test_csv_consistency(demo_out: object) -> None:
    for name in ("sections.csv", "profile.csv", "utilities.csv"):
        rows = list(csv.reader((demo_out / name).open()))  # type: ignore[attr-defined]
        assert len(rows) >= 2, f"{name} has no data rows"
        assert all(len(r) == len(rows[0]) for r in rows), f"{name} ragged rows"


# ---------------------------------------------------------------------------
# CLI error handling
# ---------------------------------------------------------------------------


def test_process_missing_file_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["process", "/nonexistent/cloud.xyz", "--out", "/tmp/tt-never"])
    assert exc.value.code == 1
    assert "file not found" in capsys.readouterr().err


def test_invalid_subcommand_exits_2() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["bogus-command"])
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# report.render_html edge cases
# ---------------------------------------------------------------------------


def _analysis_with_qa_statuses(sample_analysis_builder):
    a = sample_analysis_builder()
    a.qa = [
        QACheck("a.pass", "Passing check", Status.PASS, 1.0, "≥ 0.5", "m", "OK"),
        QACheck("b.warn", "Warning check", Status.WARN, 1.4, "≤ 1.3", "m", "Borderline."),
        QACheck("c.fail", "Failing check", Status.FAIL, 0.2, "≥ 0.6", "m", "Too shallow."),
    ]
    return a


def test_report_renders_warn_and_fail_statuses(sample_analysis_builder) -> None:
    html = render_html(_analysis_with_qa_statuses(sample_analysis_builder))
    assert "WARN" in html
    assert "FAIL" in html
    assert "PASS" in html
    # Row backgrounds for warn and fail
    assert 'style="background:#FFFBF0;"' in html  # WARN row
    assert 'style="background:#FFF2F0;"' in html  # FAIL row
    # Message text is escaped-rendered
    assert "Too shallow." in html


def test_report_empty_utilities(sample_analysis) -> None:
    sample_analysis.utilities = []
    html = render_html(sample_analysis)
    assert "No utilities detected." in html


def test_report_no_qa_checks(sample_analysis) -> None:
    sample_analysis.qa = []
    html = render_html(sample_analysis)
    assert "No QA checks." in html


def test_report_missing_crs(sample_analysis) -> None:
    sample_analysis.cloud.crs = None
    html = render_html(sample_analysis)
    assert "—" in html  # CRS row shows em dash placeholder


def test_report_escapes_html_in_warnings(sample_analysis) -> None:
    sample_analysis.warnings = ["<script>alert('x')</script>"]
    html = render_html(sample_analysis)
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_report_project_name_and_status_badge(sample_analysis) -> None:
    html = render_html(sample_analysis, title="My Report", project="Site A")
    assert "My Report" in html
    assert "Site A" in html
    assert "background:#30D158" in html  # PASS large badge


def test_report_no_coordinates_block_without_crs(sample_analysis) -> None:
    sample_analysis.cloud.crs = None
    html = render_html(sample_analysis)
    # Report is local-coordinate based; CRS absence must not leak a transform
    assert "EPSG" not in html
    assert np.all(np.asarray(sample_analysis.geometry.centerline) < 1000)


def test_demo_pdf_is_a_pdf(demo_out: object) -> None:
    pdf = (demo_out / "report.pdf").read_bytes()  # type: ignore[attr-defined]
    assert pdf.startswith(b"%PDF-")
    assert pdf.rstrip().endswith(b"%%EOF")


def test_demo_prints_measured_vs_truth_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["demo", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "Measured vs. ground truth" in out
    table = out[out.index("Measured vs. ground truth") :]
    for metric in ("Length (m)", "Mean depth (m)", "Volume, gross (m³)", "Pipes detected"):
        assert metric in table
    # The demo scene has two pipes (DN110, DN160); both must be matched, none missed.
    assert "Missed pipe" not in table
    assert "U1 diameter (mm)" in table
    assert "U2 diameter (mm)" in table
    assert "-0.000" not in table


def test_process_writes_pdf_report(tmp_path: Path) -> None:
    from trenchtwin.io import write_cloud
    from trenchtwin.synthetic import default_scene

    cloud, _ = default_scene()
    src = tmp_path / "scan.ply"
    write_cloud(cloud, src)
    out = tmp_path / "out"
    main(["process", str(src), "--out", str(out)])
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF-")
