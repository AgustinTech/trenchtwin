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


def test_report_distinguishes_skipped_pipe_fitting(sample_analysis) -> None:
    sample_analysis.utilities = []
    sample_analysis.qa = [
        QACheck(
            "utilities.detected", "Utility detection", Status.WARN, None, "", "", "Unsupported."
        )
    ]
    html = render_html(sample_analysis)
    assert "Pipe fitting was skipped." in html
    assert "No utilities detected." not in html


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
    # Max depth (deepest wall, rim to floor) against the deepest corner: millimetres, although
    # the 2 deg tilt raises the ground 12 mm across the trench.
    (row,) = [ln for ln in table.splitlines() if ln.strip().startswith("Max depth (m)")]
    assert abs(float(row.split()[-3])) < 0.005
    assert "on axis" not in table


def test_process_writes_pdf_report(tmp_path: Path) -> None:
    from trenchtwin.io import write_cloud
    from trenchtwin.synthetic import default_scene

    cloud, _ = default_scene()
    src = tmp_path / "scan.ply"
    write_cloud(cloud, src)
    out = tmp_path / "out"
    main(["process", str(src), "--out", str(out)])
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF-")


def _write_scan(tmp_path: Path, **kwargs: object) -> Path:
    from trenchtwin.io import write_cloud
    from trenchtwin.synthetic import generate_trench

    cloud, _ = generate_trench(**kwargs)  # type: ignore[arg-type]
    src = tmp_path / "scan.ply"
    write_cloud(cloud, src)
    return src


_DATA = ["analysis.json", "trench.geojson", "sections.csv", "profile.csv", "utilities.csv"]
_DRAWN = ["report.html", "report.pdf", "drawing.dxf"]


def test_process_narrow_trench_writes_every_output(tmp_path: Path) -> None:
    """Regression: a 0.25 m trench with a centred pipe crashed in the PDF step (rc 1)."""
    pipe = {"radius": 0.055, "offset": 0.0, "z": -1.2 + 0.055}
    src = _write_scan(tmp_path, length=6.0, width=0.25, depth=1.2, pipes=[pipe], seed=2)
    out = tmp_path / "out"
    main(["process", str(src), "--out", str(out)])  # no SystemExit
    for name in [*_DATA, *_DRAWN, "classified.ply"]:
        assert (out / name).stat().st_size > 0, name


def test_a_failing_deliverable_does_not_cost_the_other_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import trenchtwin.report

    def broken(*args: object, **kwargs: object) -> bytes:
        raise RuntimeError("layout overflow\nTraceback-like detail on a second line")

    monkeypatch.setattr(trenchtwin.report, "render_pdf", broken)
    src = _write_scan(tmp_path, length=6.0, seed=1)
    out = tmp_path / "out"
    out.mkdir()
    (out / "report.pdf").write_bytes(b"stale PDF from an earlier run")
    with pytest.raises(SystemExit) as exc:
        main(["process", str(src), "--out", str(out)])
    assert exc.value.code == 1
    for name in [*_DATA, "report.html", "drawing.dxf", "classified.ply"]:
        assert (out / name).stat().st_size > 0, name
    assert not (out / "report.pdf").exists()  # neither a partial nor a stale file
    err = capsys.readouterr().err
    assert "Error: could not write report.pdf: RuntimeError: layout overflow\n" in err
    assert "second line" not in err
    assert "Traceback" not in err
    assert err.strip().endswith("Failed to write: report.pdf")


def test_text_outputs_are_utf8_whatever_the_locale(tmp_path: Path) -> None:
    """DXF R2018 and the HTML report are UTF-8 files (every DXF title block says "m³").

    Regression: they were written in the locale's encoding, so under cp1252 (Windows) or
    Latin-1 the DXF was not valid UTF-8, and under an ASCII locale the CLI failed to write
    them. A subprocess runs the CLI in the C locale without UTF-8 mode.
    """
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "LC_ALL": "C",
        "LANG": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
        "PYTHONIOENCODING": "utf-8",  # the terminal output is not under test
    }
    probe = [sys.executable, "-c", "import locale; print(locale.getpreferredencoding(False))"]
    encoding = subprocess.run(probe, env=env, capture_output=True, text=True, check=True).stdout
    if "utf" in encoding.lower().replace("-", ""):
        pytest.skip(f"the C locale is {encoding.strip()} on this host")
    src = _write_scan(tmp_path, length=6.0, seed=1)
    out = tmp_path / "out"
    cmd = [sys.executable, "-m", "trenchtwin.cli", "process", str(src), "--out", str(out)]
    run = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    dxf = (out / "drawing.dxf").read_bytes().decode("utf-8")
    assert "excavated volume" in dxf
    assert "m³" in dxf
    assert "�" not in dxf
    html = (out / "report.html").read_bytes().decode("utf-8")
    assert "<meta charset='utf-8'/>" in html.lower()
    assert "m³" in html


def test_importing_exports_and_reports_loads_no_drawing_library() -> None:
    """ezdxf and reportlab are imported on first use: commands that draw nothing stay fast."""
    import subprocess
    import sys

    code = (
        "import sys, trenchtwin.export, trenchtwin.report; "
        "print('ezdxf' in sys.modules, 'reportlab' in sys.modules)"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.split() == ["False", "False"]
