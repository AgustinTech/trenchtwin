"""Tests for the command line interface (typer CliRunner, plus a few real subprocess smoke runs)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from typer.testing import CliRunner

from trenchtwin import __version__, cli
from trenchtwin.cli import OUTPUT_FILES, app
from trenchtwin.io import load_cloud, save_ply
from trenchtwin.models import Measurements, Pipe, PointCloud, QAIssue, QAReport, Trench, TwinResult
from trenchtwin.synthetic import default_scene, generate_trench

runner = CliRunner()


# --------------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def demo_run(tmp_path_factory: pytest.TempPathFactory):
    """Run ``trenchtwin demo`` once (the pipeline dominates the cost) and share the outcome."""
    out = tmp_path_factory.mktemp("demo") / "nested" / "dir"
    result = runner.invoke(app, ["demo", "--out", str(out)])
    return result, out


@pytest.fixture(scope="module")
def scene_ply(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small synthetic trench saved as a .ply file."""
    cloud, _ = generate_trench(length=8.0, width=1.0, depth=1.4, density=900.0, yaw_deg=40.0, seed=5)
    path = tmp_path_factory.mktemp("scan") / "scan.ply"
    save_ply(cloud, path)
    return path


def _pipe(start, end, radius=0.055) -> Pipe:
    start, end = np.asarray(start, float), np.asarray(end, float)
    direction = (end - start) / np.linalg.norm(end - start)
    return Pipe(
        axis_point=(start + end) / 2.0,
        direction=direction,
        radius=radius,
        start=start,
        end=end,
    )


def _fake_result() -> TwinResult:
    """A minimal, internally consistent result with no pipes and a failing QA report."""
    cloud = PointCloud(points=np.zeros((10, 3)))
    trench = Trench(
        ground_z=0.0,
        floor_z=-0.2,
        width=1.0,
        length=10.0,
        centre_line=np.zeros((2, 3)),
        mask=np.ones(10, dtype=bool),
        depth=0.2,
    )
    measurements = Measurements(
        length_m=10.0,
        mean_width_m=1.0,
        max_depth_m=0.2,
        mean_depth_m=0.2,
        volume_m3=2.0,
        n_pipes=0,
        pipe_diameters_mm=[],
        point_count=10,
    )
    qa = QAReport(
        passed=False,
        issues=[QAIssue(code="MIN_DEPTH", severity="error", message="too shallow")],
    )
    return TwinResult(cloud=cloud, trench=trench, pipes=[], measurements=measurements, qa=qa)


# --------------------------------------------------------------------------------------------
# Basic CLI behaviour (does not need the full pipeline)
# --------------------------------------------------------------------------------------------
def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("demo", "process", "serve", "benchmark"):
        assert command in result.output


def test_no_arguments_shows_help():
    result = runner.invoke(app, [])
    # click exits with 0 (older) or 2 (newer) when a group is invoked without a command
    assert result.exit_code in (0, 2)
    assert "Usage" in result.output


def test_version_flag():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_unknown_command_fails():
    result = runner.invoke(app, ["frobnicate"])
    assert result.exit_code != 0


def test_process_missing_file_is_a_usage_error(tmp_path):
    result = runner.invoke(app, ["process", str(tmp_path / "nope.ply")])
    assert result.exit_code == 2


def test_process_unsupported_extension(tmp_path):
    bad = tmp_path / "scan.xyzzy"
    bad.write_text("1 2 3\n")
    result = runner.invoke(app, ["process", str(bad), "--out", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "error" in result.output.lower()
    assert not (tmp_path / "out").exists()


def test_process_empty_file(tmp_path):
    empty = tmp_path / "empty.xyz"
    empty.write_text("")
    result = runner.invoke(app, ["process", str(empty), "--out", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "error" in result.output.lower()


def test_process_cloud_without_trench(tmp_path):
    rng = np.random.default_rng(0)
    pts = np.column_stack(
        [rng.uniform(0, 6, 6000), rng.uniform(0, 6, 6000), rng.normal(0, 0.002, 6000)]
    )
    path = tmp_path / "flat.ply"
    save_ply(PointCloud(points=pts), path)
    result = runner.invoke(app, ["process", str(path), "--out", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "error" in result.output.lower()


def test_serve_forwards_host_and_port(monkeypatch):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: calls.append((args, kwargs)))
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--port", "9123"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args == ("trenchtwin.api:app",)
    assert kwargs["host"] == "0.0.0.0"
    assert kwargs["port"] == 9123


def test_serve_defaults_to_localhost(monkeypatch):
    calls = []
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: calls.append(kwargs))
    assert runner.invoke(app, ["serve"]).exit_code == 0
    assert calls == [{"host": "127.0.0.1", "port": 8000}]


def test_serve_rejects_bad_port():
    assert runner.invoke(app, ["serve", "--port", "70000"]).exit_code == 2


def test_benchmark_runs_script_and_forwards_arguments(tmp_path, monkeypatch):
    marker = tmp_path / "args.json"
    script = tmp_path / "run_benchmark.py"
    script.write_text(
        "import json, sys\n"
        f"json.dump(sys.argv[1:], open({str(marker)!r}, 'w'))\n"
    )
    monkeypatch.setattr(cli, "_benchmark_script", lambda: script)
    result = runner.invoke(app, ["benchmark", "--scenes", "3"])
    assert result.exit_code == 0, result.output
    assert json.loads(marker.read_text()) == ["--scenes", "3"]


def test_benchmark_propagates_failure(tmp_path, monkeypatch):
    script = tmp_path / "run_benchmark.py"
    script.write_text("import sys\nsys.exit(3)\n")
    monkeypatch.setattr(cli, "_benchmark_script", lambda: script)
    assert runner.invoke(app, ["benchmark"]).exit_code == 3


def test_benchmark_without_script(monkeypatch):
    monkeypatch.setattr(cli, "_benchmark_script", lambda: None)
    result = runner.invoke(app, ["benchmark"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_benchmark_script_lookup_points_at_repo_script():
    script = cli._benchmark_script()
    assert script is None or (script.name == "run_benchmark.py" and script.is_file())


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------
def test_table_alignment():
    text = cli._table(["Name", "Value"], [["a", "1.0"], ["longer", "22.50"]])
    lines = text.splitlines()
    assert len(lines) == 4
    assert lines[1].replace(" ", "") == "-" * 6 + "-" * 5
    assert all(len(line) == len(lines[0]) for line in lines[1:])
    assert lines[2].startswith("a ")
    assert lines[3].endswith("22.50")


def test_line_distance():
    d = cli._line_distance(np.array([1.0, 3.0, 4.0]), np.zeros(3), np.array([2.0, 0.0, 0.0]))
    assert d == pytest.approx(5.0)
    # degenerate direction falls back to point distance
    assert cli._line_distance(np.array([3.0, 4.0, 0.0]), np.zeros(3), np.zeros(3)) == pytest.approx(5.0)


def test_match_pipes_is_order_independent():
    truth = [
        {"radius": 0.055, "axis_point": np.array([0.0, -0.3, 0.0]), "direction": np.array([1.0, 0, 0])},
        {"radius": 0.08, "axis_point": np.array([0.0, 0.3, 0.0]), "direction": np.array([1.0, 0, 0])},
    ]
    # detected in the opposite order, slightly off, and one spurious pipe far away
    detected = [
        _pipe([-4, 0.31, 0.01], [4, 0.31, 0.01], 0.08),
        _pipe([-4, -0.29, 0.0], [4, -0.29, 0.0], 0.055),
        _pipe([-4, 5.0, 0.0], [4, 5.0, 0.0], 0.05),
    ]
    assert cli._match_pipes(detected, truth) == [(0, 1), (1, 0)]
    assert cli._match_pipes([], truth) == []
    assert cli._match_pipes(detected, []) == []


# --------------------------------------------------------------------------------------------
# demo
# --------------------------------------------------------------------------------------------
def test_demo_exits_cleanly_and_writes_all_files(demo_run):
    result, out = demo_run
    assert result.exit_code == 0, result.output
    assert OUTPUT_FILES == (
        "twin.dxf", "twin.geojson", "report.pdf", "viewer_data.json", "scene.ply"
    )
    for name in OUTPUT_FILES:
        path = out / name
        assert path.is_file(), name
        assert path.stat().st_size > 100, name


def test_demo_prints_summary_table(demo_run):
    result, _ = demo_run
    text = result.output
    for label in ("Measurement", "Measured", "Truth", "Error", "Length (m)", "Mean width (m)",
                  "Max depth (m)", "Volume (m3)", "Pipes detected", "QA:"):
        assert label in text, label
    assert "twin.dxf" in text and "report.pdf" in text
    # two pipes in the demo scene, both with a diameter row
    assert "Pipe 1 diameter (mm)" in text and "Pipe 2 diameter (mm)" in text


def test_demo_volume_row_compares_gross_with_gross(demo_run):
    """Measured volume is gross (pipes not subtracted); the truth column must be gross too."""
    result, _ = demo_run
    _, truth = default_scene(seed=0)
    pipe_volume = sum(np.pi * p["radius"] ** 2 * truth["length"] for p in truth["pipes"])
    gross = truth["width"] * truth["length"] * truth["depth"]
    assert cli._gross_volume(truth) == pytest.approx(gross, rel=1e-9)
    assert cli._gross_volume(truth) == pytest.approx(truth["volume_m3"] + pipe_volume, rel=1e-12)
    row = next(line for line in result.output.splitlines() if line.startswith("Volume (m3)"))
    measured, truth_cell = (float(c) for c in row.split()[2:4])  # "Volume (m3) <measured> <truth>"
    assert truth_cell == pytest.approx(gross, abs=5e-4)
    assert abs(measured - gross) / gross < 0.005  # no spurious pipe-volume "error"
    assert abs(measured - truth["volume_m3"]) > 0.5 * pipe_volume  # net truth would be off
    assert cli.VOLUME_NOTE in result.output


def test_truth_rows_volume_uses_gross_truth():
    result = _fake_result()
    truth = {
        "length": 10.0,
        "width": 1.0,
        "depth": 0.2,
        "volume_m3": 2.0 - np.pi * 0.05**2 * 10.0,  # net of one pipe
        "pipes": [{"radius": 0.05}],
    }
    rows = {r[0]: r for r in cli._truth_rows(result, truth)}
    assert rows["Volume (m3)"][2] == "2.000"
    assert rows["Volume (m3)"][3] == "+0.000"


def test_demo_measurements_match_ground_truth(demo_run):
    _, out = demo_run
    _, truth = default_scene(seed=0)
    bundle = json.loads((out / "viewer_data.json").read_text())
    m = bundle["measurements"]
    assert m["length_m"] == pytest.approx(truth["length"], abs=0.3)
    assert m["mean_width_m"] == pytest.approx(truth["width"], abs=0.1)
    assert m["mean_depth_m"] == pytest.approx(truth["depth"], abs=0.1)
    assert m["n_pipes"] == 2
    assert sorted(m["pipe_diameters_mm"]) == pytest.approx([110.0, 160.0], abs=15.0)
    assert len(bundle["pipes"]) == 2
    assert bundle["qa"]["issues"] is not None


def test_demo_outputs_are_valid_files(demo_run):
    _, out = demo_run
    doc = ezdxf.readfile(out / "twin.dxf")
    layers = {layer.dxf.name for layer in doc.layers}
    assert {"TRENCH_OUTLINE", "PIPE_AXIS", "PIPE_OUTLINE", "DIMENSIONS", "TEXT"} <= layers

    geo = json.loads((out / "twin.geojson").read_text())
    assert geo["type"] == "FeatureCollection"
    kinds = [f["geometry"]["type"] for f in geo["features"]]
    assert kinds.count("LineString") == 2 and "Polygon" in kinds

    assert (out / "report.pdf").read_bytes().startswith(b"%PDF")

    cloud = load_cloud(out / "scene.ply")
    assert len(cloud) == json.loads((out / "viewer_data.json").read_text())["n_points_total"]


def test_demo_default_output_dir_is_out_demo(tmp_path, monkeypatch):
    """The default directory is out/demo relative to the cwd; the pipeline is stubbed out."""
    seen = {}

    def fake_write(result, out_dir, origin=(0.0, 0.0), crs="EPSG:25832"):
        seen["out"] = Path(out_dir)
        return {}

    monkeypatch.setattr("trenchtwin.pipeline.process", lambda cloud, **kw: _fake_result())
    monkeypatch.setattr(cli, "write_outputs", fake_write)
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 0, result.output
    assert seen["out"] == Path("out") / "demo"
    assert "QA: FAILED" in result.output
    assert "[error] MIN_DEPTH: too shallow" in result.output
    # the stub detects no pipe, so both ground-truth pipes are reported as missed
    assert "Missed pipe 1 diameter (mm)" in result.output
    assert "Missed pipe 2 diameter (mm)" in result.output


def test_demo_reports_pipeline_errors_cleanly(tmp_path, monkeypatch):
    def boom(cloud, **kw):
        raise ValueError("no trench found")

    monkeypatch.setattr("trenchtwin.pipeline.process", boom)
    result = runner.invoke(app, ["demo", "--out", str(tmp_path / "x")])
    assert result.exit_code == 1
    assert "error: no trench found" in result.output
    assert not (tmp_path / "x").exists()


# --------------------------------------------------------------------------------------------
# process
# --------------------------------------------------------------------------------------------
def test_process_ply_writes_outputs_and_prints_measurements(scene_ply, tmp_path):
    out = tmp_path / "result"
    result = runner.invoke(app, ["process", str(scene_ply), "--out", str(out), "--seed", "1"])
    assert result.exit_code == 0, result.output
    for name in OUTPUT_FILES:
        assert (out / name).stat().st_size > 100, name
    text = result.output
    assert "Loaded" in text and "Measured" in text and "Max depth (m)" in text
    assert "QA:" in text
    bundle = json.loads((out / "viewer_data.json").read_text())
    assert bundle["measurements"]["max_depth_m"] == pytest.approx(1.4, abs=0.15)
    assert bundle["meta"]["seed"] == 1


def test_process_default_out_dir_uses_file_stem(scene_ply, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["process", str(scene_ply)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "scan" / "twin.dxf").is_file()


def test_process_geojson_options(scene_ply, tmp_path):
    out = tmp_path / "geo"
    result = runner.invoke(
        app,
        ["process", str(scene_ply), "-o", str(out), "--crs", "EPSG:25833",
         "--origin-x", "500000", "--origin-y", "5400000", "--no-clean"],
    )
    assert result.exit_code == 0, result.output
    geo = json.loads((out / "twin.geojson").read_text())
    assert "25833" in json.dumps(geo)
    xs = [c[0] for f in geo["features"] if f["geometry"]["type"] == "Polygon"
          for ring in f["geometry"]["coordinates"] for c in ring]
    assert min(xs) > 400_000
    assert json.loads((out / "viewer_data.json").read_text())["meta"]["cleaned"] is False


def test_process_map_transform_aligns_geojson_and_dxf(scene_ply, tmp_path):
    out = tmp_path / "mapped"
    run = runner.invoke(app, ["process", str(scene_ply), "--out", str(out),
                              "--origin-x", "500000", "--origin-y", "5400000",
                              "--rotation-deg", "27", "--crs", "EPSG:25832"])
    assert run.exit_code == 0, run.output
    gj = json.loads((out / "twin.geojson").read_text())
    doc = ezdxf.readfile(out / "twin.dxf")
    assert not doc.audit().has_errors
    poly = doc.modelspace().query('LWPOLYLINE[layer=="TRENCH_OUTLINE"]').first
    dxf_xy = np.array([(p[0], p[1]) for p in poly.get_points("xy")])
    geo_xy = np.array(gj["features"][0]["geometry"]["coordinates"][0][:-1])
    np.testing.assert_allclose(dxf_xy, geo_xy, atol=5e-5)
    assert gj["metadata"]["rotation_deg"] == 27.0


def test_process_text_file(tmp_path):
    cloud, _ = generate_trench(length=6.0, width=0.9, depth=1.2, density=800.0, seed=2)
    path = tmp_path / "scan.xyz"
    np.savetxt(path, cloud.points, fmt="%.4f")
    result = runner.invoke(app, ["process", str(path), "--out", str(tmp_path / "o")])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "o" / "report.pdf").is_file()


def _run(args, **kwargs):
    return subprocess.run(args, capture_output=True, text=True, timeout=120, check=False, **kwargs)


def test_python_dash_m_cli_module_starts_a_real_process():
    """``python -m trenchtwin.cli`` must execute ``app()`` (the ``__main__`` guard) in a new process."""
    proc = _run([sys.executable, "-m", "trenchtwin.cli", "--help"])
    assert proc.returncode == 0, proc.stderr
    assert "Usage" in proc.stdout
    for command in ("demo", "process", "serve", "benchmark"):
        assert command in proc.stdout


def test_console_script_starts_a_real_process():
    """The installed ``trenchtwin`` console script (pyproject ``[project.scripts]``) works."""
    script = Path(sys.executable).parent / "trenchtwin"
    if not script.is_file():
        pytest.skip("console script not installed next to the interpreter (not an installed env)")
    proc = _run([str(script), "--help"])
    assert proc.returncode == 0, proc.stderr
    assert "demo" in proc.stdout and "process" in proc.stdout


def test_benchmark_quick_runs_the_real_script():
    """``trenchtwin benchmark --quick`` really launches benchmarks/run_benchmark.py (smoke run)."""
    if cli._benchmark_script() is None:
        pytest.skip("benchmarks/run_benchmark.py not available (not a source checkout)")
    proc = _run([sys.executable, "-m", "trenchtwin.cli", "benchmark", "--quick"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "success 100.0%" in proc.stdout
