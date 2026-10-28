"""End-to-end: a rotated, tilted, noisy 3-pipe trench through the real CLI and the real REST API.

Most API tests fake ``api.process`` and the CLI fixture has a single pipe, no tilt. This module
runs the full stack (file -> loader -> pipeline -> DXF/GeoJSON/PDF/viewer exporters) on a harder
scene and checks every surface against the generator's ground truth.

Scene (local frame, metres): 5 m x 1.4 m x 1.3 m trench, yaw 137 deg, ground tilt 4 or 8 deg,
noise 8 mm, 0.3 % outliers and three pipes:

* DN80 and DN110 on the floor with only a 6 cm surface gap  -> PIPE_SEPARATION
* DN160 hung high (top 0.52 m below ground)                 -> MIN_COVER
"""
from __future__ import annotations

import json
import re

import ezdxf
import numpy as np
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from trenchtwin import api
from trenchtwin.cli import OUTPUT_FILES, app
from trenchtwin.io import save_ply
from trenchtwin.synthetic import generate_trench, to_trench_frame

DEPTH = 1.3
PIPES = [
    {"radius": 0.04, "offset": -0.40, "z": -DEPTH + 0.04},
    {"radius": 0.055, "offset": -0.245, "z": -DEPTH + 0.055},  # 6 cm gap to the DN80 above
    {"radius": 0.08, "offset": 0.30, "z": -0.60},  # top at -0.52 -> cover < 0.6 m
]
N_PIPES = len(PIPES)

# tilt_deg -> (diameter tolerance mm, max-depth tolerance m). Steeper ground costs accuracy on
# the smallest pipe (DN80 is 4.4 mm off at 8 deg) and on the rim-based max depth.
CASES = {4.0: (5.0, 0.03), 8.0: (6.0, 0.06)}

runner = CliRunner()


def _frame_rows(pipes: list[dict], truth: dict) -> list[tuple[float, float, float]]:
    """(lateral offset, height rel. to ground, radius) per pipe, sorted by lateral offset."""
    rows = []
    for p in pipes:
        _, v, z = to_trench_frame(np.asarray(p["axis_point"], dtype=float)[None, :], truth)[0]
        rows.append((float(v), float(z), float(p["radius"])))
    return sorted(rows)


@pytest.fixture(scope="module", params=sorted(CASES), ids=lambda t: f"tilt{t:g}")
def run(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Generate the scene once, push it through the CLI and through POST /v1/process."""
    tilt: float = request.param
    cloud, truth = generate_trench(
        length=5.0,
        width=1.4,
        depth=DEPTH,
        pipes=PIPES,
        density=700.0,
        noise_std=0.008,
        outlier_fraction=0.003,
        tilt_deg=tilt,
        yaw_deg=137.0,
        seed=21,
    )
    work = tmp_path_factory.mktemp(f"e2e_tilt{tilt:g}")
    ply = work / "scan.ply"
    save_ply(cloud, ply)

    out = work / "cli"
    cli = runner.invoke(app, ["process", str(ply), "--out", str(out)])
    assert cli.exit_code == 0, cli.output

    client = TestClient(api.app)
    resp = client.post("/v1/process", files={"file": ("scan.ply", ply.read_bytes())})
    assert resp.status_code == 200, resp.text
    job = resp.json()
    jid = job["job_id"]
    dl = {}
    for name in ("dxf", "geojson", "viewer"):
        r = client.get(f"/v1/jobs/{jid}/{name}")
        assert r.status_code == 200, (name, r.text[:200])
        dl[name] = r
    api_dxf = work / "api.dxf"
    api_dxf.write_bytes(dl["dxf"].content)
    yield {
        "tilt": tilt,
        "truth": truth,
        "cli_text": cli.output,
        "cli_dir": out,
        "api_job": job,
        "api_dxf": api_dxf,
        "api_geojson": dl["geojson"].json(),
        "api_viewer": dl["viewer"].json(),
    }
    api.JOBS.clear()


def _surfaces(run: dict) -> dict[str, dict]:
    """The three comparable renderings of the same result: CLI bundle, API job + API bundle."""
    cli_bundle = json.loads((run["cli_dir"] / "viewer_data.json").read_text())
    return {
        "cli": {
            "measurements": cli_bundle["measurements"],
            "qa": cli_bundle["qa"],
            "viewer": cli_bundle,
            "geojson": json.loads((run["cli_dir"] / "twin.geojson").read_text()),
            "dxf": run["cli_dir"] / "twin.dxf",
        },
        "api": {
            "measurements": run["api_job"]["measurements"],
            "qa": run["api_job"]["qa"],
            "viewer": run["api_viewer"],
            "geojson": run["api_geojson"],
            "dxf": run["api_dxf"],
        },
    }


@pytest.mark.parametrize("surface", ["cli", "api"])
def test_measurements_match_truth(run: dict, surface: str) -> None:
    truth = run["truth"]
    diam_tol, max_depth_tol = CASES[run["tilt"]]
    m = _surfaces(run)[surface]["measurements"]

    assert m["n_pipes"] == N_PIPES
    expected_dn = sorted(2000.0 * p["radius"] for p in truth["pipes"])
    assert sorted(m["pipe_diameters_mm"]) == pytest.approx(expected_dn, abs=diam_tol)
    assert m["length_m"] == pytest.approx(truth["length"], abs=0.03)
    assert m["mean_width_m"] == pytest.approx(truth["width"], abs=0.02)
    assert m["mean_depth_m"] == pytest.approx(truth["depth"], abs=0.02)
    assert m["max_depth_m"] == pytest.approx(truth["max_depth_m"], abs=max_depth_tol)
    assert m["max_depth_m"] >= m["mean_depth_m"]


@pytest.mark.parametrize("surface", ["cli", "api"])
def test_exact_qa_codes_and_pipe_assignment(run: dict, surface: str) -> None:
    qa = _surfaces(run)[surface]["qa"]
    issues = {i["code"]: i for i in qa["issues"]}
    assert set(issues) == {"MIN_COVER", "PIPE_SEPARATION"}, [i["message"] for i in qa["issues"]]
    assert qa["passed"] is False

    # Pipes are numbered by lateral offset: 1 = the high DN160, 2 = DN110, 3 = DN80.
    cover = issues["MIN_COVER"]
    assert cover["severity"] == "error"
    assert cover["message"].startswith("Pipe 1 (")
    assert cover["value"] == pytest.approx(0.52, abs=0.03)
    assert cover["limit"] == pytest.approx(0.6)

    gap = issues["PIPE_SEPARATION"]
    assert re.match(r"Pipes 2 \(.*\) and 3 \(", gap["message"]), gap["message"]
    assert gap["value"] == pytest.approx(0.06, abs=0.015)
    assert gap["limit"] == pytest.approx(0.1)


@pytest.mark.parametrize("surface", ["cli", "api"])
def test_every_export_has_three_pipes(run: dict, surface: str) -> None:
    s = _surfaces(run)[surface]
    truth = run["truth"]

    line_strings = [f for f in s["geojson"]["features"] if f["geometry"]["type"] == "LineString"]
    assert len(line_strings) == N_PIPES
    assert [f["geometry"]["type"] for f in s["geojson"]["features"]].count("Polygon") == 1
    expected_dn = sorted(2000.0 * p["radius"] for p in truth["pipes"])
    diameters = sorted(f["properties"]["diameter_mm"] for f in line_strings)
    assert diameters == pytest.approx(expected_dn, abs=CASES[run["tilt"]][0])

    doc = ezdxf.readfile(str(s["dxf"]))
    assert not doc.audit().has_errors
    assert len(doc.modelspace().query("LINE[layer=='PIPE_AXIS']")) == N_PIPES

    assert len(s["viewer"]["pipes"]) == N_PIPES
    assert s["viewer"]["measurements"]["n_pipes"] == N_PIPES


@pytest.mark.parametrize("surface", ["cli", "api"])
def test_viewer_pipe_positions_match_truth(run: dict, surface: str) -> None:
    """Lateral offset and height of each pipe axis, in the trench's own frame, within 1 cm."""
    truth = run["truth"]
    got = _frame_rows(_surfaces(run)[surface]["viewer"]["pipes"], truth)
    want = _frame_rows(truth["pipes"], truth)
    assert len(got) == len(want) == N_PIPES
    for (v, z, r), (tv, tz, tr) in zip(got, want):
        assert v == pytest.approx(tv, abs=0.01)
        assert z == pytest.approx(tz, abs=0.01)
        assert r == pytest.approx(tr, abs=0.004)


def test_cli_and_api_agree(run: dict) -> None:
    """Same file, same default seed: both entry points must report the same result."""
    s = _surfaces(run)
    assert s["cli"]["measurements"] == s["api"]["measurements"]
    cli_codes = sorted((i["code"], i["severity"]) for i in s["cli"]["qa"]["issues"])
    api_codes = sorted((i["code"], i["severity"]) for i in s["api"]["qa"]["issues"])
    assert cli_codes == api_codes


def test_cli_prints_the_failing_qa(run: dict) -> None:
    text = run["cli_text"]
    assert "QA: FAILED" in text
    assert "MIN_COVER" in text and "PIPE_SEPARATION" in text
    for name in OUTPUT_FILES:
        assert (run["cli_dir"] / name).stat().st_size > 100, name
