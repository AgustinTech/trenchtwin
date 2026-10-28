import numpy as np
import pytest
from fastapi.testclient import TestClient

from trenchtwin.api import app
from trenchtwin.exports import pipes_geojson, write_ply
from trenchtwin.geometry import compute_metrics, cross_section
from trenchtwin.pipeline import load_points, process
from trenchtwin.qa import QAConfig
from trenchtwin.synthetic import make_trench
from trenchtwin.utilities import detect_pipes, fit_circle


@pytest.fixture(scope="module")
def cloud():
    return make_trench()


def test_metrics(cloud):
    m = compute_metrics(cloud)
    assert m.depth == pytest.approx(1.5, abs=0.05)
    assert m.width == pytest.approx(1.2, abs=0.1)
    assert m.length == pytest.approx(20, abs=0.3)
    assert abs(m.floor_slope_pct) < 0.5
    assert m.volume == pytest.approx(20 * 1.2 * 1.5, rel=0.1)


def test_fit_circle():
    t = np.linspace(0, 2 * np.pi, 100)
    cy, cz, r = fit_circle(np.c_[2 + 0.5 * np.cos(t), -1 + 0.5 * np.sin(t)])
    assert (cy, cz, r) == pytest.approx((2, -1, 0.5), abs=1e-6)


def test_detect_pipes(cloud):
    pipes = sorted(detect_pipes(cloud), key=lambda p: p.x)
    assert len(pipes) == 2
    assert pipes[0].x == pytest.approx(6.0, abs=0.05)
    assert pipes[0].radius == pytest.approx(0.15, abs=0.03)
    assert pipes[0].cover == pytest.approx(0.95 - 0.15, abs=0.1) or pipes[0].cover > 0.5


def test_qa_pass_and_fail(cloud):
    assert process(cloud)["qa"]["passed"]
    bad = process(cloud, QAConfig(min_depth=2.0))
    assert not bad["qa"]["passed"]
    assert any(c["check"] == "depth" and not c["ok"] for c in bad["qa"]["checks"])


def test_cross_section(cloud):
    s = cross_section(cloud, 10.0)
    assert len(s) > 50 and s[:, 1].min() < -1.4


def test_exports_roundtrip(cloud, tmp_path):
    write_ply(cloud[:500], tmp_path / "a.ply")
    assert load_points(tmp_path / "a.ply").shape == (500, 3)
    gj = pipes_geojson(detect_pipes(cloud), (-0.6, 0.6))
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 2


def test_api(cloud, tmp_path):
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/scans/demo").json()
    assert r["qa"]["passed"] and len(r["utilities"]) == 2
    sid = r["id"]
    assert c.get(f"/scans/{sid}/report").status_code == 200
    assert len(c.get(f"/scans/{sid}/section", params={"x": 10}).json()["points"]) > 50
    assert c.get(f"/scans/{sid}/utilities.geojson").json()["type"] == "FeatureCollection"
    assert len(c.get(f"/scans/{sid}/points", params={"max_points": 100}).json()["points"]) == 100
    assert c.get("/scans/nope/report").status_code == 404
    assert "TrenchTwin" in c.get("/").text
    f = tmp_path / "t.xyz"
    np.savetxt(f, cloud)
    up = c.post("/scans", files={"file": ("t.xyz", f.read_bytes())})
    assert up.status_code == 200 and up.json()["qa"]["passed"]
    assert c.post("/scans", files={"file": ("x.xyz", b"hola")}).status_code == 400
