"""Regression tests for the REST API."""

from __future__ import annotations

import json
import struct
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from trenchtwin.api import _store as store
from trenchtwin.api._app import create_app


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path) -> TestClient:
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    return TestClient(create_app())


@pytest.fixture
def done_scan(client: TestClient) -> str:
    """Create a scan and finish its analysis synchronously."""
    from trenchtwin.config import AnalysisConfig

    cloud, _ = __import__("trenchtwin.synthetic", fromlist=["default_scene"]).default_scene()
    scan_id = store.new_id()
    store.scan_dir(scan_id).mkdir(parents=True)
    store.save_cloud_npz(scan_id, cloud)
    meta = {
        "id": scan_id,
        "name": "Test scan",
        "filename": "basic.synthetic",
        "created_at": "2026-01-01T00:00:00+00:00",
        "status": "processing",
        "error": None,
        "n_points": len(cloud),
        "crs": cloud.crs,
        "qa_status": None,
        "metrics": None,
    }
    store.save_meta(scan_id, meta)
    from trenchtwin.api._app import _run_analysis

    _run_analysis(scan_id, AnalysisConfig())
    return scan_id


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "0.2.0"}


def test_points_ttp1_buffer(client: TestClient, done_scan: str) -> None:
    r = client.get(f"/api/scans/{done_scan}/points", params={"max_points": 50_000})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/octet-stream"
    n_total = int(r.headers["X-Total-Points"])
    n_buf = int(r.headers["X-Point-Count"])
    buf = r.content
    magic, n, flags, reserved = struct.unpack_from("<IIII", buf, 0)
    assert magic == 0x54545031
    assert n == n_buf == min(n_total, 50_000)
    assert reserved == 0
    expected = 16 + n * 12 + n
    if flags & 1:
        expected += n * 3
    if flags & 2:
        expected += n
    assert len(buf) == expected


def test_section_utilities_in_local_coords(client: TestClient, done_scan: str) -> None:
    """Utility offsets must be section-relative, not raw local-frame values."""
    r = client.get(f"/api/scans/{done_scan}/section", params={"station": 5.0})
    assert r.status_code == 200
    data = r.json()
    offsets = [p[0] for p in data["points"]]
    for u in data["utilities"]:
        # offset must be within the horizontal span of the section points
        assert min(offsets) - 1.0 <= u["offset"] <= max(offsets) + 1.0
        # z must be within the vertical span of the section points
        zs = [p[1] for p in data["points"]]
        assert min(zs) - 1.0 <= u["z"] <= max(zs) + 1.0


def test_invalid_config_is_400(client: TestClient, done_scan: str) -> None:
    r = client.post(f"/api/scans/{done_scan}/analyze", json={"voxel_size": "x"})
    assert r.status_code == 400
    assert r.json()["detail"]["error"]["code"] == "invalid_config"


def test_delete_scan(client: TestClient, done_scan: str) -> None:
    r = client.request("DELETE", f"/api/scans/{done_scan}")
    assert r.status_code == 204
    assert client.get(f"/api/scans/{done_scan}").status_code == 404


def test_export_404(client: TestClient, done_scan: str) -> None:
    r = client.get(f"/api/scans/{done_scan}/exports/does-not-exist.bin")
    assert r.status_code == 404
    assert r.json()["detail"]["error"]["code"] == "export_not_found"


def test_upload_roundtrip(client: TestClient, tmp_path) -> None:
    rng = np.random.default_rng(2)
    n = 4000
    xyz = np.c_[
        rng.uniform(0, 10, n),
        rng.uniform(-0.6, 0.6, n),
        np.where(
            np.abs(rng.uniform(-1, 1, n)) < 0.5,
            -1.5 - rng.uniform(0, 0.05, n),
            rng.uniform(-0.1, 0.1, n),
        ),
    ]
    p = tmp_path / "scan.xyz"
    np.savetxt(p, xyz, fmt="%.3f")
    with open(p, "rb") as f:
        r = client.post(
            "/api/scans",
            files={"file": ("scan.xyz", f, "text/plain")},
            data={"name": "Upload test", "crs": "EPSG:25830"},
        )
    assert r.status_code == 202
    scan_id = r.json()["id"]
    for _ in range(50):
        meta = client.get(f"/api/scans/{scan_id}").json()
        if meta["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert meta["status"] == "done", meta.get("error")


def test_analysis_json_roundtrip(sample_analysis_builder) -> None:
    from trenchtwin.export import analysis_from_dict, analysis_to_dict

    analysis = sample_analysis_builder()
    d = analysis_to_dict(analysis, include_labels=False)
    restored = analysis_from_dict(d)
    assert restored.cloud.n_points == analysis.cloud.n_points
    assert len(restored.utilities) == len(analysis.utilities)
    assert json.dumps(d)  # JSON-serializable
