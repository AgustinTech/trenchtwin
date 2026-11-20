"""Regression tests for the REST API."""

from __future__ import annotations

import asyncio
import json
import re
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


def test_export_pdf_report(client: TestClient, done_scan: str) -> None:
    r = client.get(f"/api/scans/{done_scan}/exports/report.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].endswith('_report.pdf"')
    assert r.content.startswith(b"%PDF-")
    assert r.content.rstrip().endswith(b"%%EOF")


def test_every_viewer_download_is_served(client: TestClient, done_scan: str) -> None:
    """The viewer's download panel offers the PDF report, and every button it draws works."""
    from pathlib import Path

    import trenchtwin

    js = (Path(trenchtwin.__file__).parent / "viewer" / "js" / "panels.js").read_text("utf-8")
    block = js[js.index("export const EXPORTS = [") :]
    names = re.findall(r"\['([\w.]+)', '[^']+'", block[: block.index("];")])
    assert names[:2] == ["report.html", "report.pdf"]  # the PDF right after the HTML report
    assert {"report.html", "drawing.dxf", "analysis.json"} <= set(names)
    for name in names:
        r = client.get(f"/api/scans/{done_scan}/exports/{name}")
        assert r.status_code == 200, name
        assert int(r.headers["content-length"]) > 0, name


def test_export_pdf_report_for_a_degenerate_width(client: TestClient, done_scan: str) -> None:
    """Regression: a tiny measured top width made report.pdf a raw HTTP 500."""
    data = store.load_analysis_json(done_scan)
    assert data is not None
    data["geometry"]["width_top"] = 0.0004
    data["geometry"]["width_bottom"] = 0.0
    store.save_analysis_json(done_scan, data)
    r = client.get(f"/api/scans/{done_scan}/exports/report.pdf")
    assert r.status_code == 200
    assert r.content.startswith(b"%PDF-")


@pytest.mark.parametrize("export", ["report.pdf", "report.html", "drawing.dxf"])
def test_export_failure_is_a_structured_error(
    client: TestClient, done_scan: str, monkeypatch: pytest.MonkeyPatch, export: str
) -> None:
    import trenchtwin.export
    import trenchtwin.report

    def broken(*args: object, **kwargs: object) -> str:
        raise RuntimeError("secret /internal/path detail")

    for module, name in (
        (trenchtwin.report, "render_pdf"),
        (trenchtwin.report, "render_html"),
        (trenchtwin.export, "to_dxf"),
    ):
        monkeypatch.setattr(module, name, broken)
    r = client.get(f"/api/scans/{done_scan}/exports/{export}")
    assert r.status_code == 500
    assert r.json() == {
        "detail": {"error": {"code": "export_failed", "message": f"Could not generate {export}."}}
    }
    assert "secret" not in r.text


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


# ---------------------------------------------------------------------------
# Upload: size limit, unreadable files, weird filenames
# ---------------------------------------------------------------------------


def _xyz_bytes(n: int, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(0, 5, (n, 3))
    return "\n".join(f"{x:.3f} {y:.3f} {z:.3f}" for x, y, z in xyz).encode()


def test_upload_size_limit_enforced(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Payload just over the (lowered) limit must be rejected while streaming."""
    monkeypatch.setattr(store, "_MAX_MB", 1)
    payload = _xyz_bytes(400_000)  # ~9 MB, well over 1 MB
    assert len(payload) > store.max_upload_bytes()
    r = client.post(
        "/api/scans",
        files={"file": ("big.xyz", payload, "text/plain")},
    )
    assert r.status_code == 413
    assert r.json()["detail"]["error"]["code"] == "upload_too_large"
    # Nothing must have been persisted for the rejected upload.
    assert client.get("/api/scans").json() == []


def test_chunked_upload_stops_reading_at_the_file_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "_MAX_MB", 1)
    first = b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="big.xyz"\r\n\r\n'
    first += b"0 1 2\n" * 180_000
    chunks = [first, b"\r\n--boundary--\r\n"]
    reads = 0
    messages = []

    async def receive():
        nonlocal reads
        body = chunks[reads]
        reads += 1
        return {"type": "http.request", "body": body, "more_body": reads < len(chunks)}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/scans",
        "query_string": b"",
        "headers": [(b"content-type", b"multipart/form-data; boundary=boundary")],
    }
    asyncio.run(client.app(scope, receive, send))
    assert messages[0]["status"] == 413
    assert reads == 1


def test_upload_unreadable_cloud_422(client: TestClient, tmp_path) -> None:
    r = client.post(
        "/api/scans",
        files={"file": ("garbage.xyz", b"this is not a point cloud\n\x00\x01", "text/plain")},
    )
    assert r.status_code == 422
    assert r.json()["detail"]["error"]["code"] == "unreadable_cloud"
    assert list((tmp_path / "scans").glob("*")) == []


def test_upload_unsupported_format_415(client: TestClient) -> None:
    r = client.post("/api/scans", files={"file": ("thing.exe", b"MZ...", "application/x-dos")})
    assert r.status_code == 415
    assert r.json()["detail"]["error"]["code"] == "unsupported_format"


def test_upload_empty_filename_415(client: TestClient) -> None:
    # An empty filename yields no usable extension -> unsupported format.
    r = client.post("/api/scans", files={"file": ("noext", _xyz_bytes(10), "text/plain")})
    assert r.status_code == 415
    assert r.json()["detail"]["error"]["code"] == "unsupported_format"


def test_upload_missing_file_field_400(client: TestClient) -> None:
    r = client.post("/api/scans", data={"name": "no file here"})
    assert r.status_code == 400
    assert r.json()["detail"]["error"]["code"] == "bad_request"


def test_upload_path_traversal_filename_sanitized(
    client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A traversal filename must never write outside the scan data dir."""
    data_dir = tmp_path
    evil = "../../etc/evil.xyz"
    r = client.post("/api/scans", files={"file": (evil, _xyz_bytes(100), "text/plain")})
    assert r.status_code == 202
    scan_id = r.json()["id"]
    # The stored source file lives inside the scan dir only.
    assert (data_dir / "scans" / scan_id / "source.xyz").exists()
    assert not (data_dir.parent / "etc" / "evil.xyz").exists()
    # The filename must not escape the scan dir when reused as a name.
    assert r.json()["filename"] == evil  # kept as metadata only


def test_upload_duplicate_names_create_distinct_scans(client: TestClient) -> None:
    ids = []
    for i in range(2):
        r = client.post(
            "/api/scans",
            files={"file": (f"dup{i}.xyz", _xyz_bytes(50, seed=i), "text/plain")},
            data={"name": "Dup"},
        )
        assert r.status_code == 202
        ids.append(r.json()["id"])
    assert ids[0] != ids[1]
    names = [m["name"] for m in client.get("/api/scans").json()]
    assert names.count("Dup") == 2


def test_clients_cannot_choose_a_server_file_as_segmentation_weights(
    client: TestClient, done_scan: str, tmp_path
) -> None:
    for path in ("/etc/passwd", str(tmp_path / "weights.pt")):
        r = client.post(f"/api/scans/{done_scan}/analyze", json={"segmentation_weights": path})
        assert r.status_code == 400
        assert r.json()["detail"]["error"]["code"] == "invalid_config"
        assert path not in r.text
        r = client.post(
            "/api/scans",
            files={"file": ("a.xyz", _xyz_bytes(10), "text/plain")},
            data={"config": json.dumps({"segmentation_weights": path})},
        )
        assert r.status_code == 400
        assert r.json()["detail"]["error"]["code"] == "invalid_config"
    # the defaults from /api/config/defaults (null: the server decides) can be sent back
    defaults = client.get("/api/config/defaults").json()
    assert defaults["segmentation_weights"] is None
    r = client.post(f"/api/scans/{done_scan}/analyze", json=defaults)
    assert r.status_code == 202, r.text


def test_upload_invalid_config_rejected_400(client: TestClient, tmp_path) -> None:
    r = client.post(
        "/api/scans",
        files={"file": ("a.xyz", _xyz_bytes(10), "text/plain")},
        data={"config": json.dumps({"section_interval": 0})},
    )
    assert r.status_code == 400
    assert r.json()["detail"]["error"]["code"] == "invalid_config"
    assert list((tmp_path / "scans").glob("*")) == []


def test_pending_capacity_rejects_new_jobs_and_duplicate_reanalysis(client, monkeypatch) -> None:
    from threading import BoundedSemaphore, Event

    from trenchtwin.api import _app

    ready, release = Event(), Event()
    run = _app._run_analysis

    def pause_job(scan_id, config):
        ready.set()
        if release.wait(5):
            run(scan_id, config)

    monkeypatch.setattr(_app, "_JOB_SLOTS", BoundedSemaphore(1))
    monkeypatch.setattr(_app, "_run_analysis", pause_job)
    first = client.post("/api/scans/demo", json={"scenario": "basic"})
    assert first.status_code == 202
    scan_id = first.json()["id"]
    try:
        assert ready.wait(5)
        busy = client.post("/api/scans/demo", json={"scenario": "basic"})
        assert busy.status_code == 429
        assert busy.json()["detail"]["error"]["code"] == "analysis_busy"
        duplicate = client.post(f"/api/scans/{scan_id}/analyze", json={})
        assert duplicate.status_code == 409
        assert duplicate.json()["detail"]["error"]["code"] == "scan_busy"
    finally:
        release.set()

    for _ in range(100):
        detail = client.get(f"/api/scans/{scan_id}").json()
        if detail["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert detail["status"] == "done"


def test_scan_capacity_rejects_a_new_scan_without_evicting(
    client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "_MAX_SCANS", 1, raising=False)
    first = client.post("/api/scans/demo", json={"scenario": "empty"})
    assert first.status_code == 202
    scan_id = first.json()["id"]

    second = client.post("/api/scans", files={"file": ("a.xyz", _xyz_bytes(10))})
    assert second.status_code == 429
    assert second.json()["detail"]["error"]["code"] == "scan_capacity"
    assert list((tmp_path / "scans").iterdir()) == [tmp_path / "scans" / scan_id]


# ---------------------------------------------------------------------------
# Reanalyze endpoint
# ---------------------------------------------------------------------------


def test_reanalyze_success(client: TestClient, done_scan: str) -> None:
    r = client.post(f"/api/scans/{done_scan}/analyze", json={"voxel_size": 0.03})
    assert r.status_code == 202
    assert r.json()["status"] == "processing"
    for _ in range(50):
        meta = client.get(f"/api/scans/{done_scan}").json()
        if meta["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert meta["status"] == "done", meta.get("error")
    assert meta["metrics"]["depth_mean_m"] == pytest.approx(1.5, abs=0.2)


def test_done_summary_has_card_metrics(client: TestClient) -> None:
    """The scan cards need max depth, top width and QA counts without the full analysis."""
    r = client.post("/api/scans/demo", json={"scenario": "basic"})
    assert r.status_code == 202, r.text
    scan_id = r.json()["id"]
    for _ in range(300):
        meta = client.get(f"/api/scans/{scan_id}").json()
        if meta["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert meta["status"] == "done", meta.get("error")
    metrics, geometry = meta["metrics"], meta["analysis"]["geometry"]
    assert metrics["depth_max_m"] == pytest.approx(geometry["depth_max"])
    assert metrics["width_top_m"] == pytest.approx(geometry["width_top"])
    assert metrics["depth_max_m"] >= metrics["depth_mean_m"]
    assert metrics["pipe_fitting_skipped"] is False
    counts = metrics["qa_counts"]
    assert set(counts) == {"pass", "warn", "fail"}
    assert sum(counts.values()) == len(meta["analysis"]["qa"])
    for status in ("pass", "warn", "fail"):
        assert counts[status] == sum(c["status"] == status for c in meta["analysis"]["qa"])
    # The list endpoint carries the same summary.
    listed = next(s for s in client.get("/api/scans").json() if s["id"] == scan_id)
    assert listed["metrics"] == metrics


def test_reanalyze_empty_body_uses_defaults(client: TestClient, done_scan: str) -> None:
    r = client.post(f"/api/scans/{done_scan}/analyze", json={})
    assert r.status_code == 202


def test_reanalyze_invalid_config_wrong_type_400(client: TestClient, done_scan: str) -> None:
    r = client.post(f"/api/scans/{done_scan}/analyze", json={"voxel_size": "big"})
    assert r.status_code == 400
    body = r.json()["detail"]["error"]
    assert body["code"] == "invalid_config"
    assert body["message"]


def test_reanalyze_invalid_config_out_of_range_400(client: TestClient, done_scan: str) -> None:
    for bad in ({"voxel_size": -1.0}, {"section_interval": 0}, {"utility_min_radius": -0.1}):
        r = client.post(f"/api/scans/{done_scan}/analyze", json=bad)
        assert r.status_code == 400, bad
        assert r.json()["detail"]["error"]["code"] == "invalid_config"


def test_reanalyze_unknown_scan_404(client: TestClient) -> None:
    r = client.post("/api/scans/0000000000/analyze", json={})
    assert r.status_code == 404
    assert r.json()["detail"]["error"]["code"] == "scan_not_found"


# ---------------------------------------------------------------------------
# DELETE endpoint
# ---------------------------------------------------------------------------


def test_delete_unknown_scan_404(client: TestClient) -> None:
    r = client.request("DELETE", "/api/scans/0000000000")
    assert r.status_code == 404


def test_delete_invalid_id_404(client: TestClient) -> None:
    r = client.request("DELETE", "/api/scans/not-a-valid-id!!")
    assert r.status_code == 404


def test_delete_scan_mid_analysis(client: TestClient) -> None:
    """A scan stuck in 'processing' can be deleted; its files are removed."""
    scan_id = store.new_id()
    store.scan_dir(scan_id).mkdir(parents=True)
    store.save_meta(scan_id, {"id": scan_id, "name": "WIP", "status": "processing"})
    r = client.request("DELETE", f"/api/scans/{scan_id}")
    assert r.status_code == 204
    assert not store.scan_dir(scan_id).exists()
    assert client.get(f"/api/scans/{scan_id}").status_code == 404


# ---------------------------------------------------------------------------
# GET /section edge cases
# ---------------------------------------------------------------------------


def test_section_unknown_scan_404(client: TestClient) -> None:
    r = client.get("/api/scans/0000000000/section", params={"station": 0.0})
    assert r.status_code == 404


def test_section_scan_not_ready_409(client: TestClient) -> None:
    scan_id = store.new_id()
    store.scan_dir(scan_id).mkdir(parents=True)
    store.save_meta(scan_id, {"id": scan_id, "status": "processing"})
    r = client.get(f"/api/scans/{scan_id}/section", params={"station": 0.0})
    assert r.status_code == 409
    assert r.json()["detail"]["error"]["code"] == "scan_not_ready"


def test_section_station_out_of_range_returns_closest(client: TestClient, done_scan: str) -> None:
    """Stations outside the trench clamp to the nearest available section."""
    data = client.get(f"/api/scans/{done_scan}").json()["analysis"]
    stations = [s["station"] for s in data["geometry"]["sections"]]
    for probe, expected in ((1000.0, max(stations)), (-1000.0, min(stations))):
        r = client.get(f"/api/scans/{done_scan}/section", params={"station": probe})
        assert r.status_code == 200
        assert r.json()["station"] == pytest.approx(expected, abs=0.5)


def test_section_analysis_data_missing_409(client: TestClient, done_scan: str) -> None:
    (store.scan_dir(done_scan) / "analysis.json").unlink()
    r = client.get(f"/api/scans/{done_scan}/section", params={"station": 5.0})
    assert r.status_code == 409
    assert r.json()["detail"]["error"]["code"] == "scan_not_ready"


def test_section_no_sections_404(client: TestClient, done_scan: str) -> None:
    p = store.scan_dir(done_scan) / "analysis.json"
    data = json.loads(p.read_text())
    data["geometry"]["sections"] = []
    p.write_text(json.dumps(data))
    r = client.get(f"/api/scans/{done_scan}/section", params={"station": 5.0})
    assert r.status_code == 404
    assert r.json()["detail"]["error"]["code"] == "export_not_found"


# ---------------------------------------------------------------------------
# Other lookup/points edge cases
# ---------------------------------------------------------------------------


def test_get_scan_invalid_id_404(client: TestClient) -> None:
    assert client.get("/api/scans/zzz").status_code == 404


def test_points_not_ready_409(client: TestClient) -> None:
    scan_id = store.new_id()
    store.scan_dir(scan_id).mkdir(parents=True)
    store.save_meta(scan_id, {"id": scan_id, "status": "queued"})
    r = client.get(f"/api/scans/{scan_id}/points")
    assert r.status_code == 409


def test_points_unknown_scan_404(client: TestClient) -> None:
    assert client.get("/api/scans/0000000000/points").status_code == 404


# ---------------------------------------------------------------------------
# Content-Disposition sanitization
# ---------------------------------------------------------------------------


def test_export_filename_sanitized(client: TestClient, done_scan: str) -> None:
    meta = store.load_meta(done_scan)
    assert meta is not None
    meta["name"] = 'we"ird\\name; hack.xyz'
    store.save_meta(done_scan, meta)
    r = client.get(f"/api/scans/{done_scan}/exports/report.html")
    assert r.status_code == 200
    cd = r.headers["content-disposition"]
    assert "\r" not in cd
    assert "\n" not in cd
    m = re.search(r'filename="([^"]*)"', cd)
    assert m is not None, cd
    inner = m.group(1)
    # No stray quotes, separators or control chars inside the filename token.
    assert '"' not in inner
    assert all(c.isalnum() or c in "._-" for c in inner)


# ---------------------------------------------------------------------------
# Store atomicity / robustness
# ---------------------------------------------------------------------------


def test_store_roundtrip(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    scan_id = store.new_id()
    assert store.valid_id(scan_id)
    assert not store.valid_id("../../etc/passwd")
    assert not store.valid_id("XYZ")

    meta = {"id": scan_id, "name": "RT", "status": "queued"}
    store.save_meta(scan_id, meta)
    assert store.load_meta(scan_id) == meta

    rng = np.random.default_rng(3)
    from trenchtwin.model import PointCloud

    cloud = PointCloud(
        xyz=rng.uniform(0, 1, (10, 3)),
        offset=np.zeros(3),
        crs="EPSG:25830",
        intensity=rng.uniform(0, 1, 10),
    )
    store.save_cloud_npz(scan_id, cloud)
    loaded = store.load_cloud_npz(scan_id)
    assert loaded is not None
    np.testing.assert_allclose(loaded.xyz, cloud.xyz)

    labels = rng.integers(0, 4, 10).astype(np.uint8)
    store.save_labels(scan_id, labels)
    np.testing.assert_array_equal(store.load_labels(scan_id), labels)

    analysis = {"frame": {"u": [1, 0, 0]}}
    store.save_analysis_json(scan_id, analysis)
    assert store.load_analysis_json(scan_id) == analysis

    # list_scans roundtrip and cleanup
    assert [m["id"] for m in store.list_scans()] == [scan_id]
    assert store.delete_scan(scan_id)
    assert not store.delete_scan(scan_id)
    assert store.load_meta(scan_id) is None
    assert store.load_cloud_npz(scan_id) is None
    assert store.load_labels(scan_id) is None
    assert store.load_analysis_json(scan_id) is None


def test_store_corrupt_files_return_none(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    scan_id = store.new_id()
    d = store.scan_dir(scan_id)
    d.mkdir(parents=True)
    (d / "meta.json").write_text("{not json")
    (d / "analysis.json").write_text("[truncated")
    (d / "cloud.npz").write_bytes(b"PK\x03\x04garbage-not-a-zip")
    assert store.load_meta(scan_id) is None
    assert store.load_analysis_json(scan_id) is None
    assert store.load_cloud_npz(scan_id) is None
    # A corrupt meta must not break listing either.
    assert store.list_scans() == []


def test_store_list_scans_skips_dirs_without_meta(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    (tmp_path / "scans" / "deadbeef00").mkdir(parents=True)  # no meta.json
    (tmp_path / "scans" / "loose_file.txt").write_text("not a dir")
    assert store.list_scans() == []


def test_store_max_upload_bytes_default() -> None:
    assert store.max_upload_bytes() == store._MAX_MB * 1024 * 1024


def test_exports_render_off_the_event_loop(client: TestClient) -> None:
    """PDF/DXF rendering takes 50-300 ms: a sync endpoint runs in the thread pool."""
    import inspect

    (route,) = [
        r
        for r in client.app.routes
        if getattr(r, "path", "") == "/api/scans/{scan_id}/exports/{export_name}"
    ]
    assert not inspect.iscoroutinefunction(route.endpoint)


@pytest.mark.parametrize(
    ("name", "title"),
    [("Graben A&B.ply", "Graben A&B"), ("Musterstr. 12", "Musterstr. 12"), ("scan.LAZ", "scan")],
)
def test_documents_are_titled_without_the_file_suffix(
    client: TestClient, done_scan: str, name: str, title: str
) -> None:
    meta = store.load_meta(done_scan)
    assert meta is not None
    meta["name"] = name
    store.save_meta(done_scan, meta)
    dxf = client.get(f"/api/scans/{done_scan}/exports/drawing.dxf").text
    assert f"TRENCHTWIN AS-BUILT - {title}\n" in dxf
    html = client.get(f"/api/scans/{done_scan}/exports/report.html").text
    assert f"<title>TrenchTwin — {title.replace('&', '&amp;')}</title>" in html
    pdf = client.get(f"/api/scans/{done_scan}/exports/report.pdf").content
    raw = re.search(rb"/Title \(((?:\\.|[^\\)])*)\)", pdf)
    assert raw is not None

    def octal(m: re.Match[bytes]) -> bytes:
        return bytes([int(m.group(1), 8)]) if m.group(1)[:1].isdigit() else m.group(1)

    text = re.sub(rb"\\([0-7]{1,3}|.)", octal, raw.group(1))
    shown = text[2:].decode("utf-16-be") if text.startswith(b"\xfe\xff") else text.decode("cp1252")
    assert shown == title
