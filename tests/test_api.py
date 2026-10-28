"""Tests for the FastAPI service (trenchtwin.api)."""
from __future__ import annotations

import asyncio
import io
import json
import tempfile
import uuid
from pathlib import Path

import ezdxf
import numpy as np
import pytest
from fastapi.testclient import TestClient

from trenchtwin import api
from trenchtwin.io import load_cloud, save_ply
from trenchtwin.models import (
    Measurements,
    PointCloud,
    QAReport,
    Trench,
    TwinResult,
)
from trenchtwin.pipeline import process
from trenchtwin.synthetic import default_scene

BOUNDARY = "trenchtwin-test-boundary"
UNKNOWN_ID = "11111111-2222-4333-8444-555555555555"


# --------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _module_store():
    """Give the whole module its own job store so tests never touch the global one."""
    with pytest.MonkeyPatch.context() as mp:
        store = api.JobStore(max_jobs=50)
        mp.setattr(api, "JOBS", store)
        yield store
        store.clear()


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch):
    """A fresh, small job store for a single test."""
    fresh = api.JobStore(max_jobs=3)
    monkeypatch.setattr(api, "JOBS", fresh)
    yield fresh
    fresh.clear()


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(api.app)


@pytest.fixture(scope="module")
def scene_ply(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, dict]:
    """The demo scene as PLY bytes together with its ground truth."""
    cloud, truth = default_scene(seed=0)
    path = tmp_path_factory.mktemp("scene") / "scene.ply"
    save_ply(cloud, path)
    return path.read_bytes(), truth


@pytest.fixture(scope="module")
def job(client: TestClient, scene_ply: tuple[bytes, dict]) -> dict:
    """One real end-to-end upload of the demo scene, shared by the download tests."""
    resp = client.post(
        "/v1/process", files={"file": ("trench_scan.ply", scene_ply[0], "application/octet-stream")}
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture(scope="module")
def tiny_ply(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """A valid but pipeline-irrelevant PLY (20 random points)."""
    pts = np.random.default_rng(0).normal(size=(20, 3))
    path = tmp_path_factory.mktemp("tiny") / "tiny.ply"
    save_ply(PointCloud(points=pts), path)
    return path.read_bytes()


def _fake_result() -> TwinResult:
    return TwinResult(
        cloud=PointCloud(points=np.zeros((1, 3))),
        trench=Trench(
            ground_z=0.0, floor_z=-1.0, width=1.0, length=5.0,
            centre_line=np.zeros((2, 3)), mask=np.ones(1, dtype=bool), depth=1.0,
        ),
        pipes=[],
        measurements=Measurements(
            length_m=5.0, mean_width_m=1.0, max_depth_m=1.0, mean_depth_m=1.0, volume_m3=5.0,
            n_pipes=0, pipe_diameters_mm=[], point_count=1,
        ),
        qa=QAReport(passed=True, issues=[]),
    )


@pytest.fixture
def fake_pipeline(monkeypatch: pytest.MonkeyPatch):
    """Replace the heavy pipeline and exporters so request-handling tests run in milliseconds.

    The real ``load_cloud`` is still used, so the uploaded bytes really go through the loader.
    """
    def fake_write(_result: TwinResult, directory: Path) -> dict[str, str]:
        for name, (file_name, _mt, _sfx) in api._ARTIFACTS.items():
            (directory / file_name).write_bytes(f"fake-{name}".encode())
        return {}

    monkeypatch.setattr(api, "process", lambda cloud: _fake_result())
    monkeypatch.setattr(api, "_write_deliverables", fake_write)


@pytest.fixture
def tmp_tempdir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect ``tempfile`` into ``tmp_path`` so leaked temporary files are detectable."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def _multipart_body(filename: str | bytes, payload: bytes, field: str = "file") -> bytes:
    name = filename if isinstance(filename, bytes) else filename.encode("utf-8")
    head = (
        f"--{BOUNDARY}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="'
    ).encode() + name + b'"\r\nContent-Type: application/octet-stream\r\n\r\n'
    return head + payload + f"\r\n--{BOUNDARY}--\r\n".encode()


def _post_raw(client: TestClient, body: bytes, content_type: str | None = None):
    ctype = content_type or f"multipart/form-data; boundary={BOUNDARY}"
    return client.post("/v1/process", content=body, headers={"content-type": ctype})


def _asgi_post(
    chunks: list[bytes], declared_length: int | None = None, chunked: bool = False
) -> tuple[int, int]:
    """Drive the app at ASGI level; return (status, number of body chunks the app consumed).

    ``chunked`` omits Content-Length (like a chunked transfer encoding), so only the byte
    counting during streaming can stop an oversized upload.
    """
    total = sum(len(c) for c in chunks)
    consumed = 0
    status = 0

    async def receive() -> dict:
        nonlocal consumed
        if consumed >= len(chunks):
            return {"type": "http.disconnect"}
        chunk = chunks[consumed]
        consumed += 1
        return {"type": "http.request", "body": chunk, "more_body": consumed < len(chunks)}

    async def send(message: dict) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]

    length = total if declared_length is None else declared_length
    length_header = [] if chunked else [(b"content-length", str(length).encode())]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/process",
        "raw_path": b"/v1/process",
        "query_string": b"",
        "root_path": "",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", f"multipart/form-data; boundary={BOUNDARY}".encode()),
            *length_header,
        ],
        "client": ("127.0.0.1", 5000),
        "server": ("testserver", 80),
    }
    asyncio.run(api.app(scope, receive, send))
    return status, consumed


# --------------------------------------------------------------------------------------
# Health, CORS
# --------------------------------------------------------------------------------------
def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_cors_allows_cross_origin_get(client: TestClient) -> None:
    resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert resp.headers["access-control-allow-origin"] == "*"


# --------------------------------------------------------------------------------------
# End to end with the real pipeline
# --------------------------------------------------------------------------------------
def test_process_default_scene(client: TestClient, job: dict, scene_ply: tuple[bytes, dict]) -> None:
    assert set(job) == {"job_id", "measurements", "qa"}
    assert str(uuid.UUID(job["job_id"])) == job["job_id"]

    truth = scene_ply[1]
    m = job["measurements"]
    assert m["point_count"] > 0
    # The same tolerances as tests/test_pipeline.py: the default scene has two pipes and a
    # tilted ground, so max depth is compared with the truth's max_depth_m (not the centre depth).
    assert m["length_m"] == pytest.approx(truth["length"], abs=0.1)
    assert m["mean_width_m"] == pytest.approx(truth["width"], abs=0.02)
    assert m["max_depth_m"] == pytest.approx(truth["max_depth_m"], abs=0.05)
    assert m["n_pipes"] == len(m["pipe_diameters_mm"]) == len(truth["pipes"]) == 2
    expected_dn = sorted(2000.0 * p["radius"] for p in truth["pipes"])
    assert sorted(m["pipe_diameters_mm"]) == pytest.approx(expected_dn, abs=5.0)
    assert isinstance(job["qa"]["passed"], bool)
    assert all({"code", "severity", "message"} <= set(i) for i in job["qa"]["issues"])


def test_job_summary_matches_upload_response(client: TestClient, job: dict) -> None:
    resp = client.get(f"/v1/jobs/{job['job_id']}")
    assert resp.status_code == 200
    assert resp.json() == job


def test_job_id_is_case_insensitive_but_otherwise_strict(client: TestClient, job: dict) -> None:
    upper = job["job_id"].upper()
    assert client.get(f"/v1/jobs/{upper}").status_code == 200
    # Not the canonical hyphenated form -> not a job id.
    assert client.get(f"/v1/jobs/{job['job_id'].replace('-', '')}").status_code == 404
    assert client.get(f"/v1/jobs/{{{job['job_id']}}}").status_code == 404
    assert client.get(f"/v1/jobs/urn:uuid:{job['job_id']}").status_code == 404


def test_download_dxf(client: TestClient, job: dict) -> None:
    resp = client.get(f"/v1/jobs/{job['job_id']}/dxf")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/dxf")
    assert ".dxf" in resp.headers["content-disposition"]
    doc = ezdxf.read(io.StringIO(resp.content.decode("utf-8", errors="replace")))
    layers = {layer.dxf.name for layer in doc.layers}
    assert {"TRENCH_OUTLINE", "PIPE_AXIS", "PIPE_OUTLINE", "DIMENSIONS", "TEXT"} <= layers


def test_download_geojson(client: TestClient, job: dict) -> None:
    resp = client.get(f"/v1/jobs/{job['job_id']}/geojson")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/geo+json")
    data = json.loads(resp.content)
    assert data["type"] == "FeatureCollection"
    kinds = [f["geometry"]["type"] for f in data["features"]]
    assert kinds.count("Polygon") >= 1
    assert kinds.count("LineString") == job["measurements"]["n_pipes"]


def test_download_report_pdf(client: TestClient, job: dict) -> None:
    resp = client.get(f"/v1/jobs/{job['job_id']}/report.pdf")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF")
    assert resp.headers["content-disposition"].startswith("attachment")


def test_download_viewer_bundle(client: TestClient, job: dict) -> None:
    resp = client.get(f"/v1/jobs/{job['job_id']}/viewer")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    data = resp.json()
    assert data["n_points"] > 0
    assert len(data["points"]) == 3 * data["n_points"]
    assert len(data["pipes"]) == job["measurements"]["n_pipes"]


def test_api_matches_direct_pipeline(job: dict, scene_ply: tuple[bytes, dict], tmp_path: Path) -> None:
    """The service must return exactly what process() computes for the same file."""
    path = tmp_path / "scene.ply"
    path.write_bytes(scene_ply[0])
    direct = process(load_cloud(path))
    assert job["measurements"] == json.loads(direct.measurements.model_dump_json())
    assert job["qa"] == json.loads(direct.qa.model_dump_json())


def test_upload_dir_removed_but_job_files_kept(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes, tmp_tempdir: Path
) -> None:
    resp = client.post("/v1/process", files={"file": ("a.ply", tiny_ply)})
    assert resp.status_code == 200
    names = sorted(p.name for p in tmp_tempdir.iterdir())
    assert len(names) == 1 and names[0].startswith("trenchtwin-job-")  # no upload dir left over


# --------------------------------------------------------------------------------------
# Unknown / malformed job ids
# --------------------------------------------------------------------------------------
ENDPOINT_SUFFIXES = ["", "/dxf", "/geojson", "/report.pdf", "/viewer"]


@pytest.mark.parametrize("suffix", ENDPOINT_SUFFIXES)
def test_unknown_job_is_404(client: TestClient, suffix: str) -> None:
    resp = client.get(f"/v1/jobs/{UNKNOWN_ID}{suffix}")
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "bad_id",
    [
        "not-a-uuid",
        "123",
        "0" * 32,
        "g" * 8 + UNKNOWN_ID[8:],
        UNKNOWN_ID + "0",
        "%00",
        "..%2F..%2Fetc%2Fpasswd",
        "%2e%2e",
        "x" * 5000,
        "\u0663" * 32,  # non-ASCII digits that int(..., 16) would accept
    ],
)
@pytest.mark.parametrize("suffix", ENDPOINT_SUFFIXES)
def test_malformed_job_id_is_404(client: TestClient, bad_id: str, suffix: str) -> None:
    resp = client.get(f"/v1/jobs/{bad_id}{suffix}")
    assert resp.status_code == 404


def test_job_id_with_slashes_never_reaches_filesystem(client: TestClient, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    resp = client.get(f"/v1/jobs/..%2F..%2F{secret.parent.name}%2Fsecret.txt/dxf")
    assert resp.status_code == 404
    assert b"top secret" not in resp.content


# --------------------------------------------------------------------------------------
# Request validation: extension, multipart shape, unreadable files
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename",
    ["scan.exe", "scan.ply.exe", "scan", "scan.", ".ply.", "scan.pdf", "archive.zip", "../x.sh"],
)
def test_unsupported_extension_is_400(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes,
    tmp_tempdir: Path, filename: str,
) -> None:
    resp = client.post("/v1/process", files={"file": (filename, tiny_ply)})
    assert resp.status_code == 400
    assert len(store) == 0
    assert list(tmp_tempdir.iterdir()) == []


@pytest.mark.parametrize("ext", sorted(api.ALLOWED_EXTENSIONS))
def test_allowed_extensions_reach_the_loader(
    client: TestClient, store: api.JobStore, monkeypatch: pytest.MonkeyPatch, ext: str
) -> None:
    seen: list[Path] = []

    def spy(path):
        seen.append(Path(path))
        raise ValueError("stop here")

    monkeypatch.setattr(api, "load_cloud", spy)
    resp = client.post("/v1/process", files={"file": (f"Scan{ext.upper()}", b"data")})
    assert resp.status_code == 422  # accepted (case-insensitive), then rejected by the loader
    assert seen and seen[0].suffix == ext


def test_missing_file_field_is_400(client: TestClient) -> None:
    resp = client.post("/v1/process", data={"note": "no file here"})
    assert resp.status_code == 400
    resp = client.post("/v1/process", files={"other": ("scan.ply", b"abc")})
    assert resp.status_code == 400


def test_non_multipart_request_is_400(client: TestClient) -> None:
    assert client.post("/v1/process", json={"file": "x"}).status_code == 400
    assert client.post("/v1/process", content=b"raw bytes").status_code == 400
    assert _post_raw(client, b"whatever", "multipart/form-data").status_code == 400  # no boundary


def test_empty_filename_is_400(client: TestClient) -> None:
    assert _post_raw(client, _multipart_body("", b"abc")).status_code == 400


def test_truncated_multipart_is_400(client: TestClient, tiny_ply: bytes) -> None:
    body = _multipart_body("a.ply", tiny_ply)
    truncated = body[: len(body) // 2]
    assert _post_raw(client, truncated).status_code == 400


def test_control_character_in_filename_is_400(client: TestClient, tiny_ply: bytes) -> None:
    assert _post_raw(client, _multipart_body(b"a.ply\x00.txt", tiny_ply)).status_code == 400
    assert _post_raw(client, _multipart_body(b"a\x07.ply", tiny_ply)).status_code == 400


def test_garbage_and_empty_files_are_422(
    client: TestClient, store: api.JobStore, tmp_tempdir: Path
) -> None:
    assert client.post("/v1/process", files={"file": ("a.ply", b"not a ply")}).status_code == 422
    assert client.post("/v1/process", files={"file": ("a.ply", b"")}).status_code == 422
    assert client.post("/v1/process", files={"file": ("a.xyz", b"")}).status_code == 422
    assert len(store) == 0
    assert list(tmp_tempdir.iterdir()) == []


def test_scan_without_trench_is_422(
    client: TestClient, store: api.JobStore, tiny_ply: bytes, tmp_tempdir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_trench(_cloud):
        raise ValueError("no trench found")

    monkeypatch.setattr(api, "process", no_trench)
    resp = client.post("/v1/process", files={"file": ("a.ply", tiny_ply)})
    assert resp.status_code == 422
    assert "no trench found" in resp.json()["detail"]
    assert len(store) == 0
    assert list(tmp_tempdir.iterdir()) == []


def test_flat_ground_xyz_is_rejected_by_the_real_pipeline(client: TestClient, store: api.JobStore) -> None:
    """A real (not mocked) scan with no trench: clean 422, never a 500."""
    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(0, 5, 3000), rng.uniform(0, 5, 3000), rng.normal(0, 0.002, 3000)])
    text = "\n".join(f"{x:.4f} {y:.4f} {z:.4f}" for x, y, z in pts).encode()
    resp = client.post("/v1/process", files={"file": ("flat.xyz", text)})
    assert resp.status_code == 422
    assert len(store) == 0


# --------------------------------------------------------------------------------------
# Path traversal in filenames
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "filename",
    [
        "../../../../tmp/pwned.ply",
        "..\\..\\pwned.ply",
        "/etc/passwd.ply",
        "C:\\Windows\\system32\\pwned.ply",
        "a/b/../../pwned.ply",
        "....//....//pwned.ply",
        "we ird;na\"me.ply",
        "\u202eylp.exe.ply",
        "pwned" + "a" * 200 + ".ply",
    ],
)
def test_filename_never_used_as_path(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes,
    tmp_tempdir: Path, monkeypatch: pytest.MonkeyPatch, filename: str,
) -> None:
    seen: list[Path] = []
    real_load = api.load_cloud

    def spy(path):
        seen.append(Path(path))
        return real_load(path)

    monkeypatch.setattr(api, "load_cloud", spy)
    resp = _post_raw(client, _multipart_body(filename.replace('"', "%22"), tiny_ply))
    assert resp.status_code == 200, resp.text

    (upload,) = seen
    assert upload.name == "upload.ply"
    assert upload.is_relative_to(tmp_tempdir)
    assert not upload.exists()  # removed after processing
    # Nothing named after the client's filename was created anywhere near the temp area.
    created = [p.name for p in tmp_tempdir.rglob("*")]
    assert not any("pwned" in n or "passwd" in n for n in created)
    assert not (tmp_tempdir.parent / "pwned.ply").exists()


def test_traversal_with_forbidden_extension_is_400(client: TestClient, tiny_ply: bytes) -> None:
    for name in ["../../evil.sh", "..\\..\\evil.exe", "/etc/cron.d/evil", "x.ply/../../evil.py"]:
        assert _post_raw(client, _multipart_body(name, tiny_ply)).status_code == 400, name


def test_uploads_stay_out_of_the_repo(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Path] = []
    real_load = api.load_cloud
    monkeypatch.setattr(api, "load_cloud", lambda p: (seen.append(Path(p)), real_load(p))[1])
    assert client.post("/v1/process", files={"file": ("a.ply", tiny_ply)}).status_code == 200
    repo = Path(api.__file__).resolve().parents[2]
    assert not seen[0].resolve().is_relative_to(repo)
    assert seen[0].resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())


# --------------------------------------------------------------------------------------
# Size limit (enforced while streaming)
# --------------------------------------------------------------------------------------
def test_default_upload_limit_is_200_mib() -> None:
    """The documented limit (docs/CONTRACT.md) must not drift; other tests monkeypatch the value."""
    assert api.MAX_UPLOAD_BYTES == 200 * 1024 * 1024


def test_oversize_upload_is_413(
    client: TestClient, store: api.JobStore, monkeypatch: pytest.MonkeyPatch, tmp_tempdir: Path
) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10_000)
    resp = client.post("/v1/process", files={"file": ("big.ply", b"x" * 50_000)})
    assert resp.status_code == 413
    assert len(store) == 0
    assert list(tmp_tempdir.iterdir()) == []


def test_upload_limit_boundary(
    client: TestClient, store: api.JobStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 5_000)
    at_limit = client.post("/v1/process", files={"file": ("a.ply", b"x" * 5_000)})
    over_limit = client.post("/v1/process", files={"file": ("a.ply", b"x" * 5_001)})
    assert at_limit.status_code == 422  # accepted by the size check, then not a valid PLY
    assert over_limit.status_code == 413


def test_oversize_upload_is_cut_off_while_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    limit = 100 * 1024
    chunk = 64 * 1024
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", limit)
    monkeypatch.setattr(api, "MULTIPART_OVERHEAD_BYTES", 1024)

    written = {"max": 0}
    real_flush = api._UploadCollector.flush

    async def spy_flush(self):
        await real_flush(self)
        written["max"] = max(written["max"], self.file_bytes)

    monkeypatch.setattr(api._UploadCollector, "flush", spy_flush)

    body = _multipart_body("big.ply", b"x" * (200 * chunk))  # ~12.5 MB, 200 chunks
    chunks = [body[i : i + chunk] for i in range(0, len(body), chunk)]
    status, consumed = _asgi_post(chunks, chunked=True)  # no Content-Length to precheck

    assert status == 413
    assert 1 <= consumed <= 4, f"app kept reading after the limit ({consumed} of {len(chunks)} chunks)"
    assert written["max"] <= limit  # bytes beyond the limit never reached the disk


def test_oversize_chunked_upload_through_test_client_is_413(
    client: TestClient, store: api.JobStore, monkeypatch: pytest.MonkeyPatch, tmp_tempdir: Path
) -> None:
    """Same via httpx with a generator body (chunked transfer, no Content-Length)."""
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 10_000)
    monkeypatch.setattr(api, "MULTIPART_OVERHEAD_BYTES", 1024)
    body = _multipart_body("big.ply", b"x" * 500_000)

    def gen():
        for i in range(0, len(body), 8192):
            yield body[i : i + 8192]

    resp = client.post(
        "/v1/process", content=gen(),
        headers={"content-type": f"multipart/form-data; boundary={BOUNDARY}"},
    )
    assert resp.status_code == 413
    assert len(store) == 0
    assert list(tmp_tempdir.iterdir()) == []


def test_content_length_over_limit_is_rejected_without_reading_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1000)
    monkeypatch.setattr(api, "MULTIPART_OVERHEAD_BYTES", 1000)
    status, consumed = _asgi_post([b"tiny body"], declared_length=10**12)
    assert status == 413
    assert consumed == 0


def test_body_with_huge_extra_field_is_413(
    client: TestClient, store: api.JobStore, monkeypatch: pytest.MonkeyPatch, tiny_ply: bytes
) -> None:
    """Junk outside the file part is bounded too (the whole body has a cap)."""
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 5_000)
    monkeypatch.setattr(api, "MULTIPART_OVERHEAD_BYTES", 2_000)
    resp = client.post(
        "/v1/process", files={"file": ("a.ply", tiny_ply)}, data={"junk": "j" * 50_000}
    )
    assert resp.status_code == 413
    assert len(store) == 0


# --------------------------------------------------------------------------------------
# Bounded job store
# --------------------------------------------------------------------------------------
def _fake_job(root: Path, n: int) -> api.Job:
    directory = root / f"job{n}"
    directory.mkdir()
    (directory / "x").write_text("x")
    return api.Job(
        job_id=str(uuid.uuid4()),
        measurements=_fake_result().measurements,
        qa=_fake_result().qa,
        directory=directory,
    )


def test_job_store_evicts_oldest_and_deletes_files(tmp_path: Path) -> None:
    jobs = api.JobStore(max_jobs=3)
    made = [_fake_job(tmp_path, i) for i in range(5)]
    for j in made:
        jobs.add(j)
    assert len(jobs) == 3
    assert [jobs.get(j.job_id) is not None for j in made] == [False, False, True, True, True]
    assert [j.directory.exists() for j in made] == [False, False, True, True, True]
    jobs.clear()
    assert len(jobs) == 0
    assert not any(j.directory.exists() for j in made)


def test_job_store_default_capacity_is_bounded() -> None:
    assert 1 <= api.MAX_JOBS <= 1000
    assert api.JobStore().max_jobs == api.MAX_JOBS


def test_endpoint_evicts_oldest_job(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes
) -> None:
    ids = []
    for _ in range(store.max_jobs + 2):
        resp = client.post("/v1/process", files={"file": ("a.ply", tiny_ply)})
        assert resp.status_code == 200
        ids.append(resp.json()["job_id"])
    assert len(set(ids)) == len(ids)
    assert len(store) == store.max_jobs

    for evicted in ids[:2]:
        assert client.get(f"/v1/jobs/{evicted}").status_code == 404
        assert client.get(f"/v1/jobs/{evicted}/dxf").status_code == 404
    for kept in ids[2:]:
        assert client.get(f"/v1/jobs/{kept}").status_code == 200
        assert client.get(f"/v1/jobs/{kept}/dxf").content == b"fake-dxf"


def test_evicted_job_directory_is_deleted(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes, tmp_tempdir: Path
) -> None:
    for _ in range(store.max_jobs + 3):
        assert client.post("/v1/process", files={"file": ("a.ply", tiny_ply)}).status_code == 200
    assert len(list(tmp_tempdir.iterdir())) == store.max_jobs


def test_lifespan_shutdown_removes_job_files(
    store: api.JobStore, fake_pipeline: None, tiny_ply: bytes, tmp_tempdir: Path
) -> None:
    with TestClient(api.app) as local:
        assert local.post("/v1/process", files={"file": ("a.ply", tiny_ply)}).status_code == 200
        assert len(list(tmp_tempdir.iterdir())) == 1
    assert list(tmp_tempdir.iterdir()) == []
    assert len(store) == 0


# --------------------------------------------------------------------------------------
# Deliverable failures are isolated
# --------------------------------------------------------------------------------------
def test_failed_deliverable_only_breaks_its_own_endpoint(
    client: TestClient, store: api.JobStore, tiny_ply: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a, **_k):
        raise RuntimeError("pdf backend exploded")

    monkeypatch.setattr(api, "process", lambda cloud: _fake_result())
    monkeypatch.setattr(api, "export_dxf", lambda r, p: Path(p).write_bytes(b"dxf"))
    monkeypatch.setattr(api, "export_geojson", lambda r, p: Path(p).write_bytes(b"{}"))
    monkeypatch.setattr(api, "export_viewer_bundle", lambda r, d: (Path(d) / "viewer_data.json").write_text("{}"))
    monkeypatch.setattr(api, "build_pdf", boom)

    resp = client.post("/v1/process", files={"file": ("a.ply", tiny_ply)})
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]
    assert client.get(f"/v1/jobs/{job_id}/dxf").content == b"dxf"
    assert client.get(f"/v1/jobs/{job_id}/geojson").content == b"{}"
    assert client.get(f"/v1/jobs/{job_id}/viewer").status_code == 200
    failed = client.get(f"/v1/jobs/{job_id}/report.pdf")
    assert failed.status_code == 500
    assert "exploded" not in failed.text  # internal error text is not leaked


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt])
def test_create_job_removes_its_directory_when_writing_deliverables_fails(
    fake_pipeline: None,
    tiny_ply: bytes,
    tmp_tempdir: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_type: type[BaseException],
) -> None:
    """A crash (or Ctrl-C) while writing the deliverables must not leak the job directory."""
    seen: list[Path] = []

    def partial_write(_result: TwinResult, directory: Path) -> dict[str, str]:
        seen.append(directory)
        (directory / "trench.dxf").write_bytes(b"half written")
        raise exc_type("disk full")

    monkeypatch.setattr(api, "_write_deliverables", partial_write)
    upload = tmp_tempdir / "upload.ply"
    upload.write_bytes(tiny_ply)

    with pytest.raises(exc_type):
        api._create_job(upload)

    assert len(seen) == 1
    assert not seen[0].exists()
    assert [p.name for p in tmp_tempdir.iterdir()] == ["upload.ply"]


def test_download_after_files_vanished_is_404(
    client: TestClient, store: api.JobStore, fake_pipeline: None, tiny_ply: bytes
) -> None:
    job_id = client.post("/v1/process", files={"file": ("a.ply", tiny_ply)}).json()["job_id"]
    (store.get(job_id).directory / "trench.dxf").unlink()
    assert client.get(f"/v1/jobs/{job_id}/dxf").status_code == 404
