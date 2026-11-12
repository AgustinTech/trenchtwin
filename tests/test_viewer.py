"""Server-side contract of the web viewer.

The viewer is static HTML/JS served by the API. These tests pin what it relies
on: upload limits it validates against, the formats it offers (OBJ included),
every asset it loads being served from the package (it must work offline), and
the pure geometry/upload helpers in ``viewer/js`` (run with Node when present).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from trenchtwin.api import _store as store
from trenchtwin.api._app import create_app
from trenchtwin.io import READ_SUFFIXES, Y_UP_TO_Z_UP
from trenchtwin.synthetic import generate_trench

VIEWER = Path(__file__).resolve().parents[1] / "src" / "trenchtwin" / "viewer"
JS_TESTS = Path(__file__).resolve().parent / "viewer"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    return TestClient(create_app())


def _wait_done(client: TestClient, scan_id: str, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while True:
        meta = client.get(f"/api/scans/{scan_id}").json()
        if meta["status"] in ("done", "failed") or time.monotonic() > deadline:
            return meta
        time.sleep(0.05)


# ---------------------------------------------------------------------------
# Upload limits the viewer validates against
# ---------------------------------------------------------------------------


def test_limits_reports_readable_formats_and_size(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(store, "_MAX_MB", 37)
    r = client.get("/api/limits")
    assert r.status_code == 200
    body = r.json()
    assert body == {"formats": list(READ_SUFFIXES), "max_upload_mb": 37}
    assert {".obj", ".ply", ".las"} <= set(body["formats"])


def test_upload_rejects_what_limits_do_not_list(client: TestClient) -> None:
    r = client.post("/api/scans", files={"file": ("scan.e57", b"\x00" * 64, "x/y")})
    assert r.status_code == 415
    err = r.json()["detail"]["error"]
    assert err["code"] == "unsupported_format"
    # The message names the accepted formats so the viewer can show it verbatim.
    assert all(f in err["message"] for f in (".ply", ".las", ".obj"))


def test_upload_obj_phone_scan_is_analysed_z_up(client: TestClient) -> None:
    """A y-up OBJ (phone app export) is accepted and converted to z-up."""
    depth = 1.2
    cloud, _ = generate_trench(length=5.0, width=1.0, depth=depth, density=600.0, seed=11)
    y_up = cloud.world @ Y_UP_TO_Z_UP  # inverse of the reader's rotation (orthonormal)
    obj = "".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in y_up).encode()

    r = client.post("/api/scans", files={"file": ("phone.obj", obj, "text/plain")})
    assert r.status_code == 202, r.text
    meta = _wait_done(client, r.json()["id"])
    assert meta["status"] == "done", meta.get("error")
    assert meta["n_points"] == len(cloud)
    # Wrong up axis would make the "trench" a vertical slab: depth would be off by metres.
    assert meta["metrics"]["depth_mean_m"] == pytest.approx(depth, abs=0.05)


# ---------------------------------------------------------------------------
# Download buttons: every one works, and every documented export has one
# ---------------------------------------------------------------------------

# Other encodings of the classified cloud the viewer offers as PLY (LAS needs laspy).
_EXPORTS_NOT_OFFERED = {"classified.las", "classified.laz"}


def _viewer_export_rows() -> list[tuple[str, str, str, str]]:
    """(file name, title, format, description) per row of EXPORTS in viewer/js/panels.js."""
    panels_js = (VIEWER / "js" / "panels.js").read_text()
    block = re.search(r"export const EXPORTS = \[(.*?)\n\];", panels_js, re.S)
    assert block, "EXPORTS list not found in viewer/js/panels.js"
    row = re.compile(r"\['([\w.]+)', '([^']+)', '([^']+)', '([^']+)'\]")
    lines = [ln.strip() for ln in block.group(1).splitlines() if ln.strip()]
    rows = [m.groups() for m in map(row.fullmatch, (ln.rstrip(",") for ln in lines)) if m]
    assert len(rows) == len(lines), f"unparsed EXPORTS rows: {lines}"
    return rows


def _viewer_export_names() -> list[str]:
    return [name for name, *_ in _viewer_export_rows()]


def _documented_export_names() -> set[str]:
    api_md = (Path(__file__).resolve().parents[1] / "docs" / "api.md").read_text()
    table = re.search(r"### Export names\n\n(.*?)\n\n", api_md, re.S)
    assert table, "export table not found in docs/api.md"
    rows = [line.split("|")[1] for line in table.group(1).splitlines()[2:]]
    return {name for cell in rows for name in re.findall(r"`([\w.]+)`", cell)}


def test_viewer_download_buttons_are_served(client: TestClient) -> None:
    names = _viewer_export_names()
    assert len(names) == len(set(names)) >= 8
    r = client.post("/api/scans/demo", json={"scenario": "basic"})
    assert r.status_code == 202, r.text
    scan_id = r.json()["id"]
    assert _wait_done(client, scan_id)["status"] == "done"
    for name in names:
        resp = client.get(f"/api/scans/{scan_id}/exports/{name}")
        assert resp.status_code == 200, f"{name}: {resp.status_code} {resp.text[:200]}"
        assert resp.headers["content-disposition"].startswith("attachment"), name
        assert resp.content, name


def test_viewer_offers_every_documented_export() -> None:
    """A new export in docs/api.md needs a download button (or a reason not to have one)."""
    documented = _documented_export_names()
    assert {"report.html", "drawing.dxf", "classified.ply"} <= documented
    missing = documented - set(_viewer_export_names()) - _EXPORTS_NOT_OFFERED
    assert not missing, f"add these to EXPORTS in viewer/js/panels.js: {sorted(missing)}"


def test_viewer_export_sheet_puts_the_report_first() -> None:
    """The Export sheet: report first, then plain rows that each say what the file is for."""
    rows = _viewer_export_rows()
    assert [name for name, *_ in rows[:2]] == ["report.html", "report.pdf"]
    assert len(rows) == 9
    for name, title, fmt, description in rows:
        assert title, name
        assert fmt, name
        assert description, name
        # Plain copy: sentence case, no trailing full stop, no API wording.
        assert description[0].isupper(), description
        assert not description.endswith("."), description
        assert "/api" not in description, description
        assert "GET" not in description, description
        assert fmt.lower() in name.lower() or (fmt, name) == ("GeoJSON", "trench.geojson"), name


# ---------------------------------------------------------------------------
# Static assets: everything the viewer loads is served locally (offline)
# ---------------------------------------------------------------------------

# Module specifiers only: `import … from '…'`, `export … from '…'`, `import '…'` and
# `import('…')`. Not any quoted word after "import" (e.g. icon('import', 32)).
_IMPORT_RE = re.compile(
    r"""^\s*(?:import|export)\b[^'";]*?\bfrom\s*['"]([^'"]+)['"]"""
    r"""|^\s*import\s*['"]([^'"]+)['"]"""
    r"""|\bimport\(\s*['"]([^'"]+)['"]\s*\)""",
    re.M,
)


def _module_specs(text: str) -> list[str]:
    return [next(g for g in groups if g) for groups in _IMPORT_RE.findall(text)]


def _viewer_sources() -> list[Path]:
    return sorted(p for p in VIEWER.rglob("*") if p.suffix in {".html", ".js", ".css"})


def test_viewer_has_no_remote_dependencies() -> None:
    remote = re.compile(r"""(?:src|href)\s*=\s*['"]https?://|import[^;]*['"]https?://""")
    offenders = [
        str(p.relative_to(VIEWER)) for p in _viewer_sources() if remote.search(p.read_text())
    ]
    assert offenders == []


def test_viewer_modules_resolve_to_packaged_files(client: TestClient) -> None:
    """Every relative module import in the viewer's own JS is served with a JS type."""
    own = [p for p in _viewer_sources() if p.suffix == ".js" and "vendor" not in p.parts]
    assert own, "viewer/js modules missing"
    assert "./core.js" in _module_specs((VIEWER / "js" / "panels.js").read_text())
    for src in own:
        for spec in _module_specs(src.read_text()):
            if not spec.startswith("."):
                assert spec in {"three"} or spec.startswith("three/addons/"), spec
                continue
            target = (src.parent / spec).resolve()
            assert target.is_file(), f"{src.name} imports missing {spec}"
            url = "/" + target.relative_to(VIEWER).as_posix()
            r = client.get(url)
            assert r.status_code == 200, url
            assert "javascript" in r.headers["content-type"], url


def test_index_import_map_targets_are_served(client: TestClient) -> None:
    html = client.get("/").text
    targets = re.findall(r':\s*"(\./(?:vendor|js)/[^"]+)"', html)
    assert "./vendor/three/three.module.min.js" in targets
    for t in targets:
        path = t[1:]
        if path.endswith("/"):
            path += "controls/OrbitControls.js"
        r = client.get(path)
        assert r.status_code == 200, path
    # The entry module and stylesheets are local files too.
    for ref in re.findall(r'(?:src|href)="(\./[^"?]+\.(?:js|css)(?:\?[^"]+)?)"', html):
        assert client.get(ref[1:]).status_code == 200, ref


def test_index_declares_inline_favicon(client: TestClient) -> None:
    """No /favicon.ico request, so no 404 in the browser console."""
    html = client.get("/").text
    assert re.search(r'<link rel="icon" href="data:image/svg\+xml', html)


def test_surface_is_served_only_for_completed_scans(client: TestClient) -> None:
    scan_id = "abcdef0123"
    url = f"/api/scans/{scan_id}/surface.ply"
    assert client.get(url).status_code == 404
    store.save_meta(scan_id, {"id": scan_id, "status": "processing"})
    surface = store.scan_dir(scan_id) / "surface.ply"
    ply = b"ply\nformat binary_little_endian 1.0\nend_header\n"
    surface.write_bytes(ply)
    assert client.get(url).status_code == 404
    store.save_meta(scan_id, {"id": scan_id, "status": "done"})
    assert client.get(f"/api/scans/{scan_id}").json()["has_surface"] is True
    assert client.get(url).content == ply
    surface.unlink()
    assert client.get(url).status_code == 404


@pytest.mark.parametrize("url", ["/", "/styles.css", "/js/app.js"])
def test_viewer_assets_revalidate_on_reload(client: TestClient, url: str) -> None:
    first = client.get(url)
    assert first.headers.get("cache-control") == "no-cache"
    second = client.get(url, headers={"If-None-Match": first.headers["etag"]})
    assert second.status_code == 304


# ---------------------------------------------------------------------------
# Pure viewer logic (geometry, section slicing, upload validation) under Node
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_viewer_js_unit_tests(tmp_path: Path, sample_analysis_builder) -> None:
    """Node unit tests, plus a contract test on analysis JSON exactly as the API serves it.

    Two fixtures: the hand-built sample (frame origin at station 0) and a real
    pipeline run (frame origin at the trench centre), so the viewer's station
    mapping is checked against both conventions.
    """
    from trenchtwin.core import analyze
    from trenchtwin.export import analysis_to_dict
    from trenchtwin.synthetic import default_scene

    fixtures = []
    real_cloud, _ = default_scene()
    for name, analysis in (
        ("sample", sample_analysis_builder()),
        ("pipeline", analyze(real_cloud)),
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(analysis_to_dict(analysis, include_labels=False)))
        fixtures.append(str(path))

    files = sorted(str(p) for p in JS_TESTS.glob("*.test.mjs"))
    assert files, "no viewer JS tests found"
    proc = subprocess.run(
        ["node", "--test", "--test-reporter=tap", *files],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**os.environ, "TT_ANALYSIS_FIXTURES": os.pathsep.join(fixtures)},
    )
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    # The contract test must have run, not been skipped.
    result = [ln for ln in proc.stdout.splitlines() if ln.startswith("ok ") and "contract:" in ln]
    assert len(result) == 1
    assert "# SKIP" not in result[0]
