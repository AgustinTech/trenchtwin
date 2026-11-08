"""``trenchtwin serve``: the options reach the server it starts."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from trenchtwin import cli
from trenchtwin.api import _store as store


def test_serve_data_dir_moves_the_scan_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--data-dir must take effect although the store module is imported before parsing."""
    # Both are restored after the test, whatever serve sets.
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path / "default")
    monkeypatch.delenv("TRENCHTWIN_DATA_DIR", raising=False)
    started: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append((app, kw)))

    data_dir = tmp_path / "chosen"
    cli.main(["serve", "--data-dir", str(data_dir), "--port", "8999"])

    ((app, kw),) = started
    assert kw["port"] == 8999
    client = TestClient(app)
    r = client.post("/api/scans/demo", json={"scenario": "basic"})
    assert r.status_code == 202, r.text
    scan_id = r.json()["id"]
    deadline = time.monotonic() + 30
    while client.get(f"/api/scans/{scan_id}").json()["status"] not in ("done", "failed"):
        assert time.monotonic() < deadline, "analysis did not finish"
        time.sleep(0.05)
    assert (data_dir / "scans" / scan_id / "meta.json").is_file()
    assert not (tmp_path / "default").exists()
