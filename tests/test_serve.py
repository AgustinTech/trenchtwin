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


def _wait_done(client: TestClient, scan_id: str) -> str:
    deadline = time.monotonic() + 60
    while (status := client.get(f"/api/scans/{scan_id}").json()["status"]) not in (
        "done",
        "failed",
    ):
        assert time.monotonic() < deadline, "analysis did not finish"
        time.sleep(0.05)
    return str(status)


def test_serve_segmentation_weights_reach_every_analysis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = pytest.importorskip("torch")
    from trenchtwin.api._app import SEGMENTATION_WEIGHTS_ENV
    from trenchtwin.core import _segnet
    from trenchtwin.model import Label

    torch.manual_seed(0)
    net = _segnet.SegNet()
    with torch.no_grad():  # a network that marks every point as utility
        net.head[-1].bias.zero_()
        net.head[-1].bias[list(_segnet.UTILITY_CLASSES)] = 20.0
    weights = tmp_path / "model.pt"
    torch.save(net.state_dict(), weights)
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path / "default")
    monkeypatch.setenv(SEGMENTATION_WEIGHTS_ENV, "")  # restored after the test, whatever serve sets
    started: list[Any] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append(app))

    cli.main(
        ["serve", "--data-dir", str(tmp_path / "data"), "--segmentation-weights", str(weights)]
    )

    client = TestClient(started[0])
    r = client.post("/api/scans/demo", json={"scenario": "basic"})
    assert r.status_code == 202, r.text
    scan_id = r.json()["id"]
    assert _wait_done(client, scan_id) == "done"
    labels = store.load_labels(scan_id)
    assert labels is not None
    assert (labels == Label.UTILITY).all()


def test_serve_refuses_a_missing_segmentation_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: pytest.fail("server started"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--segmentation-weights", str(tmp_path / "missing.pt")])
    assert exc.value.code == 2
    assert "No segmentation model" in capsys.readouterr().err
