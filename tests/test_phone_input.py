"""Phone scans through the CLI and the API: up axis and units options, plausibility checks,
OBJ uploads and the messages users see when a file or a result is unusable."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial import Delaunay

from trenchtwin.api import _store as store
from trenchtwin.api._app import create_app
from trenchtwin.core import (
    AnalysisError,
    ImplausibleScanError,
    PlausibilityLimits,
    analyze,
)
from trenchtwin.core._plausibility import check_geometry
from trenchtwin.io import axis_vector, rotation_to_z
from trenchtwin.model import Analysis, FloatArray, PointCloud
from trenchtwin.synthetic import generate_trench


@pytest.fixture(scope="module")
def scene() -> tuple[FloatArray, dict]:
    cloud, truth = generate_trench(
        length=6.0, width=0.9, depth=1.2, density=700.0, yaw_deg=30.0, seed=31
    )
    return cloud.world, truth


@pytest.fixture(scope="module")
def reference(scene) -> Analysis:
    return analyze(PointCloud.from_world(scene[0]))


def _phone_obj(path: Path, world: FloatArray, scale: float = 1000.0) -> Path:
    """An ARKit-style OBJ mesh: y up, here in millimetres, with faces and normals."""
    xyz = (world @ rotation_to_z(axis_vector("y"))) * scale
    faces = Delaunay(world[:, :2]).simplices + 1
    with path.open("w") as f:
        f.write("# Scaniverse-like export\no Mesh\n")
        np.savetxt(f, xyz, fmt="v %.4f %.4f %.4f")
        f.write("vn 0 1 0\n")
        np.savetxt(f, faces, fmt="f %d//1 %d//1 %d//1")
    return path


# ── Plausibility ─────────────────────────────────────────────────────────────


class TestPlausibility:
    def test_millimetres_read_as_metres_are_rejected(self, scene) -> None:
        with pytest.raises(ImplausibleScanError, match=r"spans 1\d\.\d km.*millimetres.*--units"):
            analyze(PointCloud.from_world(scene[0] * 1000.0))

    def test_metres_read_as_millimetres_are_rejected(self, scene) -> None:
        with pytest.raises(ImplausibleScanError, match=r"spans only 1\.\d cm.*smaller units"):
            analyze(PointCloud.from_world(scene[0] * 0.001))

    def test_it_is_an_analysis_error(self) -> None:
        # Callers that handle AnalysisError (CLI, API) show the message as is.
        assert issubclass(ImplausibleScanError, AnalysisError)

    @pytest.mark.parametrize(
        ("change", "needle"),
        [
            ({"length": 10_000.0}, "10.0 km long"),
            ({"width_top": 35.0}, "35.0 m wide"),
            ({"depth_mean": 40.0}, "40.0 m deep"),
            ({"depth_mean": 0.001}, "only 1.0 mm deep"),
            ({"depth_mean": 0.0}, "no measurable depth"),
            ({"depth_mean": float("nan")}, "no measurable depth"),
        ],
    )
    def test_absurd_measurements_become_errors(self, reference, change, needle) -> None:
        with pytest.raises(ImplausibleScanError, match=needle):
            check_geometry(replace(reference.geometry, **change), PlausibilityLimits())

    def test_real_measurements_pass(self, reference, scene) -> None:
        check_geometry(reference.geometry, PlausibilityLimits())
        assert reference.geometry.depth_mean == pytest.approx(scene[1]["depth"], abs=0.05)

    def test_limits_none_disables_the_checks(self, scene) -> None:
        huge = PointCloud.from_world(scene[0] * 1000.0)  # millimetres taken as metres
        result = analyze(huge, limits=None)
        with pytest.raises(ImplausibleScanError):  # a result, but not a measurement
            check_geometry(result.geometry, PlausibilityLimits())


# ── CLI ──────────────────────────────────────────────────────────────────────


class TestCli:
    def test_phone_obj_in_millimetres_measures_like_the_original(
        self, tmp_path, scene, reference, capsys
    ) -> None:
        from trenchtwin.cli import main

        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        main(["process", str(obj), "--out", str(tmp_path / "out")])
        captured = capsys.readouterr()
        assert "up +y (detected, confidence" in captured.out
        assert "units mm (detected, confidence 1.00)" in captured.out
        assert "Warning" not in captured.err
        data = json.loads((tmp_path / "out" / "analysis.json").read_text())
        geometry = data["geometry"]
        assert geometry["length"] == pytest.approx(reference.geometry.length, abs=0.01)
        assert geometry["depth_mean"] == pytest.approx(reference.geometry.depth_mean, abs=0.01)
        assert geometry["volume"] == pytest.approx(reference.geometry.volume, rel=0.01)

    def test_explicit_options_are_applied_and_wrong_units_fail_clearly(
        self, tmp_path, scene, capsys
    ) -> None:
        from trenchtwin.cli import main

        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        main(["process", str(obj), "--out", str(tmp_path / "ok"), "--up-axis", "y"])
        assert "up +y (as given)" in capsys.readouterr().out
        with pytest.raises(SystemExit) as exc:
            main(["process", str(obj), "--out", str(tmp_path / "bad"), "--units", "m"])
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert "Analysis failed: The scan spans" in err
        assert "--units" in err
        assert not (tmp_path / "bad" / "analysis.json").exists()

    def test_negative_axes_parse(self, tmp_path, scene, capsys) -> None:
        from trenchtwin.cli import main

        xyz = tmp_path / "scan.xyz"
        np.savetxt(xyz, scene[0] @ rotation_to_z(axis_vector("-y")), fmt="%.4f")
        main(["process", str(xyz), "--out", str(tmp_path / "out"), "--up-axis=-y"])
        assert "up -y (as given)" in capsys.readouterr().out

    @pytest.mark.parametrize("option", [["--units", "km"], ["--up-axis", "w"]])
    def test_unknown_choices_exit_2(self, tmp_path, option, capsys) -> None:
        from trenchtwin.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["process", str(tmp_path / "scan.ply"), *option])
        assert exc.value.code == 2
        assert "invalid choice" in capsys.readouterr().err

    def test_unreadable_file_names_the_problem(self, tmp_path, capsys) -> None:
        from trenchtwin.cli import main

        ply = tmp_path / "scan.ply"
        ply.write_bytes(
            b"ply\nformat binary_little_endian 1.0\nelement vertex 1000\n"
            b"property float x\nproperty float y\nproperty float z\nend_header\n" + bytes(100)
        )
        with pytest.raises(SystemExit) as exc:
            main(["process", str(ply), "--out", str(tmp_path / "out")])
        assert exc.value.code == 1
        err = capsys.readouterr().err
        assert "truncated" in err
        assert "Traceback" not in err


# ── API ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path) -> TestClient:
    monkeypatch.setattr(store, "_DATA_DIR", tmp_path)
    return TestClient(create_app())


def _wait(client: TestClient, scan_id: str) -> dict:
    for _ in range(200):
        meta = client.get(f"/api/scans/{scan_id}").json()
        if meta["status"] in ("done", "failed"):
            return meta
        time.sleep(0.05)
    raise AssertionError("analysis did not finish")


def _stored_scans() -> list[Path]:
    return list((store._DATA_DIR / "scans").glob("*"))


class TestApi:
    def test_obj_upload_detects_up_axis_and_units(self, client, tmp_path, scene, reference) -> None:
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        r = client.post(
            "/api/scans", files={"file": ("Scan 3.obj", obj.read_bytes(), "text/plain")}
        )
        assert r.status_code == 202, r.text
        meta = r.json()
        assert meta["input"]["up_axis"] == "+y"
        assert (meta["input"]["units"], meta["input"]["units_method"]) == ("mm", "geometry")
        assert meta["input"]["warnings"] == []
        done = _wait(client, meta["id"])
        assert done["status"] == "done", done["error"]
        assert done["metrics"]["depth_mean_m"] == pytest.approx(
            reference.geometry.depth_mean, abs=0.01
        )

    def test_explicit_fields_are_applied(self, client, tmp_path, scene) -> None:
        obj = _phone_obj(tmp_path / "scan.obj", scene[0], scale=100.0)
        r = client.post(
            "/api/scans",
            files={"file": ("scan.obj", obj.read_bytes(), "text/plain")},
            data={"up_axis": "y", "units": "cm"},
        )
        assert r.status_code == 202, r.text
        meta = r.json()["input"]
        assert (meta["up_method"], meta["units"], meta["units_method"]) == (
            "explicit",
            "cm",
            "explicit",
        )

    @pytest.mark.parametrize(
        ("field", "value"), [("up_axis", "up"), ("units", "km"), ("crs", "EPSG:0")]
    )
    def test_invalid_fields_are_rejected_before_storing(
        self, client, tmp_path, scene, field, value
    ) -> None:
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        r = client.post(
            "/api/scans",
            files={"file": ("scan.obj", obj.read_bytes(), "text/plain")},
            data={field: value},
        )
        assert r.status_code == 400
        assert f"'{field}'" in r.text if field != "crs" else "invalid_crs" in r.text
        assert _stored_scans() == []

    def test_unreadable_file_gets_the_readers_message_and_is_not_kept(self, client) -> None:
        r = client.post(
            "/api/scans", files={"file": ("scan.obj", b"# no vertices\nf 1 2 3\n", "text/plain")}
        )
        assert r.status_code == 422
        message = r.json()["detail"]["error"]["message"]
        assert "The OBJ file has no vertices" in message
        assert _stored_scans() == []

    def test_implausible_scan_fails_with_a_clear_message(self, client, tmp_path, scene) -> None:
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])  # millimetres ...
        r = client.post(
            "/api/scans",
            files={"file": ("scan.obj", obj.read_bytes(), "text/plain")},
            data={"units": "m"},  # ... declared as metres
        )
        assert r.status_code == 202, r.text
        done = _wait(client, r.json()["id"])
        assert done["status"] == "failed"
        assert "units" in done["error"]
        assert "km" in done["error"]

    def test_internal_errors_do_not_leak(self, client, monkeypatch, tmp_path, scene) -> None:
        import trenchtwin.core

        def boom(*args, **kwargs):
            raise RuntimeError("/srv/secret/path/scan.npz exploded")

        monkeypatch.setattr(trenchtwin.core, "analyze", boom)
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        r = client.post("/api/scans", files={"file": ("scan.obj", obj.read_bytes(), "text/plain")})
        done = _wait(client, r.json()["id"])
        assert done["status"] == "failed"
        assert done["error"] == "The analysis failed because of an internal error."
