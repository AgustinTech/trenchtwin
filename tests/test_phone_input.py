"""Phone scans through the CLI and the API: up axis and units options, plausibility checks,
OBJ uploads and the messages users see when a file or a result is unusable."""

from __future__ import annotations

import io
import json
import re
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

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
            ({"depth_mean": 0.0}, "depth could not be measured"),
            ({"depth_mean": float("nan")}, "depth could not be measured"),
        ],
    )
    def test_absurd_measurements_become_errors(self, reference, change, needle) -> None:
        with pytest.raises(ImplausibleScanError, match=needle):
            check_geometry(replace(reference.geometry, **change), PlausibilityLimits())

    def test_settled_settings_are_not_blamed(self, reference) -> None:
        # Units and up axis given or detected with high confidence: a missing depth is a depth
        # the analysis could not measure, not a reason to change settings that are right.
        empty = replace(reference.geometry, depth_mean=0.0)
        with pytest.raises(ImplausibleScanError) as exc:
            check_geometry(empty, PlausibilityLimits(), settled=("units", "up_axis"))
        message = str(exc.value)
        assert message.startswith("The trench depth could not be measured: no cross-section")
        assert "could not tell them from the walls and pipes" in message
        assert "units" not in message
        assert "up axis" not in message
        shallow = replace(reference.geometry, depth_mean=0.01)
        with pytest.raises(ImplausibleScanError, match=r"only 1\.0 cm deep") as exc:
            check_geometry(shallow, PlausibilityLimits(), settled=("units", "up_axis"))
        assert "--units" not in str(exc.value)

    @pytest.mark.parametrize(
        ("settled", "units_hint", "up_hint"),
        [((), True, True), (("units",), False, True), (("up_axis",), True, False)],
    )
    def test_only_doubtful_settings_are_suggested(
        self, reference, settled, units_hint, up_hint
    ) -> None:
        for change in ({"depth_mean": 0.0}, {"depth_mean": 40.0}):
            with pytest.raises(ImplausibleScanError) as exc:
                check_geometry(
                    replace(reference.geometry, **change), PlausibilityLimits(), settled=settled
                )
            assert ("--units" in str(exc.value)) is units_hint
            assert ("--up-axis" in str(exc.value)) is up_hint

    def test_building_pit_needs_settled_units(self, reference) -> None:
        # A 1.2 x 1.0 x 1.0 m pit in mm read as cm: 12 m long, 10 m wide, 10 m deep.
        pit = replace(reference.geometry, length=12.0, width_top=10.0, depth_mean=10.0)
        with pytest.raises(ImplausibleScanError, match="building pit") as exc:
            check_geometry(pit, PlausibilityLimits(), settled=("up_axis",))
        assert "--units" in str(exc.value)
        check_geometry(pit, PlausibilityLimits(), settled=("units",))  # given: taken as real
        deep_narrow = replace(reference.geometry, width_top=2.0, depth_mean=8.0)
        check_geometry(deep_narrow, PlausibilityLimits())  # a deep sewer trench is plausible

    @pytest.mark.parametrize("bad", [("unit",), "units", ("units", "crs")])
    def test_unknown_settled_settings_are_refused(self, scene, bad) -> None:
        with pytest.raises(ValueError, match="settings"):
            analyze(PointCloud.from_world(scene[0]), settled=bad)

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
        # Millimetres given as metres: the scan is 1000x too large to look for its up axis,
        # and the message blames the units, not the up axis.
        assert re.search(r"Read as metres, the scan spans 1\d\.\d km", err), err
        assert "probably not in metres" in err
        assert "--units" in err
        assert "--up-axis" not in err
        assert not (tmp_path / "bad" / "analysis.json").exists()
        # With the up axis given too, the analysis' own size check says the same.
        with pytest.raises(SystemExit):
            main(["process", str(obj), "--out", str(tmp_path / "bad"), "--units=m", "--up-axis=y"])
        err = capsys.readouterr().err
        assert "Analysis failed: The scan spans" in err
        assert "--units" in err

    def test_negative_axes_parse(self, tmp_path, scene, capsys) -> None:
        from trenchtwin.cli import main

        xyz = tmp_path / "scan.xyz"
        np.savetxt(xyz, scene[0] @ rotation_to_z(axis_vector("-y")), fmt="%.4f")
        main(["process", str(xyz), "--out", str(tmp_path / "out"), "--up-axis=-y"])
        assert "up -y (as given)" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("options", "shown"),
        [
            (["--up-axis", "+y"], "up +y (as given)"),  # as describe() prints it
            (["--up-axis=+y"], "up +y (as given)"),
            (["--up-axis", "Y", "--units", "MM"], "units mm (as given)"),
        ],
    )
    def test_printed_spellings_are_accepted(self, tmp_path, scene, options, shown, capsys) -> None:
        from trenchtwin.cli import main

        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        main(["process", str(obj), "--out", str(tmp_path / "out"), *options])
        assert shown in capsys.readouterr().out

    def test_negative_axis_without_equals_sign(self, tmp_path, scene, capsys) -> None:
        from trenchtwin.cli import main

        xyz = tmp_path / "scan.xyz"
        np.savetxt(xyz, scene[0] @ rotation_to_z(axis_vector("-y")), fmt="%.4f")
        main(["process", str(xyz), "--up-axis", "-y", "--out", str(tmp_path / "out")])
        assert "up -y (as given)" in capsys.readouterr().out

    def test_input_warnings_reach_the_analysis(self, tmp_path, scene, capsys) -> None:
        # A scan tilted away from every coordinate axis: up is the ground normal, and the
        # result says so in analysis.json, not only on the terminal.
        from trenchtwin.cli import main

        tilt = Rotation.from_rotvec(np.radians(30.0) * np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0))
        xyz = tmp_path / "tilted.xyz"
        np.savetxt(xyz, scene[0] @ tilt.as_matrix().T, fmt="%.4f")
        main(["process", str(xyz), "--out", str(tmp_path / "out")])
        assert "not aligned with a coordinate axis" in capsys.readouterr().err
        warnings = json.loads((tmp_path / "out" / "analysis.json").read_text())["warnings"]
        assert any("not aligned with a coordinate axis" in w for w in warnings)

    def test_settled_settings_are_passed_to_the_analysis(
        self, tmp_path, scene, monkeypatch
    ) -> None:
        import trenchtwin.core
        from trenchtwin.cli import main

        seen: dict = {}

        def fake(cloud, config=None, **kwargs):
            seen.update(kwargs)
            raise trenchtwin.core.AnalysisError("stop here")

        monkeypatch.setattr(trenchtwin.core, "analyze", fake)
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        with pytest.raises(SystemExit):
            main(["process", str(obj), "--out", str(tmp_path / "out")])
        assert seen["settled"] == ("up_axis", "units")
        with pytest.raises(SystemExit):
            main(["process", str(obj), "--out", str(tmp_path / "out"), "--units=mm"])
        assert set(seen["settled"]) == {"up_axis", "units"}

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
        ("fields", "expected"),
        [
            ({"up_axis": "+y"}, ("y", "explicit")),  # as the API reports it back
            ({"up_axis": " Y ", "units": "MM"}, ("y", "explicit")),
        ],
    )
    def test_reported_spellings_are_accepted(
        self, client, tmp_path, scene, fields, expected
    ) -> None:
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        r = client.post(
            "/api/scans",
            files={"file": ("scan.obj", obj.read_bytes(), "text/plain")},
            data=fields,
        )
        assert r.status_code == 202, r.text
        meta = r.json()["input"]
        assert (meta["up_axis"], meta["up_method"]) == ("+" + expected[0], expected[1])
        assert meta["units"] == "mm"

    def test_input_warnings_reach_the_analysis(self, client, tmp_path, scene) -> None:
        tilt = Rotation.from_rotvec(np.radians(30.0) * np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0))
        xyz = tmp_path / "tilted.xyz"
        np.savetxt(xyz, scene[0] @ tilt.as_matrix().T, fmt="%.4f")
        r = client.post(
            "/api/scans", files={"file": ("tilted.xyz", xyz.read_bytes(), "text/plain")}
        )
        assert r.status_code == 202, r.text
        assert any("not aligned" in w for w in r.json()["input"]["warnings"])
        done = _wait(client, r.json()["id"])
        assert done["status"] == "done", done["error"]
        assert any("not aligned" in w for w in done["analysis"]["warnings"])

    def test_settled_settings_are_passed_to_the_analysis(
        self, client, monkeypatch, tmp_path, scene
    ) -> None:
        import trenchtwin.core

        seen: dict = {}

        def fake(cloud, config=None, **kwargs):
            seen.update(kwargs)
            raise trenchtwin.core.AnalysisError("stop here")

        monkeypatch.setattr(trenchtwin.core, "analyze", fake)
        obj = _phone_obj(tmp_path / "scan.obj", scene[0])
        r = client.post("/api/scans", files={"file": ("scan.obj", obj.read_bytes(), "text/plain")})
        assert r.json()["input"]["settled"] == ["up_axis", "units"]
        assert _wait(client, r.json()["id"])["error"] == "stop here"
        assert list(seen["settled"]) == ["up_axis", "units"]

    def test_store_keeps_only_readable_suffixes(self, client, tmp_path) -> None:
        assert store.save_source(tmp_path, io.BytesIO(b"v 0 0 0\n"), ".obj").name == "source.obj"
        for bad in (".exe", ".OBJ", "", "/../x"):
            with pytest.raises(ValueError, match="Unsupported source suffix"):
                store.save_source(tmp_path, io.BytesIO(b""), bad)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["source.obj"]

    def test_up_axis_ambiguity_names_the_field(self, client, tmp_path) -> None:
        rng = np.random.default_rng(5)
        a, h = rng.uniform(0.0, 6.0, 20_000), rng.uniform(0.0, 3.0, 20_000)
        corner = np.vstack(
            [np.column_stack([a, np.zeros_like(a), h]), np.column_stack([np.zeros_like(a), a, h])]
        )
        xyz = tmp_path / "corner.xyz"
        np.savetxt(xyz, corner + rng.normal(0.0, 0.003, corner.shape), fmt="%.4f")
        r = client.post(
            "/api/scans",
            files={"file": ("corner.xyz", xyz.read_bytes(), "text/plain")},
            data={"units": "m"},
        )
        assert r.status_code == 422, r.text
        error = r.json()["detail"]["error"]
        assert (error["code"], error["field"]) == ("ambiguous_scan", "up_axis")
        assert "up_axis" in error["message"]
        assert _stored_scans() == []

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
        # Too large to detect the up axis in: refused at once, naming the field to set.
        assert r.status_code == 422, r.text
        error = r.json()["detail"]["error"]
        assert (error["code"], error["field"]) == ("ambiguous_scan", "units")
        assert "probably not in metres" in error["message"]
        assert "could not be read" not in error["message"]  # it was read; the units are wrong
        assert _stored_scans() == []
        # With the up axis given, the upload is stored and the analysis fails clearly.
        r = client.post(
            "/api/scans",
            files={"file": ("scan.obj", obj.read_bytes(), "text/plain")},
            data={"units": "m", "up_axis": "y"},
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
