"""Tests for the accuracy benchmark module (bench.py)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from trenchtwin import bench

SMALL_SCENE = {
    "name": "tiny",
    "length": 5.0,
    "width": 1.0,
    "depth": 1.2,
    "yaw_deg": 17.0,
    "tilt_deg": 2.0,
    "density": 800.0,
    "seed": 0,
}


def test_run_scene_passes_on_small_scene() -> None:
    r = bench._run_scene(SMALL_SCENE)
    assert r.name == "tiny"
    assert r.pipes_expected >= 1
    assert r.pipes_detected >= r.pipes_expected
    assert r.length_err_m <= bench.TOL_LENGTH_M
    assert r.depth_err_m <= bench.TOL_DEPTH_M
    assert r.width_err_m <= bench.TOL_WIDTH_M
    assert r.volume_err_pct <= bench.TOL_VOLUME_PCT
    assert r.pipe_pos_err_m is not None
    assert r.pipe_pos_err_m <= bench.TOL_PIPE_POS_M
    assert r.pipe_rad_err_mm is not None
    assert r.pipe_rad_err_mm <= bench.TOL_PIPE_RAD_MM
    assert r.time_ms >= 0.0
    assert r.passed is True


def test_run_scene_fails_when_pipes_are_missed(monkeypatch: pytest.MonkeyPatch) -> None:
    import trenchtwin.core as core

    real_analyze = core.analyze

    def fake_analyze(cloud, config):
        result = real_analyze(cloud, config)
        # Drop all detected utilities -> pipes_detected < expected -> must fail
        return dataclasses.replace(result, utilities=[])

    # _run_scene does ``from trenchtwin.core import analyze`` at call time,
    # so patching the module attribute is enough.
    monkeypatch.setattr(core, "analyze", fake_analyze)
    r = bench._run_scene(SMALL_SCENE)
    assert r.pipes_detected == 0
    assert r.pipes_expected >= 1
    assert r.passed is False


def test_ascii_and_markdown_tables_render() -> None:
    r = bench.SceneResult(
        name="tiny",
        length_err_m=0.01,
        depth_err_m=0.01,
        width_err_m=0.01,
        volume_err_pct=1.0,
        pipes_expected=1,
        pipes_detected=1,
        pipe_pos_err_m=0.01,
        pipe_rad_err_mm=1.0,
        time_ms=123.0,
        passed=True,
    )
    table = bench._ascii_table([r])
    assert "Overall: PASS" in table
    assert "tiny" in table
    assert "1/1" in table
    md = bench._markdown_table([r])
    assert "| tiny |" in md
    assert "**Overall: PASS" in md


def test_main_writes_json_and_exits_by_pass(tmp_path) -> None:
    out_json = tmp_path / "bench.json"
    with pytest.raises(SystemExit) as exc:
        bench.main(["--json", str(out_json)])
    code = exc.value.code
    assert isinstance(code, int)
    results = json.loads(out_json.read_text())
    assert len(results) == len(bench.SCENES)
    assert all(r["name"] for r in results)
    # Exit code must agree with the recorded pass/fail flags
    assert code == (0 if all(r["passed"] for r in results) else 1)


@pytest.mark.slow
def test_full_benchmark_all_scenes_pass() -> None:
    results = bench.run_benchmark()
    assert len(results) == len(bench.SCENES)
    assert all(r.passed for r in results)
