"""Smoke tests for benchmarks/run_benchmark.py (a tiny grid only; the full run takes minutes)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from trenchtwin.models import PointCloud
from trenchtwin.synthetic import generate_trench

_SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "run_benchmark.py"
_spec = importlib.util.spec_from_file_location("run_benchmark", _SCRIPT)
assert _spec is not None and _spec.loader is not None
bench = importlib.util.module_from_spec(_spec)
sys.modules["run_benchmark"] = bench  # dataclasses look the module up by name
_spec.loader.exec_module(bench)


@pytest.fixture(scope="module")
def smoke():
    """One real run of the quick grid (2 scenes, about 1 s)."""
    results = bench.run_benchmark(bench.QUICK_CONFIG)
    return results, bench.render_markdown(results)


def _truth_pipe(offset: float, z: float = -1.4, radius: float = 0.055) -> dict:
    """True pipe along +x at lateral offset ``offset`` (lateral = +y)."""
    return {
        "radius": radius,
        "axis_point": np.array([5.0, offset, z]),
        "direction": np.array([1.0, 0.0, 0.0]),
        "start": np.array([0.0, offset, z]),
        "end": np.array([10.0, offset, z]),
    }


def _detected(offset: float, z: float = -1.4) -> SimpleNamespace:
    return SimpleNamespace(axis_point=np.array([4.7, offset, z]))


def test_config_counts():
    cfg = bench.Config()
    assert cfg.n_conditions == 3 * 4 * 3 * 5
    assert cfg.n_scenes == cfg.n_conditions * cfg.seeds
    assert cfg.noise == (0.002, 0.005, 0.01)
    assert bench.QUICK_CONFIG.n_scenes == 2


@pytest.mark.parametrize("n_pipes", [0, 1, 2, 3, 4])
def test_pipe_layouts_fit_the_trench(n_pipes):
    for seed in range(8):
        pipes = bench.build_pipes(n_pipes, 1.5, seed)
        assert len(pipes) == n_pipes
        # generate_trench validates fit and non-intersection
        _, truth = generate_trench(width=1.2, depth=1.5, pipes=pipes, density=200.0, seed=seed)
        assert len(truth["pipes"]) == n_pipes


def test_build_pipes_is_deterministic_and_rejects_bad_count():
    assert bench.build_pipes(3, 1.5, 11) == bench.build_pipes(3, 1.5, 11)
    assert bench.build_pipes(3, 1.5, 11) != bench.build_pipes(3, 1.5, 12)
    with pytest.raises(ValueError):
        bench.build_pipes(9, 1.5, 0)


def test_match_pipes_pairs_optimally_and_reports_misses():
    truth = [_truth_pipe(-0.3), _truth_pipe(0.3)]
    # detections listed in the opposite order of the true pipes
    pairs, missed, false = bench.match_pipes(truth, [_detected(0.31), _detected(-0.29)])
    assert pairs == [(0, 1), (1, 0)]
    assert missed == [] and false == []

    pairs, missed, false = bench.match_pipes(truth, [_detected(-0.29), _detected(0.0, z=-0.9)])
    assert pairs == [(0, 0)]
    assert missed == [1] and false == [1]


def test_match_pipes_respects_gate_and_empty_inputs():
    truth = [_truth_pipe(0.0)]
    assert bench.match_pipes(truth, [_detected(0.2)]) == ([], [0], [0])
    assert bench.match_pipes(truth, [_detected(0.2)], gate=0.5)[0] == [(0, 0)]
    assert bench.match_pipes([], [_detected(0.0)]) == ([], [], [0])
    assert bench.match_pipes(truth, []) == ([], [0], [])


def test_stats_use_absolute_values_and_keep_the_bias():
    st = bench._stats([-2.0, 1.0, 3.0])
    assert st["n"] == 3
    assert st["mean"] == pytest.approx(2.0)
    assert st["max"] == pytest.approx(3.0)
    assert st["bias"] == pytest.approx(2.0 / 3.0)
    assert 2.0 < st["p95"] <= 3.0
    assert bench._stats([]) is None


def test_summarise_counts_rates_and_failure_modes():
    ok = {
        "success": True, "trench_ok": True, "failure_modes": [], "n_pipes_truth": 2,
        "n_pipes_matched": 2, "n_pipes_false": 0, "depth_err_m": 0.01, "width_err_m": -0.02,
        "length_err_m": 0.0, "volume_err_m3": 0.1, "volume_net_err_m3": 0.2, "runtime_s": 0.3,
        "pipe_radius_err_m": [0.001, -0.002], "pipe_lateral_err_m": [0.0, 0.01],
        "pipe_height_err_m": [0.0, 0.0],
    }
    bad = dict(ok) | {
        "success": False, "failure_modes": ["pipe_missed", "pipe_false"], "n_pipes_matched": 1,
        "n_pipes_false": 1, "pipe_radius_err_m": [0.01], "pipe_lateral_err_m": [0.02],
        "pipe_height_err_m": [0.0],
    }
    s = bench.summarise([ok, bad])
    assert s["n"] == 2
    assert s["success_rate"] == 0.5
    assert s["trench_ok_rate"] == 1.0
    assert s["pipe_recall"] == pytest.approx(3 / 4)
    assert s["false_pipes"] == 1
    assert s["failure_modes"] == {"pipe_missed": 1, "pipe_false": 1}
    assert s["radius"]["n"] == 3
    assert s["depth"]["mean"] == pytest.approx(0.01)
    assert bench.summarise([ok])["pipe_recall"] == 1.0
    assert bench.summarise([])["success_rate"] is None


def test_evaluate_scene_records_exception_as_failure():
    _, truth = generate_trench(pipes=[], density=200.0, seed=0)
    empty = PointCloud(points=np.zeros((0, 3)))
    rec = bench.evaluate_scene(empty, truth, seed=0)
    assert rec["success"] is False
    assert rec["failure_modes"] == ["exception"]
    assert rec["error"].startswith("ValueError")
    assert rec["depth_err_m"] is None
    assert rec["n_pipes_truth"] == 0


def test_smoke_run_structure(smoke):
    res, _ = smoke
    assert set(res) == {
        "meta", "config", "overall", "failure_modes", "by_factor", "conditions", "scenes"
    }
    assert len(res["scenes"]) == 2 and len(res["conditions"]) == 2
    assert set(res["by_factor"]) == {"noise", "yaw", "tilt", "pipes"}
    assert set(res["by_factor"]["pipes"]) == {"0", "2"}
    assert res["config"]["n_scenes"] == 2
    json.dumps(res, allow_nan=False)  # strictly JSON-serialisable


def test_smoke_run_numbers_are_sane(smoke):
    res, _ = smoke
    o = res["overall"]
    assert o["success_rate"] == 1.0
    assert o["pipe_recall"] == 1.0
    assert o["false_pipes"] == 0
    for scene in res["scenes"]:
        assert scene["error"] is None
        assert abs(scene["depth_err_m"]) < 0.05
        assert abs(scene["width_err_m"]) < 0.05
        assert all(abs(e) < 0.02 for e in scene["pipe_radius_err_m"])
        assert all(abs(e) < 0.05 for e in scene["pipe_lateral_err_m"])
        assert 0.0 < scene["runtime_s"] < 30.0
    # volume is judged against the gross excavation (pipes not subtracted), so the error against
    # the net volume is larger exactly when pipes are present
    with_pipes = next(s for s in res["scenes"] if s["n_pipes_truth"] == 2)
    assert abs(with_pipes["volume_net_err_m3"]) > abs(with_pipes["volume_err_m3"])


def test_report_has_all_sections_and_tables(smoke):
    _, md = smoke
    for heading in (
        "# TrenchTwin accuracy benchmark", "## Summary", "## Setup", "## Method", "## Results",
        "### Overall", "### By noise level", "### By trench yaw", "### By ground tilt",
        "### By number of pipes", "### Grid cells with failures", "### Every grid cell",
        "## Limitations",
    ):
        assert heading in md
    for column in ("Depth [mm]", "Width [mm]", "Length [mm]", "Volume [m3]", "Radius [mm]",
                   "Lateral [mm]", "Runtime [s]", "Success", "Pipe recall"):
        assert column in md
    limitations = md.split("## Limitations")[1].lower()
    assert "synthetic" in limitations and "occlusion" in limitations
    assert md.endswith("\n")


def test_report_lists_failures(monkeypatch):
    def fake(cloud, truth, seed):
        return bench._failed_record(truth, 0.1, ValueError("boom"))

    monkeypatch.setattr(bench, "evaluate_scene", fake)
    monkeypatch.setattr(bench, "_warm_up", lambda: None)
    cfg = bench.Config(noise=(0.005,), yaw=(0.0,), tilt=(0.0,), pipes=(0, 1), seeds=2)
    res = bench.run_benchmark(cfg)
    assert res["overall"]["success_rate"] == 0.0
    assert res["failure_modes"] == {"exception": 4}
    md = bench.render_markdown(res)
    assert "4 scenes failed" in md
    assert "None: every scene" not in md
    assert "exception x2" in md


def test_main_writes_both_files(tmp_path):
    md, js = tmp_path / "out" / "BENCH.md", tmp_path / "out" / "results.json"
    code = bench.main(["--quick", "--quiet", "--md", str(md), "--json", str(js)])
    assert code == 0
    assert md.read_text(encoding="utf-8").startswith("# TrenchTwin accuracy benchmark")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["overall"]["n"] == 2


def test_quick_run_does_not_touch_default_outputs(tmp_path, monkeypatch, capsys):
    default_md, default_js = tmp_path / "BENCHMARK.md", tmp_path / "results.json"
    monkeypatch.setattr(bench, "DEFAULT_MD", default_md)
    monkeypatch.setattr(bench, "DEFAULT_JSON", default_js)
    assert bench.main(["--quick", "--quiet", "--pipes", "0", "--seeds", "1"]) == 0
    assert not default_md.exists() and not default_js.exists()
    assert "1 scenes" in capsys.readouterr().out


def test_invalid_arguments_are_rejected():
    with pytest.raises(SystemExit):
        bench.main(["--quick", "--seeds", "0"])
    with pytest.raises(SystemExit):
        bench.main(["--bogus"])
