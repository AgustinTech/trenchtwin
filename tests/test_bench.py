"""Tests for the accuracy benchmark module (bench.py)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from trenchtwin import bench
from trenchtwin.io import write_cloud
from trenchtwin.model import PointCloud
from trenchtwin.synthetic import LABEL_PIPE_BASE, generate_trench_labeled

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
    assert r.pipes_detected == r.pipes_expected
    assert r.length_err_m <= bench.TOL_LENGTH_M
    assert r.depth_err_m <= bench.TOL_DEPTH_M
    assert r.width_err_m <= bench.TOL_WIDTH_M
    assert r.volume_err_pct <= bench.TOL_VOLUME_PCT
    assert r.pipe_pos_err_m is not None
    assert r.pipe_pos_err_m <= bench.TOL_PIPE_POS_M
    assert r.pipe_diameter_err_mm is not None
    assert r.pipe_diameter_err_mm <= bench.TOL_PIPE_DIAMETER_MM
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


def test_empty_scene_fails_when_pipe_search_was_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    import trenchtwin.core as core

    real_analyze = core.analyze

    def skip_pipe_search(cloud, config):
        result = real_analyze(cloud, config)
        result.qa = [
            dataclasses.replace(check, value=None) if check.id == "utilities.detected" else check
            for check in result.qa
        ]
        return result

    monkeypatch.setattr(core, "analyze", skip_pipe_search)
    result = bench._run_scene({**SMALL_SCENE, "pipes": []})
    assert result.pipes_expected == result.pipes_detected == 0
    assert result.passed is False


def test_run_scene_fails_when_a_pipe_is_duplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    import trenchtwin.core as core

    real_analyze = core.analyze

    def duplicate_pipe(cloud, config):
        result = real_analyze(cloud, config)
        duplicate = dataclasses.replace(result.utilities[0], id="duplicate")
        return dataclasses.replace(result, utilities=[*result.utilities, duplicate])

    monkeypatch.setattr(core, "analyze", duplicate_pipe)
    result = bench._run_scene(SMALL_SCENE)
    assert result.pipes_detected == 2
    assert result.passed is False


def test_run_scene_fails_when_one_pipe_exceeds_the_tolerance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trenchtwin.core as core

    real_analyze = core.analyze
    two_pipe_scene = next(scene for scene in bench.SCENES if scene["name"] == "two-pipes")

    def overestimate_one_pipe(cloud, config):
        result = real_analyze(cloud, config)
        first, second = result.utilities
        overestimated = dataclasses.replace(first, radius=first.radius + 0.005)
        return dataclasses.replace(result, utilities=[overestimated, second])

    monkeypatch.setattr(core, "analyze", overestimate_one_pipe)
    result = bench._run_scene(two_pipe_scene)
    assert result.pipes_detected == 2
    assert result.passed is False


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
        pipe_diameter_err_mm=1.0,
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


def test_opentrench_benchmark_reads_native_class_column(tmp_path) -> None:
    cloud, labels, _ = generate_trench_labeled(length=5, density=800, seed=14)
    path = tmp_path / "labelled.ply"
    classes = np.where(labels >= LABEL_PIPE_BASE, 0, 2).astype(np.uint8)
    write_cloud(cloud, path, labels=classes)
    path.write_bytes(
        path.read_bytes().replace(b"property uchar label\n", b"property uchar class\n", 1)
    )
    out = tmp_path / "result.json"

    bench.main(["--opentrench", str(path), "--json", str(out)])

    [row] = json.loads(out.read_text())
    assert row["reference_utility_points"] == int(np.count_nonzero(classes == 0))
    assert row["true_positive_points"] > 0
    assert 0 < row["point_recall"] <= 1
    assert row["point_iou"] == pytest.approx(
        row["true_positive_points"]
        / (row["reference_utility_points"] + row["false_positive_points"])
    )
    assert row["pipe_fitting_skipped"] is False


def test_opentrench_scores_external_predictions_on_the_same_points(tmp_path, capsys) -> None:
    cloud, _, _ = generate_trench_labeled(length=5, density=400, seed=14)
    reference = tmp_path / "reference.ply"
    prediction = tmp_path / "prediction.ply"
    classes = np.full(len(cloud), 2, dtype=np.uint8)
    classes[:5] = [0, 1, 3, 4, 2]
    write_cloud(cloud, reference, labels=classes)
    predicted = np.full(len(cloud), 2, dtype=np.uint8)
    predicted[:5] = [1, 2, 0, 1, 3]
    write_cloud(cloud, prediction, labels=predicted)

    args = [
        "--opentrench",
        str(reference),
        "--opentrench-predictions",
        str(prediction),
        "--opentrench-guided",
    ]
    bench.main(args)

    [row] = json.loads(capsys.readouterr().out)
    external = row["external_predictions"]
    assert external["true_positive_points"] == 2
    assert external["false_positive_points"] == 1
    assert external["false_negative_points"] == 1
    assert external["point_iou"] == pytest.approx(0.5)
    assert external["scored_points"] == len(cloud) - 1
    assert row["fitted_runs"] == 1
    assert not row["guided_fallback"]["attempted"]
    assert row["guided_fallback"]["point_iou"] == row["point_iou"]

    write_cloud(PointCloud.from_world(cloud.world[::-1]), prediction, labels=predicted[::-1])
    with pytest.raises(SystemExit) as exc:
        bench.main(args)
    assert exc.value.code == 2
    assert "same vertex coordinates in the same order" in capsys.readouterr().err


def test_the_combined_research_labels_cover_the_pipe_search_above_the_floor() -> None:
    # scripts/opentrench_baseline.py --combine adds classifier points only inside TrenchTwin's
    # pipe search along the trench, above its floor line: never the ground or the floor
    import importlib.util
    from pathlib import Path

    from trenchtwin.core import analyze
    from trenchtwin.model import Label
    from trenchtwin.synthetic import LABEL_FLOOR, LABEL_GROUND

    path = Path(__file__).resolve().parents[1] / "scripts" / "opentrench_baseline.py"
    spec = importlib.util.spec_from_file_location("opentrench_baseline", path)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cloud, labels, _ = generate_trench_labeled(length=4.0, seed=3)  # a DN110 on the floor
    pipes, region = script._pipes_and_search_region(cloud)
    assert np.array_equal(pipes, analyze(cloud).labels == Label.UTILITY)
    assert not region[labels == LABEL_GROUND].any()
    assert region[labels == LABEL_FLOOR].mean() < 0.01
    assert region[labels >= LABEL_PIPE_BASE].mean() > 0.5


def test_the_area_script_pools_cached_captures_and_combines_inside_the_search(
    tmp_path: Path,
) -> None:
    # scripts/opentrench_areas.py caches a capture's voxel features, classes, TrenchTwin's pipes
    # and its pipe-search region, and pools TP, FP and reference counts over an area's captures
    import importlib.util

    from trenchtwin.core import analyze
    from trenchtwin.model import Label

    path = Path(__file__).resolve().parents[1] / "scripts" / "opentrench_areas.py"
    spec = importlib.util.spec_from_file_location("opentrench_areas", path)
    assert spec is not None
    assert spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cloud, labels, _ = generate_trench_labeled(length=4.0, seed=3)
    classes = np.where(labels >= LABEL_PIPE_BASE, 0, 2).astype(np.uint8)
    scan = tmp_path / "scan.ply"
    write_cloud(cloud, scan, labels=classes)
    cache = tmp_path / "cache"
    cache.mkdir()
    key, data = script._cached(cache, "A", scan)
    assert key == "A__scan"
    assert np.array_equal(data["cls"], classes)
    assert np.array_equal(data["pipes"], analyze(cloud).labels == Label.UTILITY)
    _, region = script.baseline._pipes_and_search_region(cloud)
    assert np.array_equal(data["region"], region)
    features = np.load(cache / "A__scan_X.npy")
    assert features.shape == (int(data["inv"].max()) + 1, 23)

    class Everywhere:
        def predict_proba(self, x: np.ndarray) -> np.ndarray:
            return np.tile([0.0, 1.0], (len(x), 1))

    utility, excavation = classes == 0, classes == 2
    combined = data["pipes"] | region
    scores = script._scores(cache, Everywhere(), [(key, data), (key, data)], 0.5)
    expected = [
        [(data["pipes"] & utility).sum(), (data["pipes"] & excavation).sum()],
        [utility.sum(), excavation.sum()],
        [(combined & utility).sum(), (combined & excavation).sum()],
    ]
    assert np.array_equal(scores[:, :2], 2 * np.array(expected))
    assert (scores[:, 2] == 2 * utility.sum()).all()
