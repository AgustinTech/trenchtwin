"""End-to-end tests for trenchtwin.pipeline: synthetic scan -> process -> truth, QA, exports."""
from __future__ import annotations

import json
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from trenchtwin.export import export_dxf, export_geojson, export_viewer_bundle
from trenchtwin.io import load_cloud, save_ply
from trenchtwin.models import PointCloud, TwinResult
from trenchtwin.pipeline import process
from trenchtwin.qa import QARules
from trenchtwin.report import build_pdf
from trenchtwin.synthetic import default_scene, generate_trench, to_trench_frame


def _pipe_frame_positions(result: TwinResult, truth: dict) -> list[tuple[float, float, float]]:
    """Detected pipes as (lateral offset, height relative to ground, radius), sorted by offset."""
    rows = []
    for pipe in result.pipes:
        _, v, z = to_trench_frame(np.asarray(pipe.axis_point, dtype=float)[None, :], truth)[0]
        rows.append((float(v), float(z), float(pipe.radius)))
    return sorted(rows)


def _truth_pipe_positions(truth: dict) -> list[tuple[float, float, float]]:
    rows = []
    for pipe in truth["pipes"]:
        _, v, z = to_trench_frame(np.asarray(pipe["axis_point"], dtype=float)[None, :], truth)[0]
        rows.append((float(v), float(z), float(pipe["radius"])))
    return sorted(rows)


@pytest.fixture(scope="module")
def scene() -> tuple[PointCloud, dict]:
    return default_scene(seed=0)


@pytest.fixture(scope="module")
def result(scene: tuple[PointCloud, dict]) -> TwinResult:
    cloud, _ = scene
    return process(cloud)


@pytest.fixture(scope="module")
def small_scene() -> tuple[PointCloud, dict]:
    """A short, light trench with one DN110 pipe on the floor: cheap to rerun several times."""
    return generate_trench(length=6.0, width=1.0, depth=1.4, density=700.0, yaw_deg=33.0, seed=5)


# ----------------------------------------------------------------------------------------
# Default demo scene vs ground truth
# ----------------------------------------------------------------------------------------
def test_process_returns_twin_result(scene, result):
    cloud, _ = scene
    assert isinstance(result, TwinResult)
    assert len(result.cloud) > 0
    # Every detection refers to the cloud stored in the result.
    assert result.trench.mask.shape == (len(result.cloud),)
    assert result.trench.mask.dtype == bool
    assert result.measurements.n_pipes == len(result.pipes)
    assert 0 < result.measurements.point_count <= len(result.cloud)
    assert len(result.cloud) <= len(cloud)


def test_meta_is_scalar_and_consistent(scene, result):
    cloud, _ = scene
    meta = result.meta
    assert meta["n_points_input"] == len(cloud)
    assert meta["n_points_used"] == len(result.cloud)
    assert meta["cleaned"] is True
    assert meta["seed"] == 0
    assert meta["elapsed_s"] >= 0.0
    assert all(isinstance(v, (str, int, float, bool)) for v in meta.values())
    json.dumps(meta)  # must be serialisable as is


def test_trench_geometry_matches_truth(scene, result):
    _, truth = scene
    trench = result.trench
    # Observed errors on this scene are <= 1 mm (BENCHMARK.md); 1 cm / 3 cm leave ~10x margin.
    assert trench.length == pytest.approx(truth["length"], abs=0.03)
    assert trench.width == pytest.approx(truth["width"], abs=0.01)
    assert trench.depth == pytest.approx(truth["depth"], abs=0.01)
    assert trench.ground_z == pytest.approx(truth["ground_z"], abs=0.01)
    assert trench.floor_z == pytest.approx(truth["floor_z"], abs=0.01)


def test_measurements_match_truth(scene, result):
    _, truth = scene
    m = result.measurements
    assert m.length_m == pytest.approx(truth["length"], abs=0.03)
    assert m.mean_width_m == pytest.approx(truth["width"], abs=0.01)
    assert m.mean_depth_m == pytest.approx(truth["depth"], abs=0.01)
    assert m.max_depth_m == pytest.approx(truth["max_depth_m"], abs=0.03)
    assert m.max_depth_m >= m.mean_depth_m
    assert m.volume_m3 == pytest.approx(truth["volume_surface_m3"], rel=0.035)
    assert m.n_pipes == 2
    detected = sorted(m.pipe_diameters_mm)
    expected = sorted(2000.0 * p["radius"] for p in truth["pipes"])
    # BENCHMARK.md: mean diameter error well below 1 mm; 4 mm leaves margin but catches a +3 mm radius bias.
    assert detected == pytest.approx(expected, abs=4.0)


def test_pipes_match_truth(scene, result):
    _, truth = scene
    got = _pipe_frame_positions(result, truth)
    want = _truth_pipe_positions(truth)
    assert len(got) == len(want) == 2
    for (v, z, r), (tv, tz, tr) in zip(got, want):
        # Observed errors are < 1 mm on this scene (BENCHMARK.md); tolerances are ~5x that, so
        # a 10x accuracy regression fails.
        assert v == pytest.approx(tv, abs=0.005)
        assert z == pytest.approx(tz, abs=0.005)
        assert r == pytest.approx(tr, abs=0.002)
    # The pipes run along the trench axis, whatever its yaw.
    axis = np.asarray(truth["axis"], dtype=float)
    for pipe in result.pipes:
        direction = np.asarray(pipe.direction, dtype=float)
        assert abs(float(direction @ axis)) > 0.995
        pipe_len = float(np.linalg.norm(np.asarray(pipe.end) - np.asarray(pipe.start)))
        assert pipe_len == pytest.approx(truth["length"], abs=0.05)


def test_default_scene_passes_qa(result):
    codes = {issue.code for issue in result.qa.issues}
    assert result.qa.passed, [i.message for i in result.qa.issues]
    assert not [i for i in result.qa.issues if i.severity == "error"]
    assert "NO_PIPES" not in codes
    assert "MIN_COVER" not in codes
    assert "LOW_DENSITY" not in codes  # only meaningful together with the positive control below


def test_sparse_cloud_triggers_low_density():
    """Positive control: process() must hand the cloud to run_qa so LOW_DENSITY can fire."""
    cloud, _ = generate_trench(length=8.0, width=1.0, depth=1.4, density=100.0, seed=3)
    res = process(cloud)
    low = [i for i in res.qa.issues if i.code == "LOW_DENSITY"]
    assert len(low) == 1, [i.code for i in res.qa.issues]
    assert low[0].value < QARules().min_point_density_pts_m2
    assert low[0].limit == QARules().min_point_density_pts_m2


@pytest.mark.parametrize("width,noise", [(0.25, 0.003), (0.40, 0.015)])
def test_narrow_trench_volume_is_not_replaced_by_inset_mask(width, noise):
    """An inset detection mask must not halve the excavated volume of a narrow trench."""
    length, depth = 5.0, 1.4
    cloud, _ = generate_trench(
        length=length, width=width, depth=depth, pipes=[], density=900.0,
        noise_std=noise, yaw_deg=37.0, seed=53,
    )
    result = process(cloud)
    assert result.trench.width == pytest.approx(width, abs=0.015)
    assert result.trench.length == pytest.approx(length, abs=0.05)
    assert result.measurements.volume_m3 == pytest.approx(length * width * depth, rel=0.05)


# ----------------------------------------------------------------------------------------
# Export of every format from one result
# ----------------------------------------------------------------------------------------
def test_export_all_formats(result, tmp_path: Path):
    dxf_path = tmp_path / "twin.dxf"
    geo_path = tmp_path / "twin.geojson"
    pdf_path = tmp_path / "twin.pdf"
    viewer_dir = tmp_path / "viewer"

    export_dxf(result, dxf_path)
    export_geojson(result, geo_path, origin=(500000.0, 5400000.0))
    export_viewer_bundle(result, viewer_dir, max_points=50000)
    build_pdf(result, pdf_path)

    for path in (dxf_path, geo_path, pdf_path, viewer_dir / "viewer_data.json"):
        assert path.is_file(), path
        assert path.stat().st_size > 0, path

    doc = ezdxf.readfile(str(dxf_path))
    layers = {layer.dxf.name for layer in doc.layers}
    assert {"TRENCH_OUTLINE", "PIPE_AXIS", "PIPE_OUTLINE", "DIMENSIONS", "TEXT"} <= layers
    assert len(doc.modelspace().query("LINE[layer=='PIPE_AXIS']")) == len(result.pipes)

    geo = json.loads(geo_path.read_text())
    assert geo["type"] == "FeatureCollection"
    kinds = [f["geometry"]["type"] for f in geo["features"]]
    assert kinds.count("Polygon") == 1
    assert kinds.count("LineString") == len(result.pipes)
    diameters = sorted(
        f["properties"]["diameter_mm"]
        for f in geo["features"]
        if f["geometry"]["type"] == "LineString"
    )
    assert diameters == pytest.approx(sorted(result.measurements.pipe_diameters_mm), abs=0.5)

    bundle = json.loads((viewer_dir / "viewer_data.json").read_text())
    assert isinstance(bundle, dict) and bundle

    assert pdf_path.read_bytes().startswith(b"%PDF")


# ----------------------------------------------------------------------------------------
# QA outcomes
# ----------------------------------------------------------------------------------------
def test_shallow_cover_fails_qa(tmp_path: Path):
    """A shallow trench with the pipe on its floor violates the minimum cover."""
    cloud, truth = generate_trench(
        length=5.0, width=1.0, depth=0.55, density=800.0, yaw_deg=-25.0, seed=2
    )
    res = process(cloud)
    assert res.measurements.n_pipes == 1
    assert res.measurements.max_depth_m == pytest.approx(truth["max_depth_m"], abs=0.08)
    assert not res.qa.passed
    errors = {i.code for i in res.qa.issues if i.severity == "error"}
    assert "MIN_COVER" in errors
    # The failing result can still be exported and reported.
    build_pdf(res, tmp_path / "failing.pdf")
    assert (tmp_path / "failing.pdf").is_file()


def test_custom_qa_rules_are_applied(small_scene):
    cloud, _ = small_scene
    relaxed = process(cloud)
    assert relaxed.qa.passed
    strict = process(cloud, qa_rules=QARules(min_cover_m=5.0))
    assert not strict.qa.passed
    assert any(i.code == "MIN_COVER" and i.severity == "error" for i in strict.qa.issues)
    # Same geometry, only the rules differ.
    assert strict.measurements.volume_m3 == pytest.approx(relaxed.measurements.volume_m3)


def test_empty_trench_reports_no_pipes():
    cloud, _ = generate_trench(length=5.0, depth=1.0, pipes=[], density=700.0, seed=4)
    res = process(cloud)
    assert res.pipes == []
    assert res.measurements.n_pipes == 0
    assert res.measurements.pipe_diameters_mm == []
    assert any(i.code == "NO_PIPES" for i in res.qa.issues)


# ----------------------------------------------------------------------------------------
# Robustness, options and determinism
# ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, -140.0])
def test_any_trench_yaw(yaw_deg: float):
    cloud, truth = generate_trench(
        length=6.0,
        width=1.1,
        depth=1.3,
        pipes=[{"radius": 0.063, "offset": 0.1, "z": -1.3 + 0.063}],
        density=700.0,
        tilt_deg=1.5,
        yaw_deg=yaw_deg,
        seed=11,
    )
    res = process(cloud)
    assert res.trench.depth == pytest.approx(truth["depth"], abs=0.05)
    assert res.trench.width == pytest.approx(truth["width"], abs=0.06)
    assert res.measurements.length_m == pytest.approx(truth["length"], abs=0.2)
    assert res.measurements.n_pipes == 1
    assert res.measurements.pipe_diameters_mm[0] == pytest.approx(126.0, abs=12.0)
    (v, z, _), (tv, tz, _) = _pipe_frame_positions(res, truth)[0], _truth_pipe_positions(truth)[0]
    assert v == pytest.approx(tv, abs=0.04)
    assert z == pytest.approx(tz, abs=0.04)


def test_deterministic_for_same_seed(small_scene):
    cloud, _ = small_scene
    a = process(cloud, seed=7)
    b = process(cloud, seed=7)
    assert a.measurements == b.measurements
    assert a.qa == b.qa
    assert np.array_equal(a.cloud.points, b.cloud.points)
    assert np.array_equal(a.trench.mask, b.trench.mask)
    assert len(a.pipes) == len(b.pipes)
    for pa, pb in zip(a.pipes, b.pipes):
        assert np.allclose(pa.axis_point, pb.axis_point)
        assert pa.radius == pytest.approx(pb.radius)


def test_seed_reaches_every_randomised_stage(small_scene, monkeypatch):
    """process(seed=s) must forward s to trench and pipe detection, not just record it in meta."""
    from trenchtwin import pipeline

    cloud, _ = small_scene
    seen: dict[str, object] = {}
    real_trench, real_pipes = pipeline.detect_trench, pipeline.detect_pipes

    def spy_trench(*args, **kwargs):
        seen["trench"] = kwargs.get("seed")
        return real_trench(*args, **kwargs)

    def spy_pipes(*args, **kwargs):
        seen["pipes"] = kwargs.get("seed")
        return real_pipes(*args, **kwargs)

    monkeypatch.setattr(pipeline, "detect_trench", spy_trench)
    monkeypatch.setattr(pipeline, "detect_pipes", spy_pipes)
    res = process(cloud, seed=12345)
    assert seen == {"trench": 12345, "pipes": 12345}
    assert res.meta["seed"] == 12345


def test_cleaning_defaults_are_pinned():
    """The documented 1 cm cleaning voxel is the default of both clean_cloud and process()."""
    import inspect

    from trenchtwin.io import clean_cloud

    assert inspect.signature(clean_cloud).parameters["voxel"].default == 0.01
    assert inspect.signature(process).parameters["clean"].default is True


def test_clean_false_keeps_input_cloud(small_scene):
    cloud, truth = small_scene
    res = process(cloud, clean=False)
    assert res.cloud is cloud
    assert res.meta["cleaned"] is False
    assert res.meta["n_points_used"] == res.meta["n_points_input"] == len(cloud)
    assert res.trench.mask.shape == (len(cloud),)
    assert res.measurements.n_pipes == 1
    assert res.measurements.max_depth_m == pytest.approx(truth["max_depth_m"], abs=0.08)


def test_cleaning_shrinks_dense_cloud(small_scene):
    cloud, _ = small_scene
    res = process(cloud)
    assert 0 < len(res.cloud) <= len(cloud)
    assert res.meta["n_points_used"] == len(res.cloud)


def test_file_round_trip_then_process(small_scene, tmp_path: Path):
    cloud, truth = small_scene
    path = tmp_path / "scan.ply"
    save_ply(cloud, path)
    res = process(load_cloud(path))
    assert res.trench.depth == pytest.approx(truth["depth"], abs=0.05)
    assert res.measurements.n_pipes == 1


# ----------------------------------------------------------------------------------------
# Error handling
# ----------------------------------------------------------------------------------------
def test_empty_cloud_raises():
    with pytest.raises(ValueError):
        process(PointCloud(points=np.zeros((0, 3))))


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        process(PointCloud(points=np.zeros((50, 2))))


def test_flat_ground_has_no_trench():
    rng = np.random.default_rng(0)
    pts = np.column_stack(
        [rng.uniform(0, 10, 20000), rng.uniform(0, 6, 20000), rng.normal(0, 0.003, 20000)]
    )
    with pytest.raises(ValueError):
        process(PointCloud(points=pts))
