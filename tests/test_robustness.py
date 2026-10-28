"""Stress-scene construction and explicit performance limits of the current pipeline."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def _load_module(name: str, filename: str):
    """Load a benchmark script without adding non-library code to the installed wheel."""
    spec = importlib.util.spec_from_file_location(name, _BENCHMARKS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses resolve the defining module by name
    spec.loader.exec_module(module)
    return module


scenes = _load_module("robustness_scenes", "robustness_scenes.py")
bench = _load_module("run_robustness", "run_robustness.py")


def test_stress_scenes_are_repeatable_and_have_distinct_geometry():
    """Construction must be seeded and must actually apply each perturbation."""
    baseline = scenes.make_scene("baseline", 17)
    repeat = scenes.make_scene("baseline", 17)
    np.testing.assert_array_equal(baseline.cloud.points, repeat.cloud.points)

    curved = scenes.make_scene("curved", 17)
    assert curved.length_m > scenes.LENGTH_M + 0.1
    assert curved.pipe_midpoint is None
    assert scenes.CURVE_AMPLITUDE_M > 0.5

    occluded = scenes.make_scene("partial_occlusion", 17)
    assert len(occluded.cloud) < len(baseline.cloud) - 5000

    clutter = scenes.make_scene("clutter_noise", 17)
    assert len(clutter.cloud) > len(baseline.cloud) + 5000

    angled = scenes.make_scene("angled_pipe", 17)
    assert angled.pipe_direction is not None
    angle = math.degrees(
        math.acos(float(np.clip(angled.pipe_direction @ angled.reference_axis, -1, 1)))
    )
    assert angle == pytest.approx(scenes.ANGLE_DEG, abs=0.01)
    assert set(scenes.CASE_NAMES) == {
        "baseline", "curved", "partial_occlusion", "clutter_noise", "angled_pipe"
    }


def test_trapezoid_helper_is_numpy_1_compatible():
    """pyproject declares numpy>=1.26, which lacks ``np.trapezoid`` (added in NumPy 2.0)."""
    x = np.linspace(0.0, 1.0, 1001)
    assert scenes._trapezoid(x**2, x) == pytest.approx(1.0 / 3.0, abs=1e-6)
    root = Path(__file__).resolve().parents[1]
    for folder in ("src", "benchmarks", "scripts"):
        for path in (root / folder).rglob("*.py"):
            assert "np.trapezoid" not in path.read_text(), path


@pytest.mark.parametrize("seed", [17, 23, 41])
def test_baseline_geometry_and_pipe_are_detected(seed):
    """Realistic tolerances detect regression in the supported straight case."""
    row = bench.evaluate("baseline", seed)
    assert row["error"] is None
    assert abs(row["depth_err_cm"]) < 5.0
    assert abs(row["width_err_cm"]) < 6.0
    assert abs(row["length_err_cm"]) < 10.0
    assert row["pipe_match"] == "1/1"
    assert row["false_pipes"] == 0
    assert abs(row["radius_err_mm"]) < 8.0


@pytest.mark.parametrize("seed", [17, 23, 41])
def test_moderate_partial_occlusion_retains_geometry_and_pipe(seed):
    """The tested half-side scan gap should preserve the visible opposite side."""
    row = bench.evaluate("partial_occlusion", seed)
    assert row["error"] is None
    assert abs(row["depth_err_cm"]) < 5.0
    assert abs(row["width_err_cm"]) < 8.0
    assert abs(row["length_err_cm"]) < 10.0
    assert row["pipe_match"] == "1/1"
    assert row["false_pipes"] == 0


@pytest.mark.xfail(strict=True, reason="curved trench is outside the current straight-line model")
def test_curved_trench_target_no_false_pipes_and_accurate_width():
    """Future target: a curved, empty trench must not gain invented pipes."""
    row = bench.evaluate("curved", 17)
    assert row["error"] is None
    assert abs(row["width_err_cm"]) < 10.0
    assert row["false_pipes"] == 0
    assert row["centreline_max_err_cm"] < 10.0


@pytest.mark.xfail(strict=True, reason="8-degree pipe is outside the current drift fit")
def test_angled_pipe_target_is_detected_with_direction():
    """Future target: detect the angled pipe without relying on a QA pass flag."""
    row = bench.evaluate("angled_pipe", 17)
    assert row["error"] is None
    assert row["pipe_match"] == "1/1"
    assert row["false_pipes"] == 0
    assert row["axis_err_deg"] < 2.0


def test_report_marks_failures_and_undefined_metrics_explicitly():
    """A pipeline failure must remain visible in the report, never become a success."""
    report = bench.render_report(
        [{"case": "curved", "seed": 17, "points": 400, "error": "ValueError: no trench"}]
    )
    assert "| curved | 17 | 400 | failed | — |" in report
    assert "ValueError: no trench" in report
