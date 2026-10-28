"""Regression checks for the static viewer's checked-in synthetic sample."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
SAMPLE = _ROOT / "viewer" / "sample" / "viewer_data.json"


def _load_sample_script():
    """Load scripts/make_viewer_sample.py, the single source of the sample's parameters."""
    name = "make_viewer_sample"
    spec = importlib.util.spec_from_file_location(name, _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_viewer_sample_matches_pipeline_qa(tmp_path: Path) -> None:
    """The checked-in sample must equal what the current pipeline + exporter produce.

    If this fails the sample is stale: run ``make sample`` and commit the result.
    """
    built = _load_sample_script().build_sample(tmp_path)
    expected = json.loads(built.read_text())
    sample = json.loads(SAMPLE.read_text())

    assert sample["measurements"]["n_pipes"] == expected["measurements"]["n_pipes"] == 2
    # Same exporter schema, same sub-sampling, same input cloud.
    assert set(sample) == set(expected)
    assert sample["n_points"] == expected["n_points"]
    assert sample["n_points_total"] == expected["n_points_total"]
    for key, value in expected["measurements"].items():
        if isinstance(value, list):
            assert sample["measurements"][key] == pytest.approx(value, abs=0.2)
        else:
            assert sample["measurements"][key] == pytest.approx(value, abs=0.01), key

    assert sample["qa"]["passed"] == expected["qa"]["passed"]
    sample_issues = {item["code"]: item for item in sample["qa"]["issues"]}
    expected_issues = {item["code"]: item for item in expected["qa"]["issues"]}
    assert set(sample_issues) == set(expected_issues)
    for code, issue in expected_issues.items():
        assert sample_issues[code]["severity"] == issue["severity"]
        assert sample_issues[code]["value"] == pytest.approx(issue["value"], abs=0.002)
        assert sample_issues[code]["limit"] == issue["limit"]
