"""Regression checks for the static viewer's checked-in synthetic sample."""

import json
from pathlib import Path

import pytest

from trenchtwin.export import export_viewer_bundle
from trenchtwin.pipeline import process
from trenchtwin.synthetic import generate_trench


SAMPLE = Path(__file__).resolve().parents[1] / "viewer" / "sample" / "viewer_data.json"


def test_viewer_sample_matches_pipeline_qa(tmp_path: Path) -> None:
    """The showcased QA issues must come from the same geometry and default rules."""
    cloud, _ = generate_trench(
        length=12.0,
        width=1.1,
        depth=0.72,
        pipes=[
            {"radius": 0.055, "offset": -0.1, "z": -0.72 + 0.055},
            {"radius": 0.08, "offset": 0.1, "z": -0.72 + 0.08},
        ],
        density=900.0,
        yaw_deg=22.0,
        seed=0,
    )
    result = process(cloud, seed=0)
    export_viewer_bundle(result, tmp_path, max_points=5500)
    expected = json.loads((tmp_path / "viewer_data.json").read_text())
    sample = json.loads(SAMPLE.read_text())

    assert sample["measurements"]["n_pipes"] == expected["measurements"]["n_pipes"] == 2
    assert sample["qa"]["passed"] == expected["qa"]["passed"]
    sample_issues = {item["code"]: item for item in sample["qa"]["issues"]}
    expected_issues = {item["code"]: item for item in expected["qa"]["issues"]}
    assert set(sample_issues) == set(expected_issues)
    for code, issue in expected_issues.items():
        assert sample_issues[code]["severity"] == issue["severity"]
        assert sample_issues[code]["value"] == pytest.approx(issue["value"], abs=0.002)
        assert sample_issues[code]["limit"] == issue["limit"]
