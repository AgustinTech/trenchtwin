"""Tests for the measured-vs-truth table of ``trenchtwin demo``."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from trenchtwin.model import Analysis, Utility
from trenchtwin.truth import (
    PIPE_MATCH_GATE_M,
    TruthRow,
    axis_max_depth,
    compare_to_truth,
    format_truth_table,
    gross_volume,
)

# Matches conftest.build_sample_analysis: 20 m x 1.2 m x 1.5 m, U1 (DN300) crossing at
# station 6 and U2 (DN200) at station 14.


def _truth(sample: Analysis, **overrides: object) -> dict:
    pipes = [
        {
            "radius": u.radius,
            "axis_point": np.asarray(u.axis_point, float),
            "direction": np.asarray(u.direction, float),
        }
        for u in sample.utilities
    ]
    truth: dict = {
        "length": 20.0,
        "width": 1.2,
        "depth": 1.5,
        "max_depth_m": 1.5,
        "volume_m3": 20.0 * 1.2 * 1.5 - sum(math.pi * p["radius"] ** 2 * 20.0 for p in pipes),
        "pipes": pipes,
    }
    truth.update(overrides)
    return truth


def _by_metric(rows: list[TruthRow]) -> dict[str, TruthRow]:
    return {r.metric: r for r in rows}


def test_exact_analysis_has_zero_errors_and_unsigned_zeros(sample_analysis: Analysis) -> None:
    rows = _by_metric(compare_to_truth(sample_analysis, _truth(sample_analysis)))
    for metric in ("Length (m)", "Top width (m)", "Mean depth (m)", "Volume, gross (m³)"):
        assert rows[metric].measured == rows[metric].truth, metric
        assert rows[metric].error in ("0.000", "0.00"), metric
        assert rows[metric].error_pct == "0.0 %", metric
    assert rows["Pipes detected"].error == "+0"
    u1 = sample_analysis.utilities[0]
    assert rows[f"{u1.id} diameter (mm)"].error == "0.0"
    assert rows[f"{u1.id} axis offset (mm)"].measured == "0.0"


def test_volume_is_compared_gross_not_net(sample_analysis: Analysis) -> None:
    truth = _truth(sample_analysis)
    assert gross_volume(truth) == pytest.approx(36.0)
    assert truth["volume_m3"] < 35.9  # the generator's figure is net of the pipes
    row = _by_metric(compare_to_truth(sample_analysis, truth))["Volume, gross (m³)"]
    assert row.truth == "36.00"


def test_signed_errors_and_percentages(sample_analysis: Analysis) -> None:
    geometry = dataclasses.replace(sample_analysis.geometry, depth_mean=1.47, length=20.2)
    rows = _by_metric(
        compare_to_truth(
            dataclasses.replace(sample_analysis, geometry=geometry), _truth(sample_analysis)
        )
    )
    assert (rows["Mean depth (m)"].error, rows["Mean depth (m)"].error_pct) == ("-0.030", "-2.0 %")
    assert (rows["Length (m)"].error, rows["Length (m)"].error_pct) == ("+0.200", "+1.0 %")


def test_pipes_are_matched_by_axis_not_by_order(sample_analysis: Analysis) -> None:
    truth = _truth(sample_analysis)
    truth["pipes"] = truth["pipes"][::-1]
    shifted = dataclasses.replace(
        sample_analysis.utilities[1],
        axis_point=sample_analysis.utilities[1].axis_point + np.array([0.0, 0.0, 0.004]),
    )
    analysis = dataclasses.replace(
        sample_analysis, utilities=[sample_analysis.utilities[0], shifted]
    )
    rows = _by_metric(compare_to_truth(analysis, truth))
    assert rows["U1 diameter (mm)"].truth == "300.0"
    assert rows["U2 diameter (mm)"].truth == "200.0"
    assert rows["U2 axis offset (mm)"].measured == "4.0"


def test_missed_and_spurious_pipes_are_listed(sample_analysis: Analysis) -> None:
    truth = _truth(sample_analysis)
    far = Utility(
        **{
            **{
                f.name: getattr(sample_analysis.utilities[0], f.name)
                for f in dataclasses.fields(Utility)
            },
            "id": "U7",
            "axis_point": sample_analysis.utilities[0].axis_point
            + np.array([0.0, 0.0, PIPE_MATCH_GATE_M + 0.3]),
        }
    )
    analysis = dataclasses.replace(sample_analysis, utilities=[far])
    rows = compare_to_truth(analysis, truth)
    metrics = [r.metric for r in rows]
    assert "U7 (no true pipe)" in metrics  # beyond the gate: not a match
    assert metrics.count("Missed pipe") == 2
    assert _by_metric(rows)["Pipes detected"].error == "-1"


def test_table_is_aligned_with_notes(sample_analysis: Analysis) -> None:
    text = format_truth_table(compare_to_truth(sample_analysis, _truth(sample_analysis)))
    lines = text.splitlines()
    assert lines[0].split() == ["Metric", "Measured", "Truth", "Error", "Error", "%"]
    assert set(lines[1].strip()) == {"-"}
    table = lines[: lines.index(next(ln for ln in lines if "gross on both sides" in ln))]
    # Right-aligned numeric columns: every data row ends its "Truth" cell at the same column.
    truth_end = lines[0].index("Truth") + len("Truth")
    for ln in table[2:]:
        cell = ln[:truth_end].rstrip()
        assert len(cell) == truth_end, ln


def test_max_depth_is_compared_on_the_axis() -> None:
    """The analysis reports the deepest point on the axis, not the deepest corner.

    Regression: the demo table compared depth_max with ``max_depth_m`` (deepest corner), so it
    showed the cross-trench ground rise |gv| * W / 2 = 0.012 m as a measurement error.
    """
    from trenchtwin.synthetic import TILT_AZIMUTH_DEG, default_scene

    _, truth = default_scene()
    gu = math.tan(math.radians(2.0)) * math.cos(math.radians(TILT_AZIMUTH_DEG))
    assert axis_max_depth(truth) == pytest.approx(1.5 + gu * 10.0 / 2, abs=1e-9)
    gv = math.tan(math.radians(2.0)) * math.sin(math.radians(TILT_AZIMUTH_DEG))
    assert truth["max_depth_m"] - axis_max_depth(truth) == pytest.approx(gv * 1.2 / 2, abs=1e-9)


def test_level_truth_without_a_ground_normal(sample_analysis: Analysis) -> None:
    truth = _truth(sample_analysis, max_depth_m=1.9)  # a corner figure must not be used
    assert axis_max_depth(truth) == 1.5
    row = _by_metric(compare_to_truth(sample_analysis, truth))["Max depth on axis (m)"]
    assert (row.measured, row.truth, row.error) == ("1.520", "1.500", "+0.020")


def test_max_depth_is_also_compared_with_the_deepest_corner(sample_analysis: Analysis) -> None:
    """The reports' max depth against the scene's deepest corner: the axis maximum misses the
    cross-trench rise on tilted ground, and the table shows that shortfall instead of hiding it."""
    rows = _by_metric(compare_to_truth(sample_analysis, _truth(sample_analysis, max_depth_m=1.55)))
    corner = rows["Max depth vs deepest corner (m)"]
    assert (corner.measured, corner.truth, corner.error) == ("1.520", "1.550", "-0.030")
    assert rows["Max depth on axis (m)"].truth == "1.500"
    truth = _truth(sample_analysis)
    del truth["max_depth_m"]
    assert "Max depth vs deepest corner (m)" not in _by_metric(
        compare_to_truth(sample_analysis, truth)
    )
