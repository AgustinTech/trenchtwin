"""Unit tests for the SVG toolkit: nice numbers, scales, simplification and markup."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from trenchtwin.report.svg import (
    LinearScale,
    decimate,
    dots_path,
    el,
    finite_runs,
    line_path,
    nice_floor,
    nice_step,
    nice_ticks,
    num,
    path_data,
    simplify,
    text,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(0.3, 0.5), (1.0, 1.0), (1.01, 2.0), (2.0, 2.0), (2.5, 5.0), (7.0, 10.0), (0.0042, 0.005)],
)
def test_nice_step(raw: float, expected: float) -> None:
    assert nice_step(raw) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(4.26, 2.0), (5.0, 5.0), (9.99, 5.0), (10.0, 10.0), (723.0, 500.0), (0.18, 0.1)],
)
def test_nice_floor(value: float, expected: float) -> None:
    assert nice_floor(value) == pytest.approx(expected)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_nice_numbers_reject_bad_input(bad: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        nice_step(bad)
    with pytest.raises(ValueError, match="positive"):
        nice_floor(bad)


def test_nice_ticks_examples() -> None:
    assert nice_ticks(0.0, 20.0, 5) == [0.0, 5.0, 10.0, 15.0, 20.0]
    assert nice_ticks(98.38, 100.12, 6) == [98.5, 99.0, 99.5, 100.0]
    assert nice_ticks(0.0, 5000.0, 10) == [0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0]
    assert nice_ticks(-1.62, 0.12, 5) == [-1.5, -1.0, -0.5, 0.0]
    assert nice_ticks(0.1, 0.7, 7) == [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    assert nice_ticks(20.0, 0.0, 5) == [0.0, 5.0, 10.0, 15.0, 20.0]


def test_nice_ticks_edge_cases() -> None:
    assert nice_ticks(3.0, 3.0) == [3.0]
    assert nice_ticks(math.nan, 1.0) == []
    assert nice_ticks(0.0, math.inf) == []
    assert nice_ticks(0.55, 0.97, 2) == [0.6, 0.8]
    # The finest admissible step is found even when span / max_ticks rounds up past it.
    assert nice_ticks(0.5, 5.7, 5) == [1.0, 2.0, 3.0, 4.0, 5.0]


@given(
    lo=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False),
    span=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False),
    max_ticks=st.integers(min_value=2, max_value=12),
)
def test_nice_ticks_properties(lo: float, span: float, max_ticks: int) -> None:
    hi = lo + span
    assume(hi - lo > 1e-9 * max(1.0, abs(lo)))
    ticks = nice_ticks(lo, hi, max_ticks)
    assert 1 <= len(ticks) <= max_ticks
    tolerance = 1e-9 * max(1.0, abs(lo), abs(hi))
    assert all(lo - tolerance <= t <= hi + tolerance for t in ticks)
    assert ticks == sorted(ticks)
    if len(ticks) >= 2:
        measured = np.diff(ticks)
        step = nice_step(float(np.median(measured)) * (1 - 1e-6))
        assert np.allclose(measured, step, rtol=1e-6, atol=tolerance)
        assert all(math.isclose(t / step, round(t / step), abs_tol=1e-6) for t in ticks)
        # It is the finest admissible step: the next finer 1-2-5 step has too many ticks.
        finer = _finer_nice(step)
        count = math.floor(hi / finer + 1e-9) - math.ceil(lo / finer - 1e-9) + 1
        assert count > max_ticks


def _finer_nice(step: float) -> float:
    """The 1-2-5 step just below ``step`` (itself a 1-2-5 number)."""
    exponent = math.floor(math.log10(step) + 1e-9)
    mantissa = round(step / 10.0**exponent)
    return {1: 0.5, 2: 1.0, 5: 2.0}[mantissa] * 10.0**exponent


def test_linear_scale_maps_and_reverses() -> None:
    scale = LinearScale((0.0, 10.0), (100.0, 0.0))
    assert scale(0.0) == 100.0
    assert scale(2.5) == 75.0
    assert scale.factor == -10.0
    np.testing.assert_allclose(scale(np.array([0.0, 5.0, 10.0])), [100.0, 50.0, 0.0])
    assert scale.ticks(3) == [0.0, 5.0, 10.0]


def test_linear_scale_degenerate_domain_maps_to_middle() -> None:
    scale = LinearScale((2.0, 2.0), (0.0, 10.0))
    assert scale(2.0) == 5.0
    assert scale.factor == 0.0
    np.testing.assert_allclose(scale(np.array([1.0, 3.0])), [5.0, 5.0])


def test_num_is_compact() -> None:
    assert num(12.0) == "12"
    assert num(12.25, 2) == "12.25"
    assert num(-0.04) == "0"
    assert num(3.14159) == "3.1"
    with pytest.raises(ValueError, match="non-finite"):
        num(math.nan)


def test_el_escapes_and_maps_attributes() -> None:
    markup = el("text", "a &lt; b", x=1.0, class_="label", text_anchor="end", hidden=None)
    assert markup == '<text x="1" class="label" text-anchor="end">a &lt; b</text>'
    assert el("path", d="M0,0", aria_hidden=True) == '<path d="M0,0" aria-hidden="true"/>'
    assert el("g", title='"><script>') == '<g title="&quot;&gt;&lt;script&gt;"/>'
    expected = '<text x="0" y="0" class="t" text-anchor="middle">&lt;b&gt;</text>'
    assert text(0, 0, "<b>", cls="t") == expected


def test_finite_runs() -> None:
    mask = np.array([True, True, False, True, False, False, True])
    assert finite_runs(mask) == [(0, 2), (3, 4), (6, 7)]
    assert finite_runs(np.zeros(3, dtype=bool)) == []
    assert finite_runs(np.ones(2, dtype=bool)) == [(0, 2)]


def test_simplify_drops_collinear_points_and_keeps_shape() -> None:
    x = np.linspace(0.0, 100.0, 1001)
    line = np.column_stack([x, np.zeros_like(x)])
    np.testing.assert_allclose(simplify(line, 0.3), [[0.0, 0.0], [100.0, 0.0]])
    corner = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [10.0, 5.0], [10.0, 10.0]])
    np.testing.assert_allclose(simplify(corner, 0.3), [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
    ring = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]])
    simplified = simplify(ring, 0.3)
    np.testing.assert_allclose(simplified[0], simplified[-1])
    assert len(simplified) == 5


def test_decimate_preserves_column_extremes() -> None:
    rng = np.random.default_rng(1)
    x = np.linspace(0.0, 50.0, 20_000)
    y = rng.normal(size=x.size)
    points = np.column_stack([x, y])
    reduced = decimate(points)
    assert len(reduced) <= 4 * 51
    columns = np.floor(x).astype(int)
    for column in range(0, 50, 7):
        original = y[columns == column]
        kept = reduced[np.floor(reduced[:, 0]).astype(int) == column, 1]
        assert kept.min() == original.min()
        assert kept.max() == original.max()
    np.testing.assert_array_equal(reduced[[0, -1]], points[[0, -1]])


def test_line_path_breaks_at_missing_values() -> None:
    x = np.arange(6.0)
    y = np.array([0.0, 1.0, np.nan, 3.0, 4.0, np.nan])
    d = line_path(x, y)
    assert d.count("M") == 2
    assert "nan" not in d.lower()
    assert line_path(x, np.full(6, np.nan)) == ""


def test_path_and_dots() -> None:
    assert path_data(np.empty((0, 2))) == ""
    assert path_data(np.array([[1.0, 2.0]])) == "M1,2h0"
    assert path_data(np.array([[0.0, 0.0], [1.0, 1.0]]), closed=True) == "M0,0L1,1Z"
    dots = dots_path(np.array([[1.0, 1.0], [1.1, 1.05], [5.0, 5.0]]))
    assert dots.count("h0") == 2
