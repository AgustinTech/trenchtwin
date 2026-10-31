"""Measure how often the control-point checks raise false alarms and find blunders.

Prints the two Markdown tables of ``docs/GEOREFERENCING.md`` ("How reliable is the
outlier test"); ``tests/test_georef_integration.py`` re-runs this script and checks
that the document quotes its output exactly. Run from the repository root::

    python scripts/georef_outlier_rates.py

Simulation: ``n`` marks around a 12 m x 7 m site (jittered by up to 1 m, heights within
0.3 m), a random heading and a UTM-size translation, Gaussian noise of the given
standard deviation added to every map coordinate (sigma per axis in plan, sigma in
height). Each row states the tolerances it uses (the defaults, or raised ones as the
document recommends for noisier surveys). Every cell uses its own seed, so cells are
independent and the output is deterministic.
"""

from __future__ import annotations

import math

import numpy as np

from trenchtwin.georef import (
    DEFAULT_TOLERANCE_M,
    DEFAULT_VERTICAL_TOLERANCE_M,
    ControlPoints,
    Georeference,
    fit_control_points,
)

#: Mark layout (local x, y in metres); the first ``n`` are used.
MARKS = np.array(
    [[-6, -3], [6, -3], [6, 3], [-6, 3], [0, 3.5], [0, -3.5], [-3, 0.5], [3, -0.5]], dtype=float
)
COUNTS = (4, 5, 6, 8)
DEFAULTS = (DEFAULT_TOLERANCE_M, DEFAULT_VERTICAL_TOLERANCE_M)
RAISED = ((0.08, 0.10), (0.10, 0.18))
#: Clean rows: (sigma plan per axis, sigma height), (tolerance plan, tolerance height), m.
CLEAN = (
    ((0.007, 0.010), DEFAULTS),
    ((0.010, 0.020), DEFAULTS),
    ((0.014, 0.030), DEFAULTS),
    ((0.020, 0.030), DEFAULTS),
    ((0.025, 0.050), DEFAULTS),
    ((0.020, 0.030), RAISED[0]),
    ((0.025, 0.050), RAISED[1]),
)
#: Blunder rows: (component, size in metres, noise as in CLEAN, tolerances as in CLEAN).
BLUNDERS = (
    ("plan", 0.10, (0.006, 0.010), DEFAULTS),
    ("plan", 0.25, (0.014, 0.030), DEFAULTS),
    ("height", 0.20, (0.010, 0.020), DEFAULTS),
    ("height", 0.30, (0.014, 0.030), DEFAULTS),
    ("plan", 0.25, (0.020, 0.030), RAISED[0]),
    ("height", 0.30, (0.020, 0.030), RAISED[0]),
)
CLEAN_TRIALS = 1000
BLUNDER_TRIALS = 500  # one set is 0.2 %: every rate prints exactly with one decimal


def _trial(
    rng: np.random.Generator,
    n: int,
    noise: tuple[float, float],
    tolerances: tuple[float, float],
    blunder: tuple[str, float] | None,
) -> tuple[bool, str | None, str | None]:
    """One simulated survey: (consistent, flagged outlier, name of the blundered point)."""
    truth = Georeference(
        rotation_deg=float(rng.uniform(0.0, 360.0)),
        translation=(float(rng.uniform(3e5, 7e5)), float(rng.uniform(5.2e6, 6.0e6)), 100.0),
    )
    local = np.column_stack([MARKS[:n] + rng.uniform(-1.0, 1.0, (n, 2)), rng.uniform(-0.3, 0.3, n)])
    world = truth.apply(local)
    world[:, :2] += rng.normal(0.0, noise[0], (n, 2))
    world[:, 2] += rng.normal(0.0, noise[1], n)
    names = [f"P{i + 1}" for i in range(n)]
    bad = None
    if blunder is not None:
        j = int(rng.integers(n))
        kind, size = blunder
        if kind == "plan":
            angle = rng.uniform(0.0, 2.0 * math.pi)
            world[j, :2] += size * np.array([math.cos(angle), math.sin(angle)])
        else:
            world[j, 2] += size * float(rng.choice([-1.0, 1.0]))
        bad = names[j]
    fit = fit_control_points(
        ControlPoints.from_arrays(local, world, names),
        tolerance_m=tolerances[0],
        vertical_tolerance_m=tolerances[1],
    )
    flagged = fit.outliers[0] if fit.outliers else None
    return fit.consistent, flagged, bad


def clean_rates() -> list[list[tuple[float, float]]]:
    """Per CLEAN row, per point count: (P(named outlier), P(QA warning))."""
    table = []
    for a, (noise, tolerances) in enumerate(CLEAN):
        row = []
        for b, n in enumerate(COUNTS):
            rng = np.random.default_rng(1000 + 10 * a + b)
            named = warned = 0
            for _ in range(CLEAN_TRIALS):
                consistent, flagged, _ = _trial(rng, n, noise, tolerances, None)
                named += flagged is not None
                warned += not consistent
            row.append((named / CLEAN_TRIALS, warned / CLEAN_TRIALS))
        table.append(row)
    return table


def blunder_rates() -> list[list[tuple[float, float]]]:
    """Per BLUNDERS row, per point count: (P(right point named), P(wrong point named))."""
    table = []
    for a, (kind, size, noise, tolerances) in enumerate(BLUNDERS):
        row = []
        for b, n in enumerate(COUNTS):
            rng = np.random.default_rng(2000 + 10 * a + b)
            found = wrong = 0
            for _ in range(BLUNDER_TRIALS):
                _, flagged, bad = _trial(rng, n, noise, tolerances, (kind, size))
                found += flagged == bad
                wrong += flagged is not None and flagged != bad
            row.append((found / BLUNDER_TRIALS, wrong / BLUNDER_TRIALS))
        table.append(row)
    return table


def _pct(p: float) -> str:
    return f"{100 * p:.1f} %"


def _mm_pair(values: tuple[float, float]) -> str:
    return f"{1000 * values[0]:.0f} / {1000 * values[1]:.0f} mm"


def markdown(
    clean: list[list[tuple[float, float]]] | None = None,
    blunders: list[list[tuple[float, float]]] | None = None,
) -> str:
    """Both tables as they appear in ``docs/GEOREFERENCING.md`` (from the given results
    of :func:`clean_rates` and :func:`blunder_rates`, computed when not given)."""
    clean = clean_rates() if clean is None else clean
    blunders = blunder_rates() if blunders is None else blunders
    head = " | ".join(f"n = {n}" for n in COUNTS)
    rule = "|".join("---:" for _ in COUNTS)
    lines = [
        f"Clean point sets, {CLEAN_TRIALS} per cell: named false outlier / any georef QA warning.",
        "",
        f"| Noise per axis, plan / height | Tolerance, plan / height | {head} |",
        f"|---|---|{rule}|",
    ]
    for (noise, tolerances), cells in zip(CLEAN, clean, strict=True):
        text = " | ".join(f"{_pct(named)} / {_pct(warned)}" for named, warned in cells)
        lines.append(f"| {_mm_pair(noise)} | {_mm_pair(tolerances)} | {text} |")
    lines += [
        "",
        f"One blunder on a random point, {BLUNDER_TRIALS} sets per cell: right point "
        "named / wrong point named.",
        "",
        f"| Blunder | Noise per axis, plan / height | Tolerance, plan / height | {head} |",
        f"|---|---|---|{rule}|",
    ]
    for (kind, size, noise, tolerances), cells in zip(BLUNDERS, blunders, strict=True):
        text = " | ".join(f"{_pct(found)} / {_pct(wrong)}" for found, wrong in cells)
        label = f"{1000 * size:.0f} mm in {kind}"
        lines.append(f"| {label} | {_mm_pair(noise)} | {_mm_pair(tolerances)} | {text} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(markdown(), end="")
