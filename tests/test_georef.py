"""Control-point georeferencing: fit accuracy, residual statistics, degenerate sets,
outliers, CSV parsing and serialisation (``trenchtwin.georef``)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from trenchtwin.georef import (
    MAX_CONTROL_POINTS,
    MAX_CONTROL_POINTS_BYTES,
    ControlPoints,
    Georeference,
    GeorefFit,
    estimate_georeference,
    fit_control_points,
    georeference_cloud,
    load_control_points,
    parse_control_points,
)
from trenchtwin.model import PointCloud, Status

SITE = (456_912.400, 5_428_377.850, 114.600)  # Karlsruhe, ETRS89 / UTM 32N (EPSG:25832)


def _spread(n: int, seed: int = 0, radius: float = 10.0) -> np.ndarray:
    """n well-spread local points (on a jittered circle, never collinear for n >= 3)."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2 * np.pi, n, endpoint=False) + rng.uniform(-0.2, 0.2, n)
    r = radius * rng.uniform(0.6, 1.2, n)
    return np.column_stack([r * np.cos(angles), r * np.sin(angles), rng.uniform(-2.0, 0.5, n)])


def _fit(local: np.ndarray, world: np.ndarray, names: list[str] | None = None, **kw) -> GeorefFit:
    return fit_control_points(ControlPoints.from_arrays(local, world, names), **kw)


def _angle_error_deg(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


# ── known transforms ─────────────────────────────────────────────────────────


@given(
    rotation=st.floats(-180.0, 180.0),
    scale=st.floats(0.9, 1.1),
    translation=st.tuples(*[st.floats(-1000.0, 1000.0)] * 3),
    n=st.integers(2, 12),
    seed=st.integers(0, 2**16),
)
@settings(max_examples=200, deadline=None)
def test_known_transform_recovered_to_1e9(
    rotation: float, scale: float, translation: tuple[float, float, float], n: int, seed: int
) -> None:
    truth = Georeference(rotation_deg=rotation, translation=translation, scale=scale)
    local = _spread(n, seed)
    fit = _fit(local, truth.apply(local), estimate_scale=True)
    t = fit.transform
    assert _angle_error_deg(t.rotation_deg, rotation) <= 1e-9
    assert abs(t.scale / scale - 1.0) <= 1e-9
    np.testing.assert_allclose(t.translation, translation, rtol=0, atol=1e-9)
    assert fit.rms_horizontal_m <= 1e-9
    assert fit.rms_vertical_m is not None
    assert fit.rms_vertical_m <= 1e-9
    assert fit.outliers == ()
    assert fit.consistent


@given(
    rotation=st.floats(-180.0, 180.0),
    east=st.floats(300_000.0, 800_000.0),
    north=st.floats(5_200_000.0, 6_100_000.0),
    n=st.integers(3, 12),
    seed=st.integers(0, 2**16),
)
@settings(max_examples=200, deadline=None)
def test_known_transform_recovered_at_utm_magnitudes(
    rotation: float, east: float, north: float, n: int, seed: int
) -> None:
    """At UTM magnitudes the *input* carries float64 rounding (half an ulp, 0.47 nm at
    N 5.5e6), so that is the floor: the translation must be within 2 ulp and the
    rotation within 1e-9 rad of the truth, and check points must map to within 4 ulp."""
    truth = Georeference(rotation_deg=rotation, translation=(east, north, 250.0))
    local = _spread(n, seed)
    fit = _fit(local, truth.apply(local), crs="EPSG:25832")
    ulp = float(np.spacing(north))
    assert abs(fit.transform.translation[0] - east) <= 2 * ulp
    assert abs(fit.transform.translation[1] - north) <= 2 * ulp
    assert math.radians(_angle_error_deg(fit.transform.rotation_deg, rotation)) <= 1e-9
    check = _spread(7, seed + 1, radius=15.0)
    np.testing.assert_allclose(fit.transform.apply(check), truth.apply(check), rtol=0, atol=4 * ulp)


def test_quarter_turn_maps_exactly() -> None:
    geo = Georeference(rotation_deg=90.0, translation=(500_000.0, 5_400_000.0, 0.0))
    out = geo.apply(np.array([[2.0, 0.0, 1.0], [0.0, 3.0, 0.0]]))
    assert out.tolist() == [[500_000.0, 5_400_002.0, 1.0], [499_997.0, 5_400_000.0, 0.0]]


# ── noisy control points: residual statistics are what theory predicts ──────


def test_residual_rms_matches_least_squares_theory() -> None:
    """With iid noise sigma per map coordinate, E[sum of squared plan residuals] is
    sigma^2 * (2n - 3) for the 3-parameter fit and sigma_h^2 * (n - 1) for the height
    offset. Averaged over 300 seeds the measured RMS must agree within 10 %."""
    n, sigma, sigma_h, trials = 6, 0.005, 0.010, 300
    truth = Georeference(rotation_deg=37.0, translation=SITE)
    ratios_h, ratios_v, loo_vs_fit = [], [], []
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        local = _spread(n, seed)
        world = truth.apply(local)
        world[:, :2] += rng.normal(0.0, sigma, (n, 2))
        world[:, 2] += rng.normal(0.0, sigma_h, n)
        fit = _fit(local, world)
        assert fit.rms_vertical_m is not None
        assert fit.loo_rms_horizontal_m is not None
        ratios_h.append(fit.rms_horizontal_m**2 * n / (sigma**2 * (2 * n - 3)))
        ratios_v.append(fit.rms_vertical_m**2 * n / (sigma_h**2 * (n - 1)))
        loo_vs_fit.append(fit.loo_rms_horizontal_m / fit.rms_horizontal_m)
        assert _angle_error_deg(fit.transform.rotation_deg, 37.0) < 0.2
    assert np.mean(ratios_h) == pytest.approx(1.0, abs=0.1)
    assert np.mean(ratios_v) == pytest.approx(1.0, abs=0.1)
    # Cross-validated (leave-one-out) errors are always larger than fit residuals.
    assert min(loo_vs_fit) > 1.0


def test_noisy_points_pass_qa_and_keep_redundancy() -> None:
    truth = Georeference(rotation_deg=-63.2, translation=SITE)
    local = _spread(5, 3)
    world = truth.apply(local) + np.random.default_rng(3).normal(0.0, 0.005, (5, 3))
    fit = _fit(local, world, crs="EPSG:25832")
    assert fit.redundancy_horizontal == 7
    assert fit.redundancy_vertical == 4
    assert 0.0 < fit.rms_horizontal_m < 0.02
    assert fit.max_horizontal_m <= fit.tolerance_m
    assert all(check.status is Status.PASS for check in fit.qa_checks())
    assert fit.warnings == ()
    # A limit states its unit: reports show it next to the value, possibly in mm.
    for check in fit.qa_checks():
        if check.unit == "m":
            assert check.limit.endswith(" m"), check


def test_scale_is_estimated_only_on_request() -> None:
    truth = Georeference(rotation_deg=12.0, translation=SITE, scale=1.0004)
    local = _spread(6, 4, radius=40.0)
    world = truth.apply(local)
    assert _fit(local, world).transform.scale == 1.0
    fitted = _fit(local, world, estimate_scale=True)
    assert fitted.transform.scale == pytest.approx(1.0004, rel=1e-9)
    assert fitted.redundancy_horizontal == 2 * 6 - 4


# ── degenerate sets are rejected ─────────────────────────────────────────────


def test_two_points_are_accepted_but_flagged() -> None:
    truth = Georeference(rotation_deg=30.0, translation=SITE)
    local = np.array([[0.0, 0.0, 0.0], [12.0, 1.0, 0.2]])
    fit = _fit(local, truth.apply(local))
    assert fit.redundancy_horizontal == 1  # the measured distance is the only check
    checks = {c.id: c for c in fit.qa_checks()}
    assert checks["georef.control_points"].status is Status.WARN
    assert "fewer than 3" in checks["georef.control_points"].message.lower()
    assert all(cp.loo_horizontal_m is None for cp in fit.control_points)
    with_scale = _fit(local, truth.apply(local), estimate_scale=True)
    assert with_scale.redundancy_horizontal == 0
    assert any("no redundancy" in w for w in with_scale.warnings)
    horizontal = next(c for c in with_scale.qa_checks() if c.id == "georef.residual_horizontal")
    assert horizontal.status is Status.WARN  # zero residuals by construction prove nothing
    assert horizontal.value is None


@pytest.mark.parametrize(
    ("local", "world", "kwargs", "match"),
    [
        ([[0, 0, 0]], [[1, 1, 1]], {}, "at least two"),
        ([[0, 0, 0], [0, 0, 1], [0, 0, 2]], None, {}, "coincide"),
        ([[0, 0, 0], [0.4, 0, 0], [0.2, 0.3, 0]], None, {}, "span only"),
        ([[0, 0, 0], [5, 0.05, 0], [10, -0.05, 0]], None, {}, "collinear in the local frame"),
        ([[0, 0, 0], [5, 0, 0], [10, 0.1, 0], [3, 0.1, 0]], None, {}, "collinear"),
        ([[0, 0, 0], [5, 0, 0], [0, 5, 0]], [[0, 0, 0], [5, 0, 0], [10, 0, 0]], {}, "map frame"),
        ([[0, 0, 0], [5, 0, 0], [0, 5, 0]], None, {"tolerance_m": 0.0}, "tolerance"),
    ],
)
def test_degenerate_sets_are_rejected(
    local: list[list[float]], world: list[list[float]] | None, kwargs: dict, match: str
) -> None:
    loc = np.asarray(local, dtype=np.float64)
    wor = Georeference(translation=SITE).apply(loc) if world is None else np.asarray(world, float)
    with pytest.raises(ValueError, match=match):
        _fit(loc, wor, **kwargs)


def test_collinearity_is_the_width_of_the_band_around_the_main_line() -> None:
    """The rule: a set is collinear when it lies in a band narrower than 0.2 m around
    its main line (the distance between the two enclosing parallels)."""
    narrow = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.25, 0.0]])
    with pytest.raises(ValueError, match=r"lie in a band 0\.12\d m wide along one line"):
        _fit(narrow, Georeference(translation=SITE).apply(narrow))
    # 0.6 m off at one end: a band about 0.3 m wide, accepted although every point is
    # within 0.15 m of the best-fit line.
    wide = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.6, 0.0]])
    assert _fit(wide, Georeference(translation=SITE).apply(wide)).n_used == 3


def test_collinear_set_accepted_when_allowed() -> None:
    local = np.array([[0.0, 0.0, 0.0], [5.0, 0.05, 0.0], [10.0, -0.05, 0.0]])
    truth = Georeference(rotation_deg=45.0, translation=SITE)
    fit = _fit(local, truth.apply(local), allow_collinear=True)
    assert fit.transform.rotation_deg == pytest.approx(45.0, abs=1e-8)  # UTM input rounding


def test_too_many_control_points_rejected() -> None:
    n = MAX_CONTROL_POINTS + 1
    local = _spread(n, 0, radius=50.0)
    with pytest.raises(ValueError, match="at most"):
        _fit(local, local)


def test_mirrored_set_is_not_silently_fitted() -> None:
    """Swapped E/N columns are a reflection: a proper-rotation fit must leave large
    residuals instead of returning a mirrored model with zero residual."""
    truth = Georeference(rotation_deg=20.0, translation=(500_000.0, 500_000.0, 100.0))
    local = _spread(5, 7)
    world = truth.apply(local)[:, [1, 0, 2]]
    fit = _fit(local, world)
    assert fit.max_horizontal_m > 1.0
    assert not fit.consistent
    assert fit.outliers == ()  # no single point is to blame
    checks = {c.id: c for c in fit.qa_checks()}
    assert checks["georef.residual_horizontal"].status is Status.WARN
    assert any("E/N column order" in w for w in fit.warnings)


# ── outliers ─────────────────────────────────────────────────────────────────


def _blunder_set(seed: int = 5, n: int = 5) -> tuple[np.ndarray, np.ndarray, list[str]]:
    truth = Georeference(rotation_deg=63.75, translation=SITE)
    local = _spread(n, seed)
    world = truth.apply(local) + np.random.default_rng(seed).normal(0.0, 0.004, (n, 3))
    return local, world, [chr(ord("A") + i) for i in range(n)]


def test_outlier_control_point_is_flagged_and_kept_by_default() -> None:
    local, world, names = _blunder_set()
    world[2, 0] += 0.30  # C surveyed on the wrong mark
    fit = _fit(local, world, names)
    assert fit.outliers == ("C",)
    flagged = {cp.name: cp for cp in fit.control_points}
    assert flagged["C"].outlier
    assert flagged["C"].used
    assert flagged["C"].loo_horizontal_m == pytest.approx(0.30, abs=0.02)
    # The blunder drags the fit: other points miss the tolerance too, yet only C is blamed.
    assert any(cp.horizontal_m > fit.tolerance_m for cp in fit.control_points if cp.name != "C")
    assert any("C is an outlier" in w and "still used" in w for w in fit.warnings)
    checks = {c.id: c for c in fit.qa_checks()}
    assert checks["georef.control_points"].status is Status.WARN
    assert checks["georef.residual_horizontal"].status is Status.WARN


def test_excluded_outlier_restores_the_fit() -> None:
    local, world, names = _blunder_set()
    world[2, 0] += 0.30
    fit = _fit(local, world, names, exclude_outliers=True)
    c = next(cp for cp in fit.control_points if cp.name == "C")
    assert not c.used
    assert c.status == "outlier, excluded"
    assert c.horizontal_m == pytest.approx(0.30, abs=0.02)
    assert fit.n_used == 4
    assert fit.max_horizontal_m < 0.015
    assert _angle_error_deg(fit.transform.rotation_deg, 63.75) < 0.1
    checks = {c.id: c for c in fit.qa_checks()}
    assert checks["georef.residual_horizontal"].status is Status.PASS
    assert checks["georef.control_points"].status is Status.WARN


def test_vertical_outlier_is_flagged() -> None:
    local, world, names = _blunder_set(seed=8)
    world[1, 2] -= 0.20  # B: wrong antenna height
    fit = _fit(local, world, names)
    assert fit.outliers == ("B",)
    assert fit.max_horizontal_m < fit.tolerance_m
    assert any("B is an outlier (2" in w and "mm in height from" in w for w in fit.warnings)
    checks = {c.id: c for c in fit.qa_checks()}
    assert checks["georef.residual_horizontal"].status is Status.PASS
    vertical = checks["georef.residual_vertical"]
    assert vertical.status is Status.WARN
    assert vertical.value is not None
    assert vertical.value > fit.vertical_tolerance_m


def test_vertical_tolerance_is_separate_from_the_horizontal_one() -> None:
    truth = Georeference(rotation_deg=63.75, translation=SITE)
    local = _spread(5, 5)
    world = truth.apply(local)
    world[:, 2] += [0.07, -0.07, 0.0, 0.03, -0.03]  # zero mean: these are the residuals
    fit = _fit(local, world, list("ABCDE"))
    assert (fit.tolerance_m, fit.vertical_tolerance_m) == (0.05, 0.10)
    assert fit.max_vertical_m == pytest.approx(0.07, abs=1e-9)
    assert fit.consistent
    assert all(c.status is Status.PASS for c in fit.qa_checks())
    assert ("Tolerance", "50.0 mm horizontal, 100.0 mm vertical") in fit.summary_rows()
    strict = _fit(local, world, list("ABCDE"), vertical_tolerance_m=0.05)
    assert not strict.consistent
    assert strict.outliers == ()  # A and B miss alike: no single point explains it
    checks = {c.id: c for c in strict.qa_checks()}
    assert checks["georef.residual_vertical"].status is Status.WARN
    assert checks["georef.residual_horizontal"].status is Status.PASS
    assert any("70 mm in height (tolerance 50 mm)" in w for w in strict.warnings)
    assert [row[-1] for row in strict.residual_rows()][:3] == [
        "over tolerance",
        "over tolerance",
        "ok",
    ]
    # The horizontal tolerance does not touch heights.
    assert _fit(local, world, list("ABCDE"), tolerance_m=0.01).consistent
    with pytest.raises(ValueError, match="vertical_tolerance_m"):
        _fit(local, world, vertical_tolerance_m=-0.1)


def test_one_control_height_leaves_the_height_offset_unchecked() -> None:
    """A single height pair fixes H0 with zero redundancy: its residual is 0 by
    construction, so a blunder in it must not pass as a checked height."""
    truth = Georeference(rotation_deg=-20.0, translation=SITE)
    local = _spread(5, 9)
    world = truth.apply(local)
    world[1:, 2] = np.nan  # only P1 has a map height ...
    world[0, 2] += 0.50  # ... and it is 0.5 m wrong
    fit = _fit(local, world)
    assert fit.heights_fitted
    assert fit.redundancy_vertical == 0
    assert fit.transform.translation[2] == pytest.approx(SITE[2] + 0.50, abs=1e-9)
    vertical = next(c for c in fit.qa_checks() if c.id == "georef.residual_vertical")
    assert vertical.status is Status.WARN
    assert vertical.value is None
    assert "unchecked" in vertical.message
    assert any("Only one control point has a height" in w for w in fit.warnings)
    assert "0 height" in fit.format_text()


def test_a_noisy_point_is_not_blamed_when_the_others_scatter_as_much() -> None:
    """Six clean points with 22 mm noise per axis: E misses the 50 mm tolerance when
    fitted without it and leaves the others within it (the tolerance rules alone would
    blame it), but its miss is what the scatter of the others predicts (F-test)."""
    truth = Georeference(rotation_deg=63.75, translation=SITE)
    local = _spread(6, 13)
    rng = np.random.default_rng(13)
    world = truth.apply(local)
    world[:, :2] += rng.normal(0.0, 0.022, (6, 2))
    world[:, 2] += rng.normal(0.0, 0.01, 6)
    fit = _fit(local, world, list("ABCDEF"))
    worst = max(fit.control_points, key=lambda cp: cp.loo_horizontal_m or 0.0)
    assert worst.name == "A"
    assert worst.loo_horizontal_m is not None
    assert worst.loo_horizontal_m > fit.tolerance_m
    keep = np.arange(6) != 0
    others = _fit(local[keep], world[keep])
    assert others.max_horizontal_m <= fit.tolerance_m  # rules (1) to (3) hold for A
    assert fit.outliers == ()
    assert not fit.consistent
    assert any("no single point explains it" in w for w in fit.warnings)


def test_the_significance_test_singles_out_a_blunder_among_four_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With four points, a 0.10 m blunder leaves several points that the tolerance
    rules alone cannot tell apart; only the blundered one stands out from the scatter."""
    import trenchtwin.georef as georef

    truth = Georeference(rotation_deg=63.75, translation=SITE)
    local = _spread(4, 0)
    world = truth.apply(local) + np.random.default_rng(0).normal(0.0, 0.006, (4, 3))
    world[1, 0] += 0.10
    assert _fit(local, world, list("ABCD")).outliers == ("B",)
    monkeypatch.setattr(georef, "_stands_out", lambda *args: True)  # tolerance rules only
    assert _fit(local, world, list("ABCD")).outliers == ()


def test_height_blunder_among_four_points_is_tested_at_five_percent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four heights leave two degrees of freedom for the scatter of the other three.
    D's 0.20 m height error is 7.5 times their RMS scatter (26.5 mm): the F statistic
    is 42.9, above the 5 % value 18.5 but below the 1 % value 98.5, so the looser
    height level is what lets the test name D."""
    import trenchtwin.georef as georef

    truth = Georeference(rotation_deg=-41.0, translation=SITE)
    local = _spread(4, 3)
    world = truth.apply(local)
    world[:, 2] += [0.02, -0.03, 0.01, 0.20]
    fit = _fit(local, world, list("ABCD"))
    assert fit.outliers == ("D",)
    assert fit.max_horizontal_m < 1e-9
    assert any("D is an outlier (200 mm in height from" in w for w in fit.warnings)
    assert georef.OUTLIER_SIGNIFICANCE_VERTICAL == 0.05
    monkeypatch.setattr(georef, "OUTLIER_SIGNIFICANCE_VERTICAL", 0.01)
    strict = _fit(local, world, list("ABCD"))
    assert strict.outliers == ()
    assert not strict.consistent  # still reported, without a culprit


@pytest.mark.parametrize(
    ("component", "estimate_scale", "level"),
    [
        ("plan", False, None),
        ("plan", True, None),
        ("height", False, None),
        ("plan", False, 0.5),
        ("plan", True, 0.5),
        ("height", False, 0.5),
    ],
)
def test_outlier_significance_test_has_its_nominal_false_alarm_rate(
    component: str, estimate_scale: bool, level: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under pure Gaussian noise the F-test rejects a point at its stated level (the
    module's level, or 50 %, where a wrong variance factor shows most), also for a
    point far outside the others, where the rotation and scale of their fit dominate
    its prediction error (d²/S = 11.2). Only two other points carry heights, so the
    height factor 1 + 1/m is 1.5."""
    import trenchtwin.georef as georef

    name = f"OUTLIER_SIGNIFICANCE_{'HORIZONTAL' if component == 'plan' else 'VERTICAL'}"
    if level is None:
        level = float(getattr(georef, name))
    monkeypatch.setattr(georef, name, level)
    rng = np.random.default_rng(7)
    others = np.array([[0.0, 0.0], [6.0, 1.0], [5.0, 7.0], [-1.0, 6.0], [2.5, 3.0]])
    local = np.column_stack(
        [np.vstack([others, [30.0, 12.0]]), np.array([0.0, 0.3, -0.2, 0.1, 0.0, 0.2])]
    )
    mask = np.arange(6) < 5
    # Gate the other component shut and this one open (tolerances far above / below).
    tolerances = (1e-9, 1e9) if component == "plan" else (1e9, 1e-9)
    trials, rejected = 4000, 0
    for _ in range(trials):
        truth = Georeference(rotation_deg=float(rng.uniform(0.0, 360.0)), translation=SITE)
        world = truth.apply(local) + rng.normal(0.0, 0.01, (6, 3))
        world[2:5, 2] = np.nan  # heights on two of the other points (and the tested one)
        fit = _fit(local[mask], world[mask], estimate_scale=estimate_scale)
        res = world - fit.transform.apply(local)
        angle = math.radians(fit.transform.rotation_deg)
        has_h = np.isfinite(world[:, 2])
        rejected += georef._stands_out(
            5, mask, local[:, :2], has_h, angle, res, tolerances, estimate_scale
        )
    # Binomial: 3 standard deviations around the nominal rate.
    spread = 3.0 * math.sqrt(level * (1.0 - level) / trials)
    assert abs(rejected / trials - level) <= spread, rejected / trials


def test_outlier_not_blamed_when_the_others_are_collinear() -> None:
    """A mirrored file (swapped E/N columns) with three marks on a line and one off it:
    the fit to the three fits perfectly, so the fourth looks like a blunder. It is not
    blamed, because a collinear remainder cannot tell a mirror from the truth."""
    truth = Georeference(rotation_deg=20.0, translation=SITE)
    local = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.05, 0.0], [10.0, 8.0, 0.0]])
    world = truth.apply(local)[:, [1, 0, 2]]
    fit = _fit(local, world, list("ABCD"))
    assert fit.outliers == ()
    assert not fit.consistent
    assert any("E/N column order" in w for w in fit.warnings)


def test_outlier_not_blamed_when_it_cannot_be_located() -> None:
    # Three points: the inconsistency is visible but cannot be pinned on one point.
    local, world, names = _blunder_set(n=3)
    world[0, 1] += 0.25
    fit = _fit(local, world, names)
    assert fit.outliers == ()
    assert not fit.consistent
    assert any("fewer than four" in w for w in fit.warnings)
    # Two blunders among six: no single removal makes the rest consistent.
    local, world, names = _blunder_set(n=6)
    world[1, 0] += 0.25
    world[4, 1] -= 0.25
    fit = _fit(local, world, names)
    assert fit.outliers == ()
    assert any("no single point explains it" in w for w in fit.warnings)


def test_leave_one_out_equals_explicit_refit() -> None:
    local, world, names = _blunder_set(seed=11, n=6)
    world[3, 2] = np.nan  # one point without a map height
    fit = _fit(local, world, names)
    for i, cp in enumerate(fit.control_points):
        keep = np.arange(6) != i
        sub = _fit(local[keep], world[keep])
        predicted = sub.transform.apply(local[i : i + 1])[0]
        assert cp.loo_horizontal_m == pytest.approx(
            math.hypot(*(world[i, :2] - predicted[:2])), abs=1e-9
        )
        if cp.loo_vertical_m is not None:
            assert cp.loo_vertical_m == pytest.approx(abs(world[i, 2] - predicted[2]), abs=1e-9)
    assert fit.control_points[3].d_up is None
    assert fit.control_points[3].loo_vertical_m is None


# ── heights ──────────────────────────────────────────────────────────────────


def test_plan_only_control_points_leave_heights_local() -> None:
    truth = Georeference(rotation_deg=10.0, translation=SITE)
    local = _spread(4, 2)
    fit = _fit(local[:, :2], truth.apply(local)[:, :2])
    assert not fit.heights_fitted
    assert fit.transform.translation[2] == 0.0
    assert all(cp.d_up is None for cp in fit.control_points)
    assert any("local vertical frame" in w for w in fit.warnings)
    vertical = next(c for c in fit.qa_checks() if c.id == "georef.residual_vertical")
    assert vertical.status is Status.WARN
    assert vertical.value is None


# ── serialisation and presentation ───────────────────────────────────────────


def test_fit_round_trips_through_strict_json() -> None:
    local, world, names = _blunder_set()
    world[2, 0] += 0.30
    world[4, 2] = np.nan
    fit = _fit(local, world, names, crs="EPSG:25832", exclude_outliers=True)
    text = json.dumps(fit.to_dict(), allow_nan=False)
    assert GeorefFit.from_dict(json.loads(text)) == fit


def test_text_report_lists_every_point() -> None:
    local, world, names = _blunder_set()
    world[2, 0] += 0.30
    text = _fit(local, world, names, crs="EPSG:25832").format_text()
    assert "EPSG:25832" in text
    for name in names:
        assert f"\n{name} " in text
    assert "outlier" in text
    assert "Warning: Control point C is an outlier" in text
    assert all(line == line.rstrip() for line in text.splitlines())


# ── CSV parsing ──────────────────────────────────────────────────────────────


def test_parse_accepts_aliases_semicolons_comments_and_blank_heights() -> None:
    text = (
        "# surveyed 2026-10-30, RTK\n"
        "\n"
        "Point;Easting;Northing;Height;X;Y;Z\n"
        "A;456924.874;5428399.046;112.638;8.903;-22.917;-1.937\n"
        "B;456917.278;5428404.422;;17.826;-20.294;-1.672\n"
    )
    cps = parse_control_points(text)
    assert cps.names == ("A", "B")
    np.testing.assert_array_equal(cps.local[0], [8.903, -22.917, -1.937])
    np.testing.assert_array_equal(cps.world[0], [456924.874, 5428399.046, 112.638])
    assert math.isnan(cps.world[1, 2])


def test_parse_without_names_or_heights() -> None:
    cps = parse_control_points("x\ty\te\tn\n0\t0\t10\t20\n5\t0\t15\t20\n")
    assert cps.names == ("P1", "P2")
    assert np.isnan(cps.local[:, 2]).all()
    assert np.isnan(cps.world[:, 2]).all()


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no header"),
        ("x,y,e\n1,2,3\n4,5,6\n", "missing column"),
        ("x,y,e,n,q\n1,2,3,4,5\n6,7,8,9,0\n", "header"),
        ("x,y,e,n,east\n1,2,3,4,5\n6,7,8,9,0\n", "distinct"),
        ("x,y,e,n\n1,2,3,4\n", "at least two"),
        ("x,y,e,n\n1,2,3,4\n5,6,7\n", "data row 2: 3 fields"),
        ("x,y,e,n\n1,2,3,4\n5,6,7,8,9\n", "data row 2"),
        ("x,y,e,n\n1,2,3,4\n5,6,7,8.5.1\n", r"data row 2, column n: '8\.5\.1' is not a number"),
        ("x,y,e,n\n1,2,3,4\n5,,7,8\n", "column y"),
        ("x,y,e,n\n1,2,3,inf\n5,6,7,8\n", "not a finite number"),
        ("name,x,y,e,n\nA,1,2,3,4\nA,5,6,7,8\n", "duplicate point name"),
        ("x;y;e;n\n1,5;2;3;4\n5;6;7;8\n", "decimal separator"),
    ],
)
def test_parse_rejects_bad_files_with_a_precise_message(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_control_points(text)


def test_parse_rejects_too_many_rows() -> None:
    rows = "".join(f"{i},0,{i},0\n" for i in range(MAX_CONTROL_POINTS + 1))
    with pytest.raises(ValueError, match="more than"):
        parse_control_points("x,y,e,n\n" + rows)


def test_load_reads_bom_and_names_the_file_not_its_directory(tmp_path) -> None:
    path = tmp_path / "secret-dir" / "cp.csv"
    path.parent.mkdir()
    path.write_bytes("﻿x,y,e,n\n0,0,1,1\n5,0,6,1\n".encode())
    assert load_control_points(path).names == ("P1", "P2")
    path.write_text("x,y,e,n\n0,0,1,1\n")
    with pytest.raises(ValueError, match=r"cp\.csv") as info:
        load_control_points(path)
    assert "secret-dir" not in str(info.value)


def test_parse_turns_csv_module_errors_into_value_errors() -> None:
    huge = "9" * 200_000  # beyond the csv module's field size limit (128 KiB)
    with pytest.raises(ValueError, match="data row 2: field larger than field limit") as info:
        parse_control_points(f'x,y,e,n\n0,0,1,1\n"{huge}",0,6,1\n', source="cp.csv")
    assert str(info.value).startswith("cp.csv, data row 2")
    assert len(str(info.value)) < 200


def test_load_caps_the_file_size_and_requires_utf8(tmp_path) -> None:
    path = tmp_path / "cp.csv"
    body = "x,y,e,n\n0,0,1,1\n5,0,6,1\n"
    padding = "# " + "-" * (MAX_CONTROL_POINTS_BYTES - len(body) - 3) + "\n"
    path.write_text(padding + body)
    assert path.stat().st_size == MAX_CONTROL_POINTS_BYTES
    assert len(load_control_points(path)) == 2  # exactly at the limit: accepted
    path.write_text("#" + padding + body)
    with pytest.raises(ValueError, match=r"cp\.csv: larger than 64 KB"):
        load_control_points(path)
    path.write_bytes(b"x,y,e,n\n0,0,1,1\n5,0,6,\xff\n")
    with pytest.raises(ValueError, match=r"cp\.csv: not UTF-8 text"):
        load_control_points(path)


def test_control_points_validate_their_arrays() -> None:
    with pytest.raises(ValueError, match="shape"):
        ControlPoints(("A",), np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="names"):
        ControlPoints(("A",), np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="unique"):
        ControlPoints(("A", "A"), np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="plan coordinates"):
        ControlPoints(("A", "B"), np.array([[np.nan, 0, 0], [1, 1, 1]]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="heights"):
        ControlPoints(("A", "B"), np.array([[0, 0, np.inf], [1, 1, 1]]), np.zeros((2, 3)))


# ── clouds and the original API ────────────────────────────────────────────────


def test_georeference_cloud_replaces_the_source_crs() -> None:
    cloud = PointCloud(np.array([[1.0, 0.0, -1.5], [0.0, 2.0, 0.0]]), crs="EPSG:4978")
    geo = Georeference(rotation_deg=90.0, translation=SITE)
    out = georeference_cloud(cloud, geo)
    assert out.crs is None  # the source CRS no longer describes the coordinates
    np.testing.assert_allclose(out.world, geo.apply(cloud.world), rtol=0, atol=1e-9)
    assert out.offset[0] > 0  # UTM-size coordinates get a precision offset
    labelled = Georeference(translation=SITE, crs="EPSG:25832")
    assert georeference_cloud(cloud, labelled).crs == "EPSG:25832"


def test_estimate_georeference_accepts_what_the_original_accepted() -> None:
    """The original estimate_georeference accepted any set whose points do not
    coincide; the stricter geometry checks of the control-point workflow are opt-in."""
    truth = Georeference(rotation_deg=33.0, translation=FRANKFURT)
    close = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.1], [0.3, 0.6, 0.0]])  # spans 0.85 m
    collinear = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.01, 0.0]])
    for local in (close, collinear):
        fit = estimate_georeference(local, truth.apply(local))
        assert fit.rotation_deg == pytest.approx(33.0, abs=1e-6)
        np.testing.assert_allclose(fit.translation, FRANKFURT, atol=1e-6)
    with pytest.raises(ValueError, match="span only"):
        estimate_georeference(close, truth.apply(close), min_baseline_m=1.0)
    with pytest.raises(ValueError, match="collinear"):
        estimate_georeference(
            collinear, truth.apply(collinear), min_offset_m=0.2, allow_collinear=False
        )


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("name,x,y,e,n\n" + "A" * 33 + ",0,0,0,0\nB,5,0,5,0\n", "column name"),
        ('name,x,y,e,n\n"A\x07",0,0,0,0\nB,5,0,5,0\n', "printable"),
    ],
)
def test_parse_rejects_bad_point_names(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_control_points(text)


def test_parse_errors_echo_at_most_a_short_excerpt() -> None:
    junk = "9" * 5_000 + "x"
    for text in (f"x,y,e,n,{junk}\n1,2,3,4,5\n6,7,8,9,0\n", f"x,y,e,n\n1,2,3,4\n5,6,7,{junk}\n"):
        with pytest.raises(ValueError, match="…") as info:
            parse_control_points(text)
        assert len(str(info.value)) < 200


def test_control_point_names_are_validated() -> None:
    with pytest.raises(ValueError, match="printable"):
        ControlPoints(("A", ""), np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="printable"):
        ControlPoints.from_arrays(np.zeros((2, 3)), np.zeros((2, 3)), ["A", "B" * 33])


# ── the original API (estimate_georeference / Georeference) is unchanged ─────

FRANKFURT = (477_000.0, 5_552_000.0, 100.0)


def _original_api_points(
    geo: Georeference, n: int = 4, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    local = np.random.default_rng(seed).uniform(-15, 15, size=(n, 3))
    return local, geo.apply(local)


@given(rotation=st.floats(-179.9, 179.9), scale=st.floats(0.9, 1.1), n=st.integers(2, 8))
@settings(max_examples=60, deadline=None)
def test_original_api_estimate_recovers_exact_transform(
    rotation: float, scale: float, n: int
) -> None:
    """The original test, unchanged (its tolerances allow for the float64 rounding of
    UTM-size inputs; the 1e-9 tests above control that floor explicitly)."""
    truth = Georeference(rotation_deg=rotation, translation=FRANKFURT, scale=scale)
    local, world = _original_api_points(truth, n)
    fit = estimate_georeference(local, world, estimate_scale=True, crs="EPSG:25832")
    assert isinstance(fit, Georeference)
    assert fit.rotation_deg == pytest.approx(rotation, abs=1e-6)
    assert fit.scale == pytest.approx(scale, rel=1e-9)
    np.testing.assert_allclose(fit.translation, FRANKFURT, atol=1e-6)
    assert fit.rmse_m == pytest.approx(0.0, abs=1e-6)
    assert fit.crs == "EPSG:25832"


def test_original_api_estimate_noisy_points_have_small_residual() -> None:
    truth = Georeference(rotation_deg=17.0, translation=FRANKFURT)
    local, world = _original_api_points(truth, 6)
    world = world + np.random.default_rng(1).normal(0, 0.01, world.shape)
    fit = estimate_georeference(local, world)
    assert fit.scale == 1.0
    assert fit.rotation_deg == pytest.approx(17.0, abs=0.1)
    assert fit.rmse_m is not None
    assert 0.0 < fit.rmse_m < 0.03


def test_original_api_apply_inverse_roundtrip_keeps_precision() -> None:
    geo = Georeference(rotation_deg=-63.2, translation=FRANKFURT, scale=1.0003)
    pts = np.random.default_rng(2).uniform(-50, 50, size=(1000, 3))
    np.testing.assert_allclose(geo.inverse(geo.apply(pts)), pts, atol=1e-9)


def test_original_api_apply_to_cloud_moves_into_crs_with_offset() -> None:
    geo = Georeference(rotation_deg=90.0, translation=FRANKFURT, crs="EPSG:25832")
    cloud = PointCloud(
        np.array([[1.0, 0.0, -1.5], [0.0, 2.0, 0.0]]),
        intensity=np.array([0.2, 0.8]),
        rgb=np.array([[255, 0, 0], [0, 255, 0]]),
    )
    out = geo.apply_to_cloud(cloud)
    np.testing.assert_array_equal(
        out.world, [[477000.0, 5552001.0, 98.5], [476998.0, 5552000.0, 100.0]]
    )
    assert out.crs == "EPSG:25832"
    assert out.offset[0] > 0
    np.testing.assert_array_equal(out.rgb, cloud.rgb)
    np.testing.assert_allclose(out.intensity, cloud.intensity)
    # Unlike georeference_cloud, apply_to_cloud keeps the source CRS when unset.
    kept = Georeference().apply_to_cloud(PointCloud(np.zeros((1, 3)), crs="EPSG:4978"))
    assert kept.crs == "EPSG:4978"


@pytest.mark.parametrize(
    ("local", "world", "match"),
    [
        (np.zeros((1, 3)), np.zeros((1, 3)), "at least two"),
        (np.zeros((3, 2)), np.zeros((3, 2)), "shape"),
        (np.zeros((3, 3)), np.zeros((2, 3)), "shape"),
        (np.ones((3, 3)), np.ones((3, 3)), "coincide"),
        (np.array([[0, 0, 0], [1, np.nan, 0]]), np.zeros((2, 3)), "NaN"),
    ],
)
def test_original_api_estimate_rejects_invalid_points(
    local: np.ndarray, world: np.ndarray, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        estimate_georeference(local, world)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"scale": 0.0}, "scale"),
        ({"scale": float("nan")}, "scale"),
        ({"rotation_deg": float("inf")}, "rotation"),
        ({"translation": (0, 0)}, "translation"),
    ],
)
def test_georeference_rejects_invalid_parameters(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Georeference(**kwargs)


def test_describe_is_one_line_with_crs_rotation_and_origin() -> None:
    geo = Georeference(rotation_deg=128.3, translation=SITE, crs="EPSG:25832")
    assert geo.describe() == (
        "EPSG:25832: rotation 128.3000 deg, scale 1, local origin at "
        "E 456912.400 N 5428377.850 H 114.600"
    )
    local, world, names = _blunder_set()
    line = _fit(local, world, names, crs="EPSG:25832").describe()
    assert line.startswith("EPSG:25832 · 5 of 5 control points · rotation 63.7")
    assert "mm horizontal" in line
    assert "\n" not in line
