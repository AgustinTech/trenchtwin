"""Floors and grounds that are not planes, sparse scans and curved trenches.

Regressions from a verification round on scenes the project generator cannot build: a floor
undulating along the axis (bucket scallops), a floor rougher than the rest of the scan, a
steep floor, decimetres of ground relief around a narrow trench, a sparse scan of ducts on a
narrow floor and a trench curving in plan. The scenes come from :mod:`scene_builder`, which
shares nothing with the analysis code.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from scene_builder import shaped_trench
from trenchtwin.config import AnalysisConfig
from trenchtwin.core import analyze
from trenchtwin.core._legacy.models import PointCloud as LegacyCloud
from trenchtwin.core._legacy.pipes import _coverage_ok
from trenchtwin.core._legacy.trench import detect_trench


def _warned(an, text: str) -> bool:
    return any(text in w for w in an.warnings)


@pytest.mark.parametrize(("width", "wavelength"), [(0.6, 1.0), (0.8, 1.5), (1.5, 0.6)])
def test_undulating_floor_is_no_pipe_and_its_mean_is_the_depth(
    width: float, wavelength: float
) -> None:
    # +-4 cm scallops along an empty trench: in a view along the axis they fill a band of
    # heights that circles fit, and the lowest layer of a station sits in their troughs
    cloud, truth = shaped_trench(
        width=width, floor_wave=0.04, floor_wavelength=wavelength, noise=0.005, seed=3
    )
    an = analyze(cloud, AnalysisConfig())
    assert an.utilities == []
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.005)


def test_a_pipe_on_an_undulating_floor_is_found_once() -> None:
    cloud, truth = shaped_trench(
        width=0.8, floor_wave=0.04, floor_wavelength=1.0, pipes=((0.055, 0.15),), seed=4
    )
    an = analyze(cloud, AnalysisConfig())
    assert [round(u.diameter_mm, -1) for u in an.utilities] == [110.0]
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.006)


@pytest.mark.parametrize("floor_noise", [0.01, 0.015])
def test_a_floor_rougher_than_the_ground_is_measured_at_its_centre(floor_noise: float) -> None:
    # the floor seen at grazing angles is noisier than the ground: its lowest layer lies a
    # noise sigma or more below it, and its spread is no sign of debris on it
    cloud, truth = shaped_trench(
        width=0.8, floor_noise=floor_noise, pipes=((0.055, 0.2),), noise=0.004, seed=5
    )
    an = analyze(cloud, AnalysisConfig())
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.005)
    assert not _warned(an, "Something not identified as a pipe lies on the floor")


def test_a_steep_floor_is_measured_at_its_centre() -> None:
    cloud, truth = shaped_trench(width=0.8, floor_slope=0.08, noise=0.006, seed=6)
    an = analyze(cloud, AnalysisConfig())
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.005)


_ON_FLOOR = "Something not identified as a pipe lies on the floor"


@pytest.mark.parametrize(
    ("width", "fall", "pipes"),
    [
        (1.0, 0.03, ()),
        (1.2, 0.05, ()),
        (1.5, 0.08, ()),
        (1.2, -0.06, ((0.055, 0.0),)),
        (1.5, 0.08, ((0.055, 0.2),)),
    ],
)
def test_a_floor_falling_across_the_trench_is_measured_in_its_middle(
    width: float, fall: float, pipes: tuple[tuple[float, float], ...]
) -> None:
    # Regression: the floor strips follow the fall across the trench, so they never agreed and
    # the level fell back to the lowest layer, the deep side: depth 0.75-5.5 cm too deep, volume
    # up to 4.5 % high, a false "something lies on the floor" warning, and a DN110 beside the
    # middle of an 8 % fall came out 174 mm (the pipe search took the high side for it)
    cloud, truth = shaped_trench(
        width=width, floor_cross_slope=fall, pipes=pipes, noise=0.006, density=3000.0, seed=11
    )
    an = analyze(cloud, AnalysisConfig())
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.004)
    assert an.geometry.volume == pytest.approx(truth["volume"], rel=0.005)
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([110.0] * len(pipes), abs=6.0)
    assert not _warned(an, _ON_FLOOR)


@pytest.mark.parametrize(
    ("width", "seed", "pipes"),
    [(1.2, 1, ((0.055, 0.15),)), (1.2, 2, ()), (0.8, 2, ((0.055, 0.15),))],
)
def test_scan_noise_correlated_in_space_is_no_debris_on_the_floor(
    width: float, seed: int, pipes: tuple[tuple[float, float], ...]
) -> None:
    # Regression: a phone scan warps smoothly by millimetres over decimetres (8 mm here, on
    # 2.5 mm of white noise). The floor strips then disagree by more than their standard
    # errors, and the level fell back to the lowest layer, located with the ground's local
    # noise: 6-10 mm too deep and a false "something lies on the floor" warning
    cloud, truth = shaped_trench(
        width=width, warp=0.008, warp_length=0.3, noise=0.0025, pipes=pipes, seed=seed
    )
    an = analyze(cloud, AnalysisConfig())
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.004)
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([110.0] * len(pipes), abs=6.0)
    assert not _warned(an, _ON_FLOOR)


@pytest.mark.parametrize("relief", [0.07, 0.1])
def test_ground_relief_is_not_scan_noise(relief: float) -> None:
    # a narrow trench with a centred DN110 under a ground rising and falling by decimetres:
    # taking the relief for scan noise widened every floor and pipe threshold until the floor
    # beside the pipe was lost and the pipe was reported as uncertain
    cloud, truth = shaped_trench(
        width=0.3, pipes=((0.055, 0.0),), ground_relief=relief, noise=0.004, seed=7
    )
    an = analyze(cloud, AnalysisConfig())
    assert [round(u.diameter_mm, -1) for u in an.utilities] == [110.0]
    assert not _warned(an, "scan noise")
    assert not _warned(an, "floor between the walls is hidden")
    # the ground plane is fitted through the relief, so depth carries a little of it
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.015)


def test_scan_noise_is_measured_about_local_planes_of_the_ground() -> None:
    cloud, _ = shaped_trench(width=0.6, ground_relief=0.1, noise=0.005, seed=8)
    trench = detect_trench(LegacyCloud(points=cloud.xyz), seed=0)
    assert trench.ground_sigma > 0.012
    assert trench.scan_sigma == pytest.approx(0.005, rel=0.2)


@pytest.mark.parametrize("seed", [2, 3])
def test_sparse_ducts_on_a_narrow_floor_are_reported(seed: int) -> None:
    # a phone sees the floor and the walls of a narrow, deep trench at grazing angles: too few
    # points there for the ducts to be fitted or the floor to be checked at the wall foot, so
    # the floor level sits on the ducts (3-4 cm short), which the analysis must say
    cloud, truth = shaped_trench(
        length=5.3,
        width=0.26,
        depth=1.7,
        pipes=((0.025, 0.043), (0.032, -0.052)),
        density=400.0,
        visibility=0.25,
        noise=0.0065,
        seed=seed,
    )
    an = analyze(cloud, AnalysisConfig())
    assert an.utilities == []
    assert an.geometry.depth_mean < truth["depth"] - 0.02
    assert _warned(an, "could not be checked against the foot of the walls")


@pytest.mark.parametrize(("radius", "warned"), [(0.0, False), (80.0, False), (25.0, True)])
def test_a_trench_curving_in_plan_is_reported(radius: float, warned: bool) -> None:
    # over 6 m an arc of radius 25 m bows 18 cm off its chord, one of 80 m 5.6 cm
    cloud, truth = shaped_trench(width=0.6, curve_radius=radius, seed=10)
    an = analyze(cloud, AnalysisConfig())
    assert _warned(an, "The trench curves in plan") is warned
    assert an.geometry.width_bottom == pytest.approx(truth["width_bottom"], abs=0.01)


def test_a_circle_whose_crown_is_unseen_is_no_pipe() -> None:
    # inliers on the side and bottom of a circle (a wall and a floor crest in the corner of a
    # trench) and none on its top: a scan from above always sees a pipe's crown
    rng = np.random.default_rng(0)
    r, n = 0.3, 600
    x = np.array([0.0, r, r, 0.0, 0.0])  # centre (0, r), radius r, along the axis
    u = rng.uniform(-3.0, 3.0, n)
    ang = np.concatenate(
        [
            rng.uniform(math.radians(-180), math.radians(-60), n // 2),  # bottom and side
            rng.uniform(math.radians(150), math.radians(180), n - n // 2),  # up the wall
        ]
    )
    q = np.column_stack([r * np.cos(ang), r + r * np.sin(ang)])
    assert not _coverage_ok(q, u, x, 6.0)
    top = rng.uniform(math.radians(20), math.radians(160), n)
    crown = np.column_stack([r * np.cos(top), r + r * np.sin(top)])
    assert _coverage_ok(crown, u, x, 6.0)


def test_the_pipe_search_follows_only_floor_relief_seen_from_wall_to_wall() -> None:
    from trenchtwin.core._geometry import FloorModel
    from trenchtwin.core._pipeline import _floor_relief

    st = np.arange(9) * 0.25
    wave = 0.04 * np.sin(2.0 * math.pi * st / 1.0 + 0.3)
    ones = np.ones(9, dtype=bool)

    def relief(h: np.ndarray, seen: np.ndarray | None, se: float | None = None) -> np.ndarray:
        level_se = None if se is None else np.full(9, se)
        floor = FloorModel(st, h, ones, 0.005, False, ~ones, wall_to_wall=seen, level_se=level_se)
        return _floor_relief(floor, st, 0.0, 0.0, 0.005)

    # a wave seen from wall to wall is followed where it departs from the line beyond noise
    out = relief(wave, ones)
    big = np.abs(wave) > 0.01
    np.testing.assert_allclose(out[big], wave[big])
    assert np.all(out[~big] == 0.0)
    # a level known to a fraction of the scan noise shows relief well under two noise sigmas
    # (a 2 cm wave under 11 mm noise): it is tested against its standard error instead
    np.testing.assert_allclose(relief(wave, ones, se=0.002), wave)
    out = relief(wave, ones, se=0.005)
    big = np.abs(wave) > 0.015
    np.testing.assert_allclose(out[big], wave[big])
    assert np.all(out[~big] == 0.0)
    # a departure under a quarter of the scan noise moves no fit and is not followed
    assert np.all(relief(0.001 * np.sign(wave), ones, se=1e-5) == 0.0)
    # levels that may sit on a pipe (not seen from wall to wall) are never followed
    assert np.all(relief(wave, None) == 0.0)
    assert np.all(relief(wave, np.arange(9) < 2) == 0.0)
    # a station between two seen ones is interpolated; a longer gap is unknown
    gap1 = ones.copy()
    gap1[4] = False
    assert relief(np.full(9, 0.03), gap1)[4] == pytest.approx(0.03)
    gap3 = ones.copy()
    gap3[3:6] = False
    assert np.all(relief(np.full(9, 0.03), gap3)[3:6] == 0.0)
    # where the floor is not told, the relief an earlier profile told stays
    floor = FloorModel(st, np.full(9, 0.03), ones, 0.005, False, ~ones, wall_to_wall=gap3)
    prior = np.full(9, -0.02)
    out = _floor_relief(floor, st, 0.0, 0.0, 0.005, prior)
    assert np.all(out[3:6] == -0.02)
    np.testing.assert_allclose(out[gap3], 0.03)
