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
from trenchtwin.core import _pipeline, analyze
from trenchtwin.core._detection.models import PointCloud as DetectionCloud
from trenchtwin.core._detection.models import Trench as DetectedTrench
from trenchtwin.core._detection.pipes import _coverage_ok
from trenchtwin.core._detection.trench import detect_trench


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


@pytest.mark.parametrize(("width", "wavelength", "seed"), [(0.4, 6.0, 2), (1.0, 3.0, 1)])
def test_a_floor_undulating_over_metres_is_no_pipe(
    width: float, wavelength: float, seed: int
) -> None:
    # Regression: seen along the axis, a floor rising and falling by 5 cm over metres fills a
    # band of heights through which circles gather inliers all along the trench; within each
    # slice across the axis those inliers lie flat where a pipe's arc would curve. Without
    # that test (_follows_arc) two to six false pipes were reported in these trenches.
    cloud, truth = shaped_trench(
        width=width, floor_wave=0.05, floor_wavelength=wavelength, noise=0.004, seed=seed
    )
    an = analyze(cloud, AnalysisConfig())
    assert an.utilities == []
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.005)


@pytest.mark.parametrize(
    ("width", "radius", "offset", "wave", "wavelength", "noise", "seed"),
    [
        (0.6, 0.045, -0.1, 0.035, 2.5, 0.010, 202),
        (0.6, 0.055, -0.1, 0.02, 1.0, 0.012, 202),
        (1.3, 0.055, -0.1, 0.02, 2.5, 0.010, 202),
        (1.3, 0.045, 0.12, 0.02, 1.0, 0.012, 201),
    ],
)
def test_a_pipe_on_the_crests_of_a_wavy_floor_keeps_its_size_at_high_noise(
    width: float,
    radius: float,
    offset: float,
    wave: float,
    wavelength: float,
    noise: float,
    seed: int,
) -> None:
    # Regression: a straight pipe rests on the crests of a floor undulating along the trench.
    # At 10-12 mm noise the floor's departures from its line (2-3.5 cm) were under two noise
    # sigmas, so the pipe search took the floor flat and fitted the pipe down to its mean
    # level: DN90 141 mm, DN110 129-130 mm. A station level is the centre of hundreds of
    # points; its departure is tested against its standard error instead, and the search
    # runs again on the relief measured beside the pipes.
    cloud, _ = shaped_trench(
        width=width,
        floor_wave=wave,
        floor_wavelength=wavelength,
        pipes=((radius, offset),),
        noise=noise,
        density=3000.0,
        seed=seed,
    )
    an = analyze(cloud, AnalysisConfig())
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([2000.0 * radius], abs=8.0)


@pytest.mark.parametrize("noise", [0.005, 0.01])
def test_a_pipe_bending_with_a_long_floor_wave_keeps_its_size(noise: float) -> None:
    # A flexible duct bends with a floor undulating over metres instead of resting on its
    # crests: a straight cylinder only on the heights above the floor's relief. Fitted as if
    # it bridged the floor, a DN110 on a 3.5 cm wave came out 94-95 mm (79-83 mm before the
    # search followed relief at all); the search also fits the pipes above the relief and
    # keeps them when they explain the points clearly better.
    cloud, _ = shaped_trench(
        width=0.6,
        floor_wave=0.035,
        floor_wavelength=3.0,
        pipes=((0.055, 0.1),),
        pipes_bend=True,
        noise=noise,
        seed=301,
    )
    an = analyze(cloud, AnalysisConfig())
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([110.0], abs=8.0)


def test_the_pipe_search_runs_again_while_the_floor_beside_the_pipes_keeps_changing() -> None:
    # The floor profile is measured again with the pipes found on it, and the pipe search
    # then runs on its relief. A duct bending with the floor hides the floor beside it until
    # it is fitted right, so the relief that profile told was still partial: the search took
    # the duct for a stiff 83 mm pipe, and only the profile measured after it saw the floor
    # at the station that decides it.
    cloud, _ = shaped_trench(
        width=0.6,
        floor_wave=0.035,
        floor_wavelength=3.0,
        pipes=((0.055, 0.1),),
        pipes_bend=True,
        noise=0.005,
        seed=307,
    )
    an = analyze(cloud, AnalysisConfig())
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([110.0], abs=8.0)


def test_the_second_pipe_search_does_not_lose_ducts_the_first_one_found() -> None:
    # Regression: two DN64 ducts covering a 0.5 m floor at 14 mm noise were found by the
    # first pipe search; the floor measured beside them then departed from the line by a few
    # millimetres here and there, that was taken for relief, and the second search on it lost
    # both. Four rules each keep that from happening (see the tests of _floor_relief and
    # _relief_beside_pipes): relief is measured about the new profile's own line, exceeds half
    # a noise sigma, shows at three stations or more, and moves by a noise sigma to search again.
    cloud, _ = shaped_trench(
        length=4.5,
        width=0.5,
        pipes=((0.032, -0.07), (0.032, 0.07)),
        noise=0.014,
        density=1600.0,
        seed=2,
    )
    an = analyze(cloud, AnalysisConfig())
    # noise over 0.4 radii: the diameters are reported as uncertain, the ducts must be there
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([64.0, 64.0], abs=10.0)


def test_a_search_on_relief_that_loses_pipes_does_not_replace_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression (OpenTrench3D Heating Area 1, Area_1_Site_3_part_2): the floor measured
    # beside two DN400 departed from its line at three stations (-37, -29 and +76 mm, at 3 mm
    # scan noise), the second search ran on that relief, measured the floor layer 27 mm thick
    # instead of 10 mm and widened its tolerances with it; every fit of the pipes then left
    # over 20 mm of residuals, and pieces of them were found over 5.7 of their 11.5 m. A
    # synthetic cylinder survives such a relief, so here the search on it loses a pipe, as the
    # real one did: the pipes found over the flat floor, which run clearly farther, stand.
    cloud, _ = shaped_trench(
        length=6.6, width=1.8, pipes=((0.2, 0.25), (0.2, -0.3)), noise=0.005, seed=0
    )

    def spikes(floor: object, stations_u: np.ndarray, *args: object) -> np.ndarray:
        out = np.zeros(len(stations_u))
        for u, departure in ((1.11, -0.037), (1.35, -0.029), (2.34, 0.076)):
            out[int(np.argmin(np.abs(stations_u - u)))] = departure
        return out

    search = _pipeline.detect_pipes

    def loses_a_pipe_on_relief(
        cloud: DetectionCloud, trench: DetectedTrench, **kwargs: object
    ) -> list:
        found = search(cloud, trench, **kwargs)
        heights = np.asarray(trench.centre_line)[:, 2]
        return found[:1] if np.abs(np.diff(heights, 2)).max() > 1e-6 else found

    monkeypatch.setattr(_pipeline, "_relief_beside_pipes", spikes)
    monkeypatch.setattr(_pipeline, "detect_pipes", loses_a_pipe_on_relief)
    an = analyze(cloud, AnalysisConfig())
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([400.0, 400.0], abs=10.0)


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


@pytest.mark.parametrize(("length", "width", "seed"), [(4.6, 1.0, 1), (4.6, 1.4, 6), (6.0, 1.4, 6)])
def test_a_floor_stepping_down_is_not_read_as_covered_above_the_step(
    length: float, width: float, seed: int
) -> None:
    # Regression: the wall foot is located over a metre along the axis; at the station above
    # a 22 cm step that window reached the lower foot beyond it, so the station read its own
    # floor as covered ("an undetected pipe may lie on it") and took the lower level: the
    # mean depth came out 9-16 mm too deep. The station that straddles the step still takes
    # the lower level (the stations are 0.25 m apart), a few millimetres.
    cloud, truth = shaped_trench(
        length=length,
        width=width,
        floor_step=0.22,
        noise=0.008,
        density=3000.0,
        seed=seed,
    )
    an = analyze(cloud, AnalysisConfig())
    assert not _warned(an, "hidden")
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.008)


def _profile_error_away_from(an, truth: dict, at: float, reach: float) -> float:
    """Largest depth error (m) of the long profile at stations over ``reach`` from ``u = at``
    (the builder's axis; the profile stations are mapped onto it by the fitted frame)."""
    prof = an.geometry.profile
    sign = 1.0 if float(an.frame.u @ truth["axis"]) > 0 else -1.0
    u = sign * (prof.stations - an.geometry.length / 2)
    true_depth = 1.2 + truth["step"] * np.clip((u - at) / max(truth["ramp"], 1e-9) + 0.5, 0, 1)
    if truth["ramp"] <= 0:
        true_depth = 1.2 + truth["step"] * (u > at)
    far = (np.abs(u - at) > reach) & (np.abs(u) < an.geometry.length / 2 - 0.2)
    return float(np.max(np.abs(prof.depth[far] - true_depth[far])))


@pytest.mark.parametrize(
    ("step", "width", "seed", "noise"),
    [(0.30, 1.2, 1, 0.006), (0.35, 0.8, 2, 0.006), (0.35, 1.2, 0, 0.009), (0.45, 0.8, 0, 0.006)],
)
def test_an_empty_trench_with_a_deep_floor_step_has_no_pipes(
    step: float, width: float, seed: int, noise: float
) -> None:
    # Regression: the floor was searched in a band about the detector's straight floor line,
    # which a 0.30-0.45 m step leaves far from the upper floor next to it. The profile took
    # the lower level there and the upper floor, standing above it, was fitted as 2-4 pipes.
    cloud, _ = shaped_trench(width=width, floor_step=step, noise=noise, density=2500.0, seed=seed)
    an = analyze(cloud, AnalysisConfig())
    assert an.utilities == []


# Held-out scenes, exact values: rounded ones did not reproduce the failure. The detector took
# the slope of the centre line's least-squares line, which a step near one end tilts by 6 %, out
# of a floor its frame had levelled on the points: the heights above the floor then fell
# 0.2-0.37 m along the trench and floor points became candidates.
_STEP_SCENE = {"length": 7.0, "density": 2500.0, "floor_wave": 0.0}


def test_an_empty_trench_with_a_floor_step_battered_walls_and_high_noise_has_no_pipes() -> None:
    # Regression: six 100-221 mm pipes along the floor.
    cloud, _ = shaped_trench(
        **_STEP_SCENE,
        width=1.3797912934459315,
        depth=1.9417543835241045,
        batter_l_deg=15.0,
        batter_r_deg=15.0,
        floor_step=0.2,
        floor_step_at=1.8441220384741612,
        floor_slope=0.02,
        noise=0.014942985178038657,
        yaw_deg=129.47807110701768,
        seed=568,
    )
    assert analyze(cloud).utilities == []


@pytest.mark.parametrize(
    ("scene", "radius"),
    [
        (  # regression: the DN160 came out 205 mm
            {
                "width": 1.508683637762909,
                "depth": 1.507085435212442,
                "floor_step_at": 1.6285233964925738,
                "pipes": ((0.1, 0.0, -0.9, 75.0), (0.08, 0.10144330228388963)),
                "noise": 0.007879187176510573,
                "yaw_deg": 16.786011007717075,
                "seed": 557,
            },
            0.08,
        ),
        (  # regression: the DN110 came out 156 mm (the DN400 crossing at 60 deg is not found)
            {
                "width": 0.8634095898169774,
                "depth": 1.6089078108765937,
                "batter_l_deg": 15.0,
                "batter_r_deg": 15.0,
                "floor_step_at": 1.5814744118062918,
                "pipes": ((0.2, 0.0, -0.0, 60.0), (0.055, -0.1603425551260753)),
                "noise": 0.010216850149546422,
                "yaw_deg": 131.66575091862762,
                "seed": 542,
            },
            0.055,
        ),
    ],
)
def test_a_pipe_along_a_stepped_floor_keeps_its_size(scene: dict, radius: float) -> None:
    cloud, _ = shaped_trench(**_STEP_SCENE, floor_step=0.35, **scene)
    (along,) = [u for u in analyze(cloud).utilities if u.crossing_angle_deg < 10.0]
    assert along.radius == pytest.approx(radius, abs=0.004)


@pytest.mark.parametrize(
    ("width", "depth", "batter", "step", "at", "pipes", "noise", "yaw", "seed"),
    [
        (
            0.6942,
            1.3543,
            8.0,
            0.299,
            -0.186,
            ((0.1575, 0.1389), (0.08, -0.1943)),
            0.0068,
            101.8,
            909,
        ),
        (
            0.8992,
            1.9334,
            15.0,
            0.2559,
            -0.9835,
            ((0.055, -0.2362), (0.1575, 0.2346)),
            0.0061,
            41.8,
            936,
        ),
    ],
)
def test_a_floor_step_beside_two_pipes_is_modelled(
    width: float,
    depth: float,
    batter: float,
    step: float,
    at: float,
    pipes: tuple[tuple[float, float], ...],
    noise: float,
    yaw: float,
    seed: int,
) -> None:
    # Regression: two pipes side by side hid one half of the floor, and a station's level was
    # kept only where seen on both halves, so the step was not modelled and the pipe search
    # followed it as relief: a DN160 beside a DN315 was lost, a DN110 came out 98 mm.
    cloud, _ = shaped_trench(
        length=7.0,
        width=width,
        depth=depth,
        batter_l_deg=batter,
        batter_r_deg=batter,
        floor_step=step,
        floor_step_at=at,
        pipes=pipes,
        density=2500.0,
        noise=noise,
        yaw_deg=yaw,
        seed=seed,
    )
    found = sorted(u.diameter_mm for u in analyze(cloud).utilities)
    assert found == pytest.approx(sorted(2000.0 * r for r, _ in pipes), abs=8.0)


def test_a_large_pipe_crossing_a_stepped_floor_is_found_and_no_pipe_along_it() -> None:
    # Regression: an 85 mm pipe along the floor instead of the DN315 crossing it.
    cloud, _ = shaped_trench(
        **_STEP_SCENE,
        width=0.9973124168561502,
        depth=1.0591946467103945,
        floor_step=0.35,
        floor_step_at=1.7283296343129515,
        floor_slope=0.02,
        pipes=((0.1575, 0.0, -0.0, 85.0),),
        noise=0.014177993601337853,
        yaw_deg=22.499920558309153,
        seed=540,
    )
    (pipe,) = analyze(cloud).utilities
    assert pipe.radius == pytest.approx(0.1575, abs=0.006)
    assert pipe.crossing_angle_deg == pytest.approx(85.0, abs=2.0)


@pytest.mark.parametrize(
    ("step", "at", "ramp", "seed"),
    [
        (0.30, 0.0, 0.0, 1),
        (0.45, 0.0, 0.0, 2),
        (0.35, 1.0, 0.0, 3),
        (0.45, -1.0, 0.0, 4),
        (0.30, 0.0, 0.4, 5),
        (0.45, 0.5, 0.8, 6),
    ],
)
def test_a_deep_floor_step_or_steep_ramp_stays_where_it_is(
    step: float, at: float, ramp: float, seed: int
) -> None:
    # Regression: a step or steep ramp of 0.25 m or more was spread 0.5-1.5 m upstream with a
    # false "floor hidden" warning, and depth and volume read 20-80 mm too deep.
    cloud, truth = shaped_trench(
        floor_step=step,
        floor_step_at=at,
        floor_ramp=ramp,
        noise=0.006,
        density=3000.0,
        seed=seed,
    )
    truth.update(step=step, ramp=ramp)
    an = analyze(cloud, AnalysisConfig())
    assert not _warned(an, "hidden")
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.008)
    assert an.geometry.volume == pytest.approx(truth["volume"], rel=0.01)
    assert _profile_error_away_from(an, truth, at, 0.3 + ramp / 2) < 0.015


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


@pytest.mark.parametrize(
    ("radius", "floor_noise", "noise", "seed"),
    [(0.1, 0.04, 0.004, 3), (0.055, 0.04, 0.004, 4), (0.055, 0.03, 0.008, 4)],
)
def test_a_rough_floor_is_not_fitted_into_the_pipe_lying_on_it(
    radius: float, floor_noise: float, noise: float, seed: int
) -> None:
    # Regression: the pipe search sized its inlier band from the spread of the floor layer, which
    # on a rough floor (3-4 cm of scatter here, on 4-8 mm of scan noise) is mostly the floor's
    # own roughness: the band took the floor beside the pipe into its surface, and a DN200 came
    # out 258 mm, a DN110 143 mm or as four pieces of 88-100 mm
    cloud, _ = shaped_trench(
        width=1.0, pipes=((radius, 0.2),), floor_noise=floor_noise, noise=noise, seed=seed
    )
    an = analyze(cloud, AnalysisConfig())
    assert [u.diameter_mm for u in an.utilities] == pytest.approx([2000.0 * radius], abs=6.0)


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
    # the ground surface is a smoothed fit of the relief, so depth carries a little of it
    assert an.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.015)


def test_scan_noise_is_measured_about_local_planes_of_the_ground() -> None:
    cloud, _ = shaped_trench(width=0.6, ground_relief=0.1, noise=0.005, seed=8)
    trench = detect_trench(DetectionCloud(points=cloud.xyz))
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
    # a departure under half the scan noise moves no fit and is not followed, however well
    # the level is known
    assert np.all(relief(0.002 * np.sign(wave), ones, se=1e-5) == 0.0)
    # a departure at one or two stations is a blip (often at an end of the trench), not relief
    blip = np.zeros(9)
    blip[[0, 5]] = 0.03
    assert np.all(relief(blip, ones) == 0.0)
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


def test_the_relief_beside_the_pipes_is_measured_about_its_own_line() -> None:
    from trenchtwin.core._geometry import FloorModel
    from trenchtwin.core._pipeline import _relief_beside_pipes

    st = np.linspace(-2.0, 2.0, 17)
    ones = np.ones(17, dtype=bool)
    se = np.full(17, 0.001)
    flat = np.zeros(17)

    def floor(h: np.ndarray) -> FloorModel:
        return FloorModel(st, h, ones, 0.005, False, ~ones, wall_to_wall=ones, level_se=se)

    # with the pipes left out the profile sits 12 mm under the first line everywhere: an
    # offset of the line, not relief to follow
    out = _relief_beside_pipes(floor(np.full(17, -0.012)), st, 4.0, (0.0, 0.0), 0.005, flat)
    assert np.all(out == 0.0)
    # a wave about the lower line is relief, measured about the profile's own line: that line
    # also takes in whatever linear trend the sampled wave has (here a 5 mm/m fall), so the
    # relief is the wave less its own least-squares line, not less the first line
    wave = 0.03 * np.sin(2.0 * math.pi * st / 2.0 + 0.4)
    h = wave - 0.012
    expected = h - np.polyval(np.polyfit(st, h, 1), st)
    out = _relief_beside_pipes(floor(h), st, 4.0, (0.0, 0.0), 0.005, flat)
    big = np.abs(expected) > 0.005
    assert int(big.sum()) >= 10
    np.testing.assert_allclose(out[big], expected[big], atol=0.002)
    # about the first line the same profile would have read 12 mm lower everywhere
    assert np.max(np.abs(out[big] - h[big])) > 0.008
