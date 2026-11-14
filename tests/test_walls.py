"""Side-wall fitting: battered and rough walls, pipes beside a wall, and a frame turned against
the walls. Scenes with shaped walls come from ``scene_builder`` (independent of the project's
generator, which only builds vertical walls)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from scene_builder import shaped_trench
from trenchtwin.config import AnalysisConfig
from trenchtwin.core import _pipeline, analyze
from trenchtwin.core._geometry import GroundModel, WallLine, _interp_stations, fit_end_walls
from trenchtwin.model import PointCloud, TrenchFrame
from trenchtwin.synthetic import generate_trench


def _sorted_angles(geom):
    return sorted([geom.wall_angle_left_deg, geom.wall_angle_right_deg])


@pytest.mark.parametrize(
    ("batter_l", "batter_r", "pipes"),
    [
        (45.0, 45.0, ()),
        (30.0, 0.0, ((0.1, 0.37),)),  # DN200 3 cm from the battered wall's foot
        (40.0, 10.0, ((0.08, 0.0),)),
    ],
)
def test_battered_walls_up_to_45_degrees_are_fitted(batter_l, batter_r, pipes):
    """Regression: the outer wall layer was located per height bin of the band, which on a
    45 deg wall lies half a bin height (6 cm) outside the wall; the gated refit then found no
    wall, both walls fell back to vertical lines at the detector's top width, and the bottom
    width came out 2.7 m too wide (volume +60 %)."""
    cloud, truth = shaped_trench(
        length=6.0,
        width=1.0,
        depth=1.3,
        batter_l_deg=batter_l,
        batter_r_deg=batter_r,
        pipes=pipes,
        density=1500.0,
        noise=0.005,
        yaw_deg=35.0,
        seed=4,
    )
    result = analyze(cloud)
    geom = result.geometry
    assert not any("could not be fitted" in w for w in result.warnings)
    assert geom.width_bottom == pytest.approx(truth["width_bottom"], abs=0.01)
    assert geom.width_top == pytest.approx(truth["width_top"], abs=0.015)
    expected = sorted([truth["wall_angle_left_deg"], truth["wall_angle_right_deg"]])
    assert _sorted_angles(geom) == pytest.approx(expected, abs=1.0)
    assert geom.volume == pytest.approx(truth["volume"], rel=0.015)
    assert len(result.utilities) == len(pipes)


def test_rough_wall_is_averaged_not_enveloped():
    """Regression: the walls were the outer envelope of the points, so a wall with a +-3 cm
    relief along the axis (excavator bucket marks) was placed on its bulges and the trench
    came out 3.4 cm too wide. The mean surface is the wall."""
    cloud, truth = shaped_trench(
        length=6.5,
        width=0.6,
        depth=1.4,
        relief=0.03,
        relief_wavelength=1.1,
        density=2000.0,
        noise=0.005,
        yaw_deg=-20.0,
        seed=11,
    )
    geom = analyze(cloud).geometry
    assert geom.width_bottom == pytest.approx(truth["width_bottom"], abs=0.006)
    assert geom.width_top == pytest.approx(truth["width_top"], abs=0.006)
    assert geom.volume == pytest.approx(truth["volume"], rel=0.01)


def test_frame_is_turned_onto_walls_the_detector_axis_misses():
    """Regression: on an 11 m trench the detector's axis was 0.5 deg off; each wall, seen
    along that axis, was smeared over 10 cm and both came out 2-4 cm too far out. The walls
    are fitted as planes with a drift along the axis and the frame is turned onto them."""
    width = 1.5
    cloud, truth = generate_trench(
        length=11.0, width=width, depth=1.6, pipes=[], density=700.0, yaw_deg=24.0, seed=3
    )
    cfg = AnalysisConfig()
    reps, _ = _pipeline._voxel_downsample(cloud.xyz, cfg.voxel_size)
    xyz = cloud.xyz[reps]
    det = _pipeline._detect_frame(xyz)
    # turn the detected frame by 0.6 deg about its origin
    t = math.radians(0.6)
    ux, uy = det.frame.u[0], det.frame.u[1]
    turned = TrenchFrame.from_axis(
        det.frame.origin,
        np.array([ux * math.cos(t) - uy * math.sin(t), ux * math.sin(t) + uy * math.cos(t)]),
    )
    det, _gm, _suv, left, right = _pipeline._refine_frame(xyz, replace(det, frame=turned))
    angle = math.degrees(math.acos(min(1.0, abs(float(det.frame.u @ truth["axis"])))))
    assert angle < 0.03
    assert left.a - right.a == pytest.approx(width, abs=0.004)


def test_depth_and_volume_with_one_battered_wall_under_a_cross_fall():
    """Regression: the centre line sat midway between the walls at mid depth, off the middle
    of the bottom when only one wall is battered; with the ground falling across the trench
    the centre-line depth came out 1.5 cm deep (fresh harness scene rand_05). Volume used
    centre depth x mean width, which a cross-fall also biases; it is now the area of the
    quadrilateral between the wall feet and the two rim points."""
    cloud, truth = shaped_trench(
        length=7.0,
        width=1.26,
        depth=2.07,
        batter_l_deg=14.0,
        ground_cross_slope=-0.12,
        density=900.0,
        noise=0.007,
        yaw_deg=70.0,
        seed=5,
    )
    geom = analyze(cloud).geometry
    assert geom.depth_mean == pytest.approx(truth["depth"], abs=0.004)
    assert geom.width_top == pytest.approx(truth["width_top"], abs=0.01)
    assert geom.volume == pytest.approx(truth["volume"], rel=0.004)


@pytest.mark.parametrize("seed", [0, 3])
def test_a_trench_the_scan_cuts_off_keeps_its_length_when_pipes_fill_its_mid_height(seed):
    """Regression: OpenTrench3D Heating Area 1 captures are pieces of a long trench, open at
    both ends. Two district-heating pipes filled the mid-height band between the side walls
    all along it, the densest stretch of their points was taken for an end wall, and a
    7.03 m trench came out 2.45 m long, its pipes cut off with it. Here the detector's
    footprint measured 5.93-5.99 m and the end walls 1.31-4.62 m."""
    cloud, _ = shaped_trench(
        length=8.0,
        width=1.6,
        depth=1.5,
        pipes=((0.2, -0.35), (0.2, 0.35)),
        density=1500.0,
        noise=0.005,
        seed=seed,
    )
    x = cloud.xyz[:, 0]
    result = analyze(PointCloud(xyz=cloud.xyz[np.abs(x - np.median(x)) < 3.0]))
    assert result.geometry.length == pytest.approx(6.0, abs=0.15)
    assert [u.visible_length for u in result.utilities] == pytest.approx([6.0, 6.0], abs=0.3)


def test_an_end_wall_dug_back_around_the_pipe_entering_it_stays_an_end_wall():
    """Regression: in OpenTrench3D Water Area 3 (Area_3_Site_16) the end wall was dug back
    around the pipe that runs into it, from low on the wall up, 0.1-0.5 m behind its face.
    The mid-height band held 2,176 points there against 417 in front of the face, so the
    rule for faces the trench goes on past dropped the end walls, and the pipe was lost.
    No floor lies behind that face (none of 2,174 floor points in front of it)."""
    rng = np.random.default_rng(4)

    def patch(n, u, v, h):
        return np.column_stack([rng.uniform(*u, n), rng.uniform(*v, n), rng.uniform(*h, n)])

    dug = (0.3, 1.1)  # heights of the pocket around the pipe (|v| < 0.2)
    parts = [patch(4500, (-1.5, 1.5), (-0.5, 0.5), (0.0, 0.0))]  # floor
    for end in (-1.5, 1.5):  # end walls, the +u one dug back around the pipe
        wall = patch(1500, (end, end), (-0.5, 0.5), (0.0, 1.2))
        if end > 0:
            wall = wall[
                ~((np.abs(wall[:, 1]) < 0.2) & (wall[:, 2] > dug[0]) & (wall[:, 2] < dug[1]))
            ]
        parts.append(wall)
    parts += [  # the pocket: back, sides, bottom, top
        patch(430, (1.8, 1.8), (-0.2, 0.2), dug),
        patch(360, (1.5, 1.8), (0.2, 0.2), dug),
        patch(360, (1.5, 1.8), (-0.2, -0.2), dug),
        patch(180, (1.5, 1.8), (-0.2, 0.2), (dug[0], dug[0])),
        patch(180, (1.5, 1.8), (-0.2, 0.2), (dug[1], dug[1])),
    ]
    t, phi = rng.uniform(-1.5, 1.5, 1700), rng.uniform(0.0, math.pi, 1700)  # a DN110 on the floor
    parts.append(np.column_stack([t, 0.055 * np.cos(phi), 0.055 + 0.055 * np.sin(phi)]))
    suv = np.vstack(parts) + rng.normal(0.0, 0.005, (sum(len(p) for p in parts), 3))
    ground = GroundModel(h0=1.2, gu=0.0, gv=0.0, sigma=0.005)
    left, right = WallLine(a=0.5, b=0.0, sigma=0.005, n=900), WallLine(-0.5, 0.0, 0.005, 900)
    ends = fit_end_walls(suv, ground, 0.0, 0.0, left, right, 3.0)
    assert ends == pytest.approx((-1.5, 1.5), abs=0.05)


def test_an_end_wall_whose_foot_lies_behind_its_face_stays_an_end_wall():
    """Regression: in OpenTrench3D Water Area 1 two soil end walls were taken for faces the
    trench goes on past, and the trench ran on to the detector's footprint, over the slope
    behind one of them: Area_1_Site_65 (an upright in front of an end wall sloping back to the
    ground; its pipe was lost) and Area_1_Site_29. Their floor layer held 935 and 1,171 points
    0.1-0.5 m behind the face fitted to the mid-height band (1,380 and 1,065 as far in front):
    the face's own foot, none of it more than 0.3 m behind. Here the foot is undercut 0.25 m."""
    rng = np.random.default_rng(5)

    def patch(n, u, v, h):
        return np.column_stack([rng.uniform(*u, n), rng.uniform(*v, n), rng.uniform(*h, n)])

    toe = -1.75  # the -u end wall's foot, behind its face at -1.5
    parts = [
        patch(4500, (toe, 1.5), (-0.5, 0.5), (0.0, 0.0)),  # floor, into the undercut
        patch(1500, (1.5, 1.5), (-0.5, 0.5), (0.0, 1.2)),  # +u end wall
        patch(1125, (-1.5, -1.5), (-0.5, 0.5), (0.3, 1.2)),  # -u end wall above its foot
        patch(375, (toe, toe), (-0.5, 0.5), (0.0, 0.3)),  # back of the undercut
        patch(300, (toe, -1.5), (-0.5, 0.5), (0.3, 0.3)),  # its roof
    ]
    suv = np.vstack(parts) + rng.normal(0.0, 0.005, (sum(len(p) for p in parts), 3))
    ground = GroundModel(h0=1.2, gu=0.0, gv=0.0, sigma=0.005)
    left, right = WallLine(a=0.5, b=0.0, sigma=0.005, n=900), WallLine(-0.5, 0.0, 0.005, 900)
    ends = fit_end_walls(suv, ground, 0.0, 0.0, left, right, 3.25)
    assert ends == pytest.approx((-1.5, 1.5), abs=0.05)


def test_station_interpolation_equals_numpy_interp():
    """The direct-index interpolation of the floor profile is ``np.interp`` (to rounding),
    beyond the ends, at the stations and for NaN."""
    rng = np.random.default_rng(0)
    xp = np.linspace(-3.7, 3.7, 31)
    fp = rng.normal(0.0, 0.05, xp.size)
    x = np.concatenate([rng.uniform(-5.0, 5.0, 5000), xp, [np.nan]])
    np.testing.assert_allclose(_interp_stations(x, xp, fp), np.interp(x, xp, fp), atol=1e-12)
    uneven = np.sort(rng.uniform(-3.0, 3.0, 31))
    np.testing.assert_allclose(
        _interp_stations(x, uneven, fp), np.interp(x, uneven, fp), atol=1e-12
    )
