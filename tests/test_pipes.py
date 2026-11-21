"""Utility (pipe) detection regressions on noisy scans."""

import itertools
import math

import numpy as np
import pytest

from scene_builder import shaped_trench
from trenchtwin.core import analyze
from trenchtwin.core._detection.models import PointCloud, Trench
from trenchtwin.core._detection.pipes import (
    _floor_layer,
    _grow_piece,
    _Limits,
    _lm_cylinder,
    _local_floor,
    _polish,
    _ransac_circles,
    _residuals,
    _share_out,
    detect_pipes,
)
from trenchtwin.core._pipeline import _clearance, _one_pipe
from trenchtwin.model import Status, Utility
from trenchtwin.synthetic import generate_trench

DN110, DN160 = 0.055, 0.080


def _match(result, truth):
    """Detected utility closest to each truth pipe (by axis-point distance)."""
    out = []
    for p in truth["pipes"]:
        d = [np.linalg.norm(u.axis_point - p["axis_point"]) for u in result.utilities]
        out.append(result.utilities[int(np.argmin(d))] if d and min(d) < 0.08 else None)
    return out


def _shallow_cap():
    """Points on a 1.2 m-radius cap 0.3 m above the floor, wider than any pipe searched
    (radius range up to 0.8 m), and the limits of that search."""
    rng = np.random.default_rng(0)
    t = rng.uniform(math.pi / 2 - 0.35, math.pi / 2 + 0.35, 3000)
    q = np.column_stack([1.2 * np.cos(t), 1.2 * np.sin(t) - 0.9]) + rng.normal(0, 0.003, (3000, 2))
    u = rng.uniform(-1.0, 1.0, 3000)
    lim = _Limits(
        min_inliers=40, r_lo=0.02, r_hi=0.8, sigma=0.003, tol_score=0.005, tol=0.0075,
        half_width=1.0, length=2.0,
    )  # fmt: skip
    return q, u, lim


def _on_cap(q, u, lim, v, r):
    x = np.array([v, 0.3 - r, r, 0.0, 0.0])
    return x, np.flatnonzero(np.abs(_residuals(x, q, u)) < lim.tol)


def test_refits_of_shared_points_stay_within_the_radius_range():
    # With a trial blob search on an OpenTrench3D bank, this refit turned a 0.73 m fit into a
    # 2.55 m one. It may move a fit, but not past the radius a fit is allowed (10 % over the range).
    q, u, lim = _shallow_cap()
    fits = _share_out([_on_cap(q, u, lim, v, 0.7) for v in (-0.02, 0.02)], q, u, lim)
    assert max(x[2] for x, _ in fits) <= 1.1 * lim.r_hi


def test_polishing_a_fit_keeps_it_within_the_radius_range():
    q, u, lim = _shallow_cap()
    x, _ = _polish(*_on_cap(q, u, lim, 0.0, 0.7), q, u, lim)
    assert x[2] <= 1.1 * lim.r_hi


def _mound():
    """Points on a mound of soil on the floor (``w = 0``): the part above it of a 0.2 m circle
    centred 5 cm below it, and the limits of a search with that floor."""
    rng = np.random.default_rng(0)
    t = rng.uniform(math.pi / 2 - 1.2, math.pi / 2 + 1.2, 3000)
    q = np.column_stack([0.2 * np.cos(t), 0.2 * np.sin(t) - 0.05]) + rng.normal(0, 0.003, (3000, 2))
    u = rng.uniform(-1.0, 1.0, 3000)
    lim = _Limits(
        min_inliers=40, r_lo=0.02, r_hi=0.3, sigma=0.003, tol_score=0.005, tol=0.0075,
        half_width=0.7, length=2.0,
    )  # fmt: skip
    return q, u, lim


def _on_crest(q, u, lim, v):
    """A 95 mm fit touching the mound's crest, its bottom 4 cm below the floor."""
    x = np.array([v, 0.15 - 0.095, 0.095, 0.0, 0.0])
    return x, np.flatnonzero(np.abs(_residuals(x, q, u)) < lim.tol)


def test_refits_do_not_sink_a_fit_into_the_floor():
    """Regression: in OpenTrench3D Heating Area 1 (Area_1_Site_6_part_2) the refit of two fits
    that shared points turned a 40 mm fit 3 cm above the floor into a 216 mm cylinder with its
    bottom 27 cm below the floor, and it was kept (45,022 false utility points). The search
    rejects a fit whose bottom lies more than 5 cm (4 noise sigmas if that is more) below the
    floor; neither refit may put a fit there. Here the mound pulls fits on its crest towards
    its own circle, whose bottom lies 25 cm into the floor."""
    q, u, lim = _mound()
    fits = _share_out([_on_crest(q, u, lim, v) for v in (-0.02, 0.02)], q, u, lim)
    polished, _ = _polish(*_on_crest(q, u, lim, 0.0), q, u, lim)
    assert min(x[1] - x[2] for x in [polished, *(x for x, _ in fits)]) >= -0.05


@pytest.mark.parametrize(
    ("radius", "noise"), [(DN110, 0.010), (DN160, 0.010)], ids=["DN110", "DN160"]
)
def test_two_pipes_2cm_apart_are_both_sized_right(radius, noise):
    """The first of two pipes side by side was fitted with its neighbour's flank in its band
    and came out 14-35 mm too large (12 of 24 such pipes at 10 mm noise)."""
    half = radius + 0.01  # 2 cm between the two surfaces
    cloud, _ = shaped_trench(
        width=0.85,
        depth=1.3,
        pipes=((radius, -0.046 - half), (radius, -0.046 + half)),
        density=2500.0,
        noise=noise,
        yaw_deg=7.4,
        seed=700,
    )
    pipes = analyze(cloud).utilities
    assert len(pipes) == 2
    for pipe in pipes:
        assert pipe.diameter_mm == pytest.approx(2000 * radius, abs=10.0)


def test_two_touching_pipes_at_10mm_noise_are_not_sized_small():
    """Each of two pipes side by side was refitted without the points about as near to the
    other: that took its points scattered towards the other pipe and kept those scattered
    inwards, and two DN160 that touch came out 151 mm at 10 mm noise."""
    cloud, _ = shaped_trench(
        width=0.805,
        depth=1.3,
        pipes=((DN160, 0.09 - DN160), (DN160, 0.09 + DN160)),
        density=2500.0,
        noise=0.01,
        yaw_deg=25.9,
        seed=701,
    )
    pipes = analyze(cloud).utilities
    assert len(pipes) == 2
    for pipe in pipes:
        assert pipe.diameter_mm == pytest.approx(160.0, abs=5.0)


def test_two_small_pipes_5cm_apart_at_16mm_noise_are_both_found():
    """The refinement gates of one DN110 (4-9 cm at 16 mm noise) reached the crown of another
    5 cm away and both fits ran off to one circle through the two crowns: the pair was lost in
    12 of 12 scenes, while one DN110 alone was found in 6 of 6."""
    half = DN110 + 0.025
    cloud, _ = shaped_trench(
        width=0.85,
        depth=1.3,
        pipes=((DN110, -0.046 - half), (DN110, -0.046 + half)),
        density=2500.0,
        noise=0.016,
        yaw_deg=7.4,
        seed=700,
    )
    pipes = analyze(cloud).utilities
    assert len(pipes) == 2
    for pipe in pipes:
        assert pipe.diameter_mm == pytest.approx(110.0, abs=12.0)


@pytest.mark.parametrize("seed", [0, 3, 4, 8])
def test_small_pipe_next_to_larger_one_is_found_and_sized_at_20mm_noise(seed):
    """Regression: at 20 mm noise the floor-layer noise was inflated by the pipes lying on it
    (a window growing with its own sigma), so the candidate cut rose until a DN110 was seen by
    its crown alone; its diameter came out 25-75 % off, or it was missed next to a DN160."""
    depth = 1.2
    cloud, truth = generate_trench(
        length=6.0,
        width=0.9,
        depth=depth,
        pipes=[
            {"radius": DN110, "offset": -0.15, "z": -depth + DN110},
            {"radius": DN160, "offset": 0.12, "z": -depth + DN160},
        ],
        density=1500.0,
        noise_std=0.02,
        yaw_deg=23.0,
        seed=seed,
    )
    result = analyze(cloud)
    small, large = _match(result, truth)
    assert small is not None
    assert large is not None
    assert small.diameter_mm == pytest.approx(110.0, abs=15.0)
    assert large.diameter_mm == pytest.approx(160.0, abs=15.0)


def test_floor_layer_noise_is_not_inflated_by_pipes_on_the_floor():
    rng = np.random.default_rng(0)
    sigma = 0.02
    floor = rng.normal(0.0, sigma, 6000)
    # crown points of pipes lying on the floor: heights spread over 0..2r, as many as the floor
    pipes = rng.uniform(0.02, 0.16, 6000) + rng.normal(0.0, sigma, 6000)
    level, noise = _floor_layer(np.concatenate([floor, pipes]))
    assert level == pytest.approx(0.0, abs=0.006)
    assert noise == pytest.approx(sigma, rel=0.15)


def _oblique_pipe_scene(angle_deg, radius=DN110, noise=0.004, seed=0):
    """A 4 m x 0.6 m floor with one pipe resting on it at ``angle_deg`` to the trench axis."""
    rng = np.random.default_rng(seed)
    half_w, half_l = 0.3, 2.0
    a = math.radians(angle_deg)
    d = np.array([math.cos(a), math.sin(a), 0.0])
    n_dir = np.array([-math.sin(a), math.cos(a), 0.0])
    n = 40_000
    floor = np.column_stack(
        [rng.uniform(-half_l, half_l, n), rng.uniform(-half_w, half_w, n), np.zeros(n)]
    )
    floor = floor[np.abs(floor @ n_dir) > radius]  # the pipe hides the floor under it
    t = rng.uniform(-3.0, 3.0, 60_000)
    phi = rng.uniform(0.0, math.pi, 60_000)  # upper half, seen from above
    pipe = (
        t[:, None] * d
        + (radius * np.cos(phi))[:, None] * n_dir
        + (radius + radius * np.sin(phi))[:, None] * np.array([0.0, 0.0, 1.0])
    )
    pipe = pipe[(np.abs(pipe[:, 0]) < half_l) & (np.abs(pipe[:, 1]) < half_w)]
    pts = np.vstack([floor, pipe])
    pts = pts + rng.normal(0.0, noise, pts.shape)
    trench = Trench(
        ground_z=1.0,
        floor_z=0.0,
        width=2 * half_w,
        length=2 * half_l,
        centre_line=np.array([[-half_l, 0.0, 0.0], [half_l, 0.0, 0.0]]),
        mask=np.ones(len(pts), dtype=bool),
        depth=1.0,
    )
    return PointCloud(pts), trench


@pytest.mark.parametrize("angle", [0.0, 10.0, -13.0])
def test_oblique_house_connection_is_one_pipe_with_its_true_size_and_angle(angle):
    """Regression: a pipe at 10 degrees to the axis (beyond the 5 degree drift that was fitted)
    came out as four short, mis-sized fragments (48-90 mm) instead of one DN110."""
    cloud, trench = _oblique_pipe_scene(angle)
    pipes = detect_pipes(cloud, trench)
    assert len(pipes) == 1
    angle_found = math.degrees(math.atan2(pipes[0].direction[1], pipes[0].direction[0]))
    assert angle_found == pytest.approx(angle, abs=1.0)
    assert 2000 * pipes[0].radius == pytest.approx(110.0, abs=3.0)


@pytest.mark.parametrize(
    ("angle", "radius", "noise"),
    [(40.0, 0.10, 0.01), (50.0, DN110, 0.004), (50.0, DN160, 0.004), (60.0, DN160, 0.01)],
)
def test_crossing_steeper_than_the_search_gives_no_false_pipe(angle, radius, noise):
    """Regression: a pipe crossing the trench more steeply than the +-35 deg shear search was
    fitted as one to four along-axis pipes of wrong sizes (a DN110 at 50 deg as 106-139 mm)
    when the pipe was scanned denser than the floor. Their inliers are the short pieces where
    the crossing pipe meets the fitted cylinder: a few dense clumps along the axis, not a
    pipe's even spread."""
    cloud, trench = _oblique_pipe_scene(angle, radius=radius, noise=noise)
    assert detect_pipes(cloud, trench) == []


def test_cylinder_residual_is_perpendicular_to_an_oblique_axis():
    rng = np.random.default_rng(1)
    a, r = math.tan(math.radians(14.0)), 0.08
    t = rng.uniform(-1, 1, 500)
    phi = rng.uniform(0, math.pi, 500)
    # points exactly on the cylinder: circles in the planes normal to the axis (1, a, 0)
    n_lat = np.array([-a, 1.0]) / math.hypot(1.0, a)  # (u, v) of the horizontal axis normal
    s = r * np.cos(phi)
    u = t + s * n_lat[0]
    v = 0.1 + a * t + s * n_lat[1]
    w = 0.3 + r * np.sin(phi)
    res = _residuals(np.array([0.1, 0.3, r, a, 0.0]), np.column_stack([v, w]), u)
    assert np.abs(res).max() < 1e-9


def test_a_circle_fit_through_a_straight_line_is_abandoned_once_its_radius_runs_off():
    """A flat slice of floor pulls the circle towards a line; an arc is fitted as before."""
    rng = np.random.default_rng(3)
    n = 600
    u = rng.uniform(0.0, 3.0, n)
    x0 = np.array([0.0, -0.1, 0.1, 0.0, 0.0])
    line = np.column_stack([rng.uniform(-0.4, 0.4, n), 0.003 * rng.standard_normal(n)])
    assert np.isnan(_lm_cylinder(line, u, x0, False, r_max=0.8)).all()
    t = rng.uniform(0.3, math.pi - 0.3, n)
    arc = np.column_stack([0.1 * np.cos(t), 0.1 * np.sin(t)])
    arc += 0.003 * rng.standard_normal((n, 2))
    capped = _lm_cylinder(arc, u, x0, False, r_max=0.8)
    assert capped[2] == pytest.approx(0.1, abs=0.002)
    assert np.array_equal(capped, _lm_cylinder(arc, u, x0, False))


def test_hanging_pipe_at_20mm_noise_is_not_pulled_onto_the_floor():
    """The resting-on-the-floor model is for crowns seen at high noise, not for hanging pipes."""
    depth = 1.4
    cloud, truth = generate_trench(
        length=6.0,
        width=1.0,
        depth=depth,
        pipes=[{"radius": DN160, "offset": 0.0, "z": -depth + 0.35}],
        density=1500.0,
        noise_std=0.02,
        yaw_deg=-40.0,
        seed=5,
    )
    result = analyze(cloud)
    (pipe,) = _match(result, truth)
    assert pipe is not None
    assert pipe.diameter_mm == pytest.approx(160.0, abs=20.0)


@pytest.mark.parametrize(
    ("radius", "noise"),
    [(0.10, 0.004), (0.10, 0.0065), (DN160, 0.01)],
    ids=["DN200", "DN200n", "DN160n"],
)
def test_large_pipe_filling_a_slot_trench_is_found_with_its_size(radius, noise):
    """Regression: in a 0.25 m slot the flanks of a DN160-DN200 (near-vertical, so dense in
    height) out-dense the strips of floor beside it, the detector's floor search settled on
    the pipe's equator, and the pipe was missed or came out half its size (a DN200 as 101 mm).
    The detector now searches the floor near the measured floor line."""
    cloud, truth = shaped_trench(
        length=5.0,
        width=0.25,
        depth=1.0,
        pipes=((radius, 0.0),),
        density=2000.0,
        noise=noise,
        yaw_deg=33.0,
        seed=1,
    )
    result = analyze(cloud)
    assert len(result.utilities) == 1
    assert result.utilities[0].diameter_mm == pytest.approx(2000 * radius, abs=15.0)
    assert result.geometry.depth_mean == pytest.approx(truth["depth"], abs=0.005)


@pytest.mark.parametrize("bed", [0.015, 0.03])
def test_pipe_bedded_into_the_floor_keeps_its_size_at_10mm_noise(bed):
    """Regression: the model of a pipe resting on the floor was preferred for any crown seen at
    high noise, so a DN110 sitting 15 mm into its bedding came out 99 mm (the resting cylinder
    turns the hidden part into a smaller radius). A free fit whose bottom lies within the
    bedding tolerance of the floor is kept."""
    found = []
    for seed in range(3):
        cloud, _ = shaped_trench(
            length=5.0,
            width=0.8,
            depth=1.2,
            pipes=((DN110, 0.05, bed),),
            density=2000.0,
            noise=0.01,
            yaw_deg=20.0 + seed,
            seed=seed,
        )
        found.append([u.diameter_mm for u in analyze(cloud).utilities])
    assert all(len(d) == 1 for d in found)
    assert [d[0] for d in found] == pytest.approx([110.0] * 3, abs=8.0)


@pytest.mark.parametrize(
    ("width", "yaw", "side"), [(0.98, 48.6, -1), (0.91, 171.1, 1), (0.76, 53.7, -1)]
)
def test_pipe_on_the_floor_1cm_from_a_wall_keeps_its_size_at_10mm_noise(width, yaw, side):
    """Regression: the wall inset cuts off the pipe's side facing the wall, the free circle on
    the rest came out with its bottom 12-19 mm above the floor and 91-98 mm across, and that
    bottom passed for one lying in its bedding, so the resting cylinder was not preferred."""
    cloud, _ = shaped_trench(
        width=width,
        depth=1.3,
        pipes=((DN110, side * (width / 2 - DN110 - 0.01)),),
        density=2500.0,
        noise=0.01,
        yaw_deg=yaw,
        seed=900,
    )
    found = [u.diameter_mm for u in analyze(cloud).utilities]
    assert len(found) == 1
    assert found[0] == pytest.approx(110.0, abs=8.0)


@pytest.mark.parametrize(
    ("angle", "radius"),
    [(17.0, DN110), (-20.0, DN160), (25.0, DN110), (-30.0, DN160)],
)
def test_house_connection_at_17_to_30_degrees_is_one_pipe_end_to_end(angle, radius):
    """Regression: a pipe crossing the trench at 17-30 deg (past the then +-15 deg shear
    search) came out as one to three short along-axis pipes of wrong sizes (a DN110 at 17 deg
    as 123/103/103 mm), all passing QA. One pipe, its size and its crossing angle."""
    cloud, _ = shaped_trench(
        length=6.0,
        width=1.1,
        depth=1.2,
        pipes=((radius, 0.05, 0.0, angle),),
        density=2500.0,
        noise=0.006,
        yaw_deg=-63.0,
        seed=3,
    )
    utilities = analyze(cloud).utilities
    assert len(utilities) == 1
    assert utilities[0].diameter_mm == pytest.approx(2000 * radius, abs=4.0)
    assert utilities[0].crossing_angle_deg == pytest.approx(abs(angle), abs=1.5)


@pytest.mark.parametrize(
    ("radius", "noise", "uncertain"),
    [(0.025, 0.010, True), (0.0315, 0.010, True), (DN160, 0.004, False), (DN110, 0.006, False)],
    ids=["DN50@10mm", "DN63@10mm", "DN160@4mm", "DN110@6mm"],
)
def test_diameter_of_a_small_pipe_at_high_noise_is_reported_as_uncertain(radius, noise, uncertain):
    """A DN50 next to a wall or duct at 10 mm noise was sized 36-80 mm on fresh harness scenes
    without any notice: once the noise exceeds a quarter of the radius only the crown stands
    clear of the floor noise. Such a size is flagged; a pipe well above the noise is not."""
    cloud, _ = shaped_trench(
        length=5.0,
        width=0.8,
        depth=1.0,
        pipes=((radius, 0.1),),
        density=2500.0,
        noise=noise,
        yaw_deg=10.0,
        seed=0,
    )
    result = analyze(cloud)
    assert len(result.utilities) == 1
    flagged = [w for w in result.warnings if w.startswith("U1:") and "diameter" in w]
    assert bool(flagged) == uncertain


@pytest.mark.parametrize("floor_slope", [0.015, -0.015])
def test_small_pipe_off_the_floor_gradient_is_found_at_13mm_noise(floor_slope):
    """Regression: a level DN63 in a trench whose floor falls 1.5 % (it rests on the floor at
    mid length and leaves it towards the ends) was missed at 10-13 mm noise; the base found
    it. Only its crown clears the noise, the resting model (parallel to the floor) does not
    fit it, and the free fit was then rejected because its inliers lay on the lower half of
    the circle. The pipe is found, with its size flagged as uncertain."""
    cloud, _ = shaped_trench(
        length=5.0,
        width=1.1,
        depth=1.2,
        floor_slope=floor_slope,
        pipe_gradient=0.0,
        pipes=((0.0315, -0.15),),
        density=3000.0,
        noise=0.013,
        yaw_deg=35.0,
        seed=1,
    )
    result = analyze(cloud)
    assert len(result.utilities) == 1
    assert result.utilities[0].diameter_mm == pytest.approx(63.0, abs=15.0)
    assert any(w.startswith("U1:") and "diameter" in w for w in result.warnings)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_two_pipes_side_by_side_at_20mm_noise_are_both_found(seed):
    """Regression: RANSAC found the crown of each of two DN160 10 cm apart at 20 mm noise, but
    the refinement's first, wide gate (2 x 5 cm) reached the other crown and every hypothesis
    ran off to one large circle through both, which cuts into the floor and was rejected: both
    pipes were lost in half of the seeds. Such a hypothesis is now refitted with a tight gate."""
    cloud, _ = shaped_trench(
        length=6.0,
        width=1.1,
        depth=1.3,
        pipes=((DN160, -0.13), (DN160, 0.13)),
        density=2300.0,
        noise=0.02,
        yaw_deg=25.0,
        seed=seed,
    )
    result = analyze(cloud)
    assert len(result.utilities) == 2
    for util in result.utilities:
        assert util.diameter_mm == pytest.approx(160.0, abs=10.0)


@pytest.mark.parametrize("seed", [0, 2])
def test_large_pipe_in_a_slot_is_one_pipe_not_concentric_shells(seed):
    """Regression: a DN250 filling 72 % of a 0.35 m slot, scanned denser than the floor and the
    walls (grazing view) and a little below its equator, came out as two or three concentric
    pipes (e.g. 193 / 239 / 283 mm) on the fresh harness scenes: once the best cylinder is
    taken out, the noise shells around it still pass as pipes. A cylinder that runs through
    a better-supported one is dropped."""
    cloud, _ = shaped_trench(
        length=4.1,
        width=0.345,
        depth=1.29,
        floor_slope=0.0127,
        pipes=((0.125, 0.005),),
        density=3500.0,
        visibility=0.43,
        pipe_arc_below_deg=14.5,
        noise=0.0118,
        yaw_deg=60.0,
        seed=seed,
    )
    result = analyze(cloud)
    assert len(result.utilities) == 1
    assert result.utilities[0].diameter_mm == pytest.approx(250.0, abs=20.0)


@pytest.mark.parametrize("seed", [0, 1])
def test_large_pipe_between_rough_walls_keeps_its_flanks(seed):
    """Regression: the pipe search was inset from each wall by four times its spread about the
    fitted plane; on a wall with 2 cm relief that spread is relief, not noise, and the inset
    cut the flanks of a DN200 in a 0.33 m slot (183-195 mm). The inset is capped at 5 cm (or
    four ground noise sigmas)."""
    cloud, _ = shaped_trench(
        length=5.0,
        width=0.33,
        depth=1.1,
        relief=0.02,
        pipes=((0.10, 0.0),),
        density=2500.0,
        noise=0.006,
        yaw_deg=20.0,
        seed=seed,
    )
    result = analyze(cloud)
    assert len(result.utilities) == 1
    assert result.utilities[0].diameter_mm == pytest.approx(200.0, abs=6.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_floor_seen_on_one_side_of_a_pipe_is_not_extrapolated_under_it(seed):
    """Regression: the floor level under a pipe is read off a line fitted across it. For a
    DN50 beside a wall only a 4 cm strip of floor between the pipe and the wall foot is
    seen; the line through that strip, pulled up by the foot, was extrapolated 5 cm to the
    axis and put the floor 4-5 cm low (a DN50 at 9 mm noise then came out 80 mm). With the
    floor on one side only its level is taken as is."""
    rng = np.random.default_rng(seed)
    sigma, r, n = 0.009, 0.025, 400
    v = rng.uniform(r + 0.035, 0.10, n)
    w = rng.normal(0.0, sigma, n) + np.where(v > 0.085, 2.0 * (v - 0.085), 0.0)  # wall foot
    lim = _Limits(
        min_inliers=40,
        r_lo=0.02,
        r_hi=0.3,
        sigma=sigma,
        tol_score=1.5 * sigma,
        tol=2.5 * sigma,
        half_width=0.2,
        length=4.0,
        floor_pts=np.column_stack([v, w, rng.uniform(-2.0, 2.0, n)]),
        cut=3.0 * sigma,
    )
    assert _local_floor(np.array([0.0, r, r, 0.0, 0.0]), lim) == pytest.approx(0.0, abs=0.006)


def _shell(radius: float, n: int, seed: int) -> np.ndarray:
    """Points on the upper three quarters of a 2 m cylinder along x (a pipe seen from above)."""
    rng = np.random.default_rng(seed)
    along = rng.uniform(0.0, 2.0, n)
    angle = rng.uniform(-0.75 * math.pi, 0.75 * math.pi, n)
    return np.column_stack([along, radius * np.sin(angle), radius * np.cos(angle)])


@pytest.mark.parametrize(("filled", "expected"), [(0.0, False), (0.005, False), (0.06, True)])
def test_a_cylinder_that_encloses_observed_material_is_not_a_pipe(
    filled: float, expected: bool
) -> None:
    # A pipe is a hollow shell to the scanner. Large cylinders fitted to earth banks in real
    # scans enclosed 5-34 % of their shell count in points (OpenTrench3D Water Areas 1 and 4).
    from trenchtwin.core._detection.models import Pipe
    from trenchtwin.core._pipeline import _encloses_material

    radius, n = 0.3, 6000
    rng = np.random.default_rng(1)
    shell = _shell(radius, n, 0) + rng.normal(0.0, 0.006, (n, 3))
    m = int(filled * n)
    core = np.column_stack(
        [rng.uniform(0.0, 2.0, m), rng.uniform(-0.1, 0.1, m), rng.uniform(-0.1, 0.1, m)]
    )
    pipe = Pipe(
        axis_point=np.array([1.0, 0.0, 0.0]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=radius,
        start=np.zeros(3),
        end=np.array([2.0, 0.0, 0.0]),
    )
    assert _encloses_material(pipe, np.vstack([shell, core]), 0.006) is expected


def test_a_pipe_surface_just_inside_its_fit_is_not_material_inside_it() -> None:
    # An OpenTrench3D district-heating pipe (r 0.181 m over a 2 m run) was dropped: along the
    # second half of the run its surface lay about 6 cm inside the straight fit (a gentle bend),
    # 8.6 % of the shell count, all of it annotated pipe. Material fills a cylinder fitted to an
    # earth bank through its middle; a pipe's own surface stays near its fitted surface.
    from trenchtwin.core._detection.models import Pipe
    from trenchtwin.core._pipeline import _encloses_material

    radius, n = 0.181, 6000
    rng = np.random.default_rng(2)
    shell = _shell(radius, n, 0) + rng.normal(0.0, 0.006, (n, 3))
    bent = _shell(0.12, int(0.086 * n), 1) + rng.normal(0.0, 0.006, (int(0.086 * n), 3))
    bent[:, 0] = 1.0 + 0.5 * bent[:, 0]  # the second half of the run
    pipe = Pipe(
        axis_point=np.array([1.0, 0.0, 0.0]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=radius,
        start=np.zeros(3),
        end=np.array([2.0, 0.0, 0.0]),
    )
    assert not _encloses_material(pipe, np.vstack([shell, bent]), 0.006)


def test_a_cylinder_fitted_to_the_crown_of_a_larger_object_is_not_a_pipe() -> None:
    # On an OpenTrench3D utility about 0.8 m wide the search fitted a 0.179 m cylinder to its
    # crown: 89 % of the cylinder's surface count lay within 30 deg of its top, and the object's
    # flanks crossed its core (7.2 % of that count, nearly all between the core edge and half the
    # radius). Seen by its crown alone, the cylinder does not show its size.
    from trenchtwin.core._detection.models import Pipe
    from trenchtwin.core._pipeline import _encloses_material

    radius, n, inside = 0.179, 1400, 100
    rng = np.random.default_rng(3)
    angle = rng.uniform(-math.pi / 6, math.pi / 6, n)
    crown = np.column_stack(
        [rng.uniform(0.0, 2.0, n), radius * np.sin(angle), radius * np.cos(angle)]
    )
    angle = rng.choice([-1.0, 1.0], inside) * rng.uniform(math.pi / 6, math.pi / 3, inside)
    flanks = 0.65 * radius * np.column_stack([np.zeros(inside), np.sin(angle), np.cos(angle)])
    flanks[:, 0] = rng.uniform(0.0, 2.0, inside)
    points = np.vstack([crown, flanks]) + rng.normal(0.0, 0.006, (n + inside, 3))
    pipe = Pipe(
        axis_point=np.array([1.0, 0.0, 0.0]),
        direction=np.array([1.0, 0.0, 0.0]),
        radius=radius,
        start=np.zeros(3),
        end=np.array([2.0, 0.0, 0.0]),
    )
    assert _encloses_material(pipe, points, 0.006)


def test_utility_labels_cover_the_pipe_surface_not_material_inside_or_against_it() -> None:
    # Labels were a disk of radius + 2 cm or more around the axis: soil against a pipe and
    # stray points inside it counted as the pipe (OpenTrench3D: 91-94 % label precision,
    # 99 % with the surface layer only).
    from trenchtwin.model import Label
    from trenchtwin.model import PointCloud as Cloud

    cloud, _ = generate_trench(length=6.0, width=1.0, depth=1.2, noise_std=0.004, seed=3)
    first = analyze(cloud).utilities
    assert first
    pipe = first[0]
    rng = np.random.default_rng(9)
    d = pipe.direction
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1, d)

    def ring(rho: float, n: int) -> np.ndarray:
        t = rng.uniform(-0.4 * pipe.visible_length, 0.4 * pipe.visible_length, n)
        a = rng.uniform(0.25 * math.pi, 0.75 * math.pi, n)  # the upper side
        return (
            pipe.axis_point
            + t[:, None] * d
            + rho * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
        )

    inside, against = ring(0.4 * pipe.radius, 20), ring(pipe.radius + 0.017, 60)
    result = analyze(Cloud(np.vstack([cloud.xyz, inside, against])))
    assert len(result.utilities) == len(first)
    extra = result.labels[len(cloud.xyz) :]
    assert not np.any(extra == Label.UTILITY)
    assert np.mean(result.labels[: len(cloud.xyz)] == Label.UTILITY) > 0.5 * np.mean(
        analyze(cloud).labels == Label.UTILITY
    )


@pytest.mark.parametrize(
    ("angle", "radius", "lift"),
    [(90.0, DN110, 0.7), (70.0, DN110, 0.6), (90.0, DN160, 0.0), (60.0, DN160, 0.3)],
    ids=["DN110@90-hanging", "DN110@70-hanging", "DN160@90-on-floor", "DN160@60"],
)
def test_pipe_crossing_the_trench_is_found_with_its_size_angle_and_cover(angle, radius, lift):
    """An existing pipe crossing the excavation at 55-90 deg was never fitted: the search
    follows the trench axis to +-35 deg. The harness scenes std_05_cross (a DN110 at 70 deg,
    0.6 m above the floor) and str_hanging (at 90 deg, 0.7 m) were missed."""
    depth = 1.2
    cloud, _ = shaped_trench(
        length=6.0,
        width=1.1,
        depth=depth,
        pipes=((radius, 0.0, -lift, angle),),
        density=2500.0,
        noise=0.006,
        yaw_deg=-63.0,
        seed=4,
    )
    utilities = analyze(cloud).utilities
    assert len(utilities) == 1
    pipe = utilities[0]
    assert pipe.diameter_mm == pytest.approx(2000 * radius, abs=4.0)
    assert pipe.crossing_angle_deg == pytest.approx(angle, abs=1.5)
    assert pipe.cover == pytest.approx(depth - lift - 2 * radius, abs=0.01)


@pytest.mark.parametrize(
    ("angle", "radius", "lift"),
    [(40.0, DN110, 0.0), (45.0, DN160, 0.5), (50.0, 0.1575, 0.3)],
    ids=["DN110@40-on-floor", "DN160@45-hanging", "DN315@50"],
)
def test_pipe_crossing_the_trench_diagonally_is_found_with_its_size_angle_and_cover(
    angle, radius, lift
):
    """A pipe crossing at 35-55 deg was in neither search: the along-axis one reaches 35 deg,
    the one across the trench 55 deg. 3 of 20 such pipes (DN110-DN315) were found."""
    depth = 1.4
    cloud, _ = shaped_trench(
        width=1.1,
        depth=depth,
        pipes=((radius, 0.0, -lift, angle),),
        density=2500.0,
        noise=0.006,
        yaw_deg=-63.0,
        seed=48,
    )
    (pipe,) = analyze(cloud).utilities
    assert pipe.diameter_mm == pytest.approx(2000 * radius, abs=5.0)
    assert pipe.crossing_angle_deg == pytest.approx(angle, abs=1.0)
    assert pipe.cover == pytest.approx(depth - lift - 2 * radius, abs=0.01)


def _utility(point, direction, radius, length):
    d = np.asarray(direction, dtype=np.float64)
    return Utility(
        id="U",
        kind="pipe",
        axis_point=np.asarray(point, dtype=np.float64),
        direction=d / np.linalg.norm(d),
        radius=radius,
        cover=1.0,
        station=0.0,
        crossing_angle_deg=0.0,
        visible_length=length,
        inliers=500,
        rmse=0.004,
        confidence=1.0,
    )


def test_clearance_is_the_gap_where_two_pipes_come_closest():
    """It was taken between the midpoints: a DN110 crossing 0.12 m above a DN160 that lies
    0.30 m off the centre line read 0.26 m, which passes the 0.20 m minimum."""
    along = _utility((0.0, -0.30, 0.08), (1.0, 0.0, 0.0), DN160, 6.0)
    crossing = _utility((0.0, 0.0, 0.335), (0.0, 1.0, 0.0), DN110, 1.1)
    assert _clearance(along, crossing) == pytest.approx(0.12, abs=1e-9)
    # parallel runs side by side: the gap between their surfaces
    beside = _utility((0.5, 0.10, 0.08), (1.0, 0.0, 0.0), DN110, 2.0)
    assert _clearance(along, beside) == pytest.approx(0.40 - DN160 - DN110, abs=1e-9)
    # runs that do not overlap along their axes: the gap between their ends
    ahead = _utility((5.0, -0.30, 0.08), (1.0, 0.0, 0.0), DN160, 2.0)
    assert _clearance(along, ahead) == pytest.approx(1.0 - 2 * DN160, abs=1e-9)


def test_runs_of_one_bending_pipe_are_one_pipe_and_pipes_beside_or_across_are_not():
    bend = math.radians(3.0)
    first = _utility((-0.85, 0.0, 0.1), (1.0, 0.0, 0.0), DN110, 1.7)
    second = _utility(
        (0.85 * math.cos(bend), 0.01 + 0.85 * math.sin(bend), 0.1),
        (math.cos(bend), math.sin(bend), 0.0),
        DN110 + 0.002,
        1.7,
    )
    assert _one_pipe(first, second)
    along = _utility((0.0, -0.30, 0.08), (1.0, 0.0, 0.0), DN160, 6.0)
    for other in (
        _utility((0.0, 0.0, 0.335), (0.0, 1.0, 0.0), DN110, 1.1),  # crossing above
        _utility((0.5, -0.30 + 2 * DN160 + 0.05, 0.08), (1.0, 0.0, 0.0), DN160, 2.0),  # beside
        _utility((0.0, -0.30, 0.08 + 2 * DN160), (1.0, 0.0, 0.0), DN160, 6.0),  # on top
    ):
        assert not _one_pipe(along, other)


@pytest.mark.parametrize("seed", [0, 1])
def test_a_pipe_along_a_trench_curving_in_plan_is_found_as_runs_end_to_end(seed):
    """A DN200 following a 10 m trench that curves to a 30 m radius in plan strays 0.42 m from
    the chord; a straight cylinder took 7.2 m of it. Searched in stretches, it comes out as
    straight runs of its size along the whole trench, and the clearance check does not read
    the runs as pipes that touch."""
    cloud, _ = shaped_trench(
        length=10.0, width=1.2, depth=1.2, curve_radius=30.0, pipes=((0.1, 0.0),), seed=seed
    )
    result = analyze(cloud)
    runs = sorted(result.utilities, key=lambda u: u.station)
    assert [u.radius for u in runs] == pytest.approx([0.1] * len(runs), abs=0.005)
    assert sum(u.visible_length for u in runs) > 8.5
    for a, b in itertools.pairwise(runs):
        assert b.station - b.visible_length / 2 > a.station + a.visible_length / 2 - 0.05
    assert [c.id for c in result.qa if c.id.endswith(".clearance")] == []


def test_pipe_crossing_above_one_along_the_floor_gives_both_and_their_true_clearance():
    """Both runs of a str_hanging-like scene, and the clearance where they cross."""
    cloud, _ = shaped_trench(
        length=6.0,
        width=1.1,
        depth=1.2,
        pipes=((DN160, -0.30, 0.0), (DN110, 0.0, -0.28, 90.0)),
        density=2500.0,
        noise=0.006,
        yaw_deg=-63.0,
        seed=5,
    )
    result = analyze(cloud)
    assert sorted(u.diameter_mm for u in result.utilities) == pytest.approx([110, 160], abs=4.0)
    check = next(c for c in result.qa if c.id.endswith(".clearance"))
    assert check.value == pytest.approx(0.12, abs=0.015)
    assert check.status != Status.PASS


def test_large_pipe_crossing_between_the_two_searches_gives_no_wrong_pipe():
    """A DN315 crossing a 0.65 m trench at 45 deg lies beyond both searches (35 deg about the
    axis and about the cross direction). The cross search reported two pieces of it as a
    184 mm and a 200 mm pipe at 80-90 deg. Whatever is reported must be the pipe itself."""
    cloud, _ = shaped_trench(
        length=6.0,
        width=0.6487,
        depth=1.1989,
        floor_slope=0.03,
        pipes=((0.1575, 0.0, 0.0, 45.0),),
        density=2500.0,
        noise=0.00456,
        yaw_deg=130.009,
        seed=159,
    )
    for pipe in analyze(cloud).utilities:
        assert pipe.diameter_mm == pytest.approx(315.0, abs=10.0)
        assert pipe.crossing_angle_deg == pytest.approx(45.0, abs=3.0)


def test_pipe_lying_across_the_floor_at_a_step_gives_no_wrong_size():
    """A DN110 lying across the floor 13 cm from a 0.2 m step (12 mm noise) was reported as a
    148 mm pipe by the cross search, without a warning: the step's face and edge join its
    arc. Whatever is reported must have the pipe's size."""
    cloud, _ = shaped_trench(
        length=7.0,
        width=1.5397611951325811,
        depth=1.1496055765932933,
        floor_step=0.2,
        floor_step_at=-0.1291996628583414,
        pipes=((DN110, 0.0, 0.0, 75.0),),
        density=2500.0,
        noise=0.01173836365562626,
        yaw_deg=51.56076959828541,
        seed=533,
    )
    for pipe in analyze(cloud).utilities:
        assert pipe.diameter_mm == pytest.approx(110.0, abs=10.0)


@pytest.mark.parametrize(
    ("scene", "diameter", "angle"),
    [
        # a DN315 resting on the upper level, over a 0.33 m step 0.25 m from its middle
        (
            {
                "width": 1.5795601849768057,
                "depth": 1.2824944620030365,
                "batter_l_deg": 8.0,
                "batter_r_deg": 8.0,
                "floor_step": 0.33482448522087793,
                "floor_step_at": 0.2501108953553782,
                "floor_slope": 0.02,
                "pipes": ((0.1575, 0.0, 0.0, 60.0),),
                "noise": 0.009815150759554855,
                "yaw_deg": 61.03780258044317,
                "seed": 959,
            },
            315.0,
            60.0,
        ),
        # a DN160 on the lower level, against the face of a 0.28 m step
        (
            {
                "width": 1.1879907639847378,
                "depth": 1.6242219194755314,
                "batter_l_deg": 8.0,
                "batter_r_deg": 8.0,
                "floor_step": 0.2804314068177036,
                "floor_step_at": -0.005507546305215135,
                "floor_slope": -0.02,
                "pipes": ((DN160, 0.0, 0.2804314068177036, 90.0),),
                "noise": 0.0033635898301442183,
                "yaw_deg": 20.670942941098403,
                "seed": 3074,
            },
            160.0,
            90.0,
        ),
    ],
)
def test_pipe_crossing_at_a_floor_step_is_found(scene, diameter, angle):
    """A pipe crossing the trench at a floor step was not reported: every run of the cross
    search there was taken for the step's face and edge (on 80 such scenes, 17 pipes found)."""
    cloud, _ = shaped_trench(length=7.0, density=2500.0, **scene)
    pipes = analyze(cloud).utilities
    assert len(pipes) == 1
    assert pipes[0].diameter_mm == pytest.approx(diameter, abs=10.0)
    assert pipes[0].crossing_angle_deg == pytest.approx(angle, abs=3.0)


@pytest.mark.parametrize(
    ("scene", "diameter"),
    [
        (
            {
                "width": 1.2531721040394692,
                "depth": 1.1258584386703687,
                "floor_step": 0.20654426174406443,
                "floor_step_at": 0.15242544999212204,
                "pipes": ((0.1575, 0.0, 0.0, 60.0),),
                "noise": 0.00679830393735089,
                "yaw_deg": 104.19777793454983,
                "seed": 3032,
            },
            315.0,
        ),
        (
            {
                "width": 0.7398171981801402,
                "depth": 1.021702182521226,
                "floor_step": 0.2207795697805025,
                "floor_step_at": 0.35482739791153295,
                "pipes": ((0.1, 0.0, 0.0, 60.0),),
                "noise": 0.003471474472980404,
                "yaw_deg": 171.28820813870388,
                "seed": 3010,
            },
            200.0,
        ),
    ],
)
def test_pipe_crossing_at_60_deg_is_not_taken_for_pieces_along_the_trench(scene, diameter):
    """A DN315 or DN200 crossing at 60 deg was reported as one or two pieces at 34-35 deg
    (74-159 mm): the along-trench search fitted them at its 35 deg limit, and the cross search
    then dropped the pipe itself, which passes through them."""
    cloud, _ = shaped_trench(length=7.0, density=2500.0, **scene)
    pipes = analyze(cloud).utilities
    assert len(pipes) == 1
    assert pipes[0].diameter_mm == pytest.approx(diameter, abs=10.0)
    assert pipes[0].crossing_angle_deg == pytest.approx(60.0, abs=3.0)


def test_a_circle_around_material_is_not_proposed():
    # Seen from outside, a pipe is a hollow shell. A circle whose core holds more points than its
    # rim (a bank whose profile changes along the trench fills its cross-section) is dropped as
    # enclosing material later on, so it must not take one of the few hypotheses refined: such
    # circles crowded out the pipes of OpenTrench3D Heating Area 1 and Water Area 1.
    rng = np.random.default_rng(0)
    t = math.pi * rng.random(1500)
    rim = np.column_stack([0.3 * np.cos(t), 0.4 + 0.3 * np.sin(t)])
    rad, ang = 0.2 * np.sqrt(rng.random(3000)), 2.0 * math.pi * rng.random(3000)
    core = np.column_stack([rad * np.cos(ang), 0.4 + rad * np.sin(ang)])

    def proposes_it(q):
        out = _ransac_circles(q, np.random.default_rng(1), 0.02, 0.8, 0.005)
        return any(math.hypot(c[0], c[1] - 0.4) < 0.02 and abs(c[2] - 0.3) < 0.02 for c in out)

    assert proposes_it(rim)
    assert not proposes_it(np.vstack([rim, core]))


@pytest.mark.parametrize(("crown_depth", "found"), [(0.12, 0), (0.55, 1)])
def test_a_run_along_the_rim_against_a_side_wall_is_not_a_pipe(crown_depth, found):
    """Regression: on the OpenTrench3D development captures 8 runs lay along the trench with
    their crown 0.05-0.19 m below the ground (one above it) and their surface within 5 cm of a
    side wall: bulges of the wall just below the rim, 143,451 false utility points and none
    true. No pipe of the 197 captures lies there: the shallowest within 8 cm of a wall has its
    crown 0.32 m down. A pipe as shallow against the wall is taken for the rim's edge too."""
    radius = 0.05
    cloud, _ = generate_trench(
        length=6.0,
        width=1.2,
        depth=1.4,
        pipes=[{"radius": radius, "offset": 0.6 - radius - 0.03, "z": -crown_depth - radius}],
        density=1500.0,
        yaw_deg=25.0,
        seed=3,
    )
    utilities = analyze(cloud).utilities
    assert len(utilities) == found
    if found:
        assert utilities[0].cover == pytest.approx(crown_depth, abs=0.02)


def _stretch_of_pipe(v: float, r: float, seed: int = 0):
    """Upper arc of a pipe of radius ``r`` at lateral ``v`` resting on the floor, over the
    stretch ``0 <= u <= 2`` m, and the limits of a stretch search there."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(math.radians(15), math.radians(165), 4000)
    u = rng.uniform(0.0, 2.0, 4000)
    q = np.column_stack([v + r * np.cos(t), r + r * np.sin(t)]) + rng.normal(0, 0.005, (4000, 2))
    lim = _Limits(
        min_inliers=40, r_lo=0.02, r_hi=0.4, sigma=0.005, tol_score=0.0075, tol=0.0125,
        half_width=1.0, length=2.0, span=0.5, station_support=True,
    )  # fmt: skip
    return q, u, lim


def test_a_piece_grows_into_the_next_stretch_along_its_own_pipe():
    # A heating pipe of OpenTrench3D Heating Area 1 came out as pieces of the stretches whose
    # random search found it, not of the next ones: a piece found before u = 0 is refitted on
    # the stretch after it from its own cylinder.
    q, u, lim = _stretch_of_pipe(0.1, 0.2)
    seed_fit = np.array([0.11, 0.21, 0.19, 0.0, 0.0])
    piece = _grow_piece(seed_fit, q, u, np.arange(len(q)), [], lim, 0.0)
    assert piece is not None
    x, members = piece
    assert abs(x[2] - 0.2) < 0.005
    assert abs(x[0] - 0.1) < 0.01
    assert members.size > 0.8 * len(q)


def test_a_piece_does_not_grow_onto_another_pipe_in_the_next_stretch():
    q, u, lim = _stretch_of_pipe(-0.5, 0.1)
    seed_fit = np.array([0.3, 0.2, 0.2, 0.0, 0.0])
    assert _grow_piece(seed_fit, q, u, np.arange(len(q)), [], lim, 0.0) is None
