"""Utility (pipe) detection regressions on noisy scans."""

import math

import numpy as np
import pytest

from scene_builder import shaped_trench
from trenchtwin.core import analyze
from trenchtwin.core._legacy.models import PointCloud, Trench
from trenchtwin.core._legacy.pipes import (
    _floor_layer,
    _residuals,
    detect_pipes,
)
from trenchtwin.synthetic import generate_trench

DN110, DN160 = 0.055, 0.080


def _match(result, truth):
    """Detected utility closest to each truth pipe (by axis-point distance)."""
    out = []
    for p in truth["pipes"]:
        d = [np.linalg.norm(u.axis_point - p["axis_point"]) for u in result.utilities]
        out.append(result.utilities[int(np.argmin(d))] if d and min(d) < 0.08 else None)
    return out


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
