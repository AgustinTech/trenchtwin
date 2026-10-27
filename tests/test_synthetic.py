"""Tests for the synthetic trench generator: ground truth must agree with the point cloud."""
from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from trenchtwin import synthetic as syn
from trenchtwin.models import PointCloud
from trenchtwin.synthetic import (
    LABEL_FLOOR,
    LABEL_GROUND,
    LABEL_OUTLIER,
    LABEL_PIPE_BASE,
    LABEL_WALL,
    TILT_AZIMUTH_DEG,
    default_scene,
    generate_trench,
    generate_trench_labeled,
    to_trench_frame,
)

L, W, D = 6.0, 1.0, 1.5
GE = 1.5
DENSITY = 900.0
SIGMA = 0.003
SMALL = {"length": L, "width": W, "depth": D, "ground_extent": GE, "density": DENSITY}

# One pipe on the floor and one raised 5 cm on a bed, so the floor under it is hidden too.
TWO_PIPES = [
    {"radius": 0.055, "offset": -0.25, "z": -D + 0.055},
    {"radius": 0.080, "offset": 0.22, "z": -D + 0.080 + 0.05},
]
POSE_PARAMS = [(0.0, 0.0), (37.0, 0.0), (-110.0, 2.5), (200.0, 4.0)]  # (yaw_deg, tilt_deg)


def _pipes_key(pipes):
    return None if pipes is None else tuple((p["radius"], p["offset"], p["z"]) for p in pipes)


@cache
def _scene(yaw: float, tilt: float, noise: float, outliers: float, pipes_key, seed: int = 1):
    pipes = None if pipes_key is None else [
        {"radius": r, "offset": o, "z": z} for r, o, z in pipes_key
    ]
    return generate_trench_labeled(
        pipes=pipes, yaw_deg=yaw, tilt_deg=tilt, noise_std=noise, outlier_fraction=outliers,
        seed=seed, **SMALL,
    )


def scene(yaw=0.0, tilt=0.0, noise=SIGMA, outliers=0.0, pipes=TWO_PIPES, seed=1):
    return _scene(yaw, tilt, noise, outliers, _pipes_key(pipes), seed)


def ground_height(u, v, tilt_deg):
    """Ground height in the trench frame (independent re-statement of the model)."""
    az = math.radians(TILT_AZIMUTH_DEG)
    return math.tan(math.radians(tilt_deg)) * (math.cos(az) * u + math.sin(az) * v)


# ---------------------------------------------------------------------------------------
# Basic shape / determinism
# ---------------------------------------------------------------------------------------
def test_return_types_and_keys():
    cloud, truth = generate_trench(**SMALL, seed=3)
    assert isinstance(cloud, PointCloud)
    assert cloud.points.ndim == 2 and cloud.points.shape[1] == 3
    assert cloud.points.dtype == np.float64
    assert np.isfinite(cloud.points).all()
    assert cloud.colors is None
    for key in ("ground_z", "floor_z", "depth", "width", "length", "volume_m3", "pipes"):
        assert key in truth
    assert truth["depth"] == D and truth["width"] == W and truth["length"] == L
    assert truth["ground_z"] - truth["floor_z"] == pytest.approx(D)
    for p in truth["pipes"]:
        for key in ("radius", "axis_point", "direction", "start", "end"):
            assert key in p
        for key in ("axis_point", "direction", "start", "end"):
            assert p[key].shape == (3,)


def test_deterministic_and_seed_sensitive():
    a, ta = generate_trench(**SMALL, yaw_deg=20, tilt_deg=2, seed=5)
    b, tb = generate_trench(**SMALL, yaw_deg=20, tilt_deg=2, seed=5)
    c, tc = generate_trench(**SMALL, yaw_deg=20, tilt_deg=2, seed=6)
    np.testing.assert_array_equal(a.points, b.points)
    assert ta["ground_z"] == tb["ground_z"]
    assert a.points.shape != c.points.shape or not np.array_equal(a.points, c.points)
    assert not np.allclose(ta["centre"], tc["centre"])


def test_wrapper_matches_labeled():
    cloud, truth = generate_trench(**SMALL, seed=2)
    cloud2, labels, truth2 = generate_trench_labeled(**SMALL, seed=2)
    np.testing.assert_array_equal(cloud.points, cloud2.points)
    assert len(labels) == len(cloud)
    assert truth["volume_m3"] == truth2["volume_m3"]


def test_not_centred_and_placement_depends_only_on_seed():
    _, truth = generate_trench(**SMALL, seed=4)
    assert np.linalg.norm(truth["centre"][:2]) > 0.5  # translated away from the origin
    _, truth_dense = generate_trench(**{**SMALL, "density": 300.0}, noise_std=0.01, seed=4)
    np.testing.assert_allclose(truth["centre"], truth_dense["centre"])


def test_default_pipe_is_dn110_on_floor():
    _, truth = generate_trench(**SMALL, noise_std=0.0, outlier_fraction=0.0, seed=0)
    assert len(truth["pipes"]) == 1
    pipe = truth["pipes"][0]
    assert pipe["radius"] == pytest.approx(0.055)
    local = to_trench_frame(pipe["axis_point"][None, :], truth)[0]
    assert local == pytest.approx([0.0, 0.0, -D + 0.055], abs=1e-9)


# ---------------------------------------------------------------------------------------
# Floor, walls, ground: consistency of the truth with the points (parametrised over yaw/tilt)
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_floor_points_sit_at_minus_depth(yaw, tilt):
    cloud, labels, truth = scene(yaw, tilt)
    floor = cloud.points[labels == LABEL_FLOOR]
    assert len(floor) > 1000
    dz = floor[:, 2] - truth["floor_z"]
    assert abs(dz.mean()) < 5e-4
    assert dz.std() == pytest.approx(SIGMA, rel=0.1)
    uvz = to_trench_frame(floor, truth)
    assert np.abs(uvz[:, 0]).max() <= L / 2 + 1e-9
    assert np.abs(uvz[:, 1]).max() <= W / 2 + 1e-9


@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_ground_plane_matches_truth(yaw, tilt):
    cloud, labels, truth = scene(yaw, tilt)
    ground = cloud.points[labels == LABEL_GROUND]
    design = np.column_stack([ground[:, 0], ground[:, 1], np.ones(len(ground))])
    (a, b, c), *_ = np.linalg.lstsq(design, ground[:, 2], rcond=None)
    # plane height at the trench centre == truth ground_z
    cx, cy = truth["centre"][:2]
    assert a * cx + b * cy + c == pytest.approx(truth["ground_z"], abs=1e-3)
    # slope magnitude == tan(tilt) and direction == yaw + azimuth
    assert math.hypot(a, b) == pytest.approx(math.tan(math.radians(tilt)), abs=2e-4)
    n_fit = np.array([-a, -b, 1.0]) / math.sqrt(1 + a * a + b * b)
    assert float(n_fit @ truth["ground_normal"]) > 1 - 1e-6
    if tilt:
        grad_dir = math.atan2(b, a)
        expect = math.radians(yaw + TILT_AZIMUTH_DEG)
        assert math.cos(grad_dir - expect) > 0.999
    # ground points lie outside the trench opening
    uvz = to_trench_frame(ground, truth)
    inside = (np.abs(uvz[:, 0]) < L / 2 - 1e-3) & (np.abs(uvz[:, 1]) < W / 2 - 1e-3)
    assert not inside.any()


@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_walls_lie_on_the_trench_boundary_below_ground(yaw, tilt):
    cloud, labels, truth = scene(yaw, tilt)
    uvz = to_trench_frame(cloud.points[labels == LABEL_WALL], truth)
    u, v, z = uvz.T
    on_side = np.abs(np.abs(v) - W / 2) < 6 * SIGMA
    on_end = np.abs(np.abs(u) - L / 2) < 6 * SIGMA
    assert (on_side | on_end).all()
    assert on_side.sum() > 1000 and on_end.sum() > 100
    top = ground_height(u, v, tilt)
    assert (z <= top + 6 * SIGMA).all()
    assert (z >= -D - 6 * SIGMA).all()
    # the walls are filled right up to the (tilted) rim and down to the floor
    assert (top - z)[on_side].min() < 0.02
    assert (z + D)[on_side].min() < 0.02


@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_noise_free_scene_is_exact(yaw, tilt):
    cloud, labels, truth = scene(yaw, tilt, noise=0.0)
    uvz = to_trench_frame(cloud.points, truth)
    floor = uvz[labels == LABEL_FLOOR]
    np.testing.assert_allclose(floor[:, 2], -D, atol=1e-9)
    walls = uvz[labels == LABEL_WALL]
    on_side = np.isclose(np.abs(walls[:, 1]), W / 2, atol=1e-9)
    on_end = np.isclose(np.abs(walls[:, 0]), L / 2, atol=1e-9)
    assert (on_side | on_end).all()
    ground = uvz[labels == LABEL_GROUND]
    np.testing.assert_allclose(ground[:, 2], ground_height(ground[:, 0], ground[:, 1], tilt), atol=1e-9)


def test_max_depth_extra_matches_rim():
    truth = scene(-110.0, 2.5, noise=0.0)[2]
    corners = [(su * L / 2, sv * W / 2) for su in (1, -1) for sv in (1, -1)]
    rim = max(ground_height(u, v, 2.5) for u, v in corners)
    assert truth["max_depth_m"] == pytest.approx(D + rim)
    assert scene(0.0, 0.0)[2]["max_depth_m"] == pytest.approx(D)


# ---------------------------------------------------------------------------------------
# Pipes: on the cylinder, upper half only, occlusion
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_pipe_points_lie_on_the_cylinder(yaw, tilt):
    cloud, labels, truth = scene(yaw, tilt)
    for i, pipe in enumerate(truth["pipes"]):
        pts = cloud.points[labels == LABEL_PIPE_BASE + i]
        assert len(pts) > 300
        rel = pts - pipe["axis_point"]
        along = rel @ pipe["direction"]
        radial = np.linalg.norm(rel - np.outer(along, pipe["direction"]), axis=1)
        err = radial - pipe["radius"]
        assert abs(err.mean()) < 5e-4
        assert err.std() == pytest.approx(SIGMA, rel=0.15)
        assert np.abs(err).max() < 6 * SIGMA
        # between the truth start / end points
        from_start = (pts - pipe["start"]) @ pipe["direction"]
        assert from_start.min() >= -1e-9 and from_start.max() <= L + 1e-9
        assert from_start.max() - from_start.min() > 0.98 * L


@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_scan_has_no_pipe_underside(yaw, tilt):
    # noise-free: every pipe point is on or above the horizontal plane through the axis
    cloud, labels, truth = scene(yaw, tilt, noise=0.0)
    for i, pipe in enumerate(truth["pipes"]):
        pts = cloud.points[labels == LABEL_PIPE_BASE + i]
        assert (pts[:, 2] >= pipe["axis_point"][2] - 1e-9).all()
        assert pts[:, 2].max() == pytest.approx(pipe["axis_point"][2] + pipe["radius"], abs=2e-3)
    # noisy: nothing meaningfully below the equator either
    cloud, labels, truth = scene(yaw, tilt)
    for i, pipe in enumerate(truth["pipes"]):
        pts = cloud.points[labels == LABEL_PIPE_BASE + i]
        assert (pts[:, 2] >= pipe["axis_point"][2] - 6 * SIGMA).all()


def test_pipe_point_counts_follow_density():
    _, labels, truth = scene(noise=0.0)
    for i, pipe in enumerate(truth["pipes"]):
        expected = DENSITY * math.pi * pipe["radius"] * L  # half the circumference
        assert (labels == LABEL_PIPE_BASE + i).sum() == pytest.approx(expected, abs=1.0)


def test_floor_hidden_under_pipes():
    cloud, labels, truth = scene(37.0, 0.0, noise=0.0)
    uvz = to_trench_frame(cloud.points[labels == LABEL_FLOOR], truth)
    for p in TWO_PIPES:
        assert (np.abs(uvz[:, 1] - p["offset"]) >= p["radius"] - 1e-9).all()
    # but the rest of the floor is there (count follows density)
    shadow = sum(2 * p["radius"] for p in TWO_PIPES)
    expected = DENSITY * L * (W - shadow)
    assert len(uvz) == pytest.approx(expected, rel=0.03)


def test_pipe_over_pipe_occlusion():
    pipes = [
        {"radius": 0.05, "offset": 0.0, "z": -D + 0.05},
        {"radius": 0.03, "offset": 0.0, "z": -D + 0.13},  # resting on the lower pipe
    ]
    cloud, labels, truth = generate_trench_labeled(
        pipes=pipes, noise_std=0.0, outlier_fraction=0.0, yaw_deg=50.0, seed=2, **SMALL
    )
    uvz = to_trench_frame(cloud.points, truth)
    lower = uvz[labels == LABEL_PIPE_BASE]
    upper = uvz[labels == LABEL_PIPE_BASE + 1]
    assert len(lower) > 0 and len(upper) > 0
    # the lower pipe is shadowed by the upper one: nothing visible inside its footprint
    assert (np.abs(lower[:, 1]) >= 0.03 - 1e-9).all()
    # the upper pipe is fully visible
    assert len(upper) == pytest.approx(DENSITY * math.pi * 0.03 * L, abs=1.0)
    # and the floor is hidden below the lower pipe
    assert (np.abs(uvz[labels == LABEL_FLOOR][:, 1]) >= 0.05 - 1e-9).all()


def test_pipes_leave_holes_in_end_walls():
    cloud, labels, truth = scene(-110.0, 2.5, noise=0.0)
    uvz = to_trench_frame(cloud.points[labels == LABEL_WALL], truth)
    end = uvz[np.isclose(np.abs(uvz[:, 0]), L / 2, atol=1e-9)]
    assert len(end) > 100
    for p in TWO_PIPES:
        d2 = (end[:, 1] - p["offset"]) ** 2 + (end[:, 2] - p["z"]) ** 2
        assert (d2 >= p["radius"] ** 2 - 1e-12).all()


# ---------------------------------------------------------------------------------------
# Truth geometry: yaw, pipes, volume
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("yaw", [0.0, 33.0, 90.0, -70.0, 135.0, 200.0])
def test_yaw_orients_the_trench_axis(yaw):
    cloud, labels, truth = scene(yaw, 0.0)
    expected = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0])
    np.testing.assert_allclose(truth["axis"], expected, atol=1e-12)
    np.testing.assert_allclose(truth["lateral"], [-expected[1], expected[0], 0.0], atol=1e-12)
    # principal axis of the floor in plan view is the trench axis (length 6 m vs width 1 m)
    floor_xy = cloud.points[labels == LABEL_FLOOR][:, :2]
    _, vecs = np.linalg.eigh(np.cov(floor_xy.T))
    principal = vecs[:, -1]
    assert abs(principal @ expected[:2]) > 0.9999
    for pipe in truth["pipes"]:
        np.testing.assert_allclose(pipe["direction"], expected, atol=1e-12)


@pytest.mark.parametrize("yaw,tilt", POSE_PARAMS)
def test_truth_pipes_are_consistent(yaw, tilt):
    _, _, truth = scene(yaw, tilt)
    assert len(truth["pipes"]) == 2
    for pipe, spec in zip(truth["pipes"], TWO_PIPES):
        assert pipe["radius"] == spec["radius"]
        assert np.linalg.norm(pipe["direction"]) == pytest.approx(1.0)
        assert np.linalg.norm(pipe["end"] - pipe["start"]) == pytest.approx(L)
        np.testing.assert_allclose((pipe["start"] + pipe["end"]) / 2, pipe["axis_point"])
        np.testing.assert_allclose(
            (pipe["end"] - pipe["start"]) / L, pipe["direction"], atol=1e-12
        )
        local = to_trench_frame(np.array([pipe["start"], pipe["axis_point"], pipe["end"]]), truth)
        np.testing.assert_allclose(
            local,
            [[-L / 2, spec["offset"], spec["z"]], [0, spec["offset"], spec["z"]],
             [L / 2, spec["offset"], spec["z"]]],
            atol=1e-9,
        )
        # pipe axis is horizontal: world z of axis == ground_z + local z
        assert pipe["axis_point"][2] == pytest.approx(truth["ground_z"] + spec["z"])
        assert pipe["start"][2] == pytest.approx(pipe["end"][2])


def test_volume_formula():
    _, _, truth = scene()
    pipe_vol = sum(math.pi * p["radius"] ** 2 * L for p in TWO_PIPES)
    assert truth["volume_m3"] == pytest.approx(W * L * D - pipe_vol, rel=1e-12)
    # no pipes -> plain box
    _, _, empty = scene(pipes=[])
    assert empty["pipes"] == []
    assert empty["volume_m3"] == pytest.approx(W * L * D, rel=1e-12)
    assert empty["volume_surface_m3"] == pytest.approx(W * L * D, rel=1e-6)


def test_surface_volume_analytic_for_pipe_on_floor():
    r = 0.055
    _, _, truth = scene(pipes=[{"radius": r, "offset": 0.1, "z": -D + r}])
    shadow = 2 * r * r + math.pi * r * r / 2  # area under the pipe's top profile
    assert truth["volume_surface_m3"] == pytest.approx(L * (W * D - shadow), rel=1e-6)
    assert truth["volume_m3"] == pytest.approx(L * (W * D - math.pi * r * r), rel=1e-12)
    assert truth["volume_surface_m3"] < truth["volume_m3"]


@pytest.mark.parametrize("yaw,tilt", [(0.0, 0.0), (-110.0, 2.5), (200.0, 4.0)])
def test_volume_matches_grid_integration_of_the_cloud(yaw, tilt):
    """Independent check: integrate (ground - surface) on a grid, using only the point cloud."""
    cloud, labels, truth = generate_trench_labeled(
        **{**SMALL, "density": 4000.0}, pipes=TWO_PIPES, yaw_deg=yaw, tilt_deg=tilt,
        noise_std=0.0, outlier_fraction=0.0, seed=11,
    )
    sel = (labels == LABEL_FLOOR) | (labels >= LABEL_PIPE_BASE)
    u, v, z = to_trench_frame(cloud.points[sel], truth).T
    cell = 0.1
    nu, nv = round(L / cell), round(W / cell)
    iu = np.clip(((u + L / 2) / cell).astype(int), 0, nu - 1)
    iv = np.clip(((v + W / 2) / cell).astype(int), 0, nv - 1)
    flat = iu * nv + iv
    cnt = np.bincount(flat, minlength=nu * nv)
    assert (cnt > 0).all()
    mean_z = np.bincount(flat, weights=z, minlength=nu * nv) / cnt
    uc = (np.arange(nu) + 0.5) * cell - L / 2
    vc = (np.arange(nv) + 0.5) * cell - W / 2
    uu, vv = np.meshgrid(uc, vc, indexing="ij")
    depth_map = ground_height(uu, vv, tilt) - mean_z.reshape(nu, nv)
    volume = float(depth_map.sum() * cell * cell)
    assert volume == pytest.approx(truth["volume_surface_m3"], rel=0.01)
    assert volume == pytest.approx(truth["volume_m3"], rel=0.02)


# ---------------------------------------------------------------------------------------
# Density, noise, outliers
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("tilt", [0.0, 4.0])
def test_ground_density(tilt):
    _, labels, _ = scene(0.0, tilt)
    area = (L + 2 * GE) * (W + 2 * GE) - L * W
    n = (labels == LABEL_GROUND).sum()
    assert n / (area / math.cos(math.radians(tilt))) == pytest.approx(DENSITY, rel=1e-3)


def test_side_wall_density_follows_tilted_rim():
    # side walls (v = +-W/2) are trapezoids; end walls lose the pipe holes, so only count sides
    cloud, labels, truth = scene(0.0, 4.0, noise=0.0)
    uvz = to_trench_frame(cloud.points[labels == LABEL_WALL], truth)
    side = uvz[np.isclose(np.abs(uvz[:, 1]), W / 2, atol=1e-9)]
    for sign in (1, -1):
        h0 = D + ground_height(-L / 2, sign * W / 2, 4.0)
        h1 = D + ground_height(L / 2, sign * W / 2, 4.0)
        expected = L * (h0 + h1) / 2 * DENSITY
        got = (np.sign(side[:, 1]) == sign).sum()
        assert got == pytest.approx(expected, abs=1.0)


def test_trapezoid_sampler_is_area_uniform():
    rng = np.random.default_rng(0)
    x0, x1, h0, h1 = -3.0, 3.0, 1.2, 1.9
    x, h = syn._sample_trapezoid(rng, 400_000, x0, x1, h0, h1)
    assert (x >= x0).all() and (x <= x1).all()
    assert (h >= 0).all() and (h <= h0 + (h1 - h0) * (x - x0) / (x1 - x0) + 1e-12).all()
    span = x1 - x0
    area = span * (h0 + h1) / 2
    s = (h1 - h0) / span
    ex = x0 + (h0 * span**2 / 2 + s * span**3 / 3) / area
    eh = span * (h0 * h0 + h0 * h1 + h1 * h1) / 6 / area
    assert x.mean() == pytest.approx(ex, abs=0.01)
    assert h.mean() == pytest.approx(eh, abs=0.005)
    # degenerate: constant height
    x, h = syn._sample_trapezoid(rng, 1000, 0.0, 2.0, 1.0, 1.0)
    assert 0 <= x.min() and x.max() <= 2.0 and h.max() <= 1.0


def test_outliers_are_added_and_labelled():
    frac = 0.01
    cloud, labels, truth = generate_trench_labeled(**SMALL, outlier_fraction=frac, seed=7)
    n_out = int((labels == LABEL_OUTLIER).sum())
    n_clean = len(cloud) - n_out
    assert n_out == truth["n_outliers"] == round(frac * n_clean)
    out = to_trench_frame(cloud.points[labels == LABEL_OUTLIER], truth)
    assert np.abs(out[:, 0]).max() <= L / 2 + GE and np.abs(out[:, 1]).max() <= W / 2 + GE
    assert out[:, 2].min() >= -D - 0.5 and out[:, 2].max() <= 1.5

    _, labels0, truth0 = generate_trench_labeled(**SMALL, outlier_fraction=0.0, seed=7)
    assert (labels0 == LABEL_OUTLIER).sum() == 0 and truth0["n_outliers"] == 0


def test_points_are_shuffled():
    _, labels, _ = scene()
    change = np.count_nonzero(np.diff(labels))
    assert change > 0.3 * len(labels)  # surfaces interleaved, not stored in blocks


def test_noise_scales_with_noise_std():
    for sigma in (0.001, 0.01):
        cloud, labels, truth = generate_trench_labeled(
            **SMALL, noise_std=sigma, outlier_fraction=0.0, seed=9
        )
        dz = cloud.points[labels == LABEL_FLOOR][:, 2] - truth["floor_z"]
        assert dz.std() == pytest.approx(sigma, rel=0.1)


# ---------------------------------------------------------------------------------------
# Demo scene and validation
# ---------------------------------------------------------------------------------------
def test_default_scene():
    cloud, truth = default_scene(seed=0)
    cloud2, truth2 = default_scene(seed=0)
    np.testing.assert_array_equal(cloud.points, cloud2.points)
    assert len(truth["pipes"]) == 2
    assert truth["pipes"][0]["radius"] != truth["pipes"][1]["radius"]
    assert truth["yaw_deg"] != 0.0 and truth["tilt_deg"] != 0.0
    assert truth["ground_z"] - truth["floor_z"] == pytest.approx(truth["depth"])
    assert truth["volume_m3"] == pytest.approx(
        truth["width"] * truth["length"] * truth["depth"]
        - sum(math.pi * p["radius"] ** 2 * truth["length"] for p in truth["pipes"])
    )
    assert len(cloud) > 50_000
    _, other_truth = default_scene(seed=1)
    assert not np.allclose(other_truth["centre"], truth["centre"])
    assert truth2["length"] == truth["length"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"length": 0.0},
        {"width": -1.0},
        {"depth": 0.0},
        {"density": 0.0},
        {"noise_std": -0.1},
        {"outlier_fraction": 1.0},
        {"ground_extent": -1.0},
        {"tilt_deg": 45.0},
        {"tilt_deg": 29.0, "depth": 0.3},  # ground dips below the floor
        {"pipes": [{"radius": 0.055, "offset": 0.0}]},  # missing key
        {"pipes": [{"radius": 0.0, "offset": 0.0, "z": -1.0}]},
        {"pipes": [{"radius": 0.2, "offset": 0.4, "z": -1.3}]},  # sticks out sideways
        {"pipes": [{"radius": 0.2, "offset": 0.0, "z": -1.4}]},  # below the floor
        {"pipes": [{"radius": 0.2, "offset": 0.0, "z": -0.1}]},  # above ground
        {  # overlapping pipes
            "pipes": [
                {"radius": 0.1, "offset": -0.1, "z": -1.0},
                {"radius": 0.1, "offset": 0.0, "z": -1.0},
            ]
        },
    ],
)
def test_invalid_input_raises(kwargs):
    with pytest.raises(ValueError):
        generate_trench(**{**SMALL, **kwargs})
