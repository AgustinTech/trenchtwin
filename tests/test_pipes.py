"""Utility (pipe) detection regressions on noisy scans."""

import numpy as np
import pytest

from trenchtwin.core import analyze
from trenchtwin.core._legacy.pipes import _floor_layer
from trenchtwin.synthetic import generate_trench

DN110, DN160 = 0.055, 0.080


def _match(result, truth):
    """Detected utility closest to each truth pipe (by axis-point distance)."""
    out = []
    for p in truth["pipes"]:
        d = [np.linalg.norm(u.axis_point - p["axis_point"]) for u in result.utilities]
        out.append(result.utilities[int(np.argmin(d))] if d and min(d) < 0.08 else None)
    return out


@pytest.mark.parametrize("seed", [3, 8])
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
