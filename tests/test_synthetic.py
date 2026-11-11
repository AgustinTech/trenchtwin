"""Synthetic scenes: photo-like colours that leave the geometry untouched."""

from __future__ import annotations

import numpy as np

from trenchtwin.synthetic import (
    LABEL_FLOOR,
    LABEL_GROUND,
    LABEL_PIPE_BASE,
    LABEL_WALL,
    default_scene,
    generate_trench_labeled,
    to_trench_frame,
)


def test_colours_do_not_change_the_geometry() -> None:
    # Checksums of the point positions before the scenes had colours.
    assert float(default_scene()[0].xyz.sum()) == -2576385.3657889334
    assert float(generate_trench_labeled(seed=3)[0].xyz.sum()) == -16915280.677817337


def test_scene_has_deterministic_textured_soil_colours() -> None:
    cloud, labels, truth = generate_trench_labeled(seed=3)
    rgb = cloud.rgb
    assert rgb is not None
    assert rgb.dtype == np.uint8
    assert rgb.shape == (len(cloud), 3)
    np.testing.assert_array_equal(rgb, generate_trench_labeled(seed=3)[0].rgb)

    lum = rgb.astype(float) @ np.array([0.2126, 0.7152, 0.0722])
    for label in (LABEL_GROUND, LABEL_WALL, LABEL_FLOOR):
        assert lum[labels == label].std() > 6.0  # textured, not a flat fill
    # Sand bedding on the floor reads lighter than the excavated soil.
    assert lum[labels == LABEL_FLOOR].mean() > lum[labels == LABEL_WALL].mean() + 15
    # Darker topsoil in the upper 30 cm of the walls.
    z = to_trench_frame(cloud.xyz, truth)[:, 2]
    wall = labels == LABEL_WALL
    assert lum[wall & (z > -0.3)].mean() < lum[wall & (z < -0.5)].mean() - 10


def test_pipes_have_distinct_service_colours() -> None:
    cloud, labels, _ = default_scene_labeled()
    rgb = cloud.rgb.astype(float)  # type: ignore[union-attr]
    means = [rgb[labels == LABEL_PIPE_BASE + i].mean(0) for i in range(2)]
    assert np.linalg.norm(means[0] - means[1]) > 80


def default_scene_labeled() -> tuple:
    depth = 1.5
    pipes = [
        {"radius": 0.055, "offset": -0.28, "z": -depth + 0.055},
        {"radius": 0.080, "offset": 0.25, "z": -depth + 0.080},
    ]
    return generate_trench_labeled(
        length=10.0, width=1.2, depth=depth, pipes=pipes, tilt_deg=2.0, yaw_deg=17.0
    )
