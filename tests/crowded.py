"""Crowded cross-sections shared by the PDF and DXF tests: many pipes close together."""

from __future__ import annotations

import dataclasses

import numpy as np

from trenchtwin.model import Analysis


def with_pipes(
    analysis: Analysis, width: float, pipes: list[tuple[float, float, float]]
) -> Analysis:
    """The sample trench made ``width`` wide, with longitudinal pipes (offset m, Ø mm,
    height of the invert above the floor m) along its whole length."""
    half, g = 0.5 * width, analysis.geometry
    depth, length = g.depth_mean, g.length
    pts = np.vstack(
        [
            np.c_[np.linspace(-half - 1.0, -half, 12), np.zeros(12)],
            np.c_[np.full(20, -half), np.linspace(0.0, -depth, 20)],
            np.c_[np.linspace(-half, half, 40), np.full(40, -depth)],
            np.c_[np.full(20, half), np.linspace(-depth, 0.0, 20)],
            np.c_[np.linspace(half, half + 1.0, 12), np.zeros(12)],
        ]
    )
    sections = [
        dataclasses.replace(s, points=pts, top_width=width, bottom_width=width) for s in g.sections
    ]
    outline = np.array(
        [[0.0, -half, 0.0], [length, -half, 0.0], [length, half, 0.0], [0.0, half, 0.0]]
    )
    geometry = dataclasses.replace(
        g, width_top=width, width_bottom=width, outline=np.vstack([outline, outline[:1]]),
        sections=sections,
    )  # fmt: skip
    template = analysis.utilities[0]
    utilities = [
        dataclasses.replace(
            template,
            id=f"U{i + 1}",
            axis_point=np.array([0.5 * length, offset, -depth + lift + dn / 2000.0]),
            direction=np.array([1.0, 0.0, 0.0]),
            radius=dn / 2000.0,
            cover=depth - lift - dn / 1000.0,
            station=0.5 * length,
            crossing_angle_deg=0.0,
            visible_length=length - 2.0,
        )
        for i, (offset, dn, lift) in enumerate(pipes)
    ]
    return dataclasses.replace(analysis, geometry=geometry, utilities=utilities)


CROWDED: dict[str, tuple[float, list[tuple[float, float, float]]]] = {
    # 1.6 m trench, four pipes 0.35-0.4 m apart on the floor (verifier scene nw_05).
    "four_in_1.6m": (1.6, [(-0.6, 110, 0), (-0.25, 160, 0), (0.15, 200, 0), (0.55, 125, 0)]),
    # 4 m trench, six pipes, one large (verifier scene nv_05).
    "six_in_4m": (
        4.0,
        [
            (-1.5, 110, 0),
            (-1.0, 160, 0),
            (-0.5, 200, 0),
            (0.1, 110, 0),
            (0.6, 315, 0),
            (1.25, 110, 0),
        ],
    ),
    # Five pipes 0.3 m apart, the outer ones against the walls.
    "five_0.3m_apart": (
        1.6,
        [(-0.62, 160, 0), (-0.3, 110, 0), (0.0, 200, 0), (0.3, 110, 0), (0.62, 160, 0)],
    ),
    # Four pipes 0.3 m apart in the 1.2 m sample trench.
    "four_in_1.2m": (1.2, [(-0.45, 110, 0), (-0.15, 125, 0), (0.15, 110, 0), (0.45, 125, 0)]),
    # Stacked: a cable duct above a pipe, and two pipes side by side at different heights.
    "stacked": (1.6, [(-0.3, 200, 0), (-0.3, 110, 0.45), (0.25, 160, 0), (0.45, 110, 0.3)]),
}
