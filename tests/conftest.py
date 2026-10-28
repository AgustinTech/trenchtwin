"""Shared fixtures. ``sample_analysis`` is hand-built so exports/report/API tests
do not depend on the analysis algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from trenchtwin.model import (
    Analysis,
    CloudSummary,
    CrossSection,
    Label,
    LongProfile,
    Plane,
    QACheck,
    Status,
    TrenchFrame,
    TrenchGeometry,
    Utility,
)

LENGTH, WIDTH, DEPTH = 20.0, 1.2, 1.5


def _section_points(half: float, depth: float) -> np.ndarray:
    left = np.c_[np.linspace(-1.5, -half, 10), np.zeros(10)]
    wall_l = np.c_[np.full(15, -half), np.linspace(0, -depth, 15)]
    floor = np.c_[np.linspace(-half, half, 12), np.full(12, -depth)]
    wall_r = np.c_[np.full(15, half), np.linspace(-depth, 0, 15)]
    right = np.c_[np.linspace(half, 1.5, 10), np.zeros(10)]
    return np.vstack([left, wall_l, floor, wall_r, right])


def build_sample_analysis() -> Analysis:
    half = WIDTH / 2
    stations = np.arange(0.0, LENGTH + 1e-9, 0.25)
    k = len(stations)
    profile = LongProfile(
        stations=stations,
        ground_z=np.zeros(k),
        floor_z=np.full(k, -DEPTH),
        depth=np.full(k, DEPTH),
        width_top=np.full(k, WIDTH),
        width_bottom=np.full(k, WIDTH),
    )
    sections = [
        CrossSection(
            station=float(s),
            points=_section_points(half, DEPTH),
            ground_z=0.0,
            floor_z=-DEPTH,
            top_width=WIDTH,
            bottom_width=WIDTH,
            depth=DEPTH,
        )
        for s in np.arange(0.0, LENGTH + 1e-9, 1.0)
    ]
    geometry = TrenchGeometry(
        length=LENGTH,
        width_top=WIDTH,
        width_bottom=WIDTH,
        depth_mean=DEPTH,
        depth_min=1.48,
        depth_max=1.52,
        volume=LENGTH * WIDTH * DEPTH,
        floor_slope_pct=0.1,
        floor_roughness=0.01,
        wall_angle_left_deg=89.0,
        wall_angle_right_deg=88.5,
        floor_coverage=1.0,
        ground_plane=Plane(normal=np.array([0.0, 0.0, 1.0]), d=0.0),
        centerline=np.c_[stations, np.zeros(k), np.full(k, -DEPTH)],
        outline=np.array(
            [
                [0.0, -half, 0.0],
                [LENGTH, -half, 0.0],
                [LENGTH, half, 0.0],
                [0.0, half, 0.0],
                [0.0, -half, 0.0],
            ]
        ),
        profile=profile,
        sections=sections,
    )
    utilities = [
        Utility(
            id="U1",
            kind="pipe",
            axis_point=np.array([6.0, 0.0, -1.1]),
            direction=np.array([0.0, 1.0, 0.0]),
            radius=0.15,
            cover=0.95,
            station=6.0,
            crossing_angle_deg=90.0,
            visible_length=1.2,
            inliers=432,
            rmse=0.004,
            confidence=0.97,
        ),
        Utility(
            id="U2",
            kind="pipe",
            axis_point=np.array([14.0, 0.0, -0.9]),
            direction=np.array([0.0, 1.0, 0.0]),
            radius=0.10,
            cover=0.80,
            station=14.0,
            crossing_angle_deg=90.0,
            visible_length=1.2,
            inliers=287,
            rmse=0.005,
            confidence=0.93,
        ),
    ]
    qa = [
        QACheck("points.count", "Point count", Status.PASS, 58353, "≥ 1000", "pts", "OK"),
        QACheck("depth.range", "Depth within limits", Status.PASS, 1.5, "0.50–6.00 m", "m", "OK"),
        QACheck(
            "safety.shoring",
            "Shoring required",
            Status.WARN,
            1.52,
            "≤ 1.30 m with vertical walls",
            "m",
            "Depth exceeds 1.30 m with near-vertical walls: shoring or battering required.",
        ),
        QACheck("utility.U1.cover", "U1 cover", Status.PASS, 0.95, "≥ 0.60 m", "m", "OK"),
        QACheck("utility.U2.cover", "U2 cover", Status.PASS, 0.80, "≥ 0.60 m", "m", "OK"),
    ]
    n = 1000
    labels = np.zeros(n, dtype=np.uint8)
    labels[:400] = Label.GROUND
    labels[400:600] = Label.WALL
    labels[600:900] = Label.FLOOR
    labels[900:] = Label.UTILITY
    return Analysis(
        version="0.2.0",
        cloud=CloudSummary(
            n_points=n,
            n_used=n,
            bounds_min=np.array([440000.0, 4470000.0 - 2.1, 100.0 - DEPTH]),
            bounds_max=np.array([440000.0 + LENGTH, 4470000.0 + 2.1, 100.0]),
            offset=np.array([440000.0, 4470000.0, 100.0]),
            crs="EPSG:25830",
            density_pts_m2=400.0,
            spacing_m=0.05,
        ),
        frame=TrenchFrame(
            origin=np.zeros(3),
            u=np.array([1.0, 0.0, 0.0]),
            v=np.array([0.0, 1.0, 0.0]),
            w=np.array([0.0, 0.0, 1.0]),
        ),
        geometry=geometry,
        utilities=utilities,
        qa=qa,
        labels=labels,
        warnings=[],
        timings_ms={"total": 123.4},
    )


@pytest.fixture
def sample_analysis() -> Analysis:
    return build_sample_analysis()


@pytest.fixture
def sample_analysis_builder():
    return build_sample_analysis
