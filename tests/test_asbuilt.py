"""Tests for the trench-aligned drawing geometry shared by the DXF and the PDF report."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from trenchtwin.asbuilt import (
    Clearance,
    box_hits_disc,
    boxes_overlap,
    build_view,
    cover_value_box,
    format_station,
    inside_convex,
    nice_step,
    place_label,
    place_pipe_label,
    segment_hits_box,
    segment_hits_disc,
    station_marks,
)
from trenchtwin.core import analyze
from trenchtwin.model import Analysis, TrenchFrame
from trenchtwin.synthetic import generate_trench


@pytest.fixture(scope="module")
def yawed() -> tuple[Analysis, dict]:
    """A real analysis of a trench heading 137 deg with two longitudinal pipes."""
    pipes = [
        {"radius": 0.055, "offset": -0.28, "z": -1.5 + 0.055},
        {"radius": 0.080, "offset": 0.25, "z": -1.5 + 0.080},
    ]
    cloud, truth = generate_trench(
        length=8.0, width=1.2, depth=1.5, pipes=pipes, yaw_deg=137.0, density=900, seed=4
    )
    return analyze(cloud), truth


def test_station_zero_and_axis_of_hand_built_analysis(sample_analysis) -> None:
    view = build_view(sample_analysis)
    np.testing.assert_allclose(view.origin_xy, [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(view.u, [1.0, 0.0])
    np.testing.assert_allclose(view.v, [0.0, 1.0])
    assert view.bearing_deg == pytest.approx(90.0)
    assert view.length == pytest.approx(20.0)


def test_transverse_pipe_in_trench_frame(sample_analysis) -> None:
    u1 = build_view(sample_analysis).pipes[0]
    assert (u1.s_mid, u1.o_mid, u1.z_mid) == pytest.approx((6.0, 0.0, -1.1))
    # Perpendicular crossing: constant station, oriented towards +offset.
    assert u1.s0 == pytest.approx(6.0)
    assert u1.s1 == pytest.approx(6.0)
    assert (u1.o0, u1.o1) == pytest.approx((-0.6, 0.6))
    assert not u1.is_longitudinal
    assert u1.spans_station(6.0)
    assert not u1.spans_station(7.0)


def test_station_zero_does_not_depend_on_frame_origin(sample_analysis) -> None:
    """The pipeline puts the frame origin at mid-length, the model docs at station 0."""
    ref = build_view(sample_analysis)
    moved = dataclasses.replace(
        sample_analysis,
        frame=TrenchFrame(
            origin=np.array([10.0, 0.0, 0.0]),
            u=sample_analysis.frame.u,
            v=sample_analysis.frame.v,
            w=sample_analysis.frame.w,
        ),
    )
    reversed_cl = dataclasses.replace(
        sample_analysis.geometry, centerline=sample_analysis.geometry.centerline[::-1]
    )
    for variant in (moved, dataclasses.replace(sample_analysis, geometry=reversed_cl)):
        view = build_view(variant)
        np.testing.assert_allclose(view.origin_xy, ref.origin_xy, atol=1e-9)
        assert [p.s_mid for p in view.pipes] == pytest.approx([p.s_mid for p in ref.pipes])


def test_any_heading_recovers_stations_and_signed_offsets(yawed) -> None:
    analysis, truth = yawed
    view = build_view(analysis)
    # The axis sign is the analysis' choice; offsets are signed relative to it.
    sign = float(np.sign(view.u @ truth["axis"][:2]))
    np.testing.assert_allclose(view.u, sign * truth["axis"][:2], atol=1e-3)
    assert view.bearing_deg % 180.0 == pytest.approx((90.0 - 137.0) % 180.0, abs=0.5)
    # Truth offsets are positive to the left of the truth axis: DN110 at -0.28, DN160 at +0.25.
    expected = {110: -0.28 * sign, 160: 0.25 * sign}
    for p in view.pipes:
        assert p.o_mid == pytest.approx(expected[round(p.diameter_mm, -1)], abs=0.02)
        assert p.is_longitudinal
        station = next(u.station for u in analysis.utilities if u.id == p.id)
        assert p.s_mid == pytest.approx(station, abs=1e-6)
        assert min(p.s0, p.s1) >= -0.2
        assert max(p.s0, p.s1) <= view.length + 0.2
    assert len(view.pipes) == 2


def test_section_cuts_pipes_and_points_are_relative_to_ground(yawed) -> None:
    analysis, _ = yawed
    view = build_view(analysis)
    sec = view.section
    assert sec.measured
    assert all(p.spans_station(sec.station) for p in view.pipes)
    assert abs(sec.station - 0.5 * view.length) <= 1.0  # nearest to mid-length among ties
    assert sec.depth == pytest.approx(1.5, abs=0.05)
    # Ground points sit at y ~ 0; the floor at y ~ -depth; x spans both sides.
    y = sec.points[:, 1]
    assert np.median(y[y > -0.2]) == pytest.approx(0.0, abs=0.02)
    assert y.min() == pytest.approx(-sec.depth, abs=0.05)
    assert sec.points[:, 0].min() < -0.6 < 0.6 < sec.points[:, 0].max()
    assert len(sec.points) <= 1500


def test_longitudinal_pipe_at_station_interpolates(yawed) -> None:
    analysis, _ = yawed
    p = build_view(analysis).pipes[0]
    o, z = p.at_station(0.5 * (p.s0 + p.s1))
    assert o == pytest.approx(0.5 * (p.o0 + p.o1))
    assert z == pytest.approx(0.5 * (p.z0 + p.z1))
    # Clamped to the visible segment outside it.
    assert p.at_station(p.s1 + 100.0) == pytest.approx((p.o1, p.z1))


def test_without_sections_a_section_is_synthesised(sample_analysis) -> None:
    geometry = dataclasses.replace(sample_analysis.geometry, sections=[])
    view = build_view(dataclasses.replace(sample_analysis, geometry=geometry))
    assert not view.section.measured
    assert view.section.station == pytest.approx(10.0)
    assert view.section.depth == pytest.approx(1.5)
    assert view.section.points.shape == (0, 2)


@pytest.mark.parametrize(
    ("s", "decimals", "text"),
    [(0.0, 2, "0+000.00"), (12.5, 2, "0+012.50"), (1234.567, 2, "1+234.57"), (7.0, 0, "0+007")],
)
def test_format_station(s: float, decimals: int, text: str) -> None:
    assert format_station(s, decimals) == text


@pytest.mark.parametrize(
    ("span", "steps", "step"), [(10.0, 10, 1.0), (10.0, 4, 5.0), (0.9, 5, 0.2), (0.0, 5, 1.0)]
)
def test_nice_step(span: float, steps: int, step: float) -> None:
    assert nice_step(span, steps) == pytest.approx(step)


def _ten_cm_per_char(text: str) -> float:
    return 0.1 * len(text)


@pytest.mark.parametrize("length", [6.0, 6.0002, 6.004])
def test_station_marks_on_the_step_need_no_end_label(length: float) -> None:
    """Ending on a tick to the centimetre: no second, sub-centimetre end mark."""
    marks = station_marks(length, 1.0, 0, _ten_cm_per_char, 0.05)
    assert [m[1] for m in marks] == [f"0+00{i}" for i in range(7)]


def test_station_marks_label_the_end_station_exactly() -> None:
    marks = station_marks(5.999, 1.0, 0, _ten_cm_per_char, 0.05)
    assert marks[-1] == (5.999, "0+006.00")
    assert marks[-2] == (5.0, "0+005")  # 0.999 m apart: room for both labels


def test_station_marks_give_way_to_the_end_label() -> None:
    # 0.4 m apart, but the two labels need 0.5 * (0.8 + 0.5) + 0.05 = 0.7 m.
    marks = station_marks(5.4, 1.0, 0, _ten_cm_per_char, 0.05)
    assert marks[-2:] == [(5.0, None), (5.4, "0+005.40")]  # the tick at 5 stays


def test_station_marks_keep_station_zero_on_a_very_short_trench() -> None:
    assert station_marks(0.05, 0.5, 1, _ten_cm_per_char, 0.05) == [
        (0.0, "0+000.0"),
        (0.05, None),
    ]


@pytest.mark.parametrize("length", [float("nan"), -1.0])
def test_station_marks_of_an_invalid_length(length: float) -> None:
    assert station_marks(length, 1.0, 0, _ten_cm_per_char, 0.05) == []


def test_section_cover_of_a_pipe_is_measured_at_the_cut(sample_analysis) -> None:
    """Ground on the axis at the section minus the crown where the pipe meets the section."""
    view = build_view(sample_analysis)
    sec = view.section
    u1 = next(p for p in view.pipes if p.id == "U1")
    assert sec.station == pytest.approx(6.0)
    assert sec.cover_of(u1) == pytest.approx(sec.ground_z - (-1.1 + 0.15))


# ---------------------------------------------------------------------------
# Label placement (shared by the PDF and DXF sections)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("seg", "hits"),
    [
        ((-1.0, 0.5, 2.0, 0.5), True),  # straight through
        ((0.2, 0.2, 0.4, 0.4), True),  # inside
        ((-1.0, -1.0, 2.0, 2.0), True),  # diagonal through a corner region
        ((-1.0, 1.5, 2.0, 1.5), False),  # above
        ((1.5, -1.0, 1.5, 2.0), False),  # right of it
        ((-1.0, 0.0, 0.0, 2.5), False),  # left of it, ends level with the top
    ],
)
def test_segment_hits_box(seg: tuple[float, float, float, float], hits: bool) -> None:
    assert segment_hits_box(seg, (0.0, 0.0, 1.0, 1.0)) is hits


def test_inside_convex_and_disc_tests() -> None:
    trench = [(-1.0, 0.0), (-0.8, -1.5), (0.8, -1.5), (1.0, 0.0)]  # counter-clockwise
    assert inside_convex(trench, (-0.5, -1.0, 0.5, -0.5))
    assert not inside_convex(trench, (-0.5, -1.0, 0.5, 0.1))  # above the ground line
    assert not inside_convex(trench, (0.7, -1.4, 0.95, -1.2))  # through the sloped wall
    assert not inside_convex(trench, (-0.5, -1.0, 0.5, -0.5), pad=0.6)
    assert box_hits_disc((0.0, 0.0, 1.0, 1.0), (1.5, 0.5, 0.6))
    assert not box_hits_disc((0.0, 0.0, 1.0, 1.0), (1.5, 1.5, 0.6))  # 0.71 from the corner
    assert segment_hits_disc((0.0, 0.0, 2.0, 0.0), (1.0, 0.4, 0.5))
    assert not segment_hits_disc((0.0, 0.0, 2.0, 0.0), (3.0, 0.0, 0.5))
    assert boxes_overlap((0, 0, 1, 1), (0.5, 0.5, 2, 2))
    assert not boxes_overlap((0, 0, 1, 1), (1, 0, 2, 1))  # touching edges only


def test_place_label_takes_the_nearest_free_spot() -> None:
    clear = Clearance(pad=0.1)
    clear.discs.append((0.0, 0.0, 1.0))
    anywhere = lambda box: True  # noqa: E731
    box, leader = place_label(2.0, 1.0, [(0.0, 0.0, 1.0)], clear, anywhere, unit=1.0)
    assert leader is None
    assert box == pytest.approx((1.3, -0.5, 3.3, 0.5))  # right of the circle, 0.3 away
    # Block the right: the label goes to the upper right, corner on the 45 degree ray.
    clear.boxes.append((1.0, -1.0, 4.0, 0.6))
    box, leader = place_label(2.0, 1.0, [(0.0, 0.0, 1.0)], clear, anywhere, unit=1.0)
    assert leader is None
    assert box[:2] == pytest.approx((1.3 / 2**0.5, 1.3 / 2**0.5))
    # Nothing near is accepted: farther away, tied to the circle by a leader.
    far = lambda box: box[1] > 3.0  # noqa: E731
    box, leader = place_label(2.0, 1.0, [(0.0, 0.0, 1.0)], clear, far, unit=1.0)
    assert box[1] > 3.0
    assert leader is not None
    assert np.hypot(leader[0], leader[1]) == pytest.approx(1.0)  # starts on the circle


def test_place_pipe_label_prefers_the_trench_and_records_the_label() -> None:
    clear = Clearance(pad=0.02)
    trench = [(-1.0, 0.0), (-1.0, -1.0), (1.0, -1.0), (1.0, 0.0)]
    clear.add_polyline(trench)
    # A pipe in the corner: at the nearest distance there is room right of it, beyond the
    # wall, and upper left of it, in the trench. The trench wins.
    clear.discs.append((0.9, -0.9, 0.1))
    box, _ = place_pipe_label(
        0.3,
        0.1,
        [(0.9, -0.9, 0.1)],
        clear,
        unit=0.1,
        in_drawing=lambda b: b[0] >= -2 and b[2] <= 2 and b[1] >= -2 and b[3] <= 1,
        in_trench=lambda b: inside_convex(trench, b, 0.02),
    )
    assert inside_convex(trench, box, 0.02)
    assert box[2] < 0.9  # upper left
    assert clear.boxes[-1] == box  # later labels keep clear of it


def test_cover_value_goes_right_when_the_left_is_taken() -> None:
    clear = Clearance(pad=0.0)
    left = cover_value_box(0.0, -1.0, 0.0, 0.4, 0.1, 0.02, clear)
    assert left == pytest.approx((-0.12, -0.7, -0.02, -0.3))
    clear.segments.append((-0.05, -1.0, -0.05, 0.0))  # a wall just left of the line
    right = cover_value_box(0.0, -1.0, 0.0, 0.4, 0.1, 0.02, clear)
    assert right == pytest.approx((0.02, -0.7, 0.12, -0.3))
    clear.segments.append((0.05, -1.0, 0.05, 0.0))  # and one right of it
    assert cover_value_box(0.0, -1.0, 0.0, 0.4, 0.1, 0.02, clear) is None
