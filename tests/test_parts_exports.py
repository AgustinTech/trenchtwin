"""Utility parts in every export: JSON, GeoJSON, DXF, PDF and HTML report."""

from __future__ import annotations

import dataclasses
import io

import ezdxf
import numpy as np
import pytest
from ezdxf.tools.text import plain_text

from test_pdf import STAMP, _pdf_text
from trenchtwin.export import analysis_from_dict, analysis_to_dict, to_dxf, to_geojson
from trenchtwin.model import Analysis, UtilityPart
from trenchtwin.report import render_html, render_pdf

YAW = np.radians(30.0)


@pytest.fixture
def with_part(sample_analysis: Analysis) -> Analysis:
    part = UtilityPart(
        id="P1",
        center=np.array([6.0, 0.3, -1.3]),
        direction=np.array([np.cos(YAW), np.sin(YAW), 0.0]),
        size=np.array([0.4, 0.2, 0.15]),
        cover=1.15,
        station=6.0,
        points=321,
    )
    return dataclasses.replace(sample_analysis, utility_parts=[part])


def test_part_corners_are_its_box() -> None:
    part = UtilityPart("P1", np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 0.0]),
                       np.array([0.4, 0.2, 0.1]), 1.0, 0.0, 10)  # fmt: skip
    c = part.corners - part.center
    # along +y, across (left of it) -x; bottom counter-clockwise from the back left one
    np.testing.assert_allclose(c[:4, :2], [[-0.1, -0.2], [0.1, -0.2], [0.1, 0.2], [-0.1, 0.2]])
    np.testing.assert_allclose(c[:4, 2], -0.05)
    np.testing.assert_allclose(c[4:], c[:4] + np.array([0.0, 0.0, 0.1]))


def test_json_round_trip_keeps_parts_and_writes_world_centres(with_part: Analysis) -> None:
    d = analysis_to_dict(with_part)
    (q,) = d["utility_parts"]
    np.testing.assert_allclose(q["center"], np.array([6.0, 0.3, -1.3]) + with_part.cloud.offset)
    np.testing.assert_allclose(q["center_local"], [6.0, 0.3, -1.3])
    (back,) = analysis_from_dict(d).utility_parts
    (part,) = with_part.utility_parts
    for name in ("center", "direction", "size"):
        np.testing.assert_allclose(getattr(back, name), getattr(part, name))
    assert (back.id, back.cover, back.station, back.points) == ("P1", 1.15, 6.0, 321)
    # an analysis written before parts existed reads with none
    del d["utility_parts"]
    assert analysis_from_dict(d).utility_parts == []


def test_geojson_has_a_footprint_polygon_per_part(with_part: Analysis) -> None:
    gj = to_geojson(with_part)
    assert gj["properties"]["n_utility_parts"] == 1
    (f,) = [f for f in gj["features"] if f["properties"]["type"] == "utility_part"]
    ring = np.array(f["geometry"]["coordinates"][0])
    assert len(ring) == 5
    assert np.allclose(ring[0], ring[-1])
    assert -4.5 < ring[:, 0].mean() < -3.0
    assert 40.0 < ring[:, 1].mean() < 41.0
    p = f["properties"]
    assert (p["id"], p["length_m"], p["width_m"], p["height_m"]) == ("P1", 0.4, 0.2, 0.15)
    assert (p["cover_m"], p["station_m"], p["points"]) == (1.15, 6.0, 321)
    plain = to_geojson(dataclasses.replace(with_part, utility_parts=[]))
    assert plain["properties"]["n_utility_parts"] == 0
    assert all(f["properties"]["type"] != "utility_part" for f in plain["features"])


def test_dxf_draws_the_footprint_in_plan_and_the_box_in_3d(with_part: Analysis) -> None:
    doc = ezdxf.read(io.StringIO(to_dxf(with_part)))
    assert not doc.audit().has_errors
    msp = doc.modelspace()
    corners = with_part.utility_parts[0].corners + with_part.cloud.offset
    (plan,) = msp.query('LWPOLYLINE[layer=="TT_PARTS"]')
    assert plan.closed
    np.testing.assert_allclose([p[:2] for p in plan.get_points("xy")], corners[:4, :2], atol=1e-6)
    rings = msp.query('POLYLINE[layer=="TT_3D_PARTS"]')
    assert len(rings) == 2
    assert all(r.is_closed for r in rings)
    got = np.array([v.dxf.location for r in rings for v in r.vertices])
    np.testing.assert_allclose(got, corners, atol=1e-6)
    edges = msp.query('LINE[layer=="TT_3D_PARTS"]')
    assert len(edges) == 4
    for e, k in zip(edges, range(4), strict=True):
        np.testing.assert_allclose([e.dxf.start, e.dxf.end], corners[[k, k + 4]], atol=1e-6)
    assert not doc.layers.get("TT_3D_PARTS").is_on()
    title = " ".join(plain_text(t.dxf.text) for t in msp.query('TEXT[layer=="TT_TITLE"]'))
    assert "Utility parts: 1 on layer TT_PARTS" in title
    without = ezdxf.read(io.StringIO(to_dxf(dataclasses.replace(with_part, utility_parts=[]))))
    assert not without.modelspace().query('*[layer=="TT_PARTS" | layer=="TT_3D_PARTS"]')


def test_pdf_lists_the_parts(with_part: Analysis) -> None:
    text = _pdf_text(render_pdf(with_part, generated_at=STAMP))
    assert "Utility parts" in text
    for cell in ("P1", "0+006.00", "+0.30", "1.15", "0.40 × 0.20 × 0.15", "321"):
        assert cell in text, cell
    plain = dataclasses.replace(with_part, utility_parts=[])
    assert "Utility parts" not in _pdf_text(render_pdf(plain, generated_at=STAMP))


def test_html_report_lists_the_parts(with_part: Analysis) -> None:
    html = render_html(with_part)
    assert "Utility parts" in html
    assert "<td><strong>P1</strong></td>" in html
    assert "0.40 × 0.20 × 0.15&nbsp;m" in html
    assert "6.00&nbsp;m" in html
    assert "Utility parts" not in render_html(dataclasses.replace(with_part, utility_parts=[]))
