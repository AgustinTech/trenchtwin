"""Tests for the print-grade PDF as-built report (reportlab)."""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import re
import zlib

import numpy as np
import pytest
from reportlab.graphics.shapes import Group, Line, String

from trenchtwin.asbuilt import build_view
from trenchtwin.core import analyze
from trenchtwin.georef import Georeference
from trenchtwin.model import Analysis
from trenchtwin.report import render_pdf
from trenchtwin.report._pdf import (
    _MB,
    _MT,
    _PAGE_H,
    _PLAN_MAX_EXAGGERATION,
    _W,
    _num,
    _plan,
    _plan_exaggeration,
    _qa_limit,
    _qa_value,
    _section,
)
from trenchtwin.synthetic import default_scene

STAMP = dt.datetime(2026, 10, 1, 12, 0, tzinfo=dt.UTC)


def _unescape(raw: bytes) -> str:
    """A PDF literal string (WinAnsi) as text: ``\\(``, ``\\)``, ``\\\\`` and octal escapes."""

    def repl(m: re.Match[bytes]) -> bytes:
        esc = m.group(1)
        if esc[:1].isdigit():
            return bytes([int(esc, 8)])
        return {b"n": b"\n", b"r": b"\r", b"t": b"\t"}.get(esc, esc)

    return re.sub(rb"\\([0-7]{1,3}|.)", repl, raw).decode("cp1252")


def _pdf_text(pdf: bytes) -> str:
    """All text shown on the pages, one chunk per text line, joined by spaces.

    reportlab streams are ASCII85 + Flate encoded; a line may be written as several ``Tj``
    runs (``T*`` starts the next line of a paragraph).
    """
    lines: list[str] = []
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", pdf, re.S):
        try:
            content = zlib.decompress(base64.a85decode(m.group(1).strip(), adobe=True))
        except ValueError:
            continue
        for block in re.findall(rb"BT(.*?)ET", content, re.S):
            for line in block.split(b"T*"):
                runs = re.findall(rb"\(((?:\\.|[^\\)])*)\)\s*Tj", line)
                if runs:
                    lines.append("".join(_unescape(r) for r in runs))
    return " ".join(lines)


@pytest.fixture(scope="module")
def demo() -> Analysis:
    cloud, _ = default_scene()
    return analyze(cloud)


@pytest.fixture(scope="module")
def demo_pdf(demo: Analysis) -> bytes:
    return render_pdf(demo, title="Demo trench", generated_at=STAMP)


def test_is_an_a4_pdf_with_several_pages(demo_pdf: bytes) -> None:
    assert demo_pdf.startswith(b"%PDF-")
    assert demo_pdf.rstrip().endswith(b"%%EOF")
    pages = re.findall(rb"/Type /Page\b(?!s)", demo_pdf)
    assert len(pages) >= 2
    boxes = {
        tuple(round(float(v)) for v in b.split())
        for b in re.findall(rb"/MediaBox \[ ([^\]]+) \]", demo_pdf)
    }
    assert boxes == {(0, 0, 595, 842)}  # A4 portrait in points


def test_fixed_timestamp_makes_it_reproducible(demo: Analysis, demo_pdf: bytes) -> None:
    assert render_pdf(demo, title="Demo trench", generated_at=STAMP) == demo_pdf


def test_states_the_measurements_verdict_and_limits(demo: Analysis, demo_pdf: bytes) -> None:
    text = _pdf_text(demo_pdf)
    g = demo.geometry
    assert "Demo trench" in text
    assert f"{g.length:.2f} m" in text
    assert f"{g.volume:.2f} m³" in text
    assert demo.status.value.upper() in text
    for u in demo.utilities:
        assert u.id in text
        assert f"Ø{u.diameter_mm:.0f} mm" in text
    for q in demo.qa:
        assert q.title in text
    assert "Cross-section A–A" in text
    assert "Local scan coordinates (not georeferenced)" in text
    assert "accuracy validated on synthetic scenes only" in text
    assert "Generated 2026-10-01 12:00 UTC" in text
    # Unit-aware QA values: no exponent notation, no rounded-away roughness.
    assert "e+0" not in text
    assert not re.search(r"(?<![\d.])0\.000 m", text)


def test_georeference_is_reported_with_its_rmse(sample_analysis: Analysis) -> None:
    georef = Georeference(
        rotation_deg=12.5,
        translation=(500000.0, 5600000.0, 100.0),
        crs="EPSG:25832",
        rmse_m=0.012,
    )
    text = _pdf_text(render_pdf(sample_analysis, georef=georef, generated_at=STAMP))
    assert "Control-point RMSE" in text
    assert "12.0 mm" in text
    assert "12.5000°" in text
    assert "EPSG:25832" in text
    assert "similarity transform from control points" in text


def test_degenerate_analysis_still_renders(sample_analysis: Analysis) -> None:
    geometry = dataclasses.replace(
        sample_analysis.geometry,
        depth_mean=0.0,
        depth_min=0.0,
        depth_max=0.0,
        volume=0.0,
        sections=[],
        profile=dataclasses.replace(
            sample_analysis.geometry.profile,
            floor_z=np.full_like(sample_analysis.geometry.profile.floor_z, np.nan),
        ),
    )
    analysis = dataclasses.replace(
        sample_analysis, geometry=geometry, utilities=[], qa=[], warnings=[]
    )
    pdf = render_pdf(analysis, title="bad\x00\nname <b>", generated_at=STAMP)
    text = _pdf_text(pdf)
    assert pdf.startswith(b"%PDF-")
    assert "bad name <b>" in text  # control characters dropped, markup shown literally


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (0.0004, "m", "0.4 mm"),
        (-0.004, "m", "-4.0 mm"),
        (0.0, "m", "0.000 m"),
        (0.05, "m", "0.050 m"),
        (1.643, "m", "1.64 m"),
        (225994.0, "pts", "225,994 pts"),
        (0.9, "fraction", "90 %"),
        (None, "m", "–"),
        (float("nan"), "m", "–"),
    ],
)
def test_qa_value_precision(value: float | None, unit: str, text: str) -> None:
    assert _qa_value(value, unit).replace(" ", " ") == text


def _flatten(node: object) -> list[object]:
    out: list[object] = []
    for item in getattr(node, "contents", []):
        out += [item, *_flatten(item)] if isinstance(item, Group) else [item]
    return out


def test_plan_extension_lines_break_around_station_labels(sample_analysis: Analysis) -> None:
    """The length dimension's extension lines at 0+000 and 0+020 must not strike the labels."""
    drawing, _ = _plan(build_view(sample_analysis), _W)
    items = _flatten(drawing)
    labels = [s for s in items if isinstance(s, String) and re.fullmatch(r"0\+0\d\d", s.text)]
    assert {s.text for s in labels} >= {"0+000", "0+020"}
    verticals = [
        ln for ln in items if isinstance(ln, Line) and abs(ln.x1 - ln.x2) < 1e-6 and ln.y1 != ln.y2
    ]
    for s in labels:
        half = 0.5 * s.fontSize * 0.56 * len(s.text)
        box_x = (s.x - half, s.x + half)
        box_y = (s.y - 0.25 * s.fontSize, s.y + 0.75 * s.fontSize)
        for ln in verticals:
            lo, hi = sorted((ln.y1, ln.y2))
            crosses = box_x[0] < ln.x1 < box_x[1] and lo < box_y[1] and hi > box_y[0]
            assert not crosses, (s.text, ln.x1, lo, hi)


# ---------------------------------------------------------------------------
# Narrow or degenerate measured widths: the plan must always fit on a page
# ---------------------------------------------------------------------------

_FRAME_H = _PAGE_H - _MT - _MB


def _with_width(analysis: Analysis, width: float, crossing_pipe: bool) -> Analysis:
    geometry = dataclasses.replace(
        analysis.geometry, width_top=width, width_bottom=min(width, 0.02)
    )
    utilities = list(analysis.utilities)
    if crossing_pipe:  # a pipe across the trench, visible over 2 m: widens the plan
        utilities.append(
            dataclasses.replace(
                utilities[0],
                id="U9",
                direction=np.asarray(analysis.frame.v, dtype=float),
                crossing_angle_deg=90.0,
                visible_length=2.0,
            )
        )
    return dataclasses.replace(analysis, geometry=geometry, utilities=utilities)


@pytest.mark.parametrize("crossing_pipe", [False, True])
@pytest.mark.parametrize("width", [1e-4, 4e-4, 0.01, 0.03, 0.05, 0.11])
def test_narrow_measured_width_still_renders(
    demo: Analysis, width: float, crossing_pipe: bool
) -> None:
    """Regression: a tiny measured top width blew the plan up to ~52,000 pt (LayoutError)."""
    analysis = _with_width(demo, width, crossing_pipe)
    drawing, caption = _plan(build_view(analysis), _W)
    assert drawing.height < 0.75 * _FRAME_H
    m = re.search(r"exaggerated x([\d.]+)", caption)
    assert m is None or 1.0 < float(m.group(1)) <= _PLAN_MAX_EXAGGERATION
    pdf = render_pdf(analysis, generated_at=STAMP)
    assert pdf.startswith(b"%PDF-")


def test_many_longitudinal_pipes_still_fit_the_page(demo: Analysis) -> None:
    """Their stacked labels set a minimum plan height; it is bounded too."""
    u = demo.utilities[0]
    pipes = [
        dataclasses.replace(
            u,
            id=f"U{i}",
            axis_point=np.asarray(u.axis_point) + 0.004 * i * np.asarray(demo.frame.v),
        )
        for i in range(60)
    ]
    analysis = dataclasses.replace(demo, utilities=pipes)
    drawing, _ = _plan(build_view(analysis), _W)
    assert drawing.height < 0.9 * _FRAME_H
    assert render_pdf(analysis, generated_at=STAMP).startswith(b"%PDF-")


def test_plan_exaggeration_is_bounded() -> None:
    ppm = 1000.0 / 50 * 72.0 / 25.4  # 1:50 on paper
    assert _plan_exaggeration(1.2, 0.95, ppm) == 1.0  # wide enough: true scale
    assert _plan_exaggeration(0.0, 0.4, ppm) == 1.0  # nothing measured: nothing to exaggerate
    assert _plan_exaggeration(float("nan"), 0.4, ppm) == 1.0
    assert _plan_exaggeration(0.4, 0.55, ppm) == 1.5  # just enough to read: 26 pt
    # Narrow widths: limited by the lateral budget (250 pt) and by the hard cap.
    assert _plan_exaggeration(0.05, 0.95, ppm) == 2.0  # 2 * 0.95 m * 56.7 pt/m * 2 <= 250 pt
    assert _plan_exaggeration(0.02, 0.05, ppm) == _PLAN_MAX_EXAGGERATION  # wants x23
    # Degenerate: even x5.5 (the budget) would draw 0.1 mm as 0.03 pt. Not exaggerated.
    assert _plan_exaggeration(1e-4, 0.4, ppm) == 1.0


def test_scan_read_in_the_wrong_units_still_renders(sample_analysis: Analysis) -> None:
    """A millimetre scan read as metres: a 20 km 'trench' beyond the standard scales."""
    k = 1000.0
    g = sample_analysis.geometry
    geometry = dataclasses.replace(
        g,
        length=g.length * k,
        width_top=g.width_top * k,
        width_bottom=g.width_bottom * k,
        centerline=np.asarray(g.centerline) * k,
        outline=np.asarray(g.outline) * k,
        profile=dataclasses.replace(g.profile, stations=np.asarray(g.profile.stations) * k),
        sections=[dataclasses.replace(sec, station=sec.station * k) for sec in g.sections],
    )
    analysis = dataclasses.replace(sample_analysis, geometry=geometry, utilities=[])
    drawing, _ = _plan(build_view(analysis), _W)
    assert drawing.height < 0.75 * _FRAME_H
    (note,) = [t for t in _strings(drawing) if t.startswith("Scale 1:")]
    # Beyond the standard scales: the smallest 1/2/5 scale at which 20 km fit the 359 pt
    # plot (1:100000 would need 567 pt).
    assert note.startswith("Scale 1:200000 ")
    assert render_pdf(analysis, generated_at=STAMP).startswith(b"%PDF-")


# ---------------------------------------------------------------------------
# Cover: the section dimension is the length it spans; the notes define both covers
# ---------------------------------------------------------------------------


def _strings(drawing: object) -> list[str]:
    return [s.text for s in _flatten(drawing) if isinstance(s, String)]


def test_section_cover_dimension_is_measured_at_the_cut(sample_analysis: Analysis) -> None:
    """The analysis cover (ground at the trench centre) may differ from the drawn one."""
    u1 = dataclasses.replace(sample_analysis.utilities[0], cover=1.10)  # another datum
    analysis = dataclasses.replace(sample_analysis, utilities=[u1, *sample_analysis.utilities[1:]])
    view = build_view(analysis)
    (pipe,) = [p for p in view.pipes if p.spans_station(view.section.station)]
    assert pipe.id == "U1"
    assert view.section.cover_of(pipe) == pytest.approx(0.95)  # ground 0, crown -0.95
    texts = [t.replace("\u00a0", " ") for t in _strings(_section(view, _W)[0])]
    assert "0.95 m" in texts  # the dimension
    assert "1.10 m" not in texts
    assert any(t.startswith("cover 0.95 m") for t in texts)  # the legend


def test_cover_definitions_match_the_code(demo_pdf: bytes) -> None:
    text = _pdf_text(demo_pdf).replace("\u00a0", " ")
    assert "ground level at the trench centre minus the crown" in text
    assert "Cover is dimensioned at the cut" in text
    assert "ground surface above a utility" not in text  # the old, wrong definition


# ---------------------------------------------------------------------------
# Small formatting rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "signed", "text"),
    [
        (-0.004, False, "0.00"),  # never "-0.00"
        (-0.004, True, "0.00"),
        (0.004, True, "0.00"),  # never "+0.00"
        (-0.006, False, "-0.01"),
        (0.25, True, "+0.25"),
        (-1234.5, False, "-1,234.50"),
    ],
)
def test_num_has_no_signed_zero(value: float, signed: bool, text: str) -> None:
    assert _num(value, 2, signed=signed) == text


@pytest.mark.parametrize(
    ("limit", "value", "unit", "text"),
    [
        ("≤ 0.050 m", 0.0005, "m", "≤ 50 mm"),  # value shown as "0.5 mm"
        ("≥ 0.30 m", 0.004, "m", "≥ 300 mm"),
        ("0.50–6.00 m", 0.003, "m", "500–6000 mm"),  # a range: both ends converted
        ("≤ 1.30 m with vertical walls", 0.005, "m", "≤ 1300 mm with vertical walls"),
        ("≤ 0.050 m", 0.02, "m", "≤ 0.050 m"),  # value shown in metres: limit unchanged
        ("≥ 0.60 m", 0.0, "m", "≥ 0.60 m"),
        ("≥ 400 pts/m²", 0.001, "pts/m²", "≥ 400 pts/m²"),
    ],
)
def test_qa_limit_is_in_the_unit_of_its_value(
    limit: str, value: float, unit: str, text: str
) -> None:
    assert _qa_limit(limit, value, unit).replace("\u00a0", " ") == text
    # The limit is in millimetres exactly when the value is.
    assert _qa_value(value, unit).endswith("\u00a0mm") == (" mm" in text)


def test_plan_labels_the_end_station_exactly(sample_analysis: Analysis) -> None:
    geometry = dataclasses.replace(sample_analysis.geometry, length=19.37)
    drawing, _ = _plan(build_view(dataclasses.replace(sample_analysis, geometry=geometry)), _W)
    assert "0+019.37" in _strings(drawing)
