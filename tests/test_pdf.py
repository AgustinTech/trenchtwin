"""Tests for the print-grade PDF as-built report (reportlab)."""

from __future__ import annotations

import base64
import dataclasses
import datetime as dt
import re
import zlib

import numpy as np
import pytest
from reportlab.graphics.shapes import Circle, Group, Line, PolyLine, String
from reportlab.pdfbase.pdfmetrics import getAscentDescent, stringWidth

from crowded import CROWDED, with_pipes
from trenchtwin.asbuilt import build_view
from trenchtwin.core import analyze
from trenchtwin.georef import ControlPoints, Georeference, attach_georef, fit_control_points
from trenchtwin.model import Analysis
from trenchtwin.report import render_pdf
from trenchtwin.report._pdf import (
    _MB,
    _MT,
    _PAGE_H,
    _PIPE_EDGE,
    _PIPE_FILL,
    _PLAN_MAX_EXAGGERATION,
    _SOIL_EDGE,
    _W,
    _num,
    _plan,
    _plan_exaggeration,
    _qa_limit,
    _qa_value,
    _safe,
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


def _fit(blunder_m: float = 0.0):
    """A control-point fit of five marks with 3 mm noise (one moved by ``blunder_m``)."""
    site = Georeference(rotation_deg=128.3, translation=(456_912.4, 5_428_377.85, 114.6))
    local = np.array(
        [
            [2.0, -1.0, -0.2],
            [18.0, -1.5, 0.1],
            [18.5, 1.6, -0.1],
            [1.5, 1.2, 0.0],
            [10.0, 2.0, 0.05],
        ]
    )
    world = site.apply(local) + np.random.default_rng(0).normal(0.0, 0.003, (5, 3))
    world[2, 0] += blunder_m
    marks = ControlPoints.from_arrays(local, world, ["CP1", "CP2", "CP3", "CP4", "CP5"])
    return fit_control_points(marks, crs="EPSG:25832")


def test_control_point_fit_is_reported_in_full(sample_analysis: Analysis) -> None:
    """The fit the analysis carries: transform, every control point with its residuals and
    leave-one-out check, as in the HTML report and the CLI."""
    fit = _fit()
    text = _pdf_text(render_pdf(attach_georef(sample_analysis, fit), generated_at=STAMP))
    assert "Georeferencing" in text
    for label, value in fit.summary_rows():
        assert _safe(label) in text
        assert _safe(value) in text, (label, value)
    for col in fit.RESIDUAL_COLUMNS:
        assert col in text
    for row in fit.residual_rows():
        line = re.search(rf"{row[0]} (.*?) (ok|outlier|over tolerance)", text)
        assert line is not None, row[0]
        assert line.group(1).split() == list(row[1:-1]), row
    assert "leave-one-out" in text
    # The QA row of the fit gives value and limit in one unit (the limit had no unit).
    assert re.search(r"georef\.residual_vertical \d+\.\d mm <= 100 mm ", text)
    # Without a fit there is no such section.
    assert "Georeferencing" not in _pdf_text(render_pdf(sample_analysis, generated_at=STAMP))


def test_control_point_outlier_is_flagged(sample_analysis: Analysis) -> None:
    fit = _fit(blunder_m=0.4)
    assert fit.outliers
    text = _pdf_text(render_pdf(attach_georef(sample_analysis, fit), generated_at=STAMP))
    flagged = [row for row in fit.residual_rows() if row[0] in fit.outliers]
    assert flagged
    for row in flagged:  # the point's own row: its residuals, then its status
        assert row[-1].startswith("outlier")
        assert " ".join(row) in text, row
    for warning in fit.warnings:
        assert _safe(warning)[:40] in text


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
    """The analysis cover (ground above the pipe axis point) may differ from the drawn one."""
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
    assert "directly above the utility's fitted axis point minus the crown" in text
    assert "Cover is dimensioned at the cut" in text
    assert "ground level at the trench centre" not in text  # the definition before 9a50cab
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


# ---------------------------------------------------------------------------
# Cross-section with many pipes: labels clear of each other, of pipes, walls and text
# ---------------------------------------------------------------------------

_Box = tuple[float, float, float, float]
_Affine = tuple[float, float, float, float, float, float]


def _placed(
    node: object, m: _Affine = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
) -> list[tuple[object, _Affine]]:
    """Every shape of a drawing with the transform that places it on the page."""
    out: list[tuple[object, _Affine]] = []
    for item in getattr(node, "contents", []):
        if isinstance(item, Group):
            a, b, c, d, e, f = item.transform
            ma, mb, mc, md, me, mf = m
            inner = (
                ma * a + mc * b,
                mb * a + md * b,
                ma * c + mc * d,
                mb * c + md * d,
                ma * e + mc * f + me,
                mb * e + md * f + mf,
            )
            out += _placed(item, inner)
        else:
            out.append((item, m))
    return out


def _string_box(s: String, m: _Affine) -> _Box:
    """Page box of a String from the font's own metrics (not the layout code's)."""
    w = stringWidth(s.text, s.fontName, s.fontSize)
    ascent, descent = getAscentDescent(s.fontName, s.fontSize)
    u0 = {"start": 0.0, "middle": -0.5 * w, "end": -w}[s.textAnchor]
    corners = [(s.x + u, s.y + v) for u in (u0, u0 + w) for v in (descent, ascent)]
    a, b, c, d, e, f = m
    xs = [a * x + c * y + e for x, y in corners]
    ys = [b * x + d * y + f for x, y in corners]
    return min(xs), min(ys), max(xs), max(ys)


def _overlap(p: _Box, q: _Box) -> bool:
    return p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]


def _segment_meets_box(seg: tuple[float, float, float, float], box: _Box) -> bool:
    """Sampled test: good to 1/400 of the segment, plenty for lines a few hundred pt long."""
    x0, y0, x1, y1 = seg
    t = np.linspace(0.0, 1.0, 401)
    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    return bool(np.any((x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])))


@pytest.mark.parametrize("case", sorted(CROWDED))
def test_section_labels_stay_clear_with_many_pipes(sample_analysis: Analysis, case: str) -> None:
    width, pipes = CROWDED[case]
    analysis = with_pipes(sample_analysis, width, pipes)
    view = build_view(analysis)
    assert all(p.spans_station(view.section.station) for p in view.pipes)
    drawing, _ = _section(view, _W)
    items = _placed(drawing)
    legend_x = drawing.width - 150.0  # the legend column
    ids = {p.id for p in view.pipes}

    labels = [
        (s, _string_box(s, m))
        for s, m in items
        if isinstance(s, String) and s.text in ids and s.fillColor == _PIPE_EDGE
    ]
    assert sorted(s.text for s, _ in labels) == sorted(ids)  # one label per cut pipe
    circles = [
        c
        for c, _ in items
        if isinstance(c, Circle) and c.fillColor == _PIPE_FILL and c.cx < legend_x
    ]
    assert len(circles) == len(pipes)
    (profile,) = [p for p, _ in items if isinstance(p, PolyLine) and p.strokeColor == _SOIL_EDGE]
    xy = list(profile.points)
    segments = [tuple(xy[i : i + 4]) for i in range(0, len(xy) - 3, 2)]
    wall_l, wall_r, ground_y, floor_y = xy[2], xy[8], xy[3], xy[5]
    others = [
        _string_box(s, m)
        for s, m in items
        if isinstance(s, String) and s.text not in ids and _string_box(s, m)[0] < legend_x
    ]
    lines = [(ln.x1, ln.y1, ln.x2, ln.y2) for ln, _ in items if isinstance(ln, Line)]

    for i, (s, box) in enumerate(labels):
        where = f"{case}: label {s.text} at {tuple(round(v, 1) for v in box)}"
        # Inside the trench: between the walls, below the ground line, above the floor.
        assert wall_l <= box[0], where
        assert box[2] <= wall_r, where
        assert floor_y <= box[1], where
        assert box[3] <= ground_y, where
        assert not any(_segment_meets_box(seg, box) for seg in segments), where  # walls, floor
        for _, other in labels[i + 1 :]:
            assert not _overlap(box, other), where
        for c in circles:
            nx, ny = min(max(c.cx, box[0]), box[2]), min(max(c.cy, box[1]), box[3])
            assert np.hypot(nx - c.cx, ny - c.cy) >= c.r, where
        for other in others:  # cover values, dimensions, elevation marks
            assert not _overlap(box, other), where
        # Lines (cover dimensions, leaders of other labels) do not run through the label;
        # its own leader ends on its edge.
        for seg in lines:
            touches = any(
                box[0] - 0.5 <= x <= box[2] + 0.5 and box[1] - 0.5 <= y <= box[3] + 0.5
                for x, y in (seg[:2], seg[2:])
            )
            assert touches or not _segment_meets_box(seg, box), where
    texts = [t.replace("\u00a0", " ") for t in _strings(drawing)]
    assert _legend_count(texts) == len(pipes)


def _legend_count(texts: list[str]) -> int:
    shown = sum(bool(re.fullmatch(r"U\d+  Ø\d+ mm", t)) for t in texts)
    more = [int(m.group(1)) for t in texts if (m := re.fullmatch(r"\+ (\d+) more: .*", t))]
    return shown + sum(more)


@pytest.mark.parametrize("n", [1, 6, 12, 25])
def test_section_legend_lists_every_pipe_or_says_how_many_more(
    sample_analysis: Analysis, n: int
) -> None:
    pipes = [(-0.55 + 1.1 * i / max(n - 1, 1), 110, 0.05 * (i % 4)) for i in range(n)]
    drawing, _ = _section(build_view(with_pipes(sample_analysis, 1.2, pipes)), _W)
    texts = [t.replace(" ", " ") for t in _strings(drawing)]
    assert _legend_count(texts) == n
    assert drawing.height <= 480.0  # the figure keeps to its share of a page
    if n <= 12:
        assert not any(" more: " in t for t in texts)  # these fit: all listed


# ---------------------------------------------------------------------------
# Text outside the built-in fonts' character set
# ---------------------------------------------------------------------------


def _metadata_title(pdf: bytes) -> str:
    m = re.search(rb"/Title \(((?:\\.|[^\\)])*)\)", pdf)
    assert m is not None
    raw = re.sub(
        rb"\\([0-7]{1,3}|.)",
        lambda e: bytes([int(e.group(1), 8)]) if e.group(1)[:1].isdigit() else e.group(1),
        m.group(1),
    )
    return raw[2:].decode("utf-16-be") if raw.startswith(b"\xfe\xff") else raw.decode("cp1252")


def test_letters_outside_winansi_print_as_their_base_letters(sample_analysis: Analysis) -> None:
    """Regression: 'Łódź' printed as '?ód?' (Helvetica is WinAnsi only)."""
    title = "Graben Łódź, ul. Świętokrzyska"
    pdf = render_pdf(sample_analysis, title=title, generated_at=STAMP)
    text = _pdf_text(pdf)
    assert "Graben Lódz, ul. Swietokrzyska" in text
    assert "?" not in text.split("Graben", 1)[1][:30]
    assert "cannot show" not in text  # every letter has a stand-in: no note
    assert _metadata_title(pdf) == title  # the document properties keep it as written


def test_unprintable_title_is_noted_and_kept_in_the_properties(sample_analysis: Analysis) -> None:
    title = "Leitungsgraben 中文 Nord"
    pdf = render_pdf(sample_analysis, title=title, generated_at=STAMP)
    text = _pdf_text(pdf).replace(" ", " ")
    assert "Leitungsgraben ?? Nord" in text
    assert "cannot show; they are printed as '?'" in text
    assert _metadata_title(pdf) == title


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("Musterstraße 12 – Ø 160", "Musterstraße 12 – Ø 160"),
        ("ﬁt Ħ ı", "fit H i"),
        ("≥ ⌀", ">= Ø"),
    ],
)
def test_safe_keeps_winansi_and_folds_the_rest(raw: str, shown: str) -> None:
    assert _safe(raw) == shown


def _pages(pdf: bytes) -> int:
    return len(re.findall(rb"/Type /Page\b(?!s)", pdf))


@pytest.mark.parametrize("words", [60, 1])
def test_a_long_title_is_shortened_not_wrapped_over_the_page(
    sample_analysis: Analysis, words: int
) -> None:
    """A 300-character title took ten lines of 21 pt and pushed the report to one page more;
    it is now cut at a word (or inside one huge word) with an ellipsis and a note, and the
    document properties keep it whole."""
    title = " ".join(["Leitungsgraben"] * 20) if words > 1 else "X" * 300
    short = render_pdf(sample_analysis, title="Musterstraße 12", generated_at=STAMP)
    pdf = render_pdf(sample_analysis, title=title, generated_at=STAMP)
    assert _pages(pdf) == _pages(short)
    text = _pdf_text(pdf)
    assert "…" in text.split("AS-BUILT REPORT", 1)[1][:400]
    assert "The title is shortened" in text
    assert _metadata_title(pdf) == title
    assert "The title is shortened" not in _pdf_text(short)


def test_title_size_steps_down_before_shortening() -> None:
    from trenchtwin.report._pdf import _TITLE_WIDTH, _fit_title

    assert _fit_title("Musterstraße 12", _TITLE_WIDTH) == ("Musterstraße 12", 21.0, False)
    medium = "Hausanschluss Musterstraße 12, Leitungsgraben Nord, Abschnitt 3 bis 7"
    shown, size, cut = _fit_title(medium, _TITLE_WIDTH)
    assert (shown, cut) == (medium, False)
    assert size < 21.0


def test_values_that_are_not_finite_print_as_a_dash(sample_analysis: Analysis) -> None:
    nan = float("nan")
    geometry = dataclasses.replace(
        sample_analysis.geometry, width_top=nan, width_bottom=nan, depth_mean=nan, volume=nan
    )
    pdf = render_pdf(dataclasses.replace(sample_analysis, geometry=geometry), generated_at=STAMP)
    text = _pdf_text(pdf)
    assert not re.search(r"\bnan\b|\binf\b", text, re.IGNORECASE)
    assert "– / – m" in text.replace(" ", " ")
