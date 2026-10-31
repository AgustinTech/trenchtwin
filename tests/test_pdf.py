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
from trenchtwin.report._pdf import _W, _plan, _qa_value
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
