"""Tests for trenchtwin.report: build TwinResult objects by hand and inspect the PDF bytes."""
from __future__ import annotations

import base64
import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from trenchtwin.models import (
    Measurements,
    Pipe,
    PointCloud,
    QAIssue,
    QAReport,
    Trench,
    TwinResult,
)
from trenchtwin.report import _build_geometry, build_pdf

# (offset from centre line, radius, axis height) of the two hand-made pipes
PIPE_SPECS = [(-0.20, 0.055, -1.545), (0.25, 0.080, -1.000)]


def make_result(
    passed: bool = True,
    issues: list[QAIssue] | None = None,
    yaw_deg: float = 30.0,
    with_pipes: bool = True,
    length: float = 12.0,
    width: float = 1.0,
    depth: float = 1.6,
) -> TwinResult:
    """Hand-built TwinResult: a trench of arbitrary yaw with two pipes, no pipeline involved."""
    yaw = np.deg2rad(yaw_deg)
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    origin = np.array([5.0, 7.0, 0.0])

    s = np.linspace(-length / 2, length / 2, 25)
    centre_line = origin + s[:, None] * axis + np.array([0.0, 0.0, -depth])

    pipes: list[Pipe] = []
    if with_pipes:
        for offset, radius, z in PIPE_SPECS:
            ap = origin + offset * lateral + np.array([0.0, 0.0, z])
            pipes.append(
                Pipe(
                    axis_point=ap,
                    direction=axis.copy(),
                    radius=radius,
                    start=ap - axis * (length / 2 - 0.3),
                    end=ap + axis * (length / 2 - 0.3),
                    n_inliers=1800,
                    rms_error=0.0031,
                )
            )

    rng = np.random.default_rng(0)
    cloud = PointCloud(points=rng.normal(size=(500, 3)))
    trench = Trench(
        ground_z=0.0,
        floor_z=-depth,
        width=width,
        length=length,
        centre_line=centre_line,
        mask=np.ones(500, dtype=bool),
        depth=depth,
    )
    meas = Measurements(
        length_m=length,
        mean_width_m=width,
        max_depth_m=depth,
        mean_depth_m=depth - 0.01,
        volume_m3=length * width * depth,
        n_pipes=len(pipes),
        pipe_diameters_mm=[2000.0 * p.radius for p in pipes],
        point_count=180_000,
    )
    qa = QAReport(passed=passed, issues=issues or [])
    return TwinResult(
        cloud=cloud,
        trench=trench,
        pipes=pipes,
        measurements=meas,
        qa=qa,
        meta={"source": "unit-test", "seed": 0, "generated_at": "2026-01-01 00:00 UTC"},
    )


PASSING_ISSUES = [
    QAIssue(code="LOW_DENSITY", severity="warning",
            message="Point density 180 pts/m2 is below the recommended 200 pts/m2",
            value=180.0, limit=200.0),
    QAIssue(code="FLOOR_SLOPE", severity="info", message="Floor slope 0.4 percent", value=0.4,
            limit=2.0),
]
FAILING_ISSUES = [
    QAIssue(code="FLOOR_SLOPE", severity="warning", message="Floor slope too steep",
            value=2.7, limit=2.0),
    QAIssue(code="MIN_COVER", severity="error", message="Pipe P2 has only 0.92 m of cover",
            value=0.45, limit=0.6),
    QAIssue(code="PIPE_SEPARATION", severity="error", message="Pipes are too close together",
            value=0.04, limit=0.1),
]


def pdf_text(data: bytes) -> str:
    """All content-stream text of a reportlab PDF (handles ASCII85+Flate and raw streams)."""
    chunks: list[str] = []
    for m in re.finditer(rb"(?<!end)stream\r?\n(.*?)\r?\n?endstream", data, flags=re.DOTALL):
        raw = m.group(1).strip()
        try:
            if raw.endswith(b"~>"):
                raw = base64.a85decode(raw[:-2])
            raw = zlib.decompress(raw)
        except (ValueError, zlib.error):
            pass
        chunks.append(raw.decode("latin-1", errors="replace"))
    return "\n".join(chunks)


def page_count(data: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page(?![A-Za-z])", data))


def build(tmp_path: Path, result: TwinResult, name: str = "report.pdf") -> bytes:
    out = tmp_path / name
    build_pdf(result, out)
    assert out.exists()
    return out.read_bytes()


def assert_valid_pdf(data: bytes) -> None:
    assert data.startswith(b"%PDF")
    assert b"%%EOF" in data[-64:]
    assert page_count(data) >= 1
    assert len(data) > 5 * 1024


def test_passing_report_is_valid_pdf(tmp_path: Path) -> None:
    data = build(tmp_path, make_result(passed=True, issues=PASSING_ISSUES))
    assert_valid_pdf(data)
    text = pdf_text(data)
    assert "QA PASSED" in text
    assert "QA FAILED" not in text


def test_failing_report_is_valid_pdf(tmp_path: Path) -> None:
    data = build(tmp_path, make_result(passed=False, issues=FAILING_ISSUES))
    assert_valid_pdf(data)
    text = pdf_text(data)
    assert "QA FAILED" in text
    assert "QA PASSED" not in text


def test_issues_are_listed(tmp_path: Path) -> None:
    for passed, issues in ((True, PASSING_ISSUES), (False, FAILING_ISSUES)):
        text = pdf_text(build(tmp_path, make_result(passed, issues), f"r{int(passed)}.pdf"))
        for issue in issues:
            assert issue.code in text
            assert issue.severity.upper() in text
        # numeric value / limit columns
        for issue in issues:
            assert f"{issue.value:g}" in text
            assert f"{issue.limit:g}" in text


def test_measurements_and_titles_present(tmp_path: Path) -> None:
    text = pdf_text(build(tmp_path, make_result(issues=PASSING_ISSUES)))
    for token in ("TrenchTwin As-Built Report", "Measurements", "Quality assurance",
                  "Plan view", "Cross-section", "12.00 m", "19.20", "180,000", "110, 160 mm",
                  "unit-test"):
        assert token in text


def test_pdf_written_to_str_path_and_missing_parent_dir(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "dir" / "twin.pdf"
    build_pdf(make_result(), str(out))
    assert_valid_pdf(out.read_bytes())


def test_no_issues_and_no_pipes(tmp_path: Path) -> None:
    data = build(tmp_path, make_result(passed=True, issues=[], with_pipes=False))
    assert_valid_pdf(data)
    text = pdf_text(data)
    assert "No QA issues" in text
    assert "No pipes" in text


def test_many_issues_flow_over_pages(tmp_path: Path) -> None:
    issues = [
        QAIssue(code=f"CODE_{i:02d}", severity=("error", "warning", "info")[i % 3],
                message="A fairly long explanatory message that has to wrap over several lines "
                        "in the message column of the QA table. " * 2,
                value=float(i), limit=float(i + 1))
        for i in range(60)
    ]
    data = build(tmp_path, make_result(passed=False, issues=issues))
    assert_valid_pdf(data)
    assert page_count(data) >= 2
    text = pdf_text(data)
    assert "CODE_00" in text and "CODE_59" in text


def test_hostile_text_does_not_break_the_report(tmp_path: Path) -> None:
    issues = [
        QAIssue(code="MIN_COVER", severity="error",
                message=("cover <b>0.4</b> & more \u2265 0.6 \u2192 fail \u2212 "
                         "(\u4e2d\u6587) <unclosed"),
                value=float("nan"), limit=None),
        QAIssue(code="ODD", severity="critical", message="unknown severity string", value=1e9),
    ]
    result = make_result(passed=False, issues=issues)
    result.meta["note"] = "caf\u00e9 <tag> & \u2603"
    data = build(tmp_path, result)
    assert_valid_pdf(data)
    text = pdf_text(data)
    assert "MIN_COVER" in text and "ODD" in text


@pytest.mark.parametrize("yaw_deg", [0.0, 30.0, 90.0, 137.0, -45.0, 200.0])
def test_geometry_is_independent_of_trench_yaw(yaw_deg: float) -> None:
    g = _build_geometry(make_result(yaw_deg=yaw_deg))
    assert [p.index for p in g.pipes] == [1, 2]
    # sorted by lateral offset; offsets/covers recovered regardless of the axis orientation
    offsets = [p.offset for p in g.pipes]
    sign = 1.0 if abs(offsets[0] - PIPE_SPECS[0][0]) < 1e-6 else -1.0  # axis sign is canonical
    expected = sorted(sign * spec[0] for spec in PIPE_SPECS)
    assert offsets == pytest.approx(expected, abs=1e-6)
    by_radius = {round(p.radius, 3): p for p in g.pipes}
    assert by_radius[0.055].cover == pytest.approx(1.545 - 0.055, abs=1e-6)
    assert by_radius[0.080].cover == pytest.approx(1.000 - 0.080, abs=1e-6)
    assert g.length == pytest.approx(12.0)
    assert g.s_hi - g.s_lo == pytest.approx(12.0)
    assert -90.0 < g.yaw_deg <= 90.0
    for p in g.pipes:
        assert p.s1 - p.s0 == pytest.approx(11.4, abs=1e-6)


def test_report_for_any_yaw_is_valid(tmp_path: Path) -> None:
    for yaw in (0.0, 113.0, 271.0):
        data = build(tmp_path, make_result(yaw_deg=yaw), f"yaw{int(yaw)}.pdf")
        assert_valid_pdf(data)


@pytest.mark.parametrize(
    "length,width,depth",
    [(12.0, 1.0, 1.6), (2.0, 3.0, 0.5), (60.0, 0.4, 3.0), (0.5, 0.5, 0.2)],
)
def test_extreme_trench_proportions(tmp_path: Path, length: float, width: float,
                                    depth: float) -> None:
    data = build(tmp_path, make_result(length=length, width=width, depth=depth, issues=[]))
    assert_valid_pdf(data)


def test_degenerate_inputs_do_not_crash(tmp_path: Path) -> None:
    result = make_result(with_pipes=False)
    result.trench.centre_line = np.zeros((0, 3))
    result.trench.width = 0.0
    result.trench.length = 0.0
    result.trench.depth = 0.0
    result.trench.floor_z = 0.0
    result.trench.ground_z = float("nan")
    result.measurements.volume_m3 = float("nan")
    data = build(tmp_path, result)
    assert_valid_pdf(data)
    assert "n/a" in pdf_text(data)


def test_pipes_without_centre_line_still_get_a_frame(tmp_path: Path) -> None:
    result = make_result(yaw_deg=60.0)
    result.trench.centre_line = np.zeros((1, 3))
    g = _build_geometry(result)
    assert len(g.pipes) == 2
    assert g.yaw_deg == pytest.approx(60.0, abs=1e-6)
    assert_valid_pdf(build(tmp_path, result))
