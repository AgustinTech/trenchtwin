"""End-to-end tests of the rendered HTML report."""

from __future__ import annotations

import copy
import re
import time
from collections import Counter
from html.parser import HTMLParser

import pytest

from trenchtwin.model import LABEL_COLORS, Analysis, QACheck, Status
from trenchtwin.report import render_html

VOID_ELEMENTS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}
)
EDGE_CASES = [
    "sample_analysis",
    "gaps_fail_analysis",
    "long_analysis",
    "single_section_analysis",
    "degenerate_analysis",
    "hostile_analysis",
]


class Document(HTMLParser):
    """Parses a document, checking that every element is closed in order."""

    def __init__(self, markup: str) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.tags: Counter[str] = Counter()
        self.elements: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1
        self.elements.append((tag, dict(attrs)))
        if tag not in VOID_ELEMENTS:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags[tag] += 1
        self.elements.append((tag, dict(attrs)))

    def handle_endtag(self, tag: str) -> None:
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}>, open: {self.stack[-3:]}")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        self.text.append(data)

    def with_attr(self, name: str) -> list[tuple[str, dict[str, str | None]]]:
        return [(tag, attrs) for tag, attrs in self.elements if name in attrs]


def _render(analysis: Analysis, **kwargs: str) -> tuple[str, Document]:
    markup = render_html(analysis, **kwargs)
    return markup, Document(markup)


def _body(markup: str) -> str:
    return markup.split("</style>", 1)[1]


@pytest.mark.parametrize("case", EDGE_CASES)
def test_every_case_renders_well_formed_html(case: str, request: pytest.FixtureRequest) -> None:
    analysis = request.getfixturevalue(case)
    markup, document = _render(analysis, project="Project")
    assert markup.startswith("<!DOCTYPE html>")
    assert not document.errors
    assert not document.stack
    assert document.tags["html"] == document.tags["head"] == document.tags["body"] == 1
    assert document.tags["main"] == 1
    assert document.tags["footer"] == 1
    ids = [attrs["id"] for _, attrs in document.with_attr("id")]
    assert len(ids) == len(set(ids)), "element ids must be unique"


@pytest.mark.parametrize("case", EDGE_CASES)
def test_missing_values_never_print_as_nan(case: str, request: pytest.FixtureRequest) -> None:
    markup = _body(render_html(request.getfixturevalue(case)))
    assert not re.search(r"\b(nan|inf)\b", markup, flags=re.IGNORECASE)


def test_sections_appear_in_reading_order(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis)
    anchors = [
        'class="masthead"',
        'id="figures"',
        'id="plan"',
        'id="profile"',
        'id="sections"',
        'id="qa"',
        'id="utilities"',
        'class="colophon"',
    ]
    positions = [markup.index(anchor) for anchor in anchors]
    assert positions == sorted(positions)
    for heading in (
        "Key figures",
        "Plan view",
        "Longitudinal profile",
        "Cross-sections",
        "Quality checks",
        "Utilities",
        "Scan metadata",
    ):
        assert f">{heading}</h2>" in markup


def test_head_and_landmarks(sample_analysis: Analysis) -> None:
    markup, document = _render(sample_analysis)
    assert '<html lang="en">' in markup
    assert '<meta name="viewport" content="width=device-width, initial-scale=1">' in markup
    assert "<title>Trench inspection report</title>" in markup
    assert document.tags["header"] == 1
    sections = [attrs for tag, attrs in document.elements if tag == "section"]
    assert len(sections) == 6
    assert all(attrs.get("aria-labelledby") for attrs in sections)


def test_title_project_and_timestamp(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis, title="As-built check", project="Leopoldstraße 41")
    assert "<h1>As-built check</h1>" in markup
    assert '<p class="project">Leopoldstraße 41</p>' in markup
    assert "<title>As-built check · Leopoldstraße 41</title>" in markup
    assert re.search(r"<time datetime=\"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\">\d{4}-\d\d-\d\d", markup)
    assert ">Version</span> 0.2.0<" in markup
    assert '<p class="eyebrow">TrenchTwin</p>' in markup


def test_blank_title_falls_back_to_default(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis, title="   ", project="  ")
    assert "<h1>Trench inspection report</h1>" in markup
    assert 'class="project"' not in markup


def test_malicious_strings_are_escaped(hostile_analysis: Analysis) -> None:
    payload = "<script>alert(1)</script>"
    markup, document = _render(hostile_analysis, title=payload, project=payload)
    assert "<script" not in markup
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in markup
    injected = {"script", "img", "a", "u", "b", "i"}
    assert not injected & set(document.tags)
    for _, attrs in document.elements:
        assert not any(name.startswith("on") for name in attrs)
    assert "</style><script" not in markup
    # The running print footer carries the title as a CSS string: fully escaped.
    page_rule = re.search(r"@bottom-left\{content:(\"[^\"]*\")", markup)
    assert page_rule is not None
    assert "<" not in page_rule.group(1)


def test_document_is_self_contained(long_analysis: Analysis) -> None:
    markup, document = _render(long_analysis)
    assert not document.with_attr("src")
    links = [attrs["href"] for _, attrs in document.with_attr("href")]
    assert links
    assert all(link and link.startswith("#") for link in links)
    for _, attrs in document.elements:
        for value in attrs.values():
            assert not (value or "").startswith(("http:", "https:", "//"))
    assert "<link" not in markup
    assert "@import" not in markup
    assert "url(" not in markup


@pytest.mark.parametrize(
    ("statuses", "css_class", "label"),
    [
        ([Status.PASS, Status.PASS], "is-pass", "Pass"),
        ([Status.PASS, Status.WARN], "is-warn", "Pass with warnings"),
        ([Status.WARN, Status.FAIL, Status.PASS], "is-fail", "Fail"),
        ([], "is-none", "Not assessed"),
    ],
)
def test_status_badge_reflects_the_worst_check(
    sample_analysis: Analysis, statuses: list[Status], css_class: str, label: str
) -> None:
    analysis = copy.deepcopy(sample_analysis)
    analysis.qa = [
        QACheck(f"check.{i}", f"Check {i}", status, 1.0, "≤ 2", "m", "msg")
        for i, status in enumerate(statuses)
    ]
    markup, _ = _render(analysis)
    assert f'<div class="verdict {css_class}">' in markup
    assert f'<p class="verdict-value">{label}</p>' in markup


def test_qa_rows_are_sorted_failures_first(gaps_fail_analysis: Analysis) -> None:
    markup, _ = _render(gaps_fail_analysis)
    table = markup[markup.index('class="data qa-table"') :]
    table = table[: table.index("</table>")]
    order = re.findall(r'<tr class="is-(pass|warn|fail)">', table)
    rank = {"fail": 0, "warn": 1, "pass": 2}
    assert order == sorted(order, key=rank.__getitem__)
    assert order[0] == "fail"
    assert len(order) == len(gaps_fail_analysis.qa)


def test_qa_status_pills_use_shapes_not_only_colour(gaps_fail_analysis: Analysis) -> None:
    markup, _ = _render(gaps_fail_analysis)
    for status in ("pass", "warn", "fail"):
        assert f'<symbol id="tt-icon-{status}"' in markup
        assert f'<use href="#tt-icon-{status}"/>' in markup
    assert '<span class="pill is-fail">' in markup
    assert "<span>Fail</span>" in markup
    assert "<span>Warning</span>" in markup


def test_long_din_titles_keep_references_together(gaps_fail_analysis: Analysis) -> None:
    markup, _ = _render(gaps_fail_analysis)
    assert "(DIN\u00a0EN\u00a01610, DN\u00a0300: OD + 0.70\u00a0m)" in markup
    assert "(DIN\u00a04124)" in markup


def test_charts_are_accessible_images(sample_analysis: Analysis) -> None:
    markup, document = _render(sample_analysis)
    ids = {attrs["id"] for _, attrs in document.with_attr("id")}
    charts = [attrs for tag, attrs in document.elements if tag == "svg" and "role" in attrs]
    assert len(charts) >= 5
    for attrs in charts:
        assert attrs["role"] == "img"
        labelled_by = (attrs.get("aria-labelledby") or "").split()
        assert labelled_by
        assert all(target in ids for target in labelled_by)
    decorative = [attrs for tag, attrs in document.elements if tag == "svg" and "role" not in attrs]
    assert all(attrs.get("aria-hidden") == "true" for attrs in decorative)
    assert markup.count("<title id=") == len(charts)


def test_tables_have_scoped_headers(sample_analysis: Analysis) -> None:
    _, document = _render(sample_analysis)
    headers = [attrs for tag, attrs in document.elements if tag == "th"]
    assert headers
    assert {attrs.get("scope") for attrs in headers} == {"col", "row"}
    assert document.tags["table"] == 2
    assert document.tags["caption"] == 2


def test_long_trench_is_fast_compact_and_readable(long_analysis: Analysis) -> None:
    start = time.perf_counter()
    markup = render_html(long_analysis)
    elapsed = time.perf_counter() - start
    assert elapsed < 1.0
    assert len(markup.encode()) < 400_000
    plan = markup[markup.index('<svg class="tt-svg plan"') :]
    plan = plan[: plan.index("</svg>")]
    station_labels = re.findall(r'class="label-station"[^>]*>(\d+\+\d{3})<', plan)
    assert station_labels[0] == "0+000"
    assert station_labels[-1] == "5+000"
    assert len(station_labels) <= 11
    marks = re.search(r'd="([^"]*)" class="section-mark"', plan)
    assert marks is not None
    assert marks.group(1).count("M") <= 760 / 6
    assert markup.count('<figure class="panel">') == 12
    assert "12 of 5,001 sections, evenly spaced" in markup
    assert "Vertical exaggeration" in markup


def test_cross_sections_show_station_depth_and_widths(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis)
    assert markup.count('<figure class="panel">') == 12
    assert '<span class="panel-station">0+000</span>' in markup
    assert '<span class="panel-station">0+020</span>' in markup
    assert "Depth 1.50\u00a0m" in markup
    assert "<span>Top 1.20\u00a0m</span>" in markup
    assert "<span>Bottom 1.20\u00a0m</span>" in markup


def test_utilities_table_and_plan_labels(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis)
    utilities = markup[markup.index('class="data utility-table"') :]
    for expected in (
        ">U1<",
        ">pipe<",
        ">300<",
        ">0.95<",
        ">0+006<",
        ">90°<",
        ">1.20<",
        "97\u00a0%",
    ):
        assert expected in utilities
    assert re.search(r'class="label-utility"[^>]*>U1</text>', markup)


def test_utility_with_failing_cover_is_flagged(sample_analysis: Analysis) -> None:
    analysis = copy.deepcopy(sample_analysis)
    analysis.qa[3] = QACheck("utility.U1.cover", "U1 cover", Status.FAIL, 0.4, "≥ 0.60 m", "m", "")
    markup, _ = _render(analysis)
    row = markup[markup.index('<th scope="row" class="c-id">') :]
    row = row[: row.index("</th>")]
    assert '<use href="#tt-icon-fail"/>' in row
    assert "(Fail)" in row


def test_degenerate_analysis_shows_empty_states(degenerate_analysis: Analysis) -> None:
    markup, _ = _render(degenerate_analysis)
    for message in (
        "No plan geometry available.",
        "No profile data available.",
        "No cross-sections available.",
        "No quality checks were run for this scan.",
        "No buried utilities were detected in this scan.",
    ):
        assert message in markup
    assert "No trench found in the point cloud." in markup


def test_local_coordinates_note_grid_north(single_section_analysis: Analysis) -> None:
    markup, _ = _render(single_section_analysis)
    assert "Grid north" in markup
    assert "Local coordinates (no CRS)" in markup
    assert "1 section." in markup
    assert "X\u00a00.000 Y\u00a00.000 Z\u00a00.000" in markup


def test_german_crs_metadata(gaps_fail_analysis: Analysis) -> None:
    markup, _ = _render(gaps_fail_analysis)
    assert "EPSG:25832" in markup
    assert "E\u00a0691000.000 N\u00a05334000.000 Z\u00a0512.000" in markup
    assert "No data" in markup
    assert "Floor found at 83\u00a0% of stations." in markup


def test_footer_states_what_the_report_is(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis)
    assert (
        "Measurements are derived automatically from the point cloud. "
        "Validated on synthetic data only; not a certified survey."
    ) in markup


def test_stylesheet_covers_themes_print_and_label_colours(sample_analysis: Analysis) -> None:
    markup, _ = _render(sample_analysis)
    style = markup[markup.index("<style>") : markup.index("</style>")]
    assert "@media screen and (prefers-color-scheme: dark)" in style
    assert "@media print" in style
    assert "size: A4" in style
    assert "font-variant-numeric: tabular-nums" in style
    assert '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter"' in style
    for color in LABEL_COLORS.values():
        assert color in style
