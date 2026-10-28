"""Unit tests for the report's text formatting helpers."""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st

from trenchtwin.report.formatting import (
    MINUS,
    MISSING,
    NBSP,
    crs_label,
    css_string,
    esc,
    format_duration,
    format_iso,
    format_length,
    format_number,
    format_quantity,
    format_range,
    format_station,
    format_timestamp,
    keep_together,
    plural,
    tick_decimals,
    unit_symbol,
)


@pytest.mark.parametrize(
    ("station", "decimals", "expected"),
    [
        (0.0, 0, "0+000"),
        (5.0, 0, "0+005"),
        (1250.0, 0, "1+250"),
        (12345.0, 0, "12+345"),
        (999.6, 0, "1+000"),
        (999.4, 0, "0+999"),
        (0.5, 0, "0+001"),
        (5.25, 2, "0+005.25"),
        (5.0, 2, "0+005.00"),
        (1999.996, 2, "2+000.00"),
        (-5.0, 0, f"{MINUS}0+005"),
        (-0.4, 0, "0+000"),
        (-1250.5, 1, f"{MINUS}1+250.5"),
    ],
)
def test_format_station(station: float, decimals: int, expected: str) -> None:
    assert format_station(station, decimals) == expected


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_format_station_non_finite(value: float) -> None:
    assert format_station(value) == MISSING


@given(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False))
def test_format_station_round_trips(station: float) -> None:
    text = format_station(station, 2)
    sign = -1 if text.startswith(MINUS) else 1
    kilometres, metres = text.removeprefix(MINUS).split("+")
    assert len(metres.split(".")[0]) == 3
    assert sign * (int(kilometres) * 1000 + float(metres)) == pytest.approx(station, abs=0.0051)


def test_format_number_signs_and_grouping() -> None:
    assert format_number(1234.5, 1) == "1,234.5"
    assert format_number(1234.5, 1, grouping=False) == "1234.5"
    assert format_number(-0.25, 2) == f"{MINUS}0.25"
    assert format_number(0.1, 2, signed=True) == "+0.10"
    assert format_number(-0.001, 2) == "0.00"
    assert format_number(-0.001, 2, signed=True) == "0.00"
    assert format_number(None) == MISSING
    assert format_number(math.nan) == MISSING
    assert format_number(math.inf) == MISSING


def test_format_quantity_units() -> None:
    assert format_quantity(1.5, "m") == f"1.50{NBSP}m"
    assert format_quantity(89.04, "deg") == "89.0°"
    assert format_quantity(58353, "pts") == f"58,353{NBSP}pts"
    assert format_quantity(36.0, "m3") == f"36.0{NBSP}m³"
    assert format_quantity(12.0, "") == "12"
    assert format_quantity(0.123, "") == "0.12"
    assert format_quantity(math.nan, "m") == MISSING
    assert format_quantity(None, "m") == MISSING
    assert unit_symbol(" pts/m2 ") == "pts/m²"


def test_format_range_and_length() -> None:
    assert format_range(1.48, 1.52, "m") == f"1.48–1.52{NBSP}m"
    assert format_range(1.5, 1.5, "m") == f"1.50{NBSP}m"
    assert format_range(math.nan, 1.52, "m") == f"1.52{NBSP}m"
    assert format_range(math.nan, math.nan, "m") == MISSING
    assert format_length(20.0) == f"20.00{NBSP}m"
    assert format_length(250.0) == f"250.0{NBSP}m"
    assert format_length(5000.0) == f"5,000{NBSP}m"


def test_tick_decimals() -> None:
    assert tick_decimals([98.5, 99.0, 99.5]) == 1
    assert tick_decimals([0.0, 5.0, 10.0]) == 0
    assert tick_decimals([0.05, 0.1]) == 2
    assert tick_decimals([1 / 3], max_decimals=2) == 2
    assert tick_decimals([math.nan, 2.0]) == 0


def test_timestamps_are_utc() -> None:
    moment = datetime(2026, 10, 28, 9, 25, 7, tzinfo=timezone(timedelta(hours=2)))
    assert format_timestamp(moment) == "2026-10-28 07:25 UTC"
    assert format_iso(moment) == "2026-10-28T07:25:07Z"
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d UTC", format_timestamp(datetime.now(UTC)))


def test_format_duration() -> None:
    assert format_duration(123.4) == f"123{NBSP}ms"
    assert format_duration(1234.0) == f"1.23{NBSP}s"
    assert format_duration(125_000.0) == f"2{NBSP}min 05{NBSP}s"
    assert format_duration(999.6) == f"1.00{NBSP}s"
    assert format_duration(59_996.0) == f"1{NBSP}min 00{NBSP}s"
    assert format_duration(-3.0) == f"0{NBSP}ms"
    assert format_duration(math.nan) == MISSING


def test_crs_label() -> None:
    assert crs_label("EPSG:25832") == "EPSG:25832"
    assert crs_label(None) == "Local coordinates (no CRS)"
    assert crs_label("  ") == "Local coordinates (no CRS)"
    wkt = 'PROJCRS["ETRS89 / UTM zone 32N", BASEGEOGCRS["ETRS89", ...]]'
    assert crs_label(wkt) == "ETRS89 / UTM zone 32N"
    assert len(crs_label("x" * 200)) == 48


def test_keep_together_glues_references_and_quantities() -> None:
    text = keep_together("Trench width (DIN EN 1610, DN 300: OD + 0.70 m) ≥ 1.00 m")
    assert f"DIN{NBSP}EN{NBSP}1610" in text
    assert f"DN{NBSP}300" in text
    assert f"0.70{NBSP}m)" in text
    assert f"≥{NBSP}1.00{NBSP}m" in text
    assert keep_together("5 more items, OPEN 2") == "5 more items, OPEN 2"


def test_css_string_cannot_escape_its_context() -> None:
    literal = css_string('</style><script>alert("x")</script> \\ ;}')
    assert literal[0] == literal[-1] == '"'
    body = literal[1:-1]
    for forbidden in ("<", ">", '"', ";", "}", "/"):
        assert forbidden not in body
    assert len(css_string("a" * 500)) < 120


def test_esc_and_plural() -> None:
    assert esc('<a href="x">&</a>') == "&lt;a href=&quot;x&quot;&gt;&amp;&lt;/a&gt;"
    assert plural(1, "warning") == "1 warning"
    assert plural(2, "warning") == "2 warnings"
    assert plural(3, "utility", "utilities") == "3 utilities"
    assert plural(12345, "point") == "12,345 points"
