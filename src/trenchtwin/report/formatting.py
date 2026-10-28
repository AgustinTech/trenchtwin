"""Locale-independent text formatting for the report: numbers, units, stations and dates.

Every function returns *plain text*. Callers escape it with :func:`esc` when they
insert it into markup, so data-derived strings can never inject HTML.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from html import escape
from typing import TypeGuard

#: Typographic minus sign used for negative numbers.
MINUS = "\u2212"
#: No-break space between a number and its unit.
NBSP = "\u00a0"
#: Placeholder for a missing or non-finite value.
MISSING = "\u2014"
#: Separator for numeric ranges ("1.48–1.52").
EN_DASH = "\u2013"
#: Separator between inline items ("400 pts/m² · 50 mm").
DOT_SEP = " \u00b7 "

_UNIT_SYMBOLS: dict[str, str] = {
    "deg": "°",
    "degree": "°",
    "degrees": "°",
    "percent": "%",
    "m2": "m²",
    "m^2": "m²",
    "m3": "m³",
    "m^3": "m³",
    "pts/m2": "pts/m²",
    "pts/m^2": "pts/m²",
}
_UNIT_DECIMALS: dict[str, int] = {
    "m": 2,
    "cm": 1,
    "mm": 0,
    "km": 3,
    "%": 1,
    "°": 1,
    "m²": 1,
    "m³": 1,
    "pts": 0,
    "pts/m²": 0,
    "ms": 0,
    "s": 2,
}
_CRS_CODE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*:[A-Za-z0-9_.-]+$")
_WKT_NAME = re.compile(r'^\s*[A-Za-z_]+\s*\[\s*"([^"]+)"')
#: Spaces that must not break a line: inside standard references ("DIN EN 1610"),
#: nominal sizes ("DN 300"), number-unit pairs ("0.70 m") and comparisons ("≥ 1.00").
#: Each pattern captures the token before the space.
_UNBREAKABLE_SPACES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(DIN|EN|ISO|DN|OD) (?=EN\b|ISO\b|\d)"),
    re.compile(r"(\d) (?=(?:mm|cm|km|m²|m³|m|%|°|pts)(?!\w))"),
    re.compile(r"([≥≤<>±≈=]) (?=[\d−-])"),
)


def esc(text: object) -> str:
    """Escape ``text`` for use in HTML/SVG content and quoted attribute values."""
    return escape(str(text), quote=True)


def keep_together(text: str) -> str:
    """Replace spaces that must not break a line with no-break spaces (plain text)."""
    for pattern in _UNBREAKABLE_SPACES:
        text = pattern.sub(rf"\1{NBSP}", text)
    return text


def css_string(text: str, max_length: int = 90) -> str:
    """Quoted CSS string literal; everything but letters, digits and spaces is hex-escaped.

    Safe inside a ``<style>`` element: no quote, backslash or ``<`` survives.
    """
    clipped = text if len(text) <= max_length else f"{text[: max_length - 1]}…"
    body = "".join(
        ch if (ch.isascii() and ch.isalnum()) or ch == " " else f"\\{ord(ch):x} " for ch in clipped
    )
    return f'"{body}"'


def is_finite(value: float | None) -> TypeGuard[float]:
    """``True`` for a real, finite number (``None``, NaN and ±inf are not)."""
    return value is not None and math.isfinite(value)


def plural(count: int, singular: str, plural_form: str | None = None) -> str:
    """``"1 warning"``, ``"2 warnings"`` (with thousands separators)."""
    word = singular if count == 1 else (plural_form or f"{singular}s")
    return f"{count:,} {word}"


def format_number(
    value: float | None, decimals: int = 2, *, signed: bool = False, grouping: bool = True
) -> str:
    """Format a number with a fixed number of decimals.

    Negative values use a typographic minus, ``signed`` adds ``+`` to positive
    values, and a value that rounds to zero never carries a sign.
    Missing or non-finite values become an em dash.
    """
    if value is None or not math.isfinite(value):
        return MISSING
    body = f"{abs(value):{',' if grouping else ''}.{max(decimals, 0)}f}"
    if not body.strip("0.,"):
        return body
    if value < 0:
        return MINUS + body
    return f"+{body}" if signed else body


def unit_symbol(unit: str) -> str:
    """Typographic symbol for a unit (``"m3"`` → ``"m³"``, ``"deg"`` → ``"°"``)."""
    cleaned = unit.strip()
    return _UNIT_SYMBOLS.get(cleaned.lower(), cleaned)


def with_unit(number: str, unit: str) -> str:
    """Attach a unit to formatted number text (degrees attach, others get a no-break space)."""
    symbol = unit_symbol(unit)
    if number == MISSING or not symbol:
        return number
    return f"{number}{symbol}" if symbol == "°" else f"{number}{NBSP}{symbol}"


def default_decimals(value: float | None, unit: str) -> int:
    """Sensible number of decimals for ``value`` expressed in ``unit``."""
    known = _UNIT_DECIMALS.get(unit_symbol(unit))
    if known is not None:
        return known
    if value is None or not math.isfinite(value):
        return 0
    magnitude = abs(value)
    if magnitude >= 1000 or float(value).is_integer():
        return 0
    return 1 if magnitude >= 10 else 2


def format_quantity(
    value: float | None, unit: str, decimals: int | None = None, *, signed: bool = False
) -> str:
    """Number plus unit, e.g. ``"1.50 m"``, ``"89.0°"`` or ``"58,353 pts"``.

    The unit is dropped when the value is missing, so a gap reads as a single dash.
    """
    places = default_decimals(value, unit) if decimals is None else decimals
    return with_unit(format_number(value, places, signed=signed), unit)


def format_range(lo: float | None, hi: float | None, unit: str, decimals: int = 2) -> str:
    """``"1.48–1.52 m"``; a single value when both ends agree; a dash when unknown."""
    if not is_finite(lo):
        return format_quantity(hi, unit, decimals)
    if not is_finite(hi):
        return format_quantity(lo, unit, decimals)
    low, high = format_number(lo, decimals), format_number(hi, decimals)
    return with_unit(low if low == high else f"{low}{EN_DASH}{high}", unit)


def length_decimals(value: float | None) -> int:
    """Decimals for a length in metres: precision shrinks as the value grows."""
    if value is None or not math.isfinite(value):
        return 2
    magnitude = abs(value)
    return 2 if magnitude < 100 else 1 if magnitude < 1000 else 0


def format_length(value: float | None) -> str:
    """A length in metres, e.g. ``"20.00 m"`` or ``"5,000 m"``."""
    return format_quantity(value, "m", length_decimals(value))


def format_station(station: float, decimals: int = 0) -> str:
    """Chainage notation: ``5`` → ``"0+005"``, ``1250`` → ``"1+250"``.

    ``decimals`` adds fractional metres (``5.25`` with 2 → ``"0+005.25"``). The value
    is rounded half-up *before* splitting kilometres and metres, so ``999.6``
    becomes ``"1+000"``. Negative stations get a leading minus sign.
    """
    if not math.isfinite(station):
        return MISSING
    places = max(int(decimals), 0)
    per_metre = 10**places
    total = math.floor(abs(station) * per_metre + 0.5)
    kilometres, rest = divmod(total, 1000 * per_metre)
    metres, fraction = divmod(rest, per_metre)
    body = f"{kilometres}+{metres:03d}"
    if places:
        body += f".{fraction:0{places}d}"
    return f"{MINUS}{body}" if station < 0 and total else body


def tick_decimals(values: Iterable[float], max_decimals: int = 6) -> int:
    """Fewest decimals that print every value exactly, so tick labels share one format.

    ``[98.5, 99.0, 99.5]`` → 1, ``[0, 5, 10]`` → 0. Non-finite values are ignored.
    """
    needed = 0
    for value in values:
        if not math.isfinite(value):
            continue
        tolerance = 1e-9 * max(1.0, abs(value))
        while needed < max_decimals and abs(round(value, needed) - value) > tolerance:
            needed += 1
    return needed


def format_timestamp(moment: datetime) -> str:
    """Human-readable UTC timestamp, e.g. ``"2026-10-28 07:25 UTC"``."""
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def format_iso(moment: datetime) -> str:
    """Machine-readable UTC timestamp for ``<time datetime>``."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_duration(milliseconds: float | None) -> str:
    """``"85 ms"``, ``"1.24 s"`` or ``"2 min 05 s"``."""
    if milliseconds is None or not math.isfinite(milliseconds):
        return MISSING
    ms = max(milliseconds, 0.0)
    # Thresholds sit where rounding would otherwise print "1,000 ms" or "60.00 s".
    if ms < 999.5:
        return f"{ms:.0f}{NBSP}ms"
    if ms < 59_995:
        return f"{ms / 1000:.2f}{NBSP}s"
    minutes, seconds = divmod(round(ms / 1000), 60)
    return f"{minutes}{NBSP}min {seconds:02d}{NBSP}s"


def crs_label(crs: str | None) -> str:
    """Short display name of a coordinate reference system.

    Authority codes stay as they are, WKT definitions are reduced to their name
    and anything else is shortened to 48 characters.
    """
    if crs is None or not crs.strip():
        return "Local coordinates (no CRS)"
    text = " ".join(crs.split())
    if _CRS_CODE.match(text):
        return text
    match = _WKT_NAME.match(text)
    if match:
        text = match.group(1)
    return text if len(text) <= 48 else f"{text[:47]}…"
