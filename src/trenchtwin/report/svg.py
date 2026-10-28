"""A tiny SVG toolkit: 1-2-5 "nice" numbers, a linear scale, polyline helpers and markup.

All coordinates handled here are SVG user units (screen space), except the
inputs of :class:`LinearScale` and the tick functions, which work in data units.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import overload

import numpy as np
from numpy.typing import NDArray

from trenchtwin.model import FloatArray
from trenchtwin.report.formatting import esc

AttrValue = str | int | float | bool | None

#: Mantissas of the 1-2-5 sequence.
_MANTISSAS: tuple[float, ...] = (1.0, 2.0, 5.0)


def num(value: float, decimals: int = 1) -> str:
    """Compact number for SVG attributes: ``12.0`` → ``"12"``, ``-0.04`` → ``"0"``."""
    if not math.isfinite(value):
        raise ValueError(f"cannot write non-finite coordinate {value!r}")
    text = f"{value:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _attr_text(value: str | int | float) -> str:
    if isinstance(value, float):
        return num(value, 2)
    return esc(value)


def el(name: str, *children: str, **attrs: AttrValue) -> str:
    """Return an SVG element; empty elements are self-closed.

    Keyword names map to attribute names: a trailing underscore is dropped and
    other underscores become hyphens (``class_`` → ``class``, ``text_anchor`` →
    ``text-anchor``). ``None``/``False`` omit the attribute, ``True`` writes
    ``"true"``. Values are escaped; ``children`` must already be markup.
    """
    parts = [name]
    for key, value in attrs.items():
        if value is None or value is False:
            continue
        attr = key.rstrip("_").replace("_", "-")
        parts.append(f'{attr}="{"true" if value is True else _attr_text(value)}"')
    head = " ".join(parts)
    body = "".join(children)
    return f"<{head}>{body}</{name}>" if body else f"<{head}/>"


def text(x: float, y: float, content: str, *, cls: str, anchor: str = "middle") -> str:
    """An SVG ``<text>`` element with escaped content."""
    return el("text", esc(content), x=x, y=y, class_=cls, text_anchor=anchor)


def svg_root(
    uid: str, width: float, height: float, title: str, description: str, body: str, *, cls: str
) -> str:
    """Accessible root ``<svg>`` with ``role="img"``, ``<title>`` and ``<desc>``."""
    return el(
        "svg",
        el("title", esc(title), id=f"{uid}-title"),
        el("desc", esc(description), id=f"{uid}-desc"),
        body,
        class_=f"tt-svg {cls}",
        viewBox=f"0 0 {num(width)} {num(height)}",
        width=num(width),
        height=num(height),
        role="img",
        aria_labelledby=f"{uid}-title {uid}-desc",
    )


# --------------------------------------------------------------------------- nice numbers


def _decompose(value: float) -> tuple[float, int]:
    exponent = math.floor(math.log10(value))
    return value / 10.0**exponent, exponent


def nice_step(raw: float) -> float:
    """Smallest number of the form 1, 2 or 5 × 10^k that is ≥ ``raw`` (> 0)."""
    if not math.isfinite(raw) or raw <= 0:
        raise ValueError(f"step must be positive and finite, got {raw!r}")
    mantissa, exponent = _decompose(raw)
    for candidate in (*_MANTISSAS, 10.0):
        if mantissa <= candidate * (1 + 1e-9):
            return candidate * 10.0**exponent
    return 10.0 ** (exponent + 1)  # pragma: no cover - mantissa is always < 10


def nice_floor(value: float) -> float:
    """Largest number of the form 1, 2 or 5 × 10^k that is ≤ ``value`` (> 0)."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"value must be positive and finite, got {value!r}")
    mantissa, exponent = _decompose(value)
    for candidate in (10.0, 5.0, 2.0, 1.0):
        if candidate <= mantissa * (1 + 1e-9):
            return candidate * 10.0**exponent
    return 10.0 ** (exponent - 1) * 5.0  # pragma: no cover - mantissa is always ≥ 1


def _next_nice(step: float) -> float:
    mantissa, exponent = _decompose(step)
    following = {1: 2.0, 2: 5.0, 5: 10.0}.get(round(mantissa), 10.0)
    return following * 10.0**exponent


def _tick_count(lo: float, hi: float, step: float) -> int:
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return max(last - first + 1, 0)


def tick_step(lo: float, hi: float, max_ticks: int = 6) -> float:
    """Smallest 1-2-5 step whose multiples inside ``[lo, hi]`` number at most ``max_ticks``."""
    span = hi - lo
    if not (math.isfinite(lo) and math.isfinite(hi)) or span <= 0:
        raise ValueError(f"need a finite, non-empty interval, got [{lo!r}, {hi!r}]")
    limit = max(int(max_ticks), 2)
    # Any step below span / (limit + 1) puts more than ``limit`` multiples inside.
    step = nice_step(span / (limit + 1))
    while _tick_count(lo, hi, step) > limit:
        step = _next_nice(step)
    return step


def nice_ticks(lo: float, hi: float, max_ticks: int = 6) -> list[float]:
    """Round tick values (multiples of a 1-2-5 step) inside ``[lo, hi]``.

    Uses the finest step that yields at most ``max(max_ticks, 2)`` ticks, and
    always returns at least one: the first candidate step is shorter than the
    interval, and three consecutive multiples of a 1-2-5 step always contain a
    multiple of the next coarser one. A degenerate interval yields its value;
    non-finite bounds yield no ticks.
    """
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return []
    lo, hi = min(lo, hi), max(lo, hi)
    if hi - lo <= 1e-12 * max(1.0, abs(lo)):
        return [lo]
    step = tick_step(lo, hi, max_ticks)
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    digits = max(0, 2 - math.floor(math.log10(step)))
    return [round(k * step, digits) + 0.0 for k in range(first, last + 1)]


# --------------------------------------------------------------------------- scales


@dataclass(frozen=True, slots=True)
class LinearScale:
    """Affine map from a data ``domain`` to a screen ``range`` (either may be reversed)."""

    domain: tuple[float, float]
    range: tuple[float, float]

    @property
    def factor(self) -> float:
        """Screen units per data unit (0 for a degenerate domain)."""
        d0, d1 = self.domain
        return 0.0 if d1 == d0 else (self.range[1] - self.range[0]) / (d1 - d0)

    @overload
    def __call__(self, value: float) -> float: ...

    @overload
    def __call__(self, value: FloatArray) -> FloatArray: ...

    def __call__(self, value: float | FloatArray) -> float | FloatArray:
        d0, d1 = self.domain
        r0, r1 = self.range
        if d1 == d0:
            middle = (r0 + r1) / 2
            return np.full_like(value, middle) if isinstance(value, np.ndarray) else middle
        if isinstance(value, np.ndarray):
            return r0 + (value - d0) * self.factor
        return float(r0 + (value - d0) * self.factor)

    def ticks(self, max_ticks: int = 6) -> list[float]:
        """Nice ticks over the domain."""
        return nice_ticks(self.domain[0], self.domain[1], max_ticks)


# --------------------------------------------------------------------------- geometry


def finite_runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Half-open ``[start, stop)`` index ranges of consecutive ``True`` values."""
    flags = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
    edges = np.flatnonzero(np.diff(flags.astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def simplify(points: FloatArray, tolerance: float) -> FloatArray:
    """Ramer-Douglas-Peucker simplification of an (N, 2) polyline in screen units.

    Points are first snapped to a grid of a tenth of ``tolerance`` to drop
    duplicates cheaply. Endpoints are always kept, so closed rings stay closed.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= 2 or tolerance <= 0:
        return pts
    snapped = np.round(pts / (tolerance / 10)) * (tolerance / 10)
    changed = np.ones(len(pts), dtype=bool)
    changed[1:] = np.any(snapped[1:] != snapped[:-1], axis=1)
    changed[-1] = True
    pts = pts[changed]
    n = len(pts)
    if n <= 2:
        return pts
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        start, stop = stack.pop()
        if stop - start < 2:
            continue
        anchor = pts[start]
        chord = pts[stop] - anchor
        rel = pts[start + 1 : stop] - anchor
        length = math.hypot(chord[0], chord[1])
        if length > 0:
            dist = np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / length
        else:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            split = start + 1 + k
            keep[split] = True
            stack.append((start, split))
            stack.append((split, stop))
    return pts[keep]


def decimate(points: FloatArray, column: float = 1.0) -> FloatArray:
    """Keep the first, last, lowest and highest point of every screen column.

    ``points`` is an (N, 2) polyline with non-decreasing x. The visual envelope
    is preserved exactly while the size drops to at most four points per column.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 8:
        return pts
    columns = np.floor((pts[:, 0] - pts[0, 0]) / column).astype(np.int64)
    starts = np.flatnonzero(np.r_[True, columns[1:] != columns[:-1]])
    if len(starts) * 4 >= len(pts):
        return pts
    ends = np.r_[starts[1:], len(pts)] - 1
    keep = [starts, ends]
    for key in (pts[:, 1], -pts[:, 1]):
        order = np.lexsort((key, columns))
        grouped = columns[order]
        keep.append(order[np.r_[True, grouped[1:] != grouped[:-1]]])
    return pts[np.unique(np.concatenate(keep))]


def path_data(points: FloatArray, *, closed: bool = False) -> str:
    """SVG path data through (N, 2) screen points (empty string for no points)."""
    if len(points) == 0:
        return ""
    head = f"M{num(points[0, 0])},{num(points[0, 1])}"
    if len(points) == 1:
        return f"{head}h0"
    tail = "L" + " ".join(f"{num(x)},{num(y)}" for x, y in points[1:])
    return f"{head}{tail}{'Z' if closed else ''}"


def line_path(x: FloatArray, y: FloatArray, *, tolerance: float = 0.3) -> str:
    """Path data for a chart line over increasing ``x``; it breaks wherever data is missing."""
    xy = np.column_stack([np.asarray(x, np.float64), np.asarray(y, np.float64)])
    runs = finite_runs(np.all(np.isfinite(xy), axis=1))
    return "".join(path_data(simplify(decimate(xy[a:b]), tolerance)) for a, b in runs)


def dots_path(points: FloatArray) -> str:
    """Zero-length segments that render as round dots with ``stroke-linecap: round``.

    Points closer than half a unit are merged, which keeps dense scans compact
    without any visible difference.
    """
    if len(points) == 0:
        return ""
    unique = np.unique(np.round(np.asarray(points, np.float64) * 2) / 2, axis=0)
    return "".join(f"M{num(x)},{num(y)}h0" for x, y in unique)


def polygon_points(points: Iterable[tuple[float, float]]) -> str:
    """Value of a ``points`` attribute."""
    return " ".join(f"{num(x)},{num(y)}" for x, y in points)


def text_width(content: str, font_size: float) -> float:
    """Approximate rendered width of a short label in a proportional UI font."""
    return 0.6 * font_size * len(content)
