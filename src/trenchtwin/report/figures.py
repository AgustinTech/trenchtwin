"""Key figures: the headline measurements of the trench as a grid of cards."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from trenchtwin.model import Analysis
from trenchtwin.report.derive import finite_values, station_extent
from trenchtwin.report.formatting import (
    DOT_SEP,
    EN_DASH,
    MISSING,
    NBSP,
    esc,
    format_length,
    format_number,
    format_quantity,
    format_range,
    format_station,
    is_finite,
    length_decimals,
)
from trenchtwin.report.layout import section_block


@dataclass(frozen=True, slots=True)
class KeyFigure:
    """One card: a label, a big value with its unit and a secondary note.

    ``unit`` is dropped when the value is missing; ``aside`` (a companion value in
    the unit style, such as the second wall angle) is always shown.
    """

    label: str
    value: str
    unit: str = ""
    note: str = ""
    aside: str = ""


def _volume_decimals(volume: float) -> int:
    magnitude = abs(volume) if is_finite(volume) else 0.0
    return 2 if magnitude < 10 else 1 if magnitude < 1000 else 0


def key_figures(analysis: Analysis) -> list[KeyFigure]:
    """The eight headline figures, in reading order."""
    geometry, cloud = analysis.geometry, analysis.cloud
    extent = station_extent(analysis)
    stations = (
        f"{format_station(extent[0])} {EN_DASH} {format_station(extent[1])}" if extent else ""
    )
    diameters = finite_values([utility.diameter_mm for utility in analysis.utilities])
    sizes = (
        f"Ø{NBSP}{format_range(float(np.min(diameters)), float(np.max(diameters)), 'mm', 0)}"
        if diameters.size
        else ""
    )
    count = len(analysis.utilities)
    of_input = f"of {cloud.n_points:,}" if cloud.n_points > 0 else ""
    return [
        KeyFigure(
            "Length",
            format_number(geometry.length, length_decimals(geometry.length)),
            "m",
            stations,
        ),
        KeyFigure(
            "Mean depth",
            format_number(geometry.depth_mean, 2),
            "m",
            _labelled("Range", format_range(geometry.depth_min, geometry.depth_max, "m")),
        ),
        KeyFigure(
            "Bottom width",
            format_number(geometry.width_bottom, 2),
            "m",
            _labelled("Top", format_length(geometry.width_top)),
        ),
        KeyFigure(
            "Volume",
            format_number(geometry.volume, _volume_decimals(geometry.volume)),
            "m³",
            "Excavated below ground",
        ),
        KeyFigure(
            "Floor slope",
            format_number(geometry.floor_slope_pct, 2, signed=True),
            "%",
            _labelled("Roughness", format_quantity(1000.0 * geometry.floor_roughness, "mm", 0)),
        ),
        _wall_angles(geometry.wall_angle_left_deg, geometry.wall_angle_right_deg),
        KeyFigure(
            "Utilities",
            f"{count:,}",
            "",
            sizes if count else "None detected",
        ),
        KeyFigure(
            "Points used",
            f"{cloud.n_used:,}",
            "",
            DOT_SEP.join(
                part
                for part in (of_input, format_quantity(cloud.density_pts_m2, "pts/m²", 0))
                if part and part != MISSING
            ),
        ),
    ]


def _labelled(label: str, value: str) -> str:
    return "" if value == MISSING else f"{label} {value}"


def _wall_angles(left: float, right: float) -> KeyFigure:
    """Left wall as the value, right wall beside it in the unit style."""
    left_text, right_text = format_quantity(left, "°", 1), format_quantity(right, "°", 1)
    both_missing = left_text == MISSING and right_text == MISSING
    return KeyFigure(
        "Wall angles",
        left_text,
        note="Left / right, from horizontal",
        aside="" if both_missing else f"/ {right_text}",
    )


def _card(figure: KeyFigure) -> str:
    suffix = figure.aside or (figure.unit if figure.value != MISSING else "")
    unit = f'<span class="figure-unit">{esc(suffix)}</span>' if suffix else ""
    note = f'<span class="figure-note">{esc(figure.note)}</span>' if figure.note else ""
    return (
        f'<div class="card figure"><dt>{esc(figure.label)}</dt>'
        f'<dd><span class="figure-value">{esc(figure.value)}{unit}</span>{note}</dd></div>'
    )


def key_figures_section(analysis: Analysis) -> str:
    """Section with the key figure cards."""
    cards = "".join(_card(figure) for figure in key_figures(analysis))
    return section_block("figures", "Key figures", None, f'<dl class="figures">{cards}</dl>')
