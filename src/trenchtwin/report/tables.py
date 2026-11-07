"""QA checks and utilities as accessible tables that reflow into cards on phones."""

from __future__ import annotations

import math

from trenchtwin.model import STATUS_RANK, Analysis, QACheck, Status, Utility
from trenchtwin.report.formatting import (
    MISSING,
    esc,
    format_number,
    format_quantity,
    format_station,
    keep_together,
    plural,
)
from trenchtwin.report.icons import (
    STATUS_LABELS,
    status_counts,
    status_icon,
    status_pill,
    worst_status,
)
from trenchtwin.report.layout import empty_state, section_block


def _cell(content: str, *, label: str | None = None, cls: str | None = None) -> str:
    """A ``<td>``; ``label`` names the column when the table reflows into cards."""
    attrs = (f' class="{cls}"' if cls else "") + (f' data-label="{esc(label)}"' if label else "")
    return f"<td{attrs}>{content}</td>"


def _head(columns: list[tuple[str, str]]) -> str:
    """Header row of ``(title, CSS class)`` column headers."""
    cells = "".join(f'<th scope="col" class="{cls}">{esc(title)}</th>' for title, cls in columns)
    return f"<thead><tr>{cells}</tr></thead>"


# --------------------------------------------------------------------------- QA


def sort_checks(checks: list[QACheck]) -> list[QACheck]:
    """Failures first, then warnings, then passes; stable within each group."""
    return sorted(checks, key=lambda check: -STATUS_RANK[check.status])


def _check_value(check: QACheck) -> str:
    value = check.value
    if value is None or not math.isfinite(value):
        return MISSING
    return format_quantity(value, check.unit)


def _text(value: str) -> str:
    """Escaped data text that keeps standards, sizes and quantities on one line."""
    return esc(keep_together(value.strip()) or MISSING)


def _qa_row(check: QACheck) -> str:
    return (
        f'<tr class="is-{check.status.value}">'
        f"{_cell(status_pill(check.status), cls='c-status')}"
        f'<th scope="row" class="c-check"><span class="check-title">{_text(check.title)}</span>'
        f'<span class="check-id">{esc(check.id)}</span></th>'
        f"{_cell(esc(_check_value(check)), cls='c-value num')}"
        f"{_cell(_text(check.limit), label='Limit', cls='c-limit')}"
        f"{_cell(_text(check.message), cls='c-message')}"
        "</tr>"
    )


def _tally(checks: list[QACheck]) -> str:
    """Status counts as compact chips, most severe first."""
    chips = "".join(
        f'<li class="chip is-{status.value}">{status_icon(status)}{esc(label)}</li>'
        for status, label in status_counts(checks)
    )
    return f'<ul class="tally" aria-label="Check results">{chips}</ul>'


def qa_section(analysis: Analysis) -> str:
    """Table of every QA check, failures first."""
    checks = sort_checks(analysis.qa)
    if not checks:
        body = empty_state("No quality checks were run for this scan.")
        return section_block("qa", "Quality checks", None, body)
    lead = f"{plural(len(checks), 'check')} against the configured acceptance limits."
    head = _head(
        [
            ("Status", "c-status"),
            ("Check", "c-check"),
            ("Value", "c-value num"),
            ("Limit", "c-limit"),
            ("Details", "c-message"),
        ]
    )
    rows = "".join(_qa_row(check) for check in checks)
    table = (
        '<div class="card table-card"><table class="data qa-table">'
        '<caption class="visually-hidden">Quality checks: failures first, then warnings, '
        "then passes</caption>"
        f"{head}<tbody>{rows}</tbody></table></div>"
    )
    return section_block("qa", "Quality checks", lead, _tally(checks) + table)


# --------------------------------------------------------------------------- utilities


def _utility_status(utility: Utility, checks: list[QACheck]) -> Status:
    prefix = f"utility.{utility.id}."
    return worst_status(check.status for check in checks if check.id.startswith(prefix))


def _confidence(value: float) -> str:
    if not math.isfinite(value):
        return MISSING
    share = min(max(value, 0.0), 1.0) * 100
    return (
        f'<span class="meter" aria-hidden="true"><span style="width:{share:.0f}%"></span></span>'
        f'<span class="meter-value">{esc(format_quantity(share, "%", 0))}</span>'
    )


def _utility_row(utility: Utility, status: Status, station_decimals: int) -> str:
    flag = (
        f'{status_icon(status)}<span class="visually-hidden"> ({STATUS_LABELS[status]})</span>'
        if status is not Status.PASS
        else ""
    )
    values = [
        ("Kind", "c-kind", utility.kind.strip() or MISSING),
        ("Ø mm", "num", format_number(utility.diameter_mm, 0)),
        ("Cover m", "num", format_number(utility.cover, 2)),
        ("Station", "num", format_station(utility.station, station_decimals)),
        ("Crossing", "num", format_quantity(utility.crossing_angle_deg, "°", 0)),
        ("Visible m", "num", format_number(utility.visible_length, 2)),
    ]
    cells = "".join(_cell(esc(value), label=label, cls=cls) for label, cls, value in values)
    return (
        "<tr>"
        f'<th scope="row" class="c-id"><span class="id-mark" aria-hidden="true"></span>'
        f"{esc(utility.id)}{flag}</th>{cells}"
        f"{_cell(_confidence(utility.confidence), label='Confidence', cls='c-confidence')}"
        "</tr>"
    )


def utilities_section(analysis: Analysis) -> str:
    """Table of detected utilities, sorted by station."""
    utilities = sorted(
        analysis.utilities,
        key=lambda u: (not math.isfinite(u.station), u.station if math.isfinite(u.station) else 0),
    )
    if not utilities:
        body = empty_state("No buried utilities were detected in this scan.")
        return section_block("utilities", "Utilities", None, body)
    lead = f"{plural(len(utilities), 'buried utility', 'buried utilities')} found in the scan."
    fractional = any(
        math.isfinite(u.station) and abs(u.station - round(u.station)) >= 5e-3 for u in utilities
    )
    head = _head(
        [
            ("ID", "c-id"),
            ("Kind", "c-kind"),
            ("Ø mm", "num"),
            ("Cover m", "num"),
            ("Station", "num"),
            ("Crossing", "num"),
            ("Visible m", "num"),
            ("Confidence", "c-confidence"),
        ]
    )
    rows = "".join(
        _utility_row(u, _utility_status(u, analysis.qa), 2 if fractional else 0) for u in utilities
    )
    table = (
        '<div class="card table-card"><table class="data utility-table">'
        '<caption class="visually-hidden">Detected utilities by station</caption>'
        f"{head}<tbody>{rows}</tbody></table></div>"
    )
    return section_block("utilities", "Utilities", lead, table)
