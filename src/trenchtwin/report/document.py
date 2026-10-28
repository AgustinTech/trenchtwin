"""Assembles the self-contained report document from its sections."""

from __future__ import annotations

from datetime import datetime
from functools import cache
from importlib.resources import files

import trenchtwin
from trenchtwin.model import LABEL_COLORS, LABEL_NAMES, Analysis, Label
from trenchtwin.report.cross_sections import cross_sections_section
from trenchtwin.report.figures import key_figures_section
from trenchtwin.report.formatting import (
    crs_label,
    css_string,
    esc,
    format_iso,
    format_timestamp,
)
from trenchtwin.report.icons import sprite, verdict
from trenchtwin.report.metadata import footer
from trenchtwin.report.plan import plan_section
from trenchtwin.report.profile import profile_section
from trenchtwin.report.tables import qa_section, utilities_section

DEFAULT_TITLE = "Trench inspection report"


def _mix(color: str, other: str, amount: float) -> str:
    """Blend two ``#RRGGBB`` colours (``amount`` = share of ``other``)."""
    a = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * amount):02X}" for x, y in zip(a, b, strict=True))


def _label_tokens() -> str:
    """CSS custom properties for the shared label colours (single source: the model).

    Utilities also get a darker edge so their light orange keeps 3:1 contrast
    against white.
    """
    declarations = [
        f"--label-{LABEL_NAMES[label].lower()}:{color};" for label, color in LABEL_COLORS.items()
    ]
    edge = _mix(LABEL_COLORS[Label.UTILITY], "#000000", 0.32)
    declarations.append(f"--label-utility-edge:{edge};")
    return ":root{" + "".join(declarations) + "}\n"


@cache
def stylesheet() -> str:
    """The report CSS: label colour tokens followed by ``templates/style.css``."""
    css = files("trenchtwin.report").joinpath("templates/style.css").read_text(encoding="utf-8")
    return _label_tokens() + css


def _page_rules(running_title: str) -> str:
    """Running footer for printed pages: report title left, page x / y right."""
    box = (
        "font: 500 7.5pt/1 -apple-system, BlinkMacSystemFont, "
        '"SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif; color: #6e6e73;'
    )
    return (
        "@page{"
        f"@bottom-left{{content:{css_string(running_title)};{box}}}"
        f'@bottom-right{{content:counter(page) " / " counter(pages);{box}}}'
        "}\n"
    )


def _masthead(analysis: Analysis, title: str, project: str | None, generated_at: datetime) -> str:
    project_html = f'<p class="project">{esc(project)}</p>' if project else ""
    timestamp = (
        f'<time datetime="{format_iso(generated_at)}">{esc(format_timestamp(generated_at))}</time>'
    )
    meta = (
        f'<span><span class="meta-key">Generated</span> {timestamp}</span>'
        f'<span><span class="meta-key">Version</span> {esc(analysis.version)}</span>'
        f'<span><span class="meta-key">CRS</span> {esc(crs_label(analysis.cloud.crs))}</span>'
    )
    return (
        '<header class="masthead">'
        '<div class="masthead-text">'
        '<p class="eyebrow">TrenchTwin</p>'
        f"<h1>{esc(title)}</h1>{project_html}"
        f'<p class="meta">{meta}</p>'
        "</div>"
        f"{verdict(analysis.status, analysis.qa)}"
        "</header>"
    )


def render_document(
    analysis: Analysis, *, title: str | None, project: str | None, generated_at: datetime
) -> str:
    """Render the full HTML document for ``analysis``."""
    heading = title.strip() if title and title.strip() else DEFAULT_TITLE
    project_name = project.strip() if project and project.strip() else None
    page_title = f"{heading} · {project_name}" if project_name else heading
    renderer_version = str(trenchtwin.__version__)
    head = (
        "<head>"
        '<meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark">'
        f'<meta name="generator" content="TrenchTwin {esc(renderer_version)}">'
        f"<title>{esc(page_title)}</title>"
        f"<style>\n{stylesheet()}{_page_rules(page_title)}</style>"
        "</head>"
    )
    sections = [
        key_figures_section(analysis),
        plan_section(analysis),
        profile_section(analysis),
        cross_sections_section(analysis),
        qa_section(analysis),
        utilities_section(analysis),
    ]
    body = (
        "<body>"
        f"{sprite()}"
        '<div class="page">'
        f"{_masthead(analysis, heading, project_name, generated_at)}"
        f'<main id="main">{"".join(sections)}</main>'
        f"{footer(analysis, renderer_version)}"
        "</div>"
        "</body>"
    )
    return f'<!DOCTYPE html>\n<html lang="en">\n{head}\n{body}\n</html>\n'
