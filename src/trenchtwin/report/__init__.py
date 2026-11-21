"""Reports: self-contained HTML inspection report and print-grade PDF as-built report."""

from __future__ import annotations

import datetime
import html
from typing import TYPE_CHECKING

from trenchtwin.model import STATUS_RANK, Analysis, QACheck, Status, Utility, UtilityPart

if TYPE_CHECKING:
    from trenchtwin.georef import Georeference

# ── colour constants ────────────────────────────────────────────────────────
_STATUS_BG: dict[Status, str] = {
    Status.PASS: "#30D158",
    Status.WARN: "#FF9F0A",
    Status.FAIL: "#FF453A",
}
_STATUS_FG: dict[Status, str] = {
    Status.PASS: "#05230F",
    Status.WARN: "#3D2500",
    Status.FAIL: "#3A0500",
}
_STATUS_ROW_BG: dict[Status, str] = {
    Status.PASS: "#F2FFF5",
    Status.WARN: "#FFFBF0",
    Status.FAIL: "#FFF2F0",
}
_STATUS_LABEL: dict[Status, str] = {
    Status.PASS: "PASS",
    Status.WARN: "WARN",
    Status.FAIL: "FAIL",
}
# Dark ink per badge colour keeps ≥4.5:1 contrast on the tinted fills.
_STATUS_INK: dict[Status, str] = {
    Status.PASS: "#05230F",
    Status.WARN: "#3D2500",
    Status.FAIL: "#3A0500",
}
# Dark amber ink for the warnings heading (≥4.5:1 on white).
_AMBER_INK = "#7A4A00"
_ACCENT = "#007AFF"
_GRID = "#8E8E93"


def _esc(value: object) -> str:
    return html.escape(str(value))


def _fmt(value: float | None, digits: int = 2, unit: str = "") -> str:
    if value is None:
        return "—"
    s = f"{value:.{digits}f}"
    return f"{s}&nbsp;{unit}" if unit else s


def _status_badge(status: Status, large: bool = False) -> str:
    bg = _STATUS_BG[status]
    ink = _STATUS_INK[status]
    label = _STATUS_LABEL[status]
    pad = "7px 16px" if large else "3px 10px"
    font = "12px" if large else "11px"
    return (
        f'<span style="background:{bg};color:{ink};border-radius:999px;'
        f"padding:{pad};font-size:{font};font-weight:700;letter-spacing:.06em;"
        f'white-space:nowrap;display:inline-block;">{label}</span>'
    )


# ── SVG longitudinal profile ────────────────────────────────────────────────


def _svg_profile(analysis: Analysis) -> str:
    """Return an inline SVG line chart of ground_z and floor_z vs station."""
    profile = analysis.geometry.profile
    stations = profile.stations
    ground_z = profile.ground_z
    floor_z = profile.floor_z

    if len(stations) < 2:
        return "<p style='color:#8E8E93;font-style:italic;'>No profile data.</p>"

    # viewport
    W, H = 720, 150
    pad_l, pad_r, pad_t, pad_b = 54, 16, 12, 38

    cw = W - pad_l - pad_r
    ch = H - pad_t - pad_b

    s_min, s_max = float(stations.min(axis=0)), float(stations.max(axis=0))
    all_z = list(ground_z) + list(floor_z)
    z_min = min(all_z)
    z_max = max(all_z)
    z_span = z_max - z_min or 1.0
    z_pad = z_span * 0.12
    z_lo = z_min - z_pad
    z_hi = z_max + z_pad
    z_range = z_hi - z_lo

    s_range = s_max - s_min or 1.0

    def sx(s: float) -> float:
        return pad_l + (s - s_min) / s_range * cw

    def sy(z: float) -> float:
        return pad_t + (1.0 - (z - z_lo) / z_range) * ch

    def polyline(xs: list, ys: list, color: str, width: float = 2.0) -> str:
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True))
        return (
            f'<polyline points="{pts}" fill="none" stroke="{color}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    gx = [sx(float(s)) for s in stations]
    gy = [sy(float(z)) for z in ground_z]
    fx = [sx(float(s)) for s in stations]
    fy = [sy(float(z)) for z in floor_z]

    tick_font = (
        'font-family="-apple-system,BlinkMacSystemFont,system-ui,'
        'sans-serif" font-size="12" font-weight="400" '
        'letter-spacing=".01em" fill="#8E8E93"'
    )

    # axis ticks: hairline grid #E5E5EA, footnote-size tertiary-grey labels
    n_xticks = min(6, len(stations))
    x_tick_vals = (
        [s_min + i * s_range / (n_xticks - 1) for i in range(n_xticks)] if n_xticks > 1 else [s_min]
    )
    x_ticks = ""
    for tv in x_tick_vals:
        tx = sx(tv)
        x_ticks += (
            f'<line x1="{tx:.1f}" y1="{pad_t + ch}" x2="{tx:.1f}" y2="{pad_t + ch + 4}" '
            f'stroke="#C7C7CC" stroke-width="1"/>'
            f'<text x="{tx:.1f}" y="{H - 8}"'
            f' text-anchor="middle" {tick_font}>{tv:.0f}&#8202;m</text>'
        )

    n_yticks = 4
    y_tick_vals = [z_lo + i * z_range / (n_yticks - 1) for i in range(n_yticks)]
    y_ticks = ""
    for tv in y_tick_vals:
        ty = sy(tv)
        y_ticks += (
            f'<line x1="{pad_l - 4}" y1="{ty:.1f}" x2="{pad_l + cw}" y2="{ty:.1f}" '
            f'stroke="#E5E5EA" stroke-width="1"/>'
            f'<text x="{pad_l - 7}" y="{ty + 4:.1f}"'
            f' text-anchor="end" {tick_font}>{tv:.2f}</text>'
        )

    # axes
    area_pts = (
        " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(gx, gy, strict=True))
        + " "
        + " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(reversed(fx), reversed(fy), strict=True))
    )
    area = f'<polygon points="{area_pts}" fill="{_ACCENT}" fill-opacity="0.06"/>'

    # axes
    axes = (
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ch}" '
        f'stroke="#C7C7CC" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ch}" x2="{pad_l + cw}" y2="{pad_t + ch}" '
        f'stroke="#C7C7CC" stroke-width="1"/>'
    )

    return (
        f'<svg viewBox="0 0 {W} {H}" width="100%" style="display:block;height:auto;" '
        f'xmlns="http://www.w3.org/2000/svg">'
        f"{y_ticks}{axes}{area}"
        f"{polyline(gx, gy, '#8E8E93', 1.5)}"
        f"{polyline(fx, fy, _ACCENT, 2.0)}"
        f"{x_ticks}"
        f"</svg>"
    )


# ── summary metrics strip ───────────────────────────────────────────────────


def _build_metrics_strip(analysis: Analysis) -> str:
    """Compact key-metrics strip rendered from the analysis."""
    g = analysis.geometry
    n_utils = len(analysis.utilities)

    def metric(label: str, value: str) -> str:
        return (
            f'<div class="metric"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>'
        )

    items = [
        metric("Status", _status_badge(analysis.status)),
        metric("Length", f"{g.length:.2f}&nbsp;m"),
        metric(
            "Depth&nbsp;mean",
            f"{g.depth_mean:.2f}&nbsp;m",
        ),
        metric("Width&nbsp;top", f"{g.width_top:.2f}&nbsp;m"),
        metric("Volume", f"{g.volume:.1f}&nbsp;m³"),
        metric("Utilities", str(n_utils)),
    ]
    return f'<div class="metrics-strip">{"".join(items)}</div>'


# ── section builders ────────────────────────────────────────────────────────


def _section(label: str, title: str, body: str, extra_head: str = "") -> str:
    """Apple-document section: small-caps label + Title3 heading + content."""
    head_extra = f'<span class="section-head-extra">{extra_head}</span>' if extra_head else ""
    return (
        f'<section class="card">'
        f'<div class="section-head">'
        f'<div><div class="section-label">{label}</div>'
        f'<h2 class="section-title">{title}</h2></div>'
        f"{head_extra}"
        f"</div>"
        f"{body}"
        f"</section>"
    )


def _build_qa_table(qa: list[QACheck]) -> str:
    if not qa:
        return "<p style='color:#8E8E93;font-style:italic;'>No QA checks.</p>"
    rows = ""
    for check in qa:
        bg = _STATUS_ROW_BG[check.status]
        val_str = _fmt(check.value, 3, check.unit) if check.value is not None else "—"
        rows += (
            f'<tr style="background:{bg};">'
            f"<td>{_esc(check.title)}</td>"
            f'<td class="num">{val_str}</td>'
            f'<td class="num">{_esc(check.limit)}</td>'
            f'<td style="text-align:center;">{_status_badge(check.status)}</td>'
            f'<td style="color:#3A3A3C;">{_esc(check.message)}</td>'
            f"</tr>"
        )
    return (
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr>"
        '<th>Check</th><th style="text-align:right;">Value</th>'
        '<th style="text-align:right;">Limit</th><th style="text-align:center;">Status</th>'
        "<th>Note</th>"
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table></div>"
    )


def _build_utilities_table(utilities: list[Utility], skipped: bool) -> str:
    if not utilities:
        text = "Pipe fitting was skipped." if skipped else "No utilities detected."
        return f"<p style='color:#8E8E93;font-style:italic;'>{text}</p>"
    rows = ""
    for u in utilities:
        rows += (
            f"<tr>"
            f"<td><strong>{_esc(u.id)}</strong></td>"
            f"<td>{_esc(u.kind.capitalize())}</td>"
            f'<td class="num">{u.diameter_mm:.0f}&nbsp;mm</td>'
            f'<td class="num">{u.cover:.3f}&nbsp;m</td>'
            f'<td class="num">{u.station:.2f}&nbsp;m</td>'
            f'<td class="num">{u.crossing_angle_deg:.1f}°</td>'
            f'<td class="num">{u.confidence:.0%}</td>'
            f"</tr>"
        )
    return (
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr>"
        '<th>ID</th><th>Kind</th><th style="text-align:right;">Diameter</th>'
        '<th style="text-align:right;">Cover</th><th style="text-align:right;">Station</th>'
        '<th style="text-align:right;">Crossing&nbsp;∠</th>'
        '<th style="text-align:right;">Confidence</th>'
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table></div>"
    )


def _build_parts_table(parts: list[UtilityPart]) -> str:
    """Utility parts (boxes around sure utility points no pipe explains), if any."""
    if not parts:
        return ""
    rows = "".join(
        f"<tr>"
        f"<td><strong>{_esc(q.id)}</strong></td>"
        f'<td class="num">{q.station:.2f}&nbsp;m</td>'
        f'<td class="num">{q.cover:.3f}&nbsp;m</td>'
        f'<td class="num">{q.size[0]:.2f} × {q.size[1]:.2f} × {q.size[2]:.2f}&nbsp;m</td>'
        f'<td class="num">{q.points:,}</td>'
        f"</tr>"
        for q in parts
    )
    return (
        "<h3 class='subhead'>Utility parts</h3>"
        "<p class='part-note'>Boxes around points the segmentation network is sure are utility "
        "and that no fitted pipe explains: fittings, valve bodies, structures or pipe "
        "stretches no cylinder fits.</p>"
        '<div class="table-wrap"><table class="data-table">'
        "<thead><tr>"
        '<th>ID</th><th style="text-align:right;">Station</th>'
        '<th style="text-align:right;">Cover</th>'
        '<th style="text-align:right;">Length × width × height</th>'
        '<th style="text-align:right;">Points</th>'
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table></div>"
    )


def _build_summary_table(analysis: Analysis) -> str:
    g = analysis.geometry
    c = analysis.cloud
    rows_data = [
        ("Length", f"{g.length:.2f}&nbsp;m"),
        (
            "Depth (mean / min / max)",
            f"{g.depth_mean:.2f}&nbsp;m / {g.depth_min:.2f}&nbsp;m / {g.depth_max:.2f}&nbsp;m",
        ),
        ("Width top / bottom", f"{g.width_top:.2f}&nbsp;m / {g.width_bottom:.2f}&nbsp;m"),
        ("Volume", f"{g.volume:.2f}&nbsp;m³"),
        ("Floor slope", f"{g.floor_slope_pct:.2f}&nbsp;%"),
        ("Floor roughness", f"{g.floor_roughness:.4f}&nbsp;m"),
        (
            "Wall angle left / right",
            f"{g.wall_angle_left_deg:.1f}° / {g.wall_angle_right_deg:.1f}°",
        ),
        ("Scan density", f"{c.density_pts_m2:.0f}&nbsp;pts/m²"),
        ("Point count (input / used)", f"{c.n_points:,} / {c.n_used:,}"),
        ("Point spacing", f"{c.spacing_m:.4f}&nbsp;m"),
        ("CRS", _esc(c.crs) if c.crs else "—"),
    ]
    rows = ""
    for label, value in rows_data:
        rows += (
            f"<tr>"
            f'<td style="color:#3A3A3C;font-weight:500;white-space:nowrap;">{label}</td>'
            f'<td class="num">{value}</td>'
            f"</tr>"
        )
    return f'<div class="table-wrap"><table class="data-table"><tbody>{rows}</tbody></table></div>'


def _build_georef_section(analysis: Analysis) -> str:
    """Georeferencing section (empty when the scan was not georeferenced).

    Renders :meth:`GeorefFit.summary_rows` and :meth:`GeorefFit.residual_rows`, the
    same plain-text rows any other report format can use.
    """
    fit = analysis.georef
    if fit is None:
        return ""
    summary = "".join(
        f"<tr>"
        f'<td style="color:#3A3A3C;font-weight:500;white-space:nowrap;">{_esc(label)}</td>'
        f'<td class="num">{_esc(value)}</td>'
        f"</tr>"
        for label, value in fit.summary_rows()
    )
    last = len(fit.RESIDUAL_COLUMNS) - 1
    head = "".join(
        f"<th>{_esc(col)}</th>" if i in (0, last) else f'<th class="num">{_esc(col)}</th>'
        for i, col in enumerate(fit.RESIDUAL_COLUMNS)
    )
    body = ""
    for row in fit.residual_rows():
        tint = f' style="background:{_STATUS_ROW_BG[Status.WARN]};"' if row[-1] != "ok" else ""
        cells = f"<td><strong>{_esc(row[0])}</strong></td>"
        cells += "".join(f'<td class="num">{_esc(cell)}</td>' for cell in row[1:-1])
        cells += f"<td>{_esc(row[-1])}</td>"
        body += f"<tr{tint}>{cells}</tr>"
    status = max((c.status for c in fit.qa_checks()), key=STATUS_RANK.__getitem__)
    content = (
        f'<div class="table-wrap"><table class="data-table"><tbody>{summary}</tbody></table></div>'
        '<div class="table-wrap" style="margin-top:16px;"><table class="data-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        '<p style="color:#8E8E93;font-size:12px;margin-top:8px;">'
        "Residual = map position minus transformed scan position. Check = horizontal residual "
        "of the point when the transform is fitted without it (leave-one-out).</p>"
    )
    return _section("Coordinates", "Georeferencing", content, _status_badge(status))


# ── CSS ─────────────────────────────────────────────────────────────────────

_CSS = """\
:root{
  --blue:#007AFF;
  --green:#30D158;--amber:#FF9F0A;--red:#FF453A;
  --ink:#1D1D1F;--ink-2:#3A3A3C;--ink-3:#8E8E93;
  --hairline:#E5E5EA;--hairline-strong:#C7C7CC;--canvas:#FAFAFC;
  --tint-pass:#F2FFF5;--tint-warn:#FFFBF0;--tint-fail:#FFF2F0;
}
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{font-size:15px}
body{
  font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text","SF Pro Display",system-ui,
    "Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  background:var(--canvas);color:var(--ink);line-height:1.5;
  -webkit-font-smoothing:antialiased;
  text-rendering:optimizeLegibility;
  font-feature-settings:"tnum" 1;
  font-variant-numeric:tabular-nums;
}
.page{max-width:760px;margin:48px auto;padding:0 40px 64px;}
/* ── document header: a form, not a card ── */
.report-header{margin-bottom:8px;}
.doc-eyebrow{
  font-size:11px;font-weight:600;letter-spacing:.12em;
  text-transform:uppercase;color:var(--ink-3);
  padding-bottom:14px;border-bottom:1px solid var(--hairline);
}
.doc-eyebrow .doc-eyebrow-brand{color:var(--ink);}
.report-title{
  font-size:28px;font-weight:700;letter-spacing:-.02em;
  color:var(--ink);margin:20px 0 24px;line-height:1.18;
  text-wrap:balance;
}
/* meta grid: clean 2-column definition list with hairline rules */
.report-meta{
  display:grid;grid-template-columns:auto 1fr;row-gap:0;
  border-top:1px solid var(--hairline);
}
.report-meta .meta-row{display:contents;}
.report-meta dt{
  font-size:11px;font-weight:600;letter-spacing:.06em;
  text-transform:uppercase;color:var(--ink-3);
  padding:10px 24px 10px 0;border-bottom:1px solid var(--hairline);
  font-variant-caps:all-small-caps;
  white-space:nowrap;
}
.report-meta dd{
  font-size:13px;color:var(--ink);padding:9px 0;
  border-bottom:1px solid var(--hairline);
  display:flex;align-items:center;
}
.report-meta dt:last-of-type,.report-meta dd:last-of-type{border-bottom:none;}
/* ── metrics strip: hairline-separated, no boxes ── */
.metrics-strip{
  display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));
  padding:18px 0 22px;margin-bottom:20px;
  border-top:1px solid var(--hairline);border-bottom:1px solid var(--hairline);
}
.metric{padding:2px 16px;border-left:1px solid var(--hairline);min-width:0;}
.metric:first-child{border-left:none;padding-left:0;}
.metric-label{
  font-size:11px;font-weight:600;letter-spacing:.06em;
  text-transform:uppercase;color:var(--ink-3);margin-bottom:3px;
}
.metric-value{
  font-size:17px;font-weight:600;color:var(--ink);
  font-variant-numeric:tabular-nums;white-space:nowrap;
}
/* ── sections: hairline separated, never boxed ── */
.card{
  background:none;border:none;box-shadow:none;
  border-top:1px solid var(--hairline);
  padding:26px 0 30px;margin-bottom:0;
}
.section-head{
  display:flex;justify-content:space-between;align-items:flex-end;
  gap:16px;flex-wrap:wrap;margin-bottom:16px;
}
.section-label{
  font-size:11px;font-weight:600;letter-spacing:.06em;
  text-transform:uppercase;color:var(--ink-3);margin-bottom:4px;
  font-variant-caps:all-small-caps;
}
.section-title{
  font-size:20px;font-weight:600;letter-spacing:-.01em;
  color:var(--ink);line-height:1.25;
}
.section-head-extra{padding-bottom:2px;}
.legend{display:flex;gap:16px;font-size:13px;color:var(--ink-3);}
.legend-item{display:inline-flex;align-items:center;gap:6px;}
.legend-swatch{display:inline-block;width:14px;height:2px;border-radius:1px;}
/* ── tables: Apple inset-grouped ── */
.table-wrap{
  overflow-x:auto;border:1px solid var(--hairline);
  border-radius:12px;background:#fff;
}
.data-table{
  width:100%;border-collapse:collapse;font-size:13.5px;
  font-variant-numeric:tabular-nums;
}
.data-table th{
  text-align:left;font-size:11px;font-weight:600;
  letter-spacing:.06em;text-transform:uppercase;
  color:var(--ink-3);padding:10px 14px;
  border-bottom:1px solid var(--hairline-strong);
  background:#FBFBFD;
}
.data-table td{
  padding:12px 14px;border-bottom:1px solid var(--hairline);
  vertical-align:middle;
}
.data-table tbody tr:last-child td{border-bottom:none;}
.data-table tbody tr:hover{background:rgba(0,0,0,.025)!important;}
@media screen{
  .data-table thead th{
    position:sticky;top:0;background:#FBFBFD;
    box-shadow:0 1px 0 var(--hairline-strong);z-index:1;
  }
}
.num{text-align:right;font-variant-numeric:tabular-nums;}
/* ── profile figure ── */
.profile-figure svg{width:100%;height:auto;}
/* ── inline note lists (warnings) ── */
.note-list{padding-left:18px;font-size:13.5px;color:var(--ink-2);}
.subhead{margin:22px 0 4px;font-size:15px;color:var(--ink);}
.part-note{margin:0 0 10px;font-size:13px;color:var(--ink-3);}
/* ── footer ── */
.footer{
  text-align:center;font-size:13px;color:var(--ink-3);
  margin-top:8px;padding:18px 0 0;border-top:1px solid var(--hairline);
}
/* ── print ── */
@page{size:A4;margin:16mm 14mm;}
@media print{
  body{background:#fff;font-size:12px;}
  .page{max-width:100%;margin:0;padding:0;}
  .metrics-strip{break-inside:avoid;page-break-inside:avoid;}
  .card{break-inside:auto;padding:20px 0 24px;}
  .report-title,.section-head{break-after:avoid;page-break-after:avoid;}
  .section-title{break-after:avoid;page-break-after:avoid;}
  .table-wrap{border-radius:6px;break-inside:auto;}
  .data-table tr{break-inside:avoid;page-break-inside:avoid;}
  .data-table thead{display:table-header-group;}
  .data-table tbody tr:hover{background:none!important;}
  .profile-figure{break-inside:avoid;page-break-inside:avoid;}
  .footer{margin-top:4px;break-inside:avoid;page-break-inside:avoid;}
}
"""


# ── main entry point ────────────────────────────────────────────────────────


def render_html(
    analysis: Analysis,
    *,
    title: str | None = None,
    project: str | None = None,
) -> str:
    """Return a single self-contained, printable HTML document."""

    doc_title = title or "TrenchTwin Inspection Report"
    today = datetime.date.today().isoformat()
    now_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    # document header: form-like eyebrow, Large Title, 2-col meta grid
    meta_rows: list[tuple[str, str]] = []
    if project:
        meta_rows.append(("Project", _esc(project)))
    meta_rows.append(("Generated", _esc(today)))
    meta_rows.append(("Pipeline", f"v{_esc(analysis.version)}"))
    meta_rows.append(("QA", _status_badge(analysis.status, large=True)))
    meta_html = "".join(
        f'<div class="meta-row"><dt>{label}</dt><dd>{value}</dd></div>'
        for label, value in meta_rows
    )

    header_html = (
        f'<header class="report-header">'
        f'<div class="doc-eyebrow">'
        f'<span class="doc-eyebrow-brand">TrenchTwin</span>'
        f"&nbsp;·&nbsp;Inspection&nbsp;Report"
        f"</div>"
        f'<h1 class="report-title">{_esc(doc_title)}</h1>'
        f'<dl class="report-meta">{meta_html}</dl>'
        f"</header>"
    )

    summary_section = _section("Geometry &amp; Scan", "Summary", _build_summary_table(analysis))
    summary_section += _build_georef_section(analysis)
    qa_section = _section("Quality Assurance", "QA Checks", _build_qa_table(analysis.qa))
    utilities_section = _section(
        "Subsurface",
        "Detected Utilities",
        _build_utilities_table(analysis.utilities, analysis.pipe_fitting_skipped)
        + _build_parts_table(analysis.utility_parts),
    )
    profile_section = _section(
        "Longitudinal Profile",
        "Ground &amp; Floor Elevation",
        f'<div class="profile-figure">{_svg_profile(analysis)}</div>',
        extra_head=(
            f'<span class="legend">'
            f'<span class="legend-item"><span class="legend-swatch" '
            f'style="background:#8E8E93;"></span>Ground</span>'
            f'<span class="legend-item"><span class="legend-swatch" '
            f'style="background:{_ACCENT};"></span>Floor</span>'
            f"</span>"
        ),
    )

    warnings_html = ""
    if analysis.warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in analysis.warnings)
        warnings_html = (
            f'<section class="card" style="border-top-color:#FF9F0A;">'
            f'<div class="section-head"><div>'
            f'<div class="section-label" style="color:{_AMBER_INK};">Attention</div>'
            f'<h2 class="section-title" style="color:{_AMBER_INK};">Warnings</h2>'
            f"</div></div>"
            f'<ul class="note-list">{items}</ul>'
            f"</section>"
        )

    footer_html = (
        f'<div class="footer">Generated {now_ts} · TrenchTwin {_esc(analysis.version)}</div>'
    )

    return (
        "<!DOCTYPE html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        f"<meta charset='UTF-8'/>\n"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'/>\n"
        f"<title>{_esc(doc_title)}</title>\n"
        f"<style>{_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        "<div class='page'>\n"
        f"{header_html}\n"
        f"{_build_metrics_strip(analysis)}\n"
        f"{summary_section}\n"
        f"{qa_section}\n"
        f"{utilities_section}\n"
        f"{profile_section}\n"
        f"{warnings_html}\n"
        f"{footer_html}\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def render_pdf(
    analysis: Analysis,
    *,
    title: str | None = None,
    georef: Georeference | None = None,
    generated_at: datetime.datetime | None = None,
) -> bytes:
    """Return the print-grade PDF as-built report (A4) as bytes.

    See :func:`trenchtwin.report._pdf.render_pdf` for the arguments. reportlab is imported
    on the first call, so importing this package stays cheap.
    """
    from trenchtwin.report._pdf import render_pdf as _render_pdf

    return _render_pdf(analysis, title=title, georef=georef, generated_at=generated_at)


__all__ = ["render_html", "render_pdf"]
