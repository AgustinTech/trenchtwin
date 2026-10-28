"""Self-contained HTML inspection report."""

from __future__ import annotations

import datetime
import html

from trenchtwin.model import Analysis, QACheck, Status, Utility

# ── colour constants ────────────────────────────────────────────────────────
_STATUS_BG: dict[Status, str] = {
    Status.PASS: "#30D158",
    Status.WARN: "#FF9F0A",
    Status.FAIL: "#FF453A",
}
_STATUS_FG: dict[Status, str] = {
    Status.PASS: "#FFFFFF",
    Status.WARN: "#FFFFFF",
    Status.FAIL: "#FFFFFF",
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


def _esc(value: object) -> str:
    return html.escape(str(value))


def _fmt(value: float | None, digits: int = 2, unit: str = "") -> str:
    if value is None:
        return "—"
    s = f"{value:.{digits}f}"
    return f"{s}&nbsp;{unit}" if unit else s


def _status_badge(status: Status, large: bool = False) -> str:
    bg = _STATUS_BG[status]
    label = _STATUS_LABEL[status]
    pad = "6px 14px" if large else "3px 9px"
    font = "13px" if large else "11px"
    return (
        f'<span style="background:{bg};color:#fff;border-radius:999px;'
        f"padding:{pad};font-size:{font};font-weight:600;letter-spacing:.04em;"
        f'white-space:nowrap;">{label}</span>'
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
    W, H = 720, 140
    pad_l, pad_r, pad_t, pad_b = 52, 16, 14, 36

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

    # axis ticks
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
            f'<text x="{tx:.1f}" y="{H - 6}"'
            f' text-anchor="middle" '
            f'font-family="system-ui,-apple-system,sans-serif" font-size="10" '
            f'fill="#6E6E73">{tv:.0f} m</text>'
        )

    n_yticks = 4
    y_tick_vals = [z_lo + i * z_range / (n_yticks - 1) for i in range(n_yticks)]
    y_ticks = ""
    for tv in y_tick_vals:
        ty = sy(tv)
        y_ticks += (
            f'<line x1="{pad_l - 4}" y1="{ty:.1f}" x2="{pad_l + cw}" y2="{ty:.1f}" '
            f'stroke="#F2F2F7" stroke-width="1"/>'
            f'<text x="{pad_l - 7}" y="{ty + 3.5:.1f}"'
            f' text-anchor="end" '
            f'font-family="system-ui,-apple-system,sans-serif" font-size="10" '
            f'fill="#6E6E73">{tv:.2f}</text>'
        )

    # legend
    legend = (
        f'<line x1="{pad_l}" y1="{pad_t - 6}" x2="{pad_l + 20}" y2="{pad_t - 6}" '
        f'stroke="#8E8E93" stroke-width="2"/>'
        f'<text x="{pad_l + 24}" y="{pad_t - 2}" font-family="system-ui,-apple-system,sans-serif" '
        f'font-size="10" fill="#8E8E93">Ground</text>'
        f'<line x1="{pad_l + 80}" y1="{pad_t - 6}" x2="{pad_l + 100}" y2="{pad_t - 6}" '
        f'stroke="#5E5CE6" stroke-width="2"/>'
        f'<text x="{pad_l + 104}" y="{pad_t - 2}" font-family="system-ui,-apple-system,sans-serif" '
        f'font-size="10" fill="#5E5CE6">Floor</text>'
    )

    # floor fill between ground and floor
    area_pts = (
        " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(gx, gy, strict=True))
        + " "
        + " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(reversed(fx), reversed(fy), strict=True))
    )
    area = f'<polygon points="{area_pts}" fill="#5E5CE6" fill-opacity="0.07"/>'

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
        f'<rect width="{W}" height="{H}" fill="#FAFAFA" rx="8"/>'
        f"{y_ticks}{axes}{area}"
        f"{polyline(gx, gy, '#8E8E93', 1.5)}"
        f"{polyline(fx, fy, '#5E5CE6', 2.0)}"
        f"{x_ticks}{legend}"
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
            f'<td style="text-align:right;font-variant-numeric:tabular-nums;">{val_str}</td>'
            f"<td>{_esc(check.limit)}</td>"
            f'<td style="text-align:center;">{_status_badge(check.status)}</td>'
            f'<td style="color:#3A3A3C;">{_esc(check.message)}</td>'
            f"</tr>"
        )
    return (
        '<table class="data-table">'
        "<thead><tr>"
        '<th>Check</th><th style="text-align:right;">Value</th>'
        '<th>Limit</th><th style="text-align:center;">Status</th><th>Note</th>'
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
    )


def _build_utilities_table(utilities: list[Utility]) -> str:
    if not utilities:
        return "<p style='color:#8E8E93;font-style:italic;'>No utilities detected.</p>"
    rows = ""
    for u in utilities:
        rows += (
            f"<tr>"
            f"<td><strong>{_esc(u.id)}</strong></td>"
            f"<td>{_esc(u.kind.capitalize())}</td>"
            f'<td style="text-align:right;">{u.diameter_mm:.0f}&nbsp;mm</td>'
            f'<td style="text-align:right;">{u.cover:.3f}&nbsp;m</td>'
            f'<td style="text-align:right;">{u.station:.2f}&nbsp;m</td>'
            f'<td style="text-align:right;">{u.crossing_angle_deg:.1f}°</td>'
            f'<td style="text-align:right;">{u.confidence:.0%}</td>'
            f"</tr>"
        )
    return (
        '<table class="data-table">'
        "<thead><tr>"
        '<th>ID</th><th>Kind</th><th style="text-align:right;">Diameter</th>'
        '<th style="text-align:right;">Cover</th><th style="text-align:right;">Station</th>'
        '<th style="text-align:right;">Crossing&nbsp;∠</th>'
        '<th style="text-align:right;">Confidence</th>'
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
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
            f'<td style="text-align:right;font-variant-numeric:tabular-nums;">{value}</td>'
            f"</tr>"
        )
    return f'<table class="data-table"><tbody>{rows}</tbody></table>'


# ── CSS ─────────────────────────────────────────────────────────────────────

_CSS = """\
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
html{font-size:15px}
body{
  font-family:system-ui,-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",
    Roboto,"Helvetica Neue",Arial,sans-serif;
  background:#F2F2F7;color:#1C1C1E;line-height:1.55;
  -webkit-font-smoothing:antialiased;
  text-rendering:optimizeLegibility;
  font-feature-settings:"tnum" 1;
}
.page{max-width:840px;margin:40px auto;padding:0 20px 56px;}
/* ── header ── */
.report-header{
  background:#fff;border-radius:16px;
  padding:28px 32px 24px;margin-bottom:16px;
  border:1px solid rgba(0,0,0,.06);
  box-shadow:0 1px 3px rgba(0,0,0,.04);
}
.report-title{
  font-size:24px;font-weight:700;letter-spacing:-.015em;
  color:#1C1C1E;margin-bottom:6px;
}
.report-meta{font-size:13px;color:#6E6E73;display:flex;gap:18px;flex-wrap:wrap;}
.report-meta span{display:flex;align-items:center;gap:6px;}
/* ── metrics strip ── */
.metrics-strip{
  display:flex;flex-wrap:wrap;gap:10px;
  background:#fff;border-radius:14px;
  border:1px solid rgba(0,0,0,.06);
  box-shadow:0 1px 3px rgba(0,0,0,.04);
  padding:16px 20px;margin-bottom:16px;
}
.metric{
  flex:1 1 110px;min-width:110px;
  padding:2px 6px;border-left:2px solid #E5E5EA;
}
.metric-label{
  font-size:10.5px;font-weight:600;letter-spacing:.07em;
  text-transform:uppercase;color:#8E8E93;margin-bottom:2px;
}
.metric-value{
  font-size:17px;font-weight:650;color:#1C1C1E;
  font-variant-numeric:tabular-nums;white-space:nowrap;
}
/* ── cards ── */
.card{
  background:#fff;border-radius:14px;
  border:1px solid rgba(0,0,0,.06);
  box-shadow:0 1px 3px rgba(0,0,0,.04);
  padding:24px 28px;margin-bottom:16px;
}
.card-title{
  font-size:12px;font-weight:650;letter-spacing:.08em;
  text-transform:uppercase;color:#8E8E93;margin-bottom:14px;
}
/* ── tables ── */
.table-wrap{overflow-x:auto;}
.data-table{
  width:100%;border-collapse:collapse;font-size:13.5px;
  font-variant-numeric:tabular-nums;
}
.data-table th{
  text-align:left;font-size:11px;font-weight:600;
  letter-spacing:.06em;text-transform:uppercase;
  color:#8E8E93;padding:8px 10px;
  border-bottom:1px solid #C7C7CC;
}
.data-table td{
  padding:9px 10px;border-bottom:1px solid #E5E5EA;
  vertical-align:middle;
}
.data-table tbody tr:last-child td{border-bottom:none;}
.data-table tbody tr:hover{background:rgba(0,0,0,.025)!important;}
@media screen{
  .data-table thead th{
    position:sticky;top:0;background:#fff;
    box-shadow:0 1px 0 #C7C7CC;z-index:1;
  }
}
.num{text-align:right;font-variant-numeric:tabular-nums;}
/* ── profile figure ── */
.profile-figure svg{width:100%;height:auto;}
/* ── footer ── */
.footer{
  text-align:center;font-size:11px;color:#AEAEB2;
  margin-top:36px;padding-top:16px;border-top:1px solid #E5E5EA;
}
/* ── print ── */
@page{size:A4;margin:14mm 12mm;}
@media print{
  body{background:#fff;font-size:12px;}
  .page{max-width:100%;margin:0;padding:0;}
  .card,.report-header,.metrics-strip{
    border:1px solid #D1D1D6;border-radius:6px;
    box-shadow:none;break-inside:avoid;page-break-inside:avoid;
    margin-bottom:10px;
  }
  .data-table tr{break-inside:avoid;page-break-inside:avoid;}
  .data-table thead{display:table-header-group;}
  .data-table tbody tr:hover{background:none!important;}
  .footer{margin-top:20px;}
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

    # header meta line
    meta_parts = [f"<span>📅 {today}</span>"]
    if project:
        meta_parts.insert(0, f"<span>📁 {_esc(project)}</span>")
    meta_parts.append(f"<span>v{_esc(analysis.version)}</span>")
    meta_parts.append(f"<span>Status&nbsp;{_status_badge(analysis.status, large=True)}</span>")
    meta_html = "".join(meta_parts)

    header_html = (
        f'<div class="report-header">'
        f'<div class="report-title">{_esc(doc_title)}</div>'
        f'<div class="report-meta">{meta_html}</div>'
        f"</div>"
    )

    summary_card = (
        f'<div class="card">'
        f'<div class="card-title">Geometry &amp; Scan Summary</div>'
        f"{_build_summary_table(analysis)}"
        f"</div>"
    )

    qa_card = (
        f'<div class="card">'
        f'<div class="card-title">QA Checks</div>'
        f"{_build_qa_table(analysis.qa)}"
        f"</div>"
    )

    utilities_card = (
        f'<div class="card">'
        f'<div class="card-title">Detected Utilities</div>'
        f"{_build_utilities_table(analysis.utilities)}"
        f"</div>"
    )

    profile_card = (
        f'<div class="card">'
        f'<div class="card-title">Longitudinal Profile</div>'
        f'<div class="profile-figure">{_svg_profile(analysis)}</div>'
        f"</div>"
    )

    warnings_html = ""
    if analysis.warnings:
        items = "".join(f"<li>{_esc(w)}</li>" for w in analysis.warnings)
        warnings_html = (
            f'<div class="card" style="border-left:4px solid #FF9F0A;">'
            f'<div class="card-title" style="color:#FF9F0A;">Warnings</div>'
            f'<ul style="padding-left:18px;font-size:13.5px;color:#3A3A3C;">{items}</ul>'
            f"</div>"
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
        f"{summary_card}\n"
        f"{qa_card}\n"
        f"{utilities_card}\n"
        f"{profile_card}\n"
        f"{warnings_html}\n"
        f"{footer_html}\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


__all__ = ["render_html"]
