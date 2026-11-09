// Pure facts for the sheet panels: rows, pipe pages, checks, the mini plan's
// transform and the section's words. No DOM, no three.js: everything here is
// unit tested under Node (tests/viewer/facts.test.mjs).
//
// Every measured figure carries its ± from core.uncertaintyOf (real values
// when the analysis has them, otherwise the provisional placeholder that
// core documents). Counts, coverage, density, confidence, fit error and the
// coordinate system have no ±.
import {
  fmtFigure, fmtInt, fmtM, fmtPm, fmtQaValue, isNum, num, pipeName, qaSummary, stationRange,
  toStationOffset, trenchModel, uncertaintyOf,
} from './core.js';

/** Crossing angles below this read as "Along the trench" (degrees). */
export const ALONG_DEG = 20;
/** Offsets below this read as "On the centreline" (metres). */
export const CENTRELINE_M = 0.01;
/** Station steps: arrows and prev/next buttons, and with Shift / Page keys. */
export const STEP_M = 0.25;
export const STEP_BIG_M = 1;

const NBSP = '\u00A0';
const STATUS_WORD = { pass: 'Pass', warn: 'Warning', fail: 'Failed' };
/** Unit keys as core.fmtFigure / core.fmtPm take them, and how they print. */
const UNIT_TEXT = { m: 'm', m3: 'm³', deg: '°', '%': '%' };

// ── words ────────────────────────────────────────────────────────────────────

/** "0.25 m left", "0.12 m right" or "On the centreline" (+v is left of the axis). */
export function offsetWords(m) {
  if (!isNum(m)) return '—';
  if (Math.abs(m) < CENTRELINE_M) return 'On the centreline';
  return `${fmtM(Math.abs(m), 2)} ${m > 0 ? 'left' : 'right'}`;
}

/** "Along the trench" below 20°, else "Crosses at 63°"; '' without an angle. */
export function directionWords(deg) {
  if (!isNum(deg)) return '';
  const a = Math.abs(deg);
  return a < ALONG_DEG ? 'Along the trench' : `Crosses at ${Math.round(a)}°`;
}

/** Spoken form of a "± 42 mm" string. */
function pmAria(pm) {
  if (!pm) return '';
  return pm.replace(/^±\s*/, 'plus or minus ')
    .replace(/\smm$/, ' millimetres').replace(/\scm$/, ' centimetres')
    .replace(/\sm³$/, ' cubic metres').replace(/\sm$/, ' metres')
    .replace(/°$/, ' degrees').replace(/\s%$/, ' per cent');
}

const unc = (analysis, key, pipeId = null) => {
  const u = analysis ? uncertaintyOf(analysis, key, pipeId) : null;
  return u && isNum(u.m) ? u : null;
};

/**
 * One figure: value text, ± text and a spoken label. Decimals follow the ±
 * (core.fmtFigure) so no figure claims more precision than it has.
 */
function figure(label, value, u, unit = 'm', fallbackDecimals = 2) {
  if (!isNum(value)) return { label, value: '—', pm: '', aria: `${label}: not available` };
  if (u) {
    const f = fmtFigure(value, u.m, unit);
    return { label, value: f.value, pm: f.pm, aria: `${label}: ${f.aria}`, provisional: !!u.provisional };
  }
  const text = fmtM(value, fallbackDecimals, UNIT_TEXT[unit] ?? unit);
  return { label, value: text, pm: '', aria: `${label}: ${text}` };
}

/** A plain row without ±. */
const plain = (label, value, sub) => ({ label, value, pm: '', ...(sub ? { sub } : {}) });

// ── trench ───────────────────────────────────────────────────────────────────

/**
 * The Trench group: [{label, value, pm, sub?, aria?}]. Rows without data are
 * left out (except Coordinates, which always says what the frame is).
 */
export function trenchRows(summary, analysis, model = null) {
  const g = (analysis && analysis.geometry) || {};
  const c = (analysis && analysis.cloud) || {};
  const m = (summary && summary.metrics) || {};
  const pick = (...vals) => vals.map(num).find(isNum) ?? NaN;
  const rows = [];
  const add = (row) => { if (row.value !== '—') rows.push(row); };

  const length = pick(g.length, m.length_m, model && model.length);
  const dMax = pick(g.depth_max, m.depth_max_m);
  const dMean = pick(g.depth_mean, m.depth_mean_m);
  const dMin = num(g.depth_min);
  add(figure('Length', length, unc(analysis, 'length')));
  add(figure('Max depth', dMax, unc(analysis, 'depthMax')));
  const mean = figure('Mean depth', dMean, unc(analysis, 'depthMean'));
  if (isNum(dMin) && isNum(dMax)) mean.sub = `Range ${fmtM(dMin, 2, '')}–${fmtM(dMax, 2)}`;
  add(mean);
  add(figure('Top width', pick(g.width_top, m.width_top_m), unc(analysis, 'widthTop')));
  add(figure('Bottom width', pick(g.width_bottom, m.width_bottom_m), unc(analysis, 'widthBottom')));
  add(figure('Volume', pick(g.volume, m.volume_m3), unc(analysis, 'volume'), 'm3', 1));
  add(figure('Floor slope', num(g.floor_slope_pct), unc(analysis, 'slope'), '%', 1));

  const wl = num(g.wall_angle_left_deg), wr = num(g.wall_angle_right_deg);
  if (isNum(wl) && isNum(wr)) {
    const u = unc(analysis, 'wallAngle');
    const pm = u ? fmtPm(u.m, 'deg') : '';
    const value = `${Math.round(wl)}° left · ${Math.round(wr)}° right`;
    rows.push({ label: 'Wall angles', value, pm, aria: `Wall angles: ${Math.round(wl)} degrees left, ${Math.round(wr)} degrees right${pm ? `, ${pmAria(pm)}` : ''}`, ...(u ? { provisional: !!u.provisional } : {}) });
  }
  const cov = num(g.floor_coverage);
  if (isNum(cov)) rows.push(plain('Floor coverage', fmtM(cov * 100, 0, '%')));
  const n = pick(summary && summary.n_points, c.n_points);
  if (isNum(n)) rows.push(plain('Points', fmtInt(n)));
  const dens = num(c.density_pts_m2);
  if (isNum(dens)) rows.push(plain('Point density', `${fmtInt(dens)} per m²`));
  const crs = (summary && summary.crs) || c.crs;
  rows.push(plain('Coordinates', crs ? String(crs) : 'Local (not georeferenced)'));
  return rows;
}

/** Footnote under the Trench group (always shown; the ± are estimates). */
export const TRENCH_FOOTNOTE = '± values are estimates from point spacing and fit residuals.';

// ── pipes ────────────────────────────────────────────────────────────────────

function utilityOf(analysis, id) {
  return ((analysis && analysis.utilities) || []).find((u, i) => String(u.id ?? `U${i + 1}`) === id) || null;
}

/** A Pipes list row: {id, name, sub, color, aria}. */
export function pipeRow(pipe, model, analysis) {
  const pipes = model ? model.pipes : [pipe];
  const name = pipeName(pipe, pipes);
  const cover = figure('Cover', pipe.cover, unc(analysis, 'pipe.cover', pipe.id));
  const dir = directionWords(pipe.crossingDeg);
  const coverText = cover.value === '—' ? '' : `Cover ${cover.value}${cover.pm ? ` ${cover.pm}` : ''}`;
  const sub = [coverText, dir].filter(Boolean).join(' · ');
  return {
    id: pipe.id, name, sub, color: pipe.color,
    aria: `${name} pipe${coverText ? `, cover ${cover.aria.replace(/^Cover: /, '')}` : ''}${dir ? `, ${dir.toLowerCase()}` : ''}`,
  };
}

/** Station of the pipe's axis point, from the model when the analysis has none. */
function pipeStation(model, pipe) {
  return isNum(pipe.station) ? pipe.station : toStationOffset(model, pipe.axisPoint).station;
}

/**
 * Nearest other pipe by the analysis' clearance checks
 * (`utility.<a>-<b>.clearance`): {m, other} or null (one pipe, or no check).
 */
export function pipeClearance(model, analysis, id) {
  const checks = (analysis && Array.isArray(analysis.qa)) ? analysis.qa : [];
  let best = null;
  for (const other of model.pipes) {
    if (other.id === id) continue;
    const c = checks.find((q) => q && (q.id === `utility.${id}-${other.id}.clearance` || q.id === `utility.${other.id}-${id}.clearance`));
    if (c && isNum(c.value) && (!best || c.value < best.m)) best = { m: c.value, other };
  }
  return best;
}

/**
 * The pipe page: title, three figures with ±, a one-line summary, detail
 * rows and the checks that concern this pipe. Null when the id is unknown.
 */
export function pipeFacts(model, analysis, id) {
  const pipe = model && model.pipes.find((p) => p.id === id);
  if (!pipe) return null;
  const name = pipeName(pipe, model.pipes);
  const ut = utilityOf(analysis, id) || {};
  const station = pipeStation(model, pipe);
  const dir = directionWords(pipe.crossingDeg);

  const dia = unc(analysis, 'pipe.diameter', id);
  const dMm = isNum(pipe.diameterMm) ? Math.round(pipe.diameterMm) : NaN;
  const diaPm = dia ? fmtPm(dia.m) : '';
  const diameter = isNum(dMm)
    ? { label: 'Diameter', value: `${dMm}${NBSP}mm`, pm: diaPm, aria: `Diameter: ${dMm} millimetres${diaPm ? `, ${pmAria(diaPm)}` : ''}`, ...(dia ? { provisional: !!dia.provisional } : {}) }
    : { label: 'Diameter', value: '—', pm: '', aria: 'Diameter: not available' };
  const cover = figure('Cover', pipe.cover, unc(analysis, 'pipe.cover', id));
  // Invert depth: ground to the bottom of the pipe = cover + outside diameter.
  const invertM = isNum(pipe.cover) && isNum(pipe.diameterMm) ? pipe.cover + pipe.diameterMm / 1000 : NaN;
  const invert = figure('Invert depth', invertM, unc(analysis, 'pipe.invert', id));

  const rows = [];
  if (isNum(station)) rows.push(plain('Station', fmtM(station, 2)));
  const offM = toStationOffset(model, pipe.axisPoint).offset;
  if (isNum(offM)) {
    const u = unc(analysis, 'pipe.offset', id);
    const pm = u && Math.abs(offM) >= CENTRELINE_M ? fmtPm(u.m) : '';
    rows.push({ label: 'Offset from centreline', value: offsetWords(offM), pm, ...(u ? { provisional: !!u.provisional } : {}) });
  }
  if (dir) rows.push(plain('Direction', dir));
  const len = num(ut.visible_length ?? pipe.visibleLength ?? pipe.length);
  if (isNum(len) && len > 0) rows.push(plain('Visible length', fmtM(len, len >= 10 ? 1 : 2)));
  const rmse = num(ut.rmse ?? pipe.rmse);
  if (isNum(rmse)) rows.push(plain('Fit error', rmse < 0.0005 ? `< 1${NBSP}mm` : `${Math.round(rmse * 1000)}${NBSP}mm`, 'RMS distance from the fitted pipe'));
  const inl = num(ut.inliers ?? pipe.inliers);
  if (isNum(inl)) rows.push(plain('Points', fmtInt(inl)));
  const conf = num(ut.confidence ?? pipe.confidence);
  if (isNum(conf)) rows.push(plain('Confidence', `${Math.round(conf * 100)}${NBSP}%`));
  const cl = model.pipes.length > 1 ? pipeClearance(model, analysis, id) : null;
  if (cl) rows.push(plain('Clearance', `${fmtM(cl.m, 2)} to ${pipeName(cl.other, model.pipes)}`));

  const line = [isNum(station) ? `Station ${fmtM(station, 2)}` : '', dir].filter(Boolean).join(' · ');
  return {
    id, name, title: `${name} pipe`, color: pipe.color, station,
    figures: [diameter, cover, invert], line, rows,
    checks: checkRows(analysis, model, { pipeId: id }).rows,
  };
}

/** Spoken summary when a pipe is selected. */
export function pipeAnnouncement(facts) {
  if (!facts) return '';
  const cover = facts.figures[1];
  return `${facts.title}: cover ${cover.value.replace(NBSP, ' ').replace(/ m$/, ' metres')}, at station ${isNum(facts.station) ? facts.station.toFixed(2) : '—'} metres.`;
}

// ── checks ───────────────────────────────────────────────────────────────────

function pipeNames(model) {
  const map = new Map();
  for (const p of model ? model.pipes : []) map.set(p.id, pipeName(p, model.pipes));
  return map;
}

/** Internal pipe ids ("U1") never reach the UI: they become "DN 110". */
function renamePipes(text, names) {
  let out = text;
  // Longest ids first so "U12" is not rewritten as "DN …2".
  for (const id of [...names.keys()].sort((a, b) => b.length - a.length)) {
    out = out.replace(new RegExp(`\\b${id.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'g'), names.get(id));
  }
  return out;
}

function checkTitle(c, names) {
  const pair = /^utility\.(.+)\.clearance$/.exec(c.id);
  if (pair) {
    for (const [a, an] of names) {
      for (const [b, bn] of names) if (a !== b && pair[1] === `${a}-${b}`) return `Clearance ${an} to ${bn}`;
    }
  }
  const cover = /^utility\.(.+)\.cover$/.exec(c.id);
  if (cover && names.has(cover[1])) return `${names.get(cover[1])} cover`;
  if (c.id === 'utilities.detected') return c.value === null ? 'Pipe fitting' : 'Pipes found';
  return renamePipes(c.title, names);
}

function checkMessage(c, names) {
  if (!c.message || c.message === 'OK') return '';
  if (c.id === 'utilities.detected' && c.value !== null) {
    return c.status === 'pass' ? '' : 'None found. Check that the trench is empty, or scan more densely.';
  }
  return renamePipes(c.message, names);
}

/** "≥ 90%" → "≥ 90 %": one spacing for percentages across the sheet. */
function spacePercent(text) {
  return text ? text.replace(/(\d)%/g, `$1${NBSP}%`) : text;
}

/** True when a QA check concerns pipe `id` (its own checks and pairs that include it). */
export function checkConcernsPipe(checkId, id, model) {
  if (checkId.startsWith(`utility.${id}.`)) return true;
  const pair = /^utility\.(.+)\.clearance$/.exec(checkId);
  if (!pair) return false;
  return (model ? model.pipes : []).some((o) => o.id !== id && (pair[1] === `${id}-${o.id}` || pair[1] === `${o.id}-${id}`));
}

/**
 * Checks worst first, each with a status word (never colour alone):
 * {summary: "11 passed · 1 warning", counts, overall, rows, notes}.
 * With `pipeId`, only that pipe's checks.
 */
export function checkRows(analysis, model = null, { pipeId = null } = {}) {
  const m = model || trenchModel(analysis);
  const names = pipeNames(m);
  const qa = qaSummary(analysis && analysis.qa);
  const list = pipeId ? qa.list.filter((c) => checkConcernsPipe(c.id, pipeId, m)) : qa.list;
  const rows = list.map((c) => {
    const limit = c.limit && c.limit !== 'informational' ? `Limit ${spacePercent(c.limit)}` : '';
    const sub = [limit, spacePercent(checkMessage(c, names))].filter(Boolean).join(' · ');
    const value = c.unit === 'count' && isNum(c.value) ? String(Math.round(c.value)) : fmtQaValue(c.value, c.unit);
    return { id: c.id, title: checkTitle(c, names), sub, value: value === '—' ? '' : value, status: c.status, word: STATUS_WORD[c.status] };
  });
  const counts = { pass: 0, warn: 0, fail: 0 };
  for (const r of rows) counts[r.status]++;
  const parts = [];
  if (counts.pass) parts.push(`${counts.pass} passed`);
  if (counts.warn) parts.push(`${counts.warn} warning${counts.warn > 1 ? 's' : ''}`);
  if (counts.fail) parts.push(`${counts.fail} failed`);
  const notes = pipeId ? [] : ((analysis && Array.isArray(analysis.warnings)) ? analysis.warnings : [])
    .filter((w) => typeof w === 'string' && w.trim()).map((w) => renamePipes(w, names));
  return {
    summary: parts.join(' · '), counts, overall: counts.fail ? 'fail' : counts.warn ? 'warn' : 'pass', rows, notes,
  };
}

// ── section ──────────────────────────────────────────────────────────────────

/** Clamp `station + delta` to the trench, rounded to the millimetre (no float drift). */
export function stepStation(station, delta, range) {
  const [lo, hi] = range;
  const s = (isNum(station) ? station : lo) + (isNum(delta) ? delta : 0);
  return Math.round(Math.min(hi, Math.max(lo, s)) * 1000) / 1000;
}

/** Station change for a key on the station slider, or null when the key is not one. */
export function keyStep(key, shift, station, range) {
  const small = shift ? STEP_BIG_M : STEP_M;
  switch (key) {
    case 'ArrowLeft': case 'ArrowDown': return stepStation(station, -small, range);
    case 'ArrowRight': case 'ArrowUp': return stepStation(station, small, range);
    case 'PageDown': return stepStation(station, -STEP_BIG_M, range);
    case 'PageUp': return stepStation(station, STEP_BIG_M, range);
    case 'Home': return range[0];
    case 'End': return range[1];
    default: return null;
  }
}

/** Where the section starts: the first pipe's station, else mid-trench. */
export function defaultStation(model) {
  const range = stationRange(model);
  const first = model.pipes.map((p) => pipeStation(model, p)).find(isNum);
  return stepStation(isNum(first) ? first : (range[0] + range[1]) / 2, 0, range);
}

/** "4.25 m of 10.00 m" for the slider's aria-valuetext. */
export function stationValueText(station, range) {
  return `${fmtM(station, 2)} of ${fmtM(range[1], 2)}`.replace(/\u00A0/g, ' ');
}

export function floorAlignmentNeedsReview(analysis) {
  const checks = Array.isArray(analysis?.qa) ? analysis.qa : [];
  return checks.some((c) => (c?.id === 'geometry.footprint' || c?.id === 'geometry.straight_axis')
    && (c.status === 'warn' || c.status === 'fail'));
}

/** Contiguous ranges for the nearest sampled station's floor evidence. */
export function floorEvidence(analysis) {
  const { stations, floor_observed: observed } = analysis?.geometry?.profile || {};
  if (!Array.isArray(stations) || stations.length < 2 || !Array.isArray(observed)
      || observed.length !== stations.length || !observed.every((v) => typeof v === 'boolean')
      || !stations.every((s, i) => isNum(s) && (i === 0 || s > stations[i - 1]))) return [];

  const approximate = floorAlignmentNeedsReview(analysis);
  const runs = [];
  for (let i = 0; i < stations.length; i++) {
    const status = observed[i] ? (approximate ? 'review' : 'observed') : 'recapture';
    const from = i === 0 ? stations[i] : (stations[i - 1] + stations[i]) / 2;
    const to = i === stations.length - 1 ? stations[i] : (stations[i] + stations[i + 1]) / 2;
    const last = runs.at(-1);
    if (last?.status === status) last.to = to;
    else runs.push({ from, to, status });
  }
  return runs;
}

export function floorEvidenceAt(runs, station) {
  if (!isNum(station)) return null;
  return (runs.find((run) => station < run.to) ?? runs.at(-1))?.status ?? null;
}

/** Centre of the next gap in station order, wrapping at the trench end. */
export function nextFloorGap(runs, station) {
  const gaps = runs.filter((run) => run.status === 'recapture');
  const gap = gaps.find((run) => run.from > station) ?? gaps[0];
  return gap ? (gap.from + gap.to) / 2 : null;
}

/**
 * The four section values with ±: Station (a chosen position, no ±), Depth,
 * Top width, Bottom width at that station.
 */
export function sectionValues(profile, analysis) {
  const p = profile || {};
  return [
    { label: 'Station', value: fmtM(p.station, 2), pm: '' },
    figure('Depth', p.depth, unc(analysis, 'depth')),
    figure('Top width', p.widthTop, unc(analysis, 'widthTop')),
    figure('Bottom width', p.widthBottom, unc(analysis, 'widthBottom')),
  ];
}

/** "Slice ± 2.5 cm · 1 234 points" (the half thickness the section shows). */
export function sliceFootnote(info) {
  if (!info || !isNum(info.halfThickness)) return '';
  const cm = String(Number((info.halfThickness * 100).toFixed(1)));
  const n = isNum(info.count) ? info.count : 0;
  return `Slice ± ${cm}${NBSP}cm · ${fmtInt(n)} point${n === 1 ? '' : 's'}`;
}

/** The section canvas' accessible summary. `pipes` are display names. */
export function sectionSummary(info, pipes = []) {
  const p = (info && info.profile) || {};
  const sp = (v) => fmtM(v, 2).replace(/\u00A0/g, ' ');
  const cut = pipes.length ? `, pipes ${pipes.join(', ')}` : '';
  return `Cross-section at station ${sp(p.station)}: depth ${sp(p.depth)}, top width ${sp(p.widthTop)}, bottom width ${sp(p.widthBottom)}${cut}.`;
}

// ── mini plan ────────────────────────────────────────────────────────────────

/**
 * Top view with the trench axis horizontal (station grows left to right, the
 * left side of the axis up), centred in the box. Along the axis the plan
 * fills the width (it is a scrubber: every pixel is station resolution);
 * across it fills the height, so long trenches are widened and short wide
 * ones narrowed (`ky` differs from `kx`; widened at most 4×).
 * `pad` is a number or {x, y} in pixels.
 */
export function planTransform(model, width, height, pad = 0) {
  const px = typeof pad === 'number' ? pad : (pad.x ?? 0);
  const py = typeof pad === 'number' ? pad : (pad.y ?? 0);
  const [lo, hi] = stationRange(model);
  let half = 0;
  for (const q of model.outline) half = Math.max(half, Math.abs(toStationOffset(model, q).offset));
  for (const p of model.pipes) {
    for (const end of [p.start, p.end]) {
      const so = toStationOffset(model, end);
      if (so.station >= lo && so.station <= hi) half = Math.max(half, Math.abs(so.offset));
    }
  }
  if (!(half > 0)) half = isNum(model.widthTopMean) ? model.widthTopMean / 2 : 0.5;
  const w = Math.max(1, width - 2 * px), hgt = Math.max(1, height - 2 * py);
  const span = Math.max(hi - lo, 1e-6);
  const kx = w / span;
  const ky = Math.min(4 * kx, hgt / (2 * half));
  const x0 = px;
  const cy = py + hgt / 2;
  return {
    k: kx, kx, ky, range: [lo, hi], half,
    x0, x1: x0 + kx * span, cy,
    toX: (s) => x0 + (s - lo) * kx,
    toStation: (x) => lo + (x - x0) / kx,
    toXY: (p) => {
      const so = toStationOffset(model, [p[0], p[1], p[2] ?? 0]);
      return [x0 + (so.station - lo) * kx, cy - so.offset * ky];
    },
  };
}
