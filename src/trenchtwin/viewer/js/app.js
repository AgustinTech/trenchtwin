// TrenchTwin viewer: scan list, upload, analysis panels, 3D view, measuring
// and cross-sections. Talks only to the local API (docs/api.md).
import {
  DEFAULT_LIMITS, LABELS, apiErrorMessage, classColors, crosshairVisible, fileSuffix, fmtBytes, fmtCm, fmtInt, fmtM, fmtQaValue,
  groupByLabel, heightColors, isNum, measureBetween, parsePointBuffer, profileAt, qaSummary,
  robustRange, scanNameFromFile, stationOffsetArrays, stationRange, toStationOffset, trenchModel,
  validateUpload,
} from './core.js';
import { SectionView } from './section.js';

const $ = (id) => document.getElementById(id);
const ID_RE = /^[0-9a-f]{10}$/;
const MAX_POINTS = 1_000_000;
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const narrow = window.matchMedia('(max-width: 760px)');
let keyboardModality = false; // last input was a key, not a pointer (see positionCrosshair)

/** Element builder: text always goes through textContent (scan names are user data). */
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k === 'html') el.innerHTML = v; // only ever used with static SVG markup below
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children) if (c != null) el.append(c);
  return el;
}

const ICONS = {
  download: '<svg width="12" height="12" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M8 2.5v8m0 0 3-3m-3 3-3-3M3 13.5h10" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  pass: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="currentColor" opacity=".18"/><path d="m4.8 8.2 2.1 2.1 4.3-4.6" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  warn: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="currentColor" opacity=".18"/><path d="M8 4.4v4.4" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/><circle cx="8" cy="11.4" r="1.1" fill="currentColor"/></svg>',
  fail: '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7" fill="currentColor" opacity=".18"/><path d="m5.6 5.6 4.8 4.8m0-4.8-4.8 4.8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>',
  close: '<svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="m3 3 6 6m0-6-6 6" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>',
  trench: '<svg width="96" height="60" viewBox="0 0 96 60" fill="none" aria-hidden="true"><path d="M18 12 V44 M18 44 Q48 56 78 44 M78 44 V12" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" opacity=".45"/><path d="M18 12 Q48 2 78 12" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" opacity=".2" stroke-dasharray="1 5"/><path d="M30 40 Q48 46 66 40" stroke="#0A84FF" stroke-width="2.4" stroke-linecap="round"/><circle cx="30" cy="40" r="2" fill="#FF9F0A"/></svg>',
};

// ── state ────────────────────────────────────────────────────────────────────
const state = {
  limits: { ...DEFAULT_LIMITS },
  scans: [],
  currentId: null,
  token: 0,
  abort: null,
  meta: null,
  model: null,
  cloud: null, // grouped by label, centred
  centre: [0, 0, 0],
  so: null, // per-point station/offset
  labelVisible: new Map(),
  layers: { outline: true, pipes: true, grid: true },
  colorMode: 'class',
  tool: null, // 'measure' | null
  sectionOpen: false,
  station: NaN,
  measure: { pending: null, hover: null, items: [], seq: 0 },
  upload: null,
  pollTimer: null,
};

// ── small UI services ───────────────────────────────────────────────────────
function announce(text) {
  const el = $('sr-status');
  el.textContent = '';
  // Re-set on the next frame so screen readers announce repeated messages.
  requestAnimationFrame(() => { el.textContent = text; });
}

function toast(message, kind = 'info', ms = 5000) {
  const el = h('div', { class: `toast ${kind}`, role: kind === 'error' ? 'alert' : null },
    h('span', { text: message }),
    h('button', { type: 'button', class: 'toast-x', 'aria-label': 'Dismiss', html: ICONS.close, onclick: () => dismiss() }));
  const dismiss = () => { el.classList.add('leaving'); setTimeout(() => el.remove(), reducedMotion.matches ? 0 : 260); };
  $('toasts').append(el);
  while ($('toasts').children.length > 3) $('toasts').firstElementChild.remove();
  if (ms) setTimeout(dismiss, ms);
}

/** One activity card for long operations: upload, analysis, download. */
const activity = {
  show({ title, detail = '', progress = null, kind = 'busy', onCancel = null }) {
    const el = $('activity');
    el.hidden = false;
    el.dataset.kind = kind;
    el.setAttribute('role', kind === 'error' ? 'alert' : 'status');
    $('act-title').textContent = title;
    $('act-detail').textContent = detail;
    const bar = $('act-bar');
    bar.hidden = kind === 'error';
    bar.classList.toggle('indeterminate', progress == null);
    $('act-fill').style.width = progress == null ? '' : `${Math.round(progress * 100)}%`;
    bar.setAttribute('aria-valuenow', progress == null ? '' : String(Math.round(progress * 100)));
    const cancel = $('act-cancel');
    cancel.hidden = !onCancel;
    cancel.onclick = onCancel;
    $('act-dismiss').hidden = kind !== 'error';
    layoutChanged();
  },
  hide() { $('activity').hidden = true; layoutChanged(); },
};
$('act-dismiss').addEventListener('click', () => activity.hide());

function setOverlay(title, text, { error = false, actions = [] } = {}) {
  const ov = $('overlay');
  if (!title) { ov.hidden = true; return; }
  ov.hidden = false;
  ov.classList.toggle('error', error);
  $('overlay-title').textContent = title;
  $('overlay-text').textContent = text || '';
  const box = $('overlay-actions');
  box.replaceChildren(...actions.map(([label, fn, primary]) =>
    h('button', { type: 'button', class: `btn${primary ? ' btn-primary' : ''}`, text: label, onclick: fn })));
}

async function api(path, { signal, method = 'GET', body } = {}) {
  let resp;
  try {
    resp = await fetch(path, {
      method, signal,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw new Error(apiErrorMessage(0, null));
  }
  if (!resp.ok) throw new Error(apiErrorMessage(resp.status, await resp.text().catch(() => '')));
  try { return await resp.json(); }
  catch { throw new Error('The server sent data the viewer could not read.'); }
}

// ── 3D scene (WebGL may be missing) ─────────────────────────────────────────
let scene = null;
let section = null;
try {
  const { TrenchScene } = await import('./scene.js');
  scene = new TrenchScene($('gl'), $('labels'));
  scene.setReducedMotion(reducedMotion.matches);
} catch (err) {
  console.warn('3D view unavailable:', err);
  setOverlay('3D view unavailable', 'This browser could not start WebGL. Analysis results and exports below still work; try another browser or enable hardware acceleration for the 3D view.', { error: true });
}
section = new SectionView($('section-canvas'));

// ── theme ────────────────────────────────────────────────────────────────────
function applyTheme(name) {
  document.documentElement.dataset.theme = name;
  document.documentElement.style.colorScheme = name;
  document.querySelector('meta[name="theme-color"]').content = name === 'dark' ? '#1C1C1E' : '#FAFAFC';
  $('seg-dark').setAttribute('aria-pressed', String(name === 'dark'));
  $('seg-light').setAttribute('aria-pressed', String(name === 'light'));
  scene?.setTheme(name);
  section.setTheme(getComputedStyle(document.documentElement));
}
function setTheme(name) {
  applyTheme(name);
  try { localStorage.setItem('tt-theme', name); } catch { /* private mode: not persisted */ }
}
$('seg-dark').addEventListener('click', () => setTheme('dark'));
$('seg-light').addEventListener('click', () => setTheme('light'));
applyTheme(document.documentElement.dataset.theme === 'light' ? 'light' : 'dark');
reducedMotion.addEventListener('change', () => scene?.setReducedMotion(reducedMotion.matches));

// ── layout: keep the trench framed in the part of the canvas you can see ────
function layoutChanged() {
  if (!scene) return;
  const vw = window.innerWidth, vh = window.innerHeight;
  let right = 0, bottom = 0;
  const panel = $('panel').getBoundingClientRect();
  if (narrow.matches) {
    bottom = vh - panel.top;
  } else {
    right = vw - panel.left;
  }
  const card = $('section-card');
  if (!card.hidden) bottom = Math.max(bottom, vh - card.getBoundingClientRect().top);
  scene.setOcclusion(Math.round(right), Math.round(bottom));
  positionCrosshair();
}
new ResizeObserver(layoutChanged).observe($('panel'));
new ResizeObserver(layoutChanged).observe($('section-card'));
window.addEventListener('resize', layoutChanged);
narrow.addEventListener('change', () => { setSheet('peek'); layoutChanged(); });

// Bottom sheet (phone): collapsed / peek / full.
function setSheet(mode) {
  const panel = $('panel');
  panel.dataset.sheet = mode;
  $('sheet-handle').setAttribute('aria-expanded', String(mode !== 'collapsed'));
  $('sheet-handle').setAttribute('aria-label', mode === 'full' ? 'Collapse scan panel' : 'Expand scan panel');
}
$('sheet-handle').addEventListener('click', () => {
  const m = $('panel').dataset.sheet;
  setSheet(m === 'collapsed' ? 'peek' : m === 'peek' ? 'full' : 'collapsed');
});
setSheet('peek');

// ── scan list ────────────────────────────────────────────────────────────────
const STATUS_TEXT = { pass: 'Pass', warn: 'Warn', fail: 'Fail', processing: 'Analysing', queued: 'Queued', failed: 'Failed', done: 'Done' };

function badge(status) {
  const known = status in STATUS_TEXT ? status : 'processing';
  const cls = known === 'failed' ? 'fail' : known === 'done' ? 'pass' : known === 'queued' ? 'processing' : known;
  return h('span', { class: `badge badge-${cls}` }, h('span', { class: 'badge-dot', 'aria-hidden': 'true' }), STATUS_TEXT[known]);
}

function scanStatus(meta) { return meta.status === 'done' ? meta.qa_status || 'done' : meta.status; }

function renderScanList() {
  const list = $('scan-list');
  if (!state.scans.length) {
    list.replaceChildren(h('div', { class: 'empty-state' },
      h('div', { class: 'empty-art', html: ICONS.trench }),
      h('h3', { text: 'No scans yet' }),
      h('p', { text: `Drop a point cloud (${state.limits.formats.map((f) => f.slice(1).toUpperCase()).join(', ')}) anywhere on this page, or try the synthetic demo.` }),
      h('div', { class: 'empty-actions' },
        h('button', { type: 'button', class: 'btn btn-primary', text: 'Upload Scan…', onclick: openFilePicker }),
        h('button', { type: 'button', class: 'btn', id: 'btn-demo', text: 'Create Demo Scan', onclick: createDemoScan }))));
    return;
  }
  list.replaceChildren(...state.scans.map((meta) => {
    const m = meta.metrics;
    const sub = m ? `${fmtM(m.length_m, 1)} · ${m.utilities} ${m.utilities === 1 ? 'pipe' : 'pipes'}` : meta.status === 'failed' ? 'Analysis failed' : fmtInt(meta.n_points) + ' pts';
    // The list item wraps the button: a role on the button itself would hide that it is one.
    return h('div', { role: 'listitem' }, h('button', {
      type: 'button', class: 'scan-item', 'data-scan-id': meta.id,
      'aria-current': meta.id === state.currentId ? 'true' : null,
      onclick: () => selectScan(meta.id),
    },
    h('span', { class: 'scan-name', text: meta.name || meta.id }),
    h('span', { class: 'scan-sub' }, h('span', { class: 'scan-meta', text: sub }), badge(scanStatus(meta)))));
  }));
}

async function loadScans() {
  try {
    state.scans = await api('/api/scans');
  } catch (err) {
    $('scan-list').replaceChildren(h('div', { class: 'empty-state' },
      h('div', { class: 'empty-art', html: ICONS.trench }),
      h('h3', { text: 'Can’t reach the server' }),
      h('p', { text: err.message }),
      h('div', { class: 'empty-actions' }, h('button', { type: 'button', class: 'btn btn-primary', text: 'Try Again', onclick: loadScans }))));
    return false;
  }
  renderScanList();
  return true;
}

function upsertScan(meta) {
  const i = state.scans.findIndex((s) => s.id === meta.id);
  const slim = { ...meta };
  delete slim.analysis;
  if (i >= 0) state.scans[i] = slim; else state.scans.unshift(slim);
  renderScanList();
}

async function createDemoScan() {
  const btn = $('btn-demo');
  if (btn) { btn.disabled = true; btn.textContent = 'Creating…'; }
  try {
    const meta = await api('/api/scans/demo', { method: 'POST', body: { scenario: 'basic' } });
    upsertScan(meta);
    selectScan(meta.id);
  } catch (err) {
    toast(`Could not create the demo scan: ${err.message}`, 'error');
    if (btn) { btn.disabled = false; btn.textContent = 'Create Demo Scan'; }
  }
}

// ── selecting / loading a scan ──────────────────────────────────────────────
function clearPoll() { if (state.pollTimer) { clearTimeout(state.pollTimer); state.pollTimer = null; } }

async function selectScan(id) {
  if (!ID_RE.test(id)) return;
  clearPoll();
  state.abort?.abort();
  const abort = new AbortController();
  state.abort = abort;
  const token = ++state.token;
  state.currentId = id;
  try { history.replaceState(null, '', `#${id}`); } catch { /* sandboxed iframe */ }
  renderScanList();
  resetScanView();
  let meta;
  try {
    meta = await api(`/api/scans/${id}`, { signal: abort.signal });
  } catch (err) {
    if (err.name === 'AbortError' || token !== state.token) return;
    setOverlay('Couldn’t open this scan', err.message, { error: true });
    return;
  }
  if (token !== state.token) return;
  upsertScan(meta);
  state.meta = meta;
  $('sheet-title').textContent = meta.name || meta.id;
  if (meta.status === 'done') {
    await showAnalysed(meta, token, abort.signal);
  } else if (meta.status === 'failed') {
    activity.hide();
    setOverlay('Analysis failed', meta.error || 'The analysis stopped without a message.', {
      error: true, actions: [['Upload Another Scan…', openFilePicker, true]],
    });
  } else {
    setOverlay(null);
    poll(id, token, performance.now());
  }
}

function poll(id, token, started) {
  const elapsed = (performance.now() - started) / 1000;
  const name = state.meta?.name || 'scan';
  activity.show({ title: `Analysing “${name}”`, detail: `${fmtInt(state.meta?.n_points)} points · ${elapsed.toFixed(0)} s` });
  state.pollTimer = setTimeout(async () => {
    if (token !== state.token) return;
    let meta;
    try { meta = await api(`/api/scans/${id}`); } catch { meta = null; } // transient: keep polling
    if (token !== state.token) return;
    if (meta && meta.status !== 'processing' && meta.status !== 'queued') {
      upsertScan(meta);
      selectScan(id);
      return;
    }
    poll(id, token, started);
  }, elapsed < 10 ? 500 : 1000);
}

/** Download the point buffer with progress (Content-Length is set by the API). */
async function fetchPoints(id, signal, onProgress) {
  const resp = await fetch(`/api/scans/${id}/points?max_points=${MAX_POINTS}`, { signal });
  if (!resp.ok) throw new Error(apiErrorMessage(resp.status, await resp.text().catch(() => '')));
  const total = Number(resp.headers.get('Content-Length')) || 0;
  if (!resp.body) return { buffer: await resp.arrayBuffer(), totalPoints: Number(resp.headers.get('X-Total-Points')) };
  const reader = resp.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress(received, total);
  }
  const out = new Uint8Array(received);
  let o = 0;
  for (const c of chunks) { out.set(c, o); o += c.byteLength; }
  return { buffer: out.buffer, totalPoints: Number(resp.headers.get('X-Total-Points')) };
}

async function showAnalysed(meta, token, signal) {
  const analysis = meta.analysis || null;
  state.model = trenchModel(analysis);
  renderAnalysis(meta, analysis);
  setOverlay(null);
  if (narrow.matches) {
    // Phone: the sheet is short, so bring the results (not the scan list) into view.
    const body = $('panel-body');
    body.scrollTop += $('sec-analysis').getBoundingClientRect().top - body.getBoundingClientRect().top;
  }
  if (!scene) { activity.hide(); return; }
  const t0 = performance.now();
  let pts;
  try {
    activity.show({ title: 'Loading points', detail: '', progress: 0 });
    pts = await fetchPoints(meta.id, signal, (got, total) => {
      if (token !== state.token) return;
      activity.show({ title: 'Loading points', detail: total ? `${fmtBytes(got)} of ${fmtBytes(total)}` : fmtBytes(got), progress: total ? got / total : null });
    });
  } catch (err) {
    if (err.name === 'AbortError' || token !== state.token) return;
    activity.show({ title: 'Couldn’t load the points', detail: err.message, kind: 'error' });
    return;
  }
  if (token !== state.token) return;
  let cloud;
  try { cloud = parsePointBuffer(pts.buffer); } catch (err) {
    activity.show({ title: 'Couldn’t read the points', detail: err.message, kind: 'error' });
    return;
  }
  buildCloud(cloud, analysis);
  activity.hide();
  state.loadMs = performance.now() - t0;
  const shown = cloud.n < pts.totalPoints ? ` (${fmtInt(cloud.n)} of ${fmtInt(pts.totalPoints)} shown)` : '';
  announce(`${meta.name} loaded${shown}. QA ${meta.qa_status || ''}.`);
  if (shown) toast(`Large scan: showing an even subset of ${fmtInt(cloud.n)} of ${fmtInt(pts.totalPoints)} points. Measurements and exports use all points.`, 'info', 7000);
}

function buildCloud(cloud, analysis) {
  const model = state.model;
  // Centre on the trench frame when known (float32-safe, and the camera orbits the trench).
  let centre;
  if (model) centre = model.origin.slice();
  else {
    centre = [0, 1, 2].map((a) => { const [lo, hi] = robustRange(cloud.positions, a, 0.01, 0.99); return (lo + hi) / 2; });
  }
  const grouped = groupByLabel(cloud, centre);
  const [zLo, zHi] = robustRange(grouped.positions, 2, 0.01, 0.99);
  const colorSets = { class: classColors(grouped.labels), height: heightColors(grouped.positions, zLo, zHi) };
  if (grouped.rgb) colorSets.rgb = grouped.rgb;
  state.cloud = grouped;
  state.centre = centre;
  state.heightRange = [zLo + centre[2], zHi + centre[2]];
  state.zOffset = analysis?.cloud?.offset?.[2] ?? 0;
  state.so = model ? stationOffsetArrays(model, grouped.positions, centre) : null;
  state.labelVisible = new Map(grouped.runs.map((r) => [r.label, true]));
  if (state.colorMode === 'rgb' && !colorSets.rgb) state.colorMode = 'class';
  scene.setCloud(grouped, colorSets, centre);
  scene.setColorMode(state.colorMode);
  scene.setPointSize(Number($('pt-size').value));
  scene.setOverlays(model);
  for (const [k, v] of Object.entries(state.layers)) scene.setLayerVisible(k, v);

  // Fit on a robust sample of the cloud (outliers must not drive framing) plus the overlays.
  const ranges = [0, 1, 2].map((a) => robustRange(grouped.positions, a, 0.005, 0.995));
  const fit = [];
  const step = Math.max(1, Math.floor(grouped.n / 3000));
  for (let i = 0; i < grouped.n; i += step) {
    const x = grouped.positions[i * 3], y = grouped.positions[i * 3 + 1], z = grouped.positions[i * 3 + 2];
    if (x < ranges[0][0] || x > ranges[0][1] || y < ranges[1][0] || y > ranges[1][1] || z < ranges[2][0] || z > ranges[2][1]) continue;
    fit.push(scene.vec(x, y, z));
  }
  if (model) {
    model.outline.forEach((p) => fit.push(scene.local(p)));
    model.pipes.forEach((p) => fit.push(scene.local(p.start), scene.local(p.end)));
  }
  const radius = 0.5 * Math.hypot(ranges[0][1] - ranges[0][0], ranges[1][1] - ranges[1][0], ranges[2][1] - ranges[2][0]);
  scene.setFitPoints(fit, radius, model ? model.u : null);
  scene.rebuildGrid();
  layoutChanged();
  scene.frame('home');
  renderLegend();
  renderColorModes();
  $('sec-display').hidden = false;
  $('tool-section').disabled = !model;
  $('tool-measure').disabled = false;
  if (state.sectionOpen) openSection(state.station);
}

function resetScanView() {
  setTool(null);
  closeSection({ silent: true });
  clearMeasurements();
  state.model = null;
  state.cloud = null;
  state.so = null;
  scene?.clearScan();
  for (const id of ['sec-analysis', 'sec-qa', 'sec-display', 'sec-exports']) $(id).hidden = true;
  $('tool-section').disabled = true;
  $('tool-measure').disabled = true;
}

// ── analysis panels ─────────────────────────────────────────────────────────
function metricTile(label, value, sub) {
  return h('div', { class: 'tile' }, h('div', { class: 'tile-label', text: label }), h('div', { class: 'tile-value', text: value }),
    sub ? h('div', { class: 'tile-sub', text: sub }) : null);
}

function row(label, value) {
  return h('div', { class: 'row' }, h('dt', { text: label }), h('dd', { text: value }));
}

function renderAnalysis(meta, a) {
  $('sec-analysis').hidden = false;
  $('info-title').textContent = meta.name || meta.id;
  $('info-badge').replaceChildren(badge(meta.qa_status || 'done'));
  const g = (a && a.geometry) || {};
  const m = meta.metrics || {};
  $('tiles').replaceChildren(
    metricTile('Length', fmtM(g.length ?? m.length_m)),
    metricTile('Depth', fmtM(g.depth_mean ?? m.depth_mean_m), isNum(g.depth_min) ? `${fmtM(g.depth_min, 2, '')}–${fmtM(g.depth_max)}` : null),
    metricTile('Width', fmtM(g.width_bottom ?? m.width_bottom_m), isNum(g.width_top) ? `top ${fmtM(g.width_top)}` : 'bottom'),
    metricTile('Volume', fmtM(g.volume ?? m.volume_m3, 2, 'm³')),
  );
  const c = (a && a.cloud) || {};
  $('details').replaceChildren(
    row('Floor slope', fmtM(g.floor_slope_pct, 2, '%')),
    row('Walls', isNum(g.wall_angle_left_deg) ? `${fmtM(g.wall_angle_left_deg, 0, '°')} / ${fmtM(g.wall_angle_right_deg, 0, '°')}` : '—'),
    row('Floor coverage', isNum(g.floor_coverage) ? fmtM(g.floor_coverage * 100, 0, '%') : '—'),
    row('Points', fmtInt(meta.n_points)),
    row('Density', isNum(c.density_pts_m2) ? `${fmtInt(c.density_pts_m2)} pts/m²` : '—'),
    row('CRS', meta.crs || c.crs || 'Local (not georeferenced)'),
  );

  // Utilities: each opens the section at the pipe and centres the view on it.
  const model = state.model;
  const list = $('pipes');
  list.replaceChildren();
  $('pipes-empty').hidden = !!(model && model.pipes.length);
  for (const p of model ? model.pipes : []) {
    const angle = isNum(p.crossingDeg) ? (p.crossingDeg < 20 ? 'along trench' : `crossing ${fmtM(p.crossingDeg, 0, '°')}`) : '';
    list.append(h('li', {}, h('button', {
      type: 'button', class: 'pipe-item',
      'aria-label': `${p.id}, DN ${Math.round(p.diameterMm)}, cover ${fmtM(p.cover)}. Show in cross-section`,
      onclick: () => showPipe(p),
    },
    h('span', { class: 'swatch', style: `--c:${p.color}`, 'aria-hidden': 'true' }),
    h('span', { class: 'pipe-main' }, h('b', { text: `${p.id} · DN ${Math.round(p.diameterMm)}` }), h('span', { text: angle })),
    h('span', { class: 'pipe-sub' }, h('span', { text: `cover ${fmtM(p.cover)}` }), h('span', { text: `st. ${fmtM(p.station)}` })))));
  }

  // QA: worst first, status shape + colour + word (never colour alone).
  const qa = qaSummary(a && a.qa);
  $('sec-qa').hidden = false;
  $('qa-counts').replaceChildren(...['fail', 'warn', 'pass'].filter((s) => qa.counts[s]).map((s) =>
    h('span', { class: `count count-${s}` }, h('b', { text: String(qa.counts[s]) }), ` ${STATUS_TEXT[s].toLowerCase()}`)));
  $('qa-list').replaceChildren(...qa.list.map((c) => h('li', { class: `qa qa-${c.status}` },
    h('span', { class: 'qa-icon', html: ICONS[c.status] }),
    h('span', { class: 'qa-body' },
      h('span', { class: 'qa-title' }, h('span', { text: c.title }), h('span', { class: 'visually-hidden', text: `: ${STATUS_TEXT[c.status]}.` })),
      h('span', { class: 'qa-meta', text: [c.limit ? `limit ${c.limit}` : '', c.message && c.message !== 'OK' ? c.message : ''].filter(Boolean).join(' · ') })),
    h('span', { class: 'qa-value', text: fmtQaValue(c.value, c.unit) }))));
  if (!qa.list.length) $('qa-list').replaceChildren(h('li', { class: 'muted', text: 'No QA checks in this analysis.' }));
  const warnings = (a && Array.isArray(a.warnings) ? a.warnings : []).filter((w) => typeof w === 'string');
  $('qa-warnings').replaceChildren(...warnings.map((w) => h('li', { text: w })));
  $('qa-warnings').hidden = !warnings.length;

  renderExports(meta);
}

const EXPORTS = [
  ['report.html', 'Report', 'HTML'], ['drawing.dxf', 'Drawing', 'DXF'], ['trench.geojson', 'Map', 'GeoJSON'],
  ['analysis.json', 'Analysis', 'JSON'], ['sections.csv', 'Sections', 'CSV'], ['profile.csv', 'Profile', 'CSV'],
  ['utilities.csv', 'Utilities', 'CSV'], ['classified.ply', 'Classified cloud', 'PLY'],
];
function renderExports(meta) {
  $('sec-exports').hidden = false;
  $('dl-grid').replaceChildren(...EXPORTS.map(([name, label, fmt]) => h('a', {
    class: 'dl', href: `/api/scans/${meta.id}/exports/${name}`, download: '',
    'aria-label': `Download ${label} (${fmt})`,
  }, h('span', { class: 'dl-icon', html: ICONS.download }), h('span', { class: 'dl-label', text: label }), h('span', { class: 'dl-fmt', text: fmt }))));
}

// ── legend, colour modes, layers ─────────────────────────────────────────────
function visibleLabels() { return [...state.labelVisible.keys()].sort((a, b) => a - b); }

function renderLegend() {
  const legend = $('legend');
  const runs = state.cloud ? state.cloud.runs : [];
  legend.replaceChildren(...runs.map((r, i) => {
    const info = LABELS[r.label] || { name: `Class ${r.label}`, hex: '#8E8E93' };
    return h('button', {
      type: 'button', class: 'chip', 'aria-pressed': String(state.labelVisible.get(r.label) !== false),
      'aria-keyshortcuts': i < 9 ? String(i + 1) : null,
      title: `Show or hide ${info.name} points${i < 9 ? ` (${i + 1})` : ''}`,
      onclick: () => toggleLabel(r.label),
    },
    h('span', { class: 'swatch', style: `--c:${info.hex}`, 'aria-hidden': 'true' }), info.name,
    h('span', { class: 'chip-count', text: fmtInt(r.count) }));
  }));
  legend.hidden = state.colorMode !== 'class';
  const ramp = $('ramp');
  ramp.hidden = state.colorMode !== 'height';
  if (state.heightRange) {
    $('ramp-lo').textContent = fmtM(state.heightRange[0] + state.zOffset, 2);
    $('ramp-hi').textContent = fmtM(state.heightRange[1] + state.zOffset, 2);
  }
}

function toggleLabel(label) {
  const now = state.labelVisible.get(label) === false;
  state.labelVisible.set(label, now);
  scene?.setLabelVisible(label, now);
  renderLegend();
  if (state.sectionOpen) drawSection();
  if (!now && state.measure.hover) { scene.removeMarker(state.measure.hover); state.measure.hover = null; }
  announce(`${(LABELS[label] || { name: 'Class' }).name} points ${now ? 'shown' : 'hidden'}`);
}

function renderColorModes() {
  for (const btn of document.querySelectorAll('#color-modes button')) {
    const mode = btn.dataset.mode;
    btn.disabled = mode === 'rgb' && !(state.cloud && state.cloud.rgb);
    btn.title = btn.disabled ? 'This scan has no colour' : '';
    btn.setAttribute('aria-pressed', String(mode === state.colorMode));
  }
}
document.querySelectorAll('#color-modes button').forEach((btn) => btn.addEventListener('click', () => {
  if (scene?.setColorMode(btn.dataset.mode)) { state.colorMode = btn.dataset.mode; renderColorModes(); renderLegend(); }
}));

function setLayer(name, on) {
  state.layers[name] = on;
  scene?.setLayerVisible(name, on);
  document.querySelector(`[data-layer="${name}"]`).setAttribute('aria-pressed', String(on));
}
document.querySelectorAll('[data-layer]').forEach((b) => b.addEventListener('click', () => setLayer(b.dataset.layer, !state.layers[b.dataset.layer])));

const ptSize = $('pt-size');
function sliderFill() {
  const pct = ((ptSize.value - ptSize.min) / (ptSize.max - ptSize.min)) * 100;
  ptSize.style.setProperty('--fill-pct', `${pct.toFixed(1)}%`);
  ptSize.setAttribute('aria-valuetext', `${Math.round(ptSize.value * 1000)} millimetres`);
}
ptSize.addEventListener('input', () => { sliderFill(); scene?.setPointSize(Number(ptSize.value)); });
sliderFill();

// ── tools: measuring ────────────────────────────────────────────────────────
function setTool(tool) {
  if (tool === 'measure' && !state.cloud) tool = null;
  state.tool = tool;
  $('tool-measure').setAttribute('aria-pressed', String(tool === 'measure'));
  $('gl').classList.toggle('measuring', tool === 'measure');
  if (tool !== 'measure') {
    cancelPending();
    if (state.measure.hover) { scene?.removeMarker(state.measure.hover); state.measure.hover = null; }
  }
  updateHint();
  positionCrosshair();
}

function updateHint() {
  const hint = $('tool-hint');
  positionCrosshair(); // the hint mentions the crosshair: show both or neither
  if (state.tool !== 'measure') { hint.hidden = true; return; }
  hint.hidden = false;
  const kb = !$('crosshair').hidden ? 'Enter picks the point under the crosshair. ' : '';
  hint.textContent = state.measure.pending
    ? `${kb}Pick the second point · Esc cancels`
    : `${kb}Pick a point on the cloud to start measuring`;
}

function cancelPending() {
  if (state.measure.pending) { scene?.removeMarker(state.measure.pending.marker); state.measure.pending = null; }
  updateHint();
}

function pickAt(clientX, clientY) {
  const hit = scene.pick(clientX, clientY);
  if (!hit) { toast('No point there. Pick closer to the cloud.', 'info', 2200); return; }
  const m = state.measure;
  if (!m.pending) {
    m.pending = { position: hit.position, marker: scene.addMarker(hit.position, 5, 'measure') };
    announce('First point set. Pick the second point.');
  } else {
    const a = m.pending.position, b = hit.position;
    scene.removeMarker(m.pending.marker);
    m.pending = null;
    if (a.distanceToSquared(b) < 1e-12) { toast('Both picks snapped to the same point.', 'info', 2200); updateHint(); return; }
    addMeasurement(a, b);
  }
  updateHint();
}

function addMeasurement(a, b) {
  const r = measureBetween(a.toArray(), b.toArray());
  const n = ++state.measure.seq;
  const gfx = scene.addMeasurement(a, b, fmtM(r.distance, 3));
  const remove = () => removeMeasurement(item);
  const li = h('li', { class: 'measure' },
    h('span', { class: 'm-idx', text: String(n) }),
    h('span', { class: 'm-body' }, h('b', { text: fmtM(r.distance, 3) }),
      h('span', { text: `horizontal ${fmtM(r.horizontal, 3)} · vertical ${fmtM(r.vertical, 3)}` })),
    h('button', { type: 'button', class: 'icon-btn', 'aria-label': `Remove measurement ${n}`, html: ICONS.close, onclick: remove }));
  const item = { n, a, b, r, gfx, li };
  state.measure.items.push(item);
  $('measure-list').append(li);
  $('sec-measure').hidden = false;
  announce(`Measurement ${n}: ${r.distance.toFixed(3)} metres; horizontal ${r.horizontal.toFixed(3)}, vertical ${r.vertical.toFixed(3)}.`);
}

function removeMeasurement(item) {
  scene?.removeMeasurement(item.gfx);
  item.li.remove();
  state.measure.items = state.measure.items.filter((x) => x !== item);
  $('sec-measure').hidden = !state.measure.items.length;
}

function clearMeasurements() {
  cancelPending();
  [...state.measure.items].forEach(removeMeasurement);
  state.measure.seq = 0;
}
$('measure-clear').addEventListener('click', clearMeasurements);
$('tool-measure').addEventListener('click', () => setTool(state.tool === 'measure' ? null : 'measure'));

// Pointer: a click (no drag, short) picks; drags orbit. Hover shows the snap target.
const canvas = $('gl');
let down = null;
const pointers = new Set();
canvas.addEventListener('pointerdown', (e) => {
  pointers.add(e.pointerId);
  if (pointers.size > 1) { if (down) down.moved = true; return; }
  down = { x: e.clientX, y: e.clientY, t: performance.now(), button: e.button, moved: false };
});
let lastHover = 0;
canvas.addEventListener('pointermove', (e) => {
  if (down) {
    if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > (e.pointerType === 'touch' ? 10 : 4)) down.moved = true;
    return;
  }
  if (state.tool !== 'measure' || e.pointerType !== 'mouse' || e.buttons || !scene) return;
  const now = performance.now();
  if (now - lastHover < 50) return;
  lastHover = now;
  const hit = scene.pick(e.clientX, e.clientY);
  if (hit) {
    if (!state.measure.hover) state.measure.hover = scene.addMarker(hit.position, 7, 'hover', 0.6);
    state.measure.hover.position.copy(hit.position);
    state.measure.hover.visible = true;
  } else if (state.measure.hover) state.measure.hover.visible = false;
  scene.requestRender();
});
canvas.addEventListener('pointerleave', () => { if (state.measure.hover) { state.measure.hover.visible = false; scene.requestRender(); } });
const endPointer = (e, cancelled) => {
  pointers.delete(e.pointerId);
  const d = down;
  if (!pointers.size) down = null;
  if (!d || cancelled || d.moved || d.button !== 0 || state.tool !== 'measure') return;
  if (performance.now() - d.t > 600) return;
  pickAt(e.clientX, e.clientY);
};
canvas.addEventListener('pointerup', (e) => endPointer(e, false));
canvas.addEventListener('pointercancel', (e) => endPointer(e, true));

// Keyboard measuring: a crosshair in the middle of the visible canvas. It is shown only
// while the canvas has keyboard focus: after a mouse or touch pick it would sit on top
// of the measurement just made.
function setModality(keyboard) {
  if (keyboard === keyboardModality) return;
  keyboardModality = keyboard;
  updateHint();
}
window.addEventListener('keydown', (e) => { if (!['Shift', 'Meta', 'Control', 'Alt'].includes(e.key)) setModality(true); }, true);
window.addEventListener('pointerdown', () => setModality(false), true);
function positionCrosshair() {
  const ch = $('crosshair');
  const show = crosshairVisible({
    tool: state.tool, keyboard: keyboardModality, focused: document.activeElement === canvas, ready: !!scene,
  });
  ch.hidden = !show;
  if (!show) return;
  const c = scene.visibleCentreClient();
  ch.style.transform = `translate(${c.x}px, ${c.y}px)`;
}
canvas.addEventListener('focus', () => { positionCrosshair(); updateHint(); });
canvas.addEventListener('blur', () => { positionCrosshair(); updateHint(); });

// ── tools: cross-section ────────────────────────────────────────────────────
function sectionData() {
  return {
    model: state.model, station: state.so.station, offset: state.so.offset, positions: state.cloud.positions,
    labels: state.cloud.labels, centre: state.centre, visible: (l) => state.labelVisible.get(l) !== false,
  };
}

function openSection(station) {
  if (!state.model || !state.cloud || !state.so) return;
  const [lo, hi] = stationRange(state.model);
  const slider = $('section-slider');
  slider.min = String(lo);
  slider.max = String(hi);
  state.sectionOpen = true;
  $('section-card').hidden = false;
  $('tool-section').setAttribute('aria-pressed', 'true');
  if (narrow.matches) setSheet('collapsed');
  section.setTheme(getComputedStyle(document.documentElement));
  section.setData(sectionData());
  setStation(isNum(station) ? station : (lo + hi) / 2);
  layoutChanged();
}

function closeSection({ silent = false } = {}) {
  if (!state.sectionOpen) return;
  state.sectionOpen = false;
  $('section-card').hidden = true;
  $('tool-section').setAttribute('aria-pressed', 'false');
  scene?.setSectionStation(null);
  if (narrow.matches) setSheet('peek');
  layoutChanged();
  if (!silent) $('tool-section').focus();
}

function setStation(station) {
  const [lo, hi] = stationRange(state.model);
  const s = Math.min(hi, Math.max(lo, station));
  state.station = s;
  const slider = $('section-slider');
  slider.value = String(s);
  const pct = ((s - lo) / (hi - lo || 1)) * 100;
  slider.style.setProperty('--fill-pct', `${pct.toFixed(1)}%`);
  slider.setAttribute('aria-valuetext', `Station ${s.toFixed(2)} metres`);
  $('section-station').textContent = `Station ${fmtM(s)}`;
  scene?.setSectionStation(s);
  drawSection();
}

function drawSection() {
  if (!state.sectionOpen) return;
  section.setData(sectionData());
  const info = section.setStation(state.station);
  if (!info) return;
  const p = info.profile;
  $('sec-depth').textContent = fmtM(p.depth);
  $('sec-top').textContent = fmtM(p.widthTop);
  $('sec-bottom').textContent = fmtM(p.widthBottom);
  $('sec-slice').textContent = `±${fmtCm(info.halfThickness)} · ${fmtInt(info.count)}`;
  $('section-canvas').setAttribute('aria-label',
    `Cross-section at station ${p.station.toFixed(2)} m: depth ${fmtM(p.depth)}, top width ${fmtM(p.widthTop)}, bottom width ${fmtM(p.widthBottom)}` +
    (info.pipes.length ? `, pipes ${info.pipes.join(', ')}` : '') + '.');
}

function stepStation(delta) { if (state.sectionOpen) setStation(state.station + delta); }

function showPipe(p) {
  openSection(p.station);
  if (scene) scene.focus(scene.local(p.axisPoint));
  announce(`${p.id}: diameter ${Math.round(p.diameterMm)} millimetres, cover ${p.cover.toFixed(2)} metres, at station ${p.station.toFixed(2)}.`);
}

$('tool-section').addEventListener('click', () => (state.sectionOpen ? closeSection() : openSection(state.station)));
$('section-close').addEventListener('click', () => closeSection());
$('section-slider').addEventListener('input', (e) => setStation(Number(e.target.value)));
$('section-prev').addEventListener('click', () => stepStation(-0.25));
$('section-next').addEventListener('click', () => stepStation(0.25));
$('section-canvas').addEventListener('pointermove', (e) => {
  const p = section.probe(e.clientX, e.clientY);
  const out = $('section-probe');
  out.hidden = !p;
  if (p) out.textContent = `offset ${fmtM(p.offset)} · height ${fmtM(p.height)}`;
});
$('section-canvas').addEventListener('pointerleave', () => { $('section-probe').hidden = true; });

// ── views ────────────────────────────────────────────────────────────────────
$('view-top').addEventListener('click', () => scene?.frame('top'));
$('view-reset').addEventListener('click', () => scene?.frame('home'));

// ── upload ──────────────────────────────────────────────────────────────────
const fileInput = $('file-input');
function openFilePicker() {
  fileInput.accept = state.limits.formats.join(',');
  fileInput.click();
}
$('btn-upload').addEventListener('click', openFilePicker);
fileInput.addEventListener('change', () => {
  const f = fileInput.files && fileInput.files[0];
  fileInput.value = '';
  if (f) uploadFile(f);
});

function uploadFile(file) {
  const problem = validateUpload(file, state.limits);
  if (problem) {
    activity.show({ title: `Can’t upload “${file.name}”`, detail: problem, kind: 'error' });
    announce(problem);
    return;
  }
  if (state.upload) { toast('An upload is already running. Wait for it or cancel it first.', 'info'); return; }
  const form = new FormData();
  form.append('file', file, file.name);
  form.append('name', scanNameFromFile(file.name));
  const xhr = new XMLHttpRequest();
  state.upload = xhr;
  const title = `Uploading “${file.name}”`;
  const cancel = () => xhr.abort();
  activity.show({ title, detail: fmtBytes(file.size), progress: 0, onCancel: cancel });
  xhr.upload.addEventListener('progress', (e) => {
    // A late progress event must not bring back "Reading…" over the finished upload.
    if (!e.lengthComputable || state.upload !== xhr) return;
    const done = e.loaded >= e.total;
    activity.show(done
      ? { title: `Reading “${file.name}”`, detail: 'Checking the point cloud…', progress: null }
      : { title, detail: `${fmtBytes(e.loaded)} of ${fmtBytes(e.total)}`, progress: e.loaded / e.total, onCancel: cancel });
  });
  xhr.addEventListener('load', () => {
    state.upload = null;
    if (xhr.status === 202) {
      let meta = null;
      try { meta = JSON.parse(xhr.responseText); } catch { /* handled below */ }
      if (!meta || !ID_RE.test(meta.id || '')) {
        activity.show({ title: 'Upload finished, but the reply was unreadable', detail: 'Reload the page to see the scan.', kind: 'error' });
        return;
      }
      upsertScan(meta);
      announce(`Uploaded ${file.name}. Analysing.`);
      selectScan(meta.id);
    } else {
      activity.show({ title: `Couldn’t analyse “${file.name}”`, detail: apiErrorMessage(xhr.status, xhr.responseText), kind: 'error' });
    }
  });
  xhr.addEventListener('error', () => {
    state.upload = null;
    activity.show({ title: 'Upload failed', detail: apiErrorMessage(0, null), kind: 'error' });
  });
  xhr.addEventListener('abort', () => {
    state.upload = null;
    activity.hide();
    toast('Upload cancelled.', 'info', 2500);
  });
  xhr.open('POST', '/api/scans');
  xhr.send(form);
}

// Drag & drop anywhere on the page.
let dragDepth = 0;
const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
window.addEventListener('dragenter', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  if (dragDepth++ === 0) { $('dropzone').hidden = false; }
});
window.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
window.addEventListener('dragleave', (e) => {
  if (!hasFiles(e)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $('dropzone').hidden = true;
});
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('dropzone').hidden = true;
  const files = Array.from(e.dataTransfer.files || []);
  if (!files.length) return;
  if (files.length > 1) toast(`${files.length} files dropped; uploading “${files[0].name}”.`, 'info');
  uploadFile(files[0]);
});

// ── keyboard ────────────────────────────────────────────────────────────────
const help = $('help-dialog');
$('btn-help').addEventListener('click', () => help.showModal());
$('help-close').addEventListener('click', () => help.close());
help.addEventListener('click', (e) => { if (e.target === help) help.close(); });

document.addEventListener('keydown', (e) => {
  if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
  if (help.open) return;
  const t = e.target;
  const typing = t instanceof HTMLElement && (t.matches('input:not([type="range"]), textarea, select') || t.isContentEditable);
  if (typing) return;
  const onCanvas = t === canvas;
  const key = e.key;
  if (key === 'Escape') {
    if (state.measure.pending) cancelPending();
    else if (state.tool) setTool(null);
    else if (state.sectionOpen) closeSection();
    else return;
    e.preventDefault();
    return;
  }
  if (key === 'Enter' && onCanvas && state.tool === 'measure') {
    const c = scene.visibleCentreClient();
    pickAt(c.x, c.y);
    e.preventDefault();
    return;
  }
  // Range inputs own their arrow keys; letters still work everywhere else.
  const lower = key.length === 1 ? key.toLowerCase() : key;
  const actions = {
    m: () => setTool(state.tool === 'measure' ? null : 'measure'),
    s: () => (state.sectionOpen ? closeSection() : openSection(state.station)),
    t: () => scene?.frame('top'),
    r: () => scene?.frame('home'),
    o: () => setLayer('outline', !state.layers.outline),
    p: () => setLayer('pipes', !state.layers.pipes),
    g: () => setLayer('grid', !state.layers.grid),
    u: () => openFilePicker(),
    '?': () => help.showModal(),
    '[': () => stepStation(e.shiftKey ? -1 : -0.25),
    ']': () => stepStation(e.shiftKey ? 1 : 0.25),
    '{': () => stepStation(-1),
    '}': () => stepStation(1),
    Backspace: () => { const last = state.measure.items.at(-1); if (last) removeMeasurement(last); },
    Delete: () => { const last = state.measure.items.at(-1); if (last) removeMeasurement(last); },
    '+': () => zoomBy(0.8),
    '=': () => zoomBy(0.8),
    '-': () => zoomBy(1.25),
  };
  if (/^[1-9]$/.test(key)) {
    const label = visibleLabels()[Number(key) - 1];
    if (label != null) toggleLabel(label);
    e.preventDefault();
    return;
  }
  const fn = actions[lower];
  if (!fn) return;
  if ((key === 'Backspace' || key === 'Delete') && !state.measure.items.length) return;
  if (['+', '=', '-'].includes(key) && !onCanvas) return;
  fn();
  e.preventDefault();
});

function zoomBy(f) {
  if (!scene) return;
  const c = scene.controls;
  scene.camera.position.sub(c.target).multiplyScalar(f).add(c.target);
  c.update();
  scene.requestRender();
}

// ── boot ─────────────────────────────────────────────────────────────────────
async function boot() {
  api('/api/limits').then((l) => {
    if (Array.isArray(l.formats) && l.formats.length) state.limits = { formats: l.formats, max_upload_mb: l.max_upload_mb };
    $('dz-formats').textContent = `${state.limits.formats.map((f) => f.slice(1).toUpperCase()).join(' · ')} up to ${fmtBytes(state.limits.max_upload_mb * 1048576)} — uploaded to this TrenchTwin server`;
    if (!state.scans.length) renderScanList();
  }).catch(() => { /* keep defaults; the server still validates */ });
  const ok = await loadScans();
  if (!ok) {
    setOverlay('Can’t reach the server', 'Start it with “trenchtwin serve”, then try again.', { error: true, actions: [['Try Again', () => location.reload(), true]] });
    return;
  }
  const fromHash = location.hash.slice(1);
  const pick = state.scans.find((s) => s.id === fromHash) || state.scans.find((s) => s.status === 'done') || state.scans[0];
  if (pick) selectScan(pick.id);
  else setOverlay('Start with a scan', 'Drop a phone or TLS point cloud on this page, or create the synthetic demo trench from the panel.');
}

// A link to another scan (#<scan id>) opened in this tab switches to it; the
// hash changes without a page load, so nothing else would notice.
window.addEventListener('hashchange', () => {
  const id = location.hash.slice(1);
  if (ID_RE.test(id) && id !== state.currentId) selectScan(id);
});

// Test and debugging hook (no effect on normal use).
window.__trenchtwin = {
  state,
  get scene() { return scene; },
  section,
  selectScan,
  uploadFile,
  pickAt,
  openSection,
  setStation,
  stationOf: (p) => (state.model ? toStationOffset(state.model, p) : null),
  profileAt: (s) => (state.model ? profileAt(state.model, s) : null),
  fileSuffix,
};
window.__ttBooted = true;
boot();
