// TrenchTwin viewer shell: boot, appearance, the hash router, the scan view
// (loading, processing, failure, the card ↔ full-screen transition, reveal),
// the sheet's summary header, floating controls, View options, dialogs,
// keyboard, first-run tip, pipe selection and the window.__tt test hooks.
// Content modules: scene.js / camera.js / measure.js (3D), panels.js (sheet groups).
import {
  LABELS, SCAN_ID_RE, apiErrorMessage, fmtInt, headerFigures, isNum, legendItems, parsePointBuffer, parseRoute,
  prepareCloud, qaBadge, routeHash, trenchModel,
} from './core.js';
import { createCapture } from './capture.js';
import { collapseToCard, createHome, createImport, expandFromCard, releaseLayer } from './home.js';
import { MeasureTool } from './measure.js';
import { active as motionActive, fade, installCssEasings, reducedMotion, springTo, stagger } from './motion.js';
import { createPanels } from './panels.js';
import { SURFACE_SWEEP_MS } from './scenemath.js';
import { Sheet, ViewOptions, modalSheet } from './sheet.js';
import { announce, api, badge, coarse, createBanner, fine, h, icon, store } from './ui.js';

const $ = (id) => document.getElementById(id);
const MAX_POINTS = 1_000_000;
const MAX_DETAIL_POINTS = 5_000_000;
const wideMq = window.matchMedia('(min-width: 900px)');
const darkMq = window.matchMedia('(prefers-color-scheme: dark)');
const isBusy = (s) => s?.status === 'queued' || s?.status === 'processing';
const nextFrame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

installCssEasings();
$('btn-scan-preview').style.setProperty('--scan-preview-ms', `${SURFACE_SWEEP_MS}ms`);

const S = {
  view: 'home', scanId: null, pipeId: null, meta: null, analysis: null, model: null, prepared: null,
  token: 0, abort: null, pollTimer: 0, elapsedTimer: 0, loading: false, routing: 0,
  expanded: false, pointsReady: false, canvasShown: false, fresh: null, dataReady: null, totalPoints: 0, inspectorReady: false,
  capture: false, colorMode: 'class', layers: { outline: true, pipes: true, grid: true }, classes: {}, pointSize: 0.022,
  capturePointSize: null,
  detailAbort: null, detailPoints: 0,
  surfaceAvailable: false, surface: false, surfaceFaces: 0, surfaceIntro: null, surfaceScanning: false,
  themeSetting: 'auto', cameraMoved: false, reveal: 'idle', savedView: null, measuring: false, distances: 0,
  station: NaN, tipVisible: false, popover: false, lastError: null,
};

// ── services ────────────────────────────────────────────────────────────────

const bus = new EventTarget();
const scanEl = $('scan');
const canvas = $('gl');
const banner = createBanner($('banner'), {
  springIn: (el) => springTo(el, [{ opacity: 0, transform: 'translate3d(-50%, -8px, 0)' }, { opacity: 1, transform: 'translate3d(-50%, 0, 0)' }], { token: 'snappy' }),
  springOut: (el) => springTo(el, [{ opacity: 1, transform: 'translate3d(-50%, 0, 0)' }, { opacity: 0, transform: 'translate3d(-50%, -8px, 0)' }], { token: 'snappy' }).finished,
});
const showBanner = (text, opts) => banner.show(text, opts);

let scene = null;
try {
  const { TrenchScene, CAPTURE_POINT_SIZE } = await import('./scene.js');
  S.capturePointSize = CAPTURE_POINT_SIZE;
  scene = new TrenchScene(canvas, $('labels'), { bus });
  scene.setReducedMotion(reducedMotion.matches);
  scene.setPointSize(S.pointSize);
} catch {
  scene = null;
  $('gl-message').hidden = false;
  canvas.removeAttribute('tabindex');
}
reducedMotion.addEventListener?.('change', () => scene?.setReducedMotion(reducedMotion.matches));

const ctx = {
  bus, scene, announce, banner: showBanner,
  selectPipe: (id) => selectPipe(id),
  theme: () => resolvedTheme(),
  analysis: () => S.analysis,
  scanId: () => S.scanId,
  classVisible: (label) => S.classes[label] !== false,
};

const panels = createPanels(ctx, {
  section: $('slot-section'), trench: $('slot-trench'), pipes: $('slot-pipes'), checks: $('slot-checks'),
  notes: $('slot-notes'), exportGroup: $('slot-export'), exportRows: $('export-rows'),
});
const measure = new MeasureTool(scene, ctx, { list: $('slot-distances'), hint: $('measure-hint'), crosshair: $('crosshair'), canvas });

const home = createHome({
  getScene: () => scene,
  theme: () => resolvedTheme(),
  onOpen: (id) => navigate({ scanId: id }),
});
const importer = createImport({
  banner: showBanner,
  onDone: (meta) => {
    home.upsert(meta);
    S.fresh = meta.id;
    navigate({ scanId: meta.id }, { replace: S.view === 'scan' });
  },
});
const exportSheet = modalSheet($('export-sheet'));
const helpSheet = modalSheet($('help-dialog'));
const captureSheet = createCapture($('capture-sheet'), {
  featuredScan: () => $('feature-link').dataset.id,
  onPreview(id) {
    S.fresh = id;
    navigate({ scanId: id });
  },
});

// ── appearance ──────────────────────────────────────────────────────────────

S.themeSetting = (() => { const t = store.get('localStorage', 'tt-theme'); return t === 'light' || t === 'dark' ? t : 'auto'; })();

function resolvedTheme() {
  return S.themeSetting === 'dark' || (S.themeSetting === 'auto' && darkMq.matches) ? 'dark' : 'light';
}

function syncViewerAppearance() {
  const lightChrome = S.view === 'home' || !S.prepared || S.capture;
  document.body.classList.toggle('light-chrome', lightChrome);
  const color = lightChrome || resolvedTheme() === 'light' ? '#F5F5F7' : '#000000';
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta.content !== color) meta.content = color;
}

function applyTheme() {
  const root = document.documentElement;
  if (S.themeSetting === 'auto') delete root.dataset.theme; else root.dataset.theme = S.themeSetting;
  const t = resolvedTheme();
  syncViewerAppearance();
  scene?.setTheme(t);
  panels.setTheme();
  home.setTheme();
  syncViews();
}

function setThemeSetting(setting) {
  S.themeSetting = ['light', 'dark'].includes(setting) ? setting : 'auto';
  if (S.themeSetting === 'auto') { try { localStorage.removeItem('tt-theme'); } catch { /* blocked */ } }
  else store.set('localStorage', 'tt-theme', S.themeSetting);
  applyTheme();
}
darkMq.addEventListener?.('change', () => { if (S.themeSetting === 'auto') applyTheme(); });

// ── sheet, occlusion, section activity ─────────────────────────────────────

const resetWrap = $('reset-wrap');
const sheet = new Sheet($('sheet'), {
  onOcclusion: ({ right, bottom, visible, mode, medium }) => {
    scene?.setOcclusion({ right, bottom });
    scanEl.style.setProperty('--area-bottom', `${bottom}px`);
    if (mode === 'sheet') {
      resetWrap.style.transform = `translate3d(0, ${-Math.round(visible)}px, 0)`;
      resetWrap.classList.toggle('above-medium', visible > medium + 2);
    } else {
      resetWrap.style.transform = '';
      resetWrap.classList.remove('above-medium');
    }
  },
  onDetent: () => updateSectionActive(),
  onPage: () => updateSectionActive(),
  onMode: () => { updateSectionActive(); positionPopover(); },
  onDrag: () => dismissTip(),
});

let sectionVisible = false;
if ('IntersectionObserver' in window) {
  new IntersectionObserver((entries) => {
    sectionVisible = entries.some((e) => e.isIntersecting);
    updateSectionActive();
  }, { root: $('page-main'), threshold: 0.2 }).observe($('slot-section'));
}

function updateSectionActive() {
  if (S.view !== 'scan' || !S.model) { panels.setSectionActive(false); return; }
  const onMain = sheet.page === 'main';
  const on = sheet.mode === 'inspector' ? onMain && sectionVisible : onMain && sheet.shown && sheet.detent !== 'collapsed';
  if (S.capture) { panels.setSectionActive(false); return; }
  panels.setSectionActive(on);
}

// ── header: name, badge, figures, legend ───────────────────────────────────

function renderHeader() {
  const meta = S.meta || {};
  $('sheet-title').textContent = meta.name || 'Scan';
  const status = qaBadge(meta, S.analysis);
  $('sheet-badge').replaceChildren(badge(status));
  $('sheet-badge').setAttribute('aria-label', `Quality checks, ${status.text}`);
  const figs = headerFigures(S.analysis, meta);
  const ready = !!S.analysis;
  const els = figs.map((f) => {
    const value = h('div', { class: `figure-value${ready ? '' : ' empty'}`, 'aria-hidden': 'true', text: ready ? f.text : '—' });
    return h('div', { class: 'figure', role: 'group', 'aria-label': ready ? f.aria : `${f.label}: not available yet` },
      h('div', { class: 'figure-label', 'aria-hidden': 'true', text: f.label }),
      value,
      h('div', { class: 'figure-pm', 'aria-hidden': 'true', text: ready ? f.pm || ' ' : ' ' }));
  });
  $('figures').replaceChildren(...els);
  renderLegend();
  const name = meta.name || 'scan';
  canvas.setAttribute('aria-label', `3D view of ${name}`);
}

function renderLegend() {
  const el = $('legend');
  el.hidden = !S.analysis || !S.prepared;
  if (el.hidden) { el.replaceChildren(); return; }
  if (S.capture) {
    if (S.surface && !S.measuring) {
      el.textContent = S.surfaceFaces ? `Reconstructed surface · ${fmtInt(S.surfaceFaces)} triangles` : 'Loading reconstructed surface…';
      return;
    }
    const points = S.prepared.n;
    const count = S.totalPoints > points ? `${fmtInt(points)} of ${fmtInt(S.totalPoints)} points shown` : `${fmtInt(points)} points`;
    el.textContent = S.detailPoints && !S.measuring
      ? `Detail loaded · ${fmtInt(S.detailPoints)} source points`
      : `Original colours · ${count}`;
    return;
  }
  const offsetZ = S.analysis?.cloud?.offset?.[2] ?? 0;
  const l = legendItems({
    mode: S.colorMode, counts: S.prepared?.counts || null, pipes: S.model?.pipes || [],
    heightRange: S.prepared?.heightRange || null, offsetZ,
  });
  if (l.kind === 'ramp') {
    el.replaceChildren(h('span', { text: 'Height' }), h('span', { class: 'num', text: l.lo }), h('span', { class: 'legend-ramp', 'aria-hidden': 'true' }), h('span', { class: 'num', text: l.hi }));
    return;
  }
  if (l.kind === 'text') { el.replaceChildren(h('span', { text: l.text })); return; }
  const parts = [];
  l.items.forEach((it, i) => {
    if (i) parts.push(h('span', { class: 'legend-sep', 'aria-hidden': 'true', text: '·' }));
    parts.push(h('span', { class: 'legend-item' }, h('span', { class: 'dot', style: { '--c': it.color }, 'aria-hidden': 'true' }), h('span', { text: it.label })));
  });
  el.replaceChildren(...parts);
}

// ── progress capsule, failure card, 3D visibility ──────────────────────────

const progressEl = $('progress');
function showProgress(text, p = null) {
  progressEl.querySelector('.progress-text').textContent = text;
  const bar = progressEl.querySelector('.progress-bar');
  bar.classList.toggle('indeterminate-bar', p == null);
  if (p != null) bar.style.setProperty('--p', String(Math.max(0, Math.min(1, p))));
  if (progressEl.hidden) { progressEl.hidden = false; fade(progressEl, 0, 1); }
}
function hideProgress() { progressEl.hidden = true; }

function showFailure(title, message, { importAction = true } = {}) {
  S.failed = true;
  hideProgress();
  const card = $('failure');
  card.replaceChildren(icon('fail', 28),
    h('p', { class: 'headline', text: title }),
    message ? h('p', { text: message }) : null,
    importAction ? h('button', { type: 'button', class: 'btn-filled', text: 'Import another scan', onclick: (e) => importer.open(e.currentTarget) }) : null);
  card.hidden = false;
  fade(card, 0, 1);
  sheet.hide();
  showCanvas();
}

/** The live canvas takes over from the expand layer (150 ms cross-fade). */
async function showCanvas() {
  if (S.canvasShown || !S.expanded) return;
  S.canvasShown = true;
  scanEl.classList.remove('loading');
  await fade(canvas, 0, 1);
  canvas.style.opacity = '';
  releaseLayer(true);
}

function maybeReveal(token) {
  if (token !== S.token || !S.expanded || !S.pointsReady || S.revealed) return;
  S.revealed = true;
  const seen = revealedIds();
  const sweep = S.fresh === S.scanId || !seen.has(S.scanId);
  if (sweep) { seen.add(S.scanId); store.set('sessionStorage', 'tt-revealed', JSON.stringify([...seen].slice(-200))); }
  if (S.fresh === S.scanId) S.fresh = null;
  if (S.surfaceIntro === null) S.surfaceIntro = sweep && S.surface;
  if (scene) {
    // First open (or a fresh upload): the sweep; later opens fade in with the canvas.
    scene.reveal(sweep && !S.capture ? 'sweep' : 'none').then(() => { if (token === S.token && !S.capture) scheduleTip(); });
  }
  showCanvas();
  maybeRevealSurface();
}

function maybeRevealSurface() {
  if (!S.surfaceIntro || !S.canvasShown || !S.surfaceFaces) return;
  S.surfaceIntro = false;
  scene.reveal('surface');
}

const memRevealed = new Set();
function revealedIds() {
  try {
    const list = JSON.parse(sessionStorage.getItem('tt-revealed') || '[]');
    return new Set([...memRevealed, ...(Array.isArray(list) ? list : [])]);
  } catch { return memRevealed; }
}

// ── loading a scan ──────────────────────────────────────────────────────────

async function fetchPoints(id, signal, { maxPoints = MAX_POINTS, onProgress } = {}) {
  const resp = await fetch(`/api/scans/${id}/points?max_points=${maxPoints}`, { signal });
  if (!resp.ok) throw new Error(apiErrorMessage(resp.status, await resp.text().catch(() => '')));
  const total = Number(resp.headers.get('Content-Length')) || 0;
  const totalPoints = Number(resp.headers.get('X-Total-Points'));
  if (!onProgress || !resp.body) return { buffer: await resp.arrayBuffer(), totalPoints };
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
  return { buffer: out.buffer, totalPoints };
}

function resetScanState() {
  clearTimeout(S.pollTimer);
  clearInterval(S.elapsedTimer);
  S.abort?.abort();
  S.detailAbort?.abort();
  Object.assign(S, {
    meta: null, analysis: null, model: null, prepared: null, pipeId: null, savedView: null,
    expanded: false, pointsReady: false, canvasShown: false, revealed: false, failed: false, loading: false,
    cameraMoved: false, distances: 0, measuring: false, capture: false, totalPoints: 0, inspectorReady: false,
    detailAbort: null, detailPoints: 0,
    surfaceAvailable: false, surface: false, surfaceFaces: 0, surfaceIntro: null, surfaceScanning: false,
  });
  hideProgress();
  $('failure').hidden = true;
  $('figures').replaceChildren();
  $('legend').replaceChildren();
  panels.clear();
  measure.setScan(null);
  hideTip();
  closePopover({ focus: false });
  setResetVisible(false);
  syncSceneModes();
}

function applyViewState() {
  if (!scene) return;
  if (!scene.setColorMode(S.capture ? 'rgb' : S.colorMode)) {
    S.colorMode = 'class';
    scene.setColorMode('class');
  }
  scene.setCapture(S.capture);
  scene.setSurfaceMode(S.capture && S.surface);
  for (const [name, on] of Object.entries(S.layers)) scene.setLayerVisible(name, !S.capture && on);
  for (const [id, on] of Object.entries(S.classes)) scene.setClassVisible(Number(id), S.capture || on);
  scene.setPointSize(S.capture ? S.capturePointSize : S.pointSize);
}

function syncSceneModes() {
  $('scene-controls').hidden = !S.prepared?.rgb || !!S.pipeId;
  $('mode-surface').hidden = !S.surfaceAvailable;
  $('mode-surface').setAttribute('aria-pressed', String(S.capture && S.surface));
  $('mode-capture').setAttribute('aria-pressed', String(S.capture && !S.surface));
  $('mode-analysis').setAttribute('aria-pressed', String(!S.capture));
  const canInspect = !!S.model && (!scene || !!S.prepared) && !S.pipeId;
  $('btn-section').disabled = !canInspect;
  $('sheet-badge').disabled = !canInspect;
  $('figures').hidden = S.capture || !S.analysis || (!!scene && !S.prepared);
  $('scene-gesture').hidden = !S.capture || S.measuring;
  const detail = $('btn-detail');
  detail.hidden = !S.capture || S.surface || !(S.totalPoints > S.prepared?.n);
  detail.disabled = !!S.detailAbort || S.measuring;
  detail.textContent = S.detailAbort ? 'Loading…' : 'Full detail';
  detail.setAttribute('aria-pressed', String(S.detailPoints > 0));
  $('capture-description').textContent = S.surface
    ? 'A surface reconstructed from nearby samples and their recorded colours. Measure uses the original points.'
    : 'Inspect the excavation from any angle. Switch to Analysis for fitted geometry and quality checks.';
  scanEl.classList.toggle('capture-mode', S.capture);
  syncViewerAppearance();
  scanEl.classList.toggle('surface-view', S.capture && S.surface && !!S.surfaceFaces && !S.measuring);
  syncScanPreview();
}

function syncScanPreview() {
  const button = $('btn-scan-preview');
  button.hidden = !S.capture || !S.surface || !S.surfaceFaces || S.measuring || reducedMotion.matches;
  button.textContent = S.surfaceScanning ? 'Skip scan' : 'Replay scan';
  button.classList.toggle('scanning', S.surfaceScanning);
  $('scene-gesture').textContent = S.surfaceScanning ? 'Scan preview · Drag to skip'
    : coarse() ? 'Drag to rotate · Pinch to zoom' : 'Drag to rotate · Scroll to zoom';
}

async function toggleDetail() {
  if (!S.capture || S.surface || S.detailAbort || S.measuring || S.totalPoints <= S.prepared.n) return;
  if (S.detailPoints) {
    scene.setCaptureDetail(null);
    S.detailPoints = 0;
    syncSceneModes();
    renderLegend();
    return;
  }
  const ctrl = new AbortController();
  S.detailAbort = ctrl;
  syncSceneModes();
  announce('Loading capture detail.');
  try {
    const { buffer } = await fetchPoints(S.scanId, ctrl.signal, { maxPoints: MAX_DETAIL_POINTS });
    if (ctrl.signal.aborted || S.detailAbort !== ctrl) return;
    const cloud = parsePointBuffer(buffer);
    if (!cloud.rgb || cloud.n <= S.prepared.n) throw new Error('Additional colour points aren’t available.');
    scene.setCaptureDetail(cloud);
    S.detailPoints = cloud.n;
    renderLegend();
    announce(`Detail loaded. ${fmtInt(cloud.n)} source points.`);
  } catch (err) {
    if (!ctrl.signal.aborted) showBanner(err.message || 'Couldn’t load the capture detail.', { kind: 'error' });
  } finally {
    if (S.detailAbort === ctrl) {
      S.detailAbort = null;
      syncSceneModes();
    }
  }
}

async function loadSurface(id, token, signal) {
  try {
    const [response, { PLYLoader }] = await Promise.all([
      fetch(`/api/scans/${id}/surface.ply`, { signal }),
      import('three/addons/loaders/PLYLoader.js'),
    ]);
    if (!response.ok) throw new Error('Surface data is unavailable.');
    const buffer = await response.arrayBuffer();
    if (signal.aborted || token !== S.token) return;
    const geometry = new PLYLoader().parse(buffer);
    if (!geometry.index?.count || !geometry.hasAttribute('color')) {
      geometry.dispose();
      throw new Error('Surface data has no coloured triangles.');
    }
    scene.setSurface(geometry);
    S.surfaceFaces = geometry.index.count / 3;
    syncSceneModes();
    renderLegend();
    maybeRevealSurface();
  } catch {
    if (signal.aborted || token !== S.token) return;
    S.surfaceAvailable = false;
    S.surface = false;
    scene.setSurfaceMode(false);
    syncSceneModes();
    renderLegend();
    showBanner('The reconstructed surface couldn’t load. Showing the original points.');
  }
}

function prepareInspector() {
  if (S.inspectorReady) return;
  panels.setScan({ meta: S.meta, analysis: S.analysis, model: S.model });
  if (S.prepared) panels.setPoints(S.prepared);
  S.inspectorReady = true;
}

function setCapture(on, { reframe = false } = {}) {
  if (!S.prepared?.rgb || S.capture === on) return;
  S.surfaceIntro = false;
  S.capture = on;
  if (on) hideTip();
  else prepareInspector();
  applyViewState();
  syncSceneModes();
  updateSectionActive();
  syncViews();
  renderLegend();
  sheet.relayout();
  if (reframe) scene.frame('home');
}

async function loadScan(id, token) {
  const ctrl = new AbortController();
  S.abort = ctrl;
  S.loading = true;
  let meta;
  try {
    meta = await api(`/api/scans/${id}`, { signal: ctrl.signal, messageFor: apiErrorMessage });
  } catch (err) {
    if (err.name === 'AbortError' || token !== S.token) return;
    S.loading = false;
    S.dataReady?.resolve();
    showFailure('Couldn’t open this scan', err.status === 404 ? 'This scan no longer exists.' : err.message, { importAction: err.status === 404 });
    return;
  }
  if (token !== S.token) return;
  home.upsert(meta);
  const { analysis, ...summary } = meta;
  S.meta = summary;
  renderHeader();
  if (isBusy(meta)) { S.loading = false; startProcessing(id, token); return; }
  if (meta.status === 'failed') {
    S.loading = false;
    S.dataReady?.resolve();
    showFailure('Couldn’t analyse this scan', meta.error || 'The analysis stopped without a message.');
    return;
  }
  S.analysis = analysis || null;
  S.model = trenchModel(S.analysis);
  renderHeader();
  measure.setScan(S.analysis);
  $('btn-export').disabled = false;
  S.sheetSettled.then(() => {
    if (token === S.token) stagger($('figures').children, [{ opacity: 0.55, transform: 'translateY(4px)' }, { opacity: 1, transform: 'translateY(0)' }]);
  });
  announce(`${summary.name || 'Scan'} opened. ${qaBadge(summary, S.analysis).text}.`);
  if (!scene) {
    prepareInspector();
    syncSceneModes();
    S.loading = false;
    S.dataReady?.resolve();
    sheet.setDetent('medium');
    showCanvas();
    return;
  }
  showProgress('Loading points · 0 %', 0);
  let got;
  let percentage = 0;
  try {
    got = await fetchPoints(id, ctrl.signal, { onProgress(received, total) {
      if (token !== S.token || !total) return;
      const next = Math.min(100, Math.floor(100 * received / total));
      if (next === percentage) return;
      percentage = next;
      showProgress(`Loading points · ${percentage} %`, percentage / 100);
    } });
  } catch (err) {
    if (err.name === 'AbortError' || token !== S.token) return;
    S.loading = false;
    S.dataReady?.resolve();
    showFailure('Couldn’t load the points', err.message, { importAction: false });
    return;
  }
  if (token !== S.token) return;
  let prepared;
  try {
    const cloud = parsePointBuffer(got.buffer);
    prepared = prepareCloud(cloud, S.model);
    S.totalPoints = got.totalPoints || cloud.n;
  } catch (err) {
    S.loading = false;
    S.dataReady?.resolve();
    showFailure('Couldn’t load the points', err.message, { importAction: false });
    return;
  }
  hideProgress();
  S.prepared = prepared;
  S.capture = !!prepared.rgb;
  S.surfaceAvailable = S.capture && !!meta.has_surface;
  S.surface = S.surfaceAvailable;
  S.classes = Object.fromEntries(Object.keys(prepared.counts).map((k) => [k, true]));
  scene.setScan(prepared, S.model, S.analysis);
  applyViewState();
  if (!S.capture) prepareInspector();
  syncSceneModes();
  renderLegend();
  sheet.relayout();
  if (S.capture) scene.frame('home', { animate: false });
  else if (S.totalPoints > prepared.n) {
    showBanner(`Showing ${fmtInt(prepared.n)} of ${fmtInt(S.totalPoints)} points. Measurements use all points.`);
  }
  renderViews();
  updateSectionActive();
  S.loading = false;
  S.dataReady?.resolve();
  await nextFrame();
  if (token !== S.token) return;
  S.pointsReady = true;
  maybeReveal(token);
  if (S.surfaceAvailable) loadSurface(id, token, ctrl.signal);
}

function startProcessing(id, token) {
  const t0 = performance.now();
  const tick = () => showProgress(`Analysing · ${Math.floor((performance.now() - t0) / 1000)} s`);
  tick();
  clearInterval(S.elapsedTimer);
  S.elapsedTimer = setInterval(() => { if (token === S.token) tick(); }, 1000);
  showCanvas();
  const poll = async () => {
    if (token !== S.token) return;
    let meta = null;
    try { meta = await api(`/api/scans/${id}`); } catch { meta = null; } // transient: keep polling
    if (token !== S.token) return;
    if (meta && !isBusy(meta)) {
      clearInterval(S.elapsedTimer);
      hideProgress();
      loadScan(id, token);
      return;
    }
    S.pollTimer = setTimeout(poll, performance.now() - t0 < 10000 ? 500 : 1000);
  };
  S.pollTimer = setTimeout(poll, 500);
}

function deferred() {
  let resolve;
  const p = new Promise((r) => { resolve = r; });
  p.resolve = resolve;
  return p;
}

/** Area of the window the 3D view uses (left of the inspector on desktop). */
function areaRect() {
  const w = window.innerWidth, hgt = window.innerHeight;
  return { x: 0, y: 0, w: wideMq.matches ? Math.max(1, w - 380) : w, h: hgt };
}

async function openScanView(id, { animate, focus }) {
  const token = ++S.token;
  resetScanState();
  S.view = 'scan';
  syncViewerAppearance();
  S.scanId = id;
  S.meta = home.summary(id) || { id, name: '' };
  S.dataReady = deferred();
  S.sheetSettled = deferred();
  home.pauseThumbs();
  home.setInert(true);
  document.body.classList.add('in-scan');
  $('btn-export').disabled = true;
  $('gl-help').textContent = coarse()
    ? 'Drag to rotate, pinch to zoom, two fingers to move.'
    : 'Drag to rotate, right-drag to move, scroll to zoom. With the canvas focused, arrow keys move and Shift with arrows rotates.';
  renderHeader();
  sheet.reset();
  scanEl.classList.add('loading');
  scanEl.hidden = false;
  loadScan(id, token);
  const card = animate ? home.thumbRect(id) : null;
  fade($('float-top'), 0, 1);
  if (!animate) fade(scanEl, 0, 1);
  const expand = expandFromCard({ card, url: home.thumbUrl(id), to: areaRect() });
  sheet.setDetent(scene ? 'collapsed' : 'medium', { animate: false });
  setTimeout(() => {
    if (token !== S.token) return;
    if (S.failed) { S.sheetSettled.resolve(); return; }
    sheet.show({ animate }).then(() => S.sheetSettled.resolve());
  }, card ? 150 : 0);
  await expand;
  if (token !== S.token) return;
  S.expanded = true;
  if (focus) $('sheet-title').focus({ preventScroll: true });
  if (S.pointsReady) maybeReveal(token);
  else if (!scene || isBusy(S.meta) || S.meta?.status === 'failed') showCanvas();
}

async function closeScanView({ animate }) {
  const id = S.scanId;
  const token = ++S.token;
  S.abort?.abort();
  S.detailAbort?.abort();
  scene?.finishReveal();
  clearTimeout(S.pollTimer);
  clearInterval(S.elapsedTimer);
  closePopover({ focus: false });
  if (exportSheet.open) exportSheet.close();
  measure.toggle(false);
  hideTip();
  if (S.prepared && scene) await home.snapshotFrom(id, S.prepared, S.model);
  const frame = animate && scene && S.canvasShown && S.prepared ? scene.captureFrame(0.5) : null;
  const card = animate ? home.thumbRect(id) : null;
  const area = areaRect();
  scanEl.classList.add('closing');
  fade($('float-top'), 1, 0);
  setResetVisible(false);
  const sheetGone = sheet.hide({ animate });
  if (animate) await collapseToCard({ frame, area, card, url: home.thumbUrl(id) });
  else releaseLayer(true);
  await sheetGone;
  if (token !== S.token) return;
  scanEl.hidden = true;
  scanEl.classList.remove('closing', 'loading');
  sheet.reset();
  scene?.clearScan();
  resetScanState();
  S.view = 'home';
  syncViewerAppearance();
  S.scanId = null;
  document.body.classList.remove('in-scan');
  home.setInert(false);
  home.resumeThumbs();
  home.card(id)?.focus({ preventScroll: true });
  home.load();
}

// ── router ──────────────────────────────────────────────────────────────────

let depth = Number(history.state?.tt) || 0;
let chain = Promise.resolve();
let popWaiter = null;

function navigate(target, { replace = false } = {}) {
  const hash = routeHash(target);
  const url = hash || `${location.pathname}${location.search}`;
  try {
    if (replace) history.replaceState({ tt: depth }, '', url);
    else { depth += 1; history.pushState({ tt: depth }, '', url); }
  } catch { /* sandboxed: route from memory */ }
  return route('ui');
}

/** Back in the app: a real history step when we pushed one, else replace. */
function goBack(target) {
  if ((Number(history.state?.tt) || 0) > 0) {
    const p = deferred();
    popWaiter = p;
    history.back();
    return p;
  }
  return navigate(target, { replace: true });
}

function route(via) {
  S.routing++;
  chain = chain.then(() => applyRoute(via)).catch((err) => { S.lastError = String(err?.message || err); })
    .finally(() => { S.routing--; });
  return chain;
}

window.addEventListener('popstate', () => {
  depth = Number(history.state?.tt) || 0;
  const waiter = popWaiter;
  popWaiter = null;
  const done = route(waiter ? 'ui' : 'pop');
  if (waiter) done.then(() => waiter.resolve());
});
window.addEventListener('hashchange', () => {
  const t = parseRoute(location.hash);
  if (t.scanId !== S.scanId || (t.scanId && t.pipeId !== S.pipeId)) route('pop');
});

async function applyRoute(via) {
  const target = parseRoute(location.hash);
  // After a browser or edge-swipe back on touch devices Safari has already animated.
  const animate = via === 'ui' || (via === 'pop' && !coarse());
  if (target.scanId !== S.scanId) {
    if (S.scanId) await closeScanView({ animate });
    if (target.scanId) await openScanView(target.scanId, { animate: animate && via !== 'boot', focus: via !== 'boot' });
  }
  if (S.scanId && (target.pipeId || null) !== S.pipeId) await applyPipe(target.pipeId || null);
}

// ── pipe detail ─────────────────────────────────────────────────────────────

function selectPipe(id) {
  if (!S.scanId) return Promise.resolve();
  if (id) return navigate({ scanId: S.scanId, pipeId: id }, { replace: !!S.pipeId });
  if (S.pipeId) return goBack({ scanId: S.scanId });
  return Promise.resolve();
}

async function applyPipe(pipeId) {
  const token = S.token;
  await S.dataReady;
  if (token !== S.token) return;
  if (pipeId && !S.model?.pipes.some((p) => p.id === pipeId)) {
    try { history.replaceState({ tt: depth }, '', routeHash({ scanId: S.scanId })); } catch { /* sandboxed */ }
    pipeId = null;
    if (!S.pipeId) return;
  }
  if (pipeId) {
    setCapture(false);
    measure.toggle(false);
    if (scene && !S.savedView) S.savedView = scene.saveView();
    S.pipeId = pipeId;
    syncSceneModes();
    scene?.selectPipe(pipeId);
    scene?.framePipe(pipeId);
    const page = panels.pipePage(pipeId);
    updateSectionActive();
    await sheet.push(page);
    page.querySelector('.page-title')?.focus({ preventScroll: true });
  } else {
    const was = S.pipeId;
    S.pipeId = null;
    syncSceneModes();
    scene?.selectPipe(null);
    if (scene && S.savedView) scene.restoreView(S.savedView);
    S.savedView = null;
    await sheet.pop();
    updateSectionActive();
    const row = document.querySelector(`#slot-pipes [data-pipe="${CSS.escape(was || '')}"]`);
    (row || $('sheet-title')).focus({ preventScroll: true });
  }
}

// ── floating controls, View options, Export ───────────────────────────────

function labelTool(id, glyph, label) {
  $(id).replaceChildren(icon(glyph, 19), h('span', { class: 'tool-label', 'aria-hidden': 'true', text: label }));
}

labelTool('btn-back', 'chevronLeft', 'Scans');
labelTool('btn-measure', 'ruler', 'Measure');
labelTool('btn-section', 'section', 'Section');
labelTool('btn-view', 'layers', 'View');
labelTool('btn-export', 'share', 'Export');
$('btn-reset').replaceChildren(icon('reset', 20));
if (fine()) {
  $('btn-back').title = 'Back to scans';
  $('btn-measure').title = 'Measure (M)';
  $('btn-section').title = 'Cross-section (S)';
  $('btn-view').title = 'View options';
  $('btn-export').title = 'Export';
  $('btn-reset').title = 'Reset view (R)';
}

$('btn-back').addEventListener('click', () => goBack({}));
$('btn-measure').addEventListener('click', () => measure.toggle());
$('btn-section').addEventListener('click', openSection);
$('sheet-badge').addEventListener('click', openChecks);
$('mode-surface').addEventListener('click', () => openCaptureMode(true));
$('mode-capture').addEventListener('click', () => openCaptureMode(false));
$('mode-analysis').addEventListener('click', () => setCapture(false, { reframe: true }));
$('btn-detail').addEventListener('click', toggleDetail);
$('btn-scan-preview').addEventListener('click', () => {
  S.surfaceIntro = false;
  if (S.surfaceScanning) scene.interruptReveal();
  else scene.reveal('surface');
});
for (const type of ['pointerdown', 'wheel', 'keydown']) {
  canvas.addEventListener(type, () => { S.surfaceIntro = false; }, { passive: true });
}
reducedMotion.addEventListener?.('change', syncScanPreview);
$('btn-export').addEventListener('click', (e) => { if (S.meta?.status === 'done') exportSheet.show(e.currentTarget); });
$('btn-reset').addEventListener('click', () => scene?.frame('home'));
if (!scene) { $('btn-measure').disabled = true; $('btn-measure').title = '3D view unavailable'; }

function openCaptureMode(surface) {
  S.surfaceIntro = false;
  S.surface = surface;
  if (!S.capture) {
    if (sheet.mode === 'sheet') sheet.setDetent('collapsed');
    setCapture(true, { reframe: true });
    return;
  }
  scene.setSurfaceMode(surface);
  syncSceneModes();
  renderLegend();
}

async function openSection() {
  if (S.view !== 'scan' || !S.model || S.pipeId) return;
  setCapture(false);
  if (sheet.mode === 'sheet' && sheet.detent === 'collapsed') await sheet.setDetent('medium');
  $('slot-section').scrollIntoView({ block: 'start', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
  panels.focusSection();
}

async function openChecks() {
  const token = S.token;
  setCapture(false);
  if (sheet.mode === 'sheet') await sheet.setDetent('large');
  if (token !== S.token) return;
  const heading = $('h-checks');
  if (!heading) return;
  heading.tabIndex = -1;
  heading.focus({ preventScroll: true });
  heading.scrollIntoView({ block: 'start', behavior: reducedMotion.matches ? 'auto' : 'smooth' });
}

function setResetVisible(on) {
  const b = $('btn-reset');
  if (on === !b.hidden) return;
  if (on) {
    b.hidden = false;
    springTo(b, [{ opacity: 0, transform: 'scale(0.8)' }, { opacity: 1, transform: 'scale(1)' }], { token: 'snappy' });
  } else {
    b.hidden = true;
  }
}

const viewState = () => ({
  colorMode: S.colorMode,
  hasRgb: !!S.prepared?.rgb,
  layers: { ...S.layers },
  classes: Object.keys(S.classes).map(Number)
    .sort((a, b) => (LABELS[a]?.quiet ? 10 : 0) + a - ((LABELS[b]?.quiet ? 10 : 0) + b))
    .map((id) => ({ id, name: LABELS[id]?.name || `Class ${id}`, count: S.prepared?.counts[id] || 0, countText: fmtInt(S.prepared?.counts[id] || 0), visible: S.classes[id] !== false })),
  pointSizeMm: (S.capture ? S.capturePointSize : S.pointSize) * 1000,
  themeSetting: S.themeSetting,
});

const viewActions = {
  setColorMode(mode) {
    if (scene && !scene.setColorMode(mode)) return;
    S.colorMode = mode;
    setCapture(false);
    renderLegend();
    syncViews();
  },
  setLayer(name, on) {
    S.layers[name] = !!on;
    setCapture(false);
    scene?.setLayerVisible(name, !!on);
    syncViews();
  },
  setClass(id, on) {
    S.classes[id] = !!on;
    setCapture(false);
    scene?.setClassVisible(Number(id), !!on);
    panels.redraw?.();
    announce(`${LABELS[id]?.name || 'Class'} ${on ? 'shown' : 'hidden'}.`);
    syncViews();
  },
  setPointSize(m) {
    const size = Math.min(0.08, Math.max(0.005, m));
    if (S.capture) S.capturePointSize = size;
    else S.pointSize = size;
    scene?.setPointSize(size);
    syncViews();
  },
  setTheme: (t) => setThemeSetting(t),
  topView() { closePopover(); scene?.frame('top'); },
  shortcuts() { closePopover({ focus: false }); helpSheet.show($('btn-view')); },
};

const views = [new ViewOptions($('view-popover'), viewState, viewActions)];
const viewGroup = h('div', { class: 'view-group' });
$('slot-view').replaceChildren(h('h2', { class: 'group-title', text: 'View' }), viewGroup);
views.push(new ViewOptions(viewGroup, viewState, viewActions));
function syncViews() { for (const v of views) v.sync(); }
function renderViews() { for (const v of views) v.render(); }

const popover = $('view-popover');
function positionPopover() { /* CSS places it under the button in both layouts */ }
function openPopover() {
  if (S.popover) return;
  S.popover = true;
  popover.hidden = false;
  syncViews();
  $('btn-view').setAttribute('aria-expanded', 'true');
  springTo(popover, [{ opacity: 0, transform: 'scale(0.92)' }, { opacity: 1, transform: 'scale(1)' }], { token: 'snappy' });
  (popover.querySelector('button:not(:disabled), input') || popover).focus({ preventScroll: true });
}
function closePopover({ focus = true } = {}) {
  if (!S.popover) return;
  S.popover = false;
  $('btn-view').setAttribute('aria-expanded', 'false');
  const anim = springTo(popover, [{ opacity: 1, transform: 'scale(1)' }, { opacity: 0, transform: 'scale(0.96)' }], { token: 'snappy' });
  anim.finished.then(() => { if (!S.popover) { popover.hidden = true; popover.style.opacity = ''; popover.style.transform = ''; } });
  if (focus) $('btn-view').focus({ preventScroll: true });
}
$('btn-view').addEventListener('click', () => (S.popover ? closePopover() : openPopover()));
document.addEventListener('pointerdown', (e) => {
  if (S.popover && !popover.contains(e.target) && !$('btn-view').contains(e.target)) closePopover({ focus: false });
}, true);

// ── first-run tip ───────────────────────────────────────────────────────────

let tipTimer = 0;
let tipShownThisLoad = false;
function scheduleTip() {
  if (tipShownThisLoad || store.get('localStorage', 'tt-tip-v1') || !scene || S.view !== 'scan') return;
  clearTimeout(tipTimer);
  tipTimer = setTimeout(() => {
    if (S.view !== 'scan' || S.pipeId) return;
    tipShownThisLoad = true;
    const tip = $('tip');
    tip.replaceChildren(
      h('p', { text: coarse()
        ? 'Drag to look around. Pull the sheet up for the section and all measurements.'
        : 'Drag to look around, right-drag to move, scroll to zoom. The section and all measurements are on the right.' }),
      h('button', { type: 'button', class: 'btn-text', text: 'OK', onclick: () => dismissTip() }));
    tip.hidden = false;
    S.tipVisible = true;
    const x = wideMq.matches ? '0px' : '-50%';
    springTo(tip, [{ opacity: 0, transform: `translate3d(${x}, 8px, 0)` }, { opacity: 1, transform: `translate3d(${x}, 0, 0)` }], { token: 'snappy' });
  }, 300);
}
function hideTip() {
  clearTimeout(tipTimer);
  $('tip').hidden = true;
  S.tipVisible = false;
}
function dismissTip() {
  clearTimeout(tipTimer);
  if (!S.tipVisible) return;
  store.set('localStorage', 'tt-tip-v1', '1');
  S.tipVisible = false;
  const tip = $('tip');
  fade(tip, 1, 0).then(() => { tip.hidden = true; tip.style.opacity = ''; });
}

// ── events from the scene, measuring and the section ───────────────────────

bus.addEventListener('tt:pipe-tap', (e) => selectPipe(e.detail.id));
bus.addEventListener('tt:empty-tap', () => { if (S.pipeId) selectPipe(null); });
bus.addEventListener('tt:camera-moved', (e) => {
  S.cameraMoved = !!e.detail.moved;
  setResetVisible(S.cameraMoved && S.view === 'scan');
  if (S.cameraMoved) dismissTip();
});
bus.addEventListener('tt:reveal', (e) => {
  S.reveal = e.detail.state;
  if (e.detail.kind !== 'surface') return;
  S.surfaceScanning = e.detail.state === 'running';
  syncScanPreview();
});
bus.addEventListener('tt:station', (e) => { S.station = e.detail.station; });
bus.addEventListener('tt:measure', (e) => {
  const was = S.measuring;
  S.measuring = !!e.detail.active;
  if (S.measuring) S.surfaceIntro = false;
  S.distances = e.detail.count;
  $('btn-measure').setAttribute('aria-pressed', String(S.measuring));
  scene?.setMeasuring(S.measuring);
  syncSceneModes();
  renderLegend();
  if (S.measuring && !was && sheet.mode === 'sheet' && sheet.detent !== 'collapsed') sheet.setDetent('collapsed');
});

// ── keyboard ────────────────────────────────────────────────────────────────

document.addEventListener('keydown', (e) => {
  if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
  if (document.querySelector('dialog[open]')) return; // dialogs handle their own keys (Esc closes)
  const t = e.target;
  if (t instanceof HTMLElement && (t.matches('input:not([type="range"]):not([type="checkbox"]), textarea, select') || t.isContentEditable)) return;
  const key = e.key;
  const inScan = S.view === 'scan';
  if (key === 'Escape') {
    if (S.popover) closePopover();
    else if (measure.active && measure.pending) measure.cancelPending();
    else if (measure.active) measure.toggle(false);
    else if (S.pipeId) selectPipe(null);
    else return;
    e.preventDefault();
    return;
  }
  if (t instanceof HTMLElement && t.matches('input[type="range"], [role="slider"]') && key.startsWith('Arrow')) return;
  const onCanvas = t === canvas;
  const lower = key.length === 1 ? key.toLowerCase() : key;
  const step = (d) => { if (inScan && S.model) panels.step(d); };
  const actions = {
    u: () => importer.open(),
    '?': () => { if (fine()) helpSheet.show(); },
    m: () => inScan && measure.toggle(),
    s: openSection,
    t: () => inScan && scene?.frame('top'),
    r: () => inScan && scene?.frame('home'),
    o: () => inScan && viewActions.setLayer('outline', !S.layers.outline),
    p: () => inScan && viewActions.setLayer('pipes', !S.layers.pipes),
    g: () => inScan && viewActions.setLayer('grid', !S.layers.grid),
    '[': () => step(e.shiftKey ? -1 : -0.25),
    ']': () => step(e.shiftKey ? 1 : 0.25),
    '{': () => step(-1),
    '}': () => step(1),
    Backspace: () => inScan && measure.removeLast(),
    Delete: () => inScan && measure.removeLast(),
    '+': () => onCanvas && scene?.zoomBy(0.8),
    '=': () => onCanvas && scene?.zoomBy(0.8),
    '-': () => onCanvas && scene?.zoomBy(1.25),
  };
  if (inScan && /^[1-6]$/.test(key)) {
    const c = viewState().classes[Number(key) - 1];
    if (c) viewActions.setClass(c.id, !c.visible);
    e.preventDefault();
    return;
  }
  const fn = actions[lower];
  if (!fn) return;
  if ((key === 'Backspace' || key === 'Delete') && !(inScan && measure.items.length)) return;
  if (['+', '=', '-'].includes(key) && !onCanvas) return;
  fn();
  e.preventDefault();
});

$('btn-import').addEventListener('click', (e) => importer.open(e.currentTarget));
$('btn-capture').addEventListener('click', (e) => captureSheet.open(e.currentTarget));
$('btn-home-demo').addEventListener('click', async (e) => {
  const demo = home.scans.find((s) => s.filename === 'basic.synthetic' && s.status !== 'failed');
  if (demo) { navigate({ scanId: demo.id }); return; }
  const button = e.currentTarget;
  button.disabled = true;
  button.textContent = 'Preparing demo…';
  try { await importer.demo(); }
  finally { button.disabled = false; button.textContent = 'Explore synthetic demo'; }
});

// ── test hooks (harmless helpers; every one goes through the UI's code path) ─

function ready() {
  return new Promise((resolve) => {
    let calm = 0;
    const check = () => {
      const busy = S.routing > 0 || motionActive() > 0 || !!scene?.stats.animating || S.loading
        || (S.view === 'scan' && S.meta?.status === 'done' && !!scene && !S.canvasShown);
      calm = busy ? 0 : calm + 1;
      if (calm >= 3) resolve(); else setTimeout(check, 16);
    };
    check();
  });
}

window.__tt = {
  openScan: async (id) => { if (!SCAN_ID_RE.test(String(id))) throw new Error('bad id'); await navigate({ scanId: id }); await ready(); },
  closeScan: async () => { if (S.scanId) await goBack({}); await ready(); },
  setDetent: async (name) => { await sheet.setDetent(name); await ready(); },
  selectPipe: async (id) => { await selectPipe(id || null); await ready(); },
  setStation: (m) => panels.setStation(m),
  startMeasure: () => measure.toggle(true),
  ready,
  thumbsReady: () => home.thumbsReady(),
  benchmark: (frames = 60) => (scene ? scene.benchmark(frames) : NaN),
  state: () => {
    const st = scene?.stats;
    return {
      view: S.view, scanId: S.scanId, status: S.meta?.status || null, detent: sheet.mode === 'inspector' ? 'inspector' : sheet.detent,
      page: sheet.page, selectedPipe: S.pipeId, station: panels.station, measuring: measure.active,
      distances: measure.items.map((i) => i.distance), colorMode: S.colorMode, layers: { ...S.layers },
      classes: Object.fromEntries(Object.entries(S.classes).map(([k, v]) => [k, v !== false])), pointSize: S.pointSize,
      theme: resolvedTheme(), themeSetting: S.themeSetting, cameraMoved: S.cameraMoved, reveal: S.reveal,
      animating: motionActive() > 0 || !!st?.animating, scene: st ? { frames: st.frames, points: st.points, edl: st.edl } : null,
      thumbs: home.thumbState(), tipVisible: S.tipVisible, sheetVisible: Math.round(sheet.visible), lastError: S.lastError,
    };
  },
};

// ── boot ────────────────────────────────────────────────────────────────────

applyTheme();
api('/api/limits').then((l) => importer.setLimits(l)).catch(() => importer.setLimits(null));
window.__ttBooted = true;
document.getElementById('boot-fail')?.remove();
await home.load();
route('boot');
