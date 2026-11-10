// Scans (home): the scan library, card thumbnails cached in IndexedDB, polling while
// a scan is analysed, the empty and error states; the Import sheet with drag &
// drop and upload progress; and the card ↔ full-screen transition.
import {
  DEFAULT_LIMITS, SCAN_ID_RE, apiErrorMessage, cardFacts, coverScale, coverTransform, fmtBytes, fmtInt, importSentence,
  insetClip, parsePointBuffer, prepareCloud, scanNameFromFile, thumbKey, trenchModel, validateUpload,
} from './core.js';
import { fade, reducedMotion, springTo, track } from './motion.js';
import { modalSheet } from './sheet.js';
import { announce, api, badge, h, icon } from './ui.js';

const $ = (id) => document.getElementById(id);
const THUMB_POINTS = 80000;
const FEATURE_POINTS = 400000;
const busy = (s) => s.status === 'queued' || s.status === 'processing';
const idle = (fn) => (window.requestIdleCallback ? requestIdleCallback(fn, { timeout: 800 }) : setTimeout(fn, 200));

// ── thumbnail cache (IndexedDB, memory fallback) ────────────────────────────

const idb = (() => {
  let dbp = null;
  const open = () => {
    if (!dbp) {
      dbp = new Promise((resolve) => {
        try {
          const req = indexedDB.open('trenchtwin', 1);
          req.onupgradeneeded = () => req.result.createObjectStore('thumbs');
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => resolve(null);
          req.onblocked = () => resolve(null);
        } catch { resolve(null); }
      });
    }
    return dbp;
  };
  const run = async (mode, fn) => {
    const db = await open();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction('thumbs', mode);
        const req = fn(tx.objectStore('thumbs'));
        tx.oncomplete = () => resolve(req ? req.result ?? null : null);
        tx.onerror = () => resolve(null);
        tx.onabort = () => resolve(null);
      } catch { resolve(null); }
    });
  };
  return {
    get: (key) => run('readonly', (s) => s.get(key)),
    put: (key, value) => run('readwrite', (s) => s.put(value, key)),
    keys: () => run('readonly', (s) => s.getAllKeys()),
    del: (key) => run('readwrite', (s) => s.delete(key)),
  };
})();

// ── card ↔ full-screen transition (#expand-layer) ───────────────────────────

const layer = () => $('expand-layer');

function placeAt(el, r) {
  Object.assign(el.style, { left: `${r.x}px`, top: `${r.y}px`, width: `${r.w}px`, height: `${r.h}px`, transformOrigin: '0 0' });
}

/**
 * The card's thumbnail grows into the full-screen 3D area with its corner
 * radius and the image's cover transform easing together.
 * The layer stays up (as the loading state) until releaseLayer().
 */
export async function expandFromCard({ card, url, to }) {
  const L = layer();
  const vw = window.innerWidth, vh = window.innerHeight;
  let el;
  if (url) {
    el = h('img', { src: url, alt: '', decoding: 'sync' });
    try { await Promise.race([el.decode(), new Promise((r) => setTimeout(r, 120))]); } catch { /* shown as soon as it decodes */ }
  } else {
    el = h('div', { class: 'expand-blank' });
  }
  placeAt(el, to);
  L.style.opacity = '1';
  L.style.clipPath = '';
  L.replaceChildren(el);
  L.hidden = false;
  if (!card || reducedMotion.matches) {
    await fade(L, 0, 1);
    return;
  }
  // The thumbnail is 16:10 and fills the card; the same image covers the target area.
  const sA = coverScale(16, 10, to.w, to.h);
  const shown = { w: 16 * sA, h: 10 * sA };
  const s = coverScale(shown.w, shown.h, card.w, card.h);
  const t = coverTransform(to, to, card, s);
  const a = springTo(L, [{ clipPath: insetClip(card, vw, vh, card.radius) }, { clipPath: insetClip(to, vw, vh, 0) }], { token: 'smooth' });
  const b = springTo(el, [{ transform: `translate(${t.x}px, ${t.y}px) scale(${s})` }, { transform: 'translate(0px, 0px) scale(1)' }], { token: 'smooth' });
  await track(Promise.all([a.finished, b.finished]));
}

/**
 * The current 3D frame shrinks back into the card: rounded clip, cover
 * transform, and from 60 % of the way the card's own thumbnail fades in.
 */
export async function collapseToCard({ frame, area, card, url }) {
  const L = layer();
  const vw = window.innerWidth, vh = window.innerHeight;
  const full = { x: 0, y: 0, w: vw, h: vh };
  const kids = [];
  if (frame) { frame.className = 'expand-frame'; placeAt(frame, full); kids.push(frame); }
  else { const b = h('div', { class: 'expand-blank' }); placeAt(b, full); kids.push(b); }
  let thumb = null;
  if (card && url) { thumb = h('img', { src: url, alt: '', class: 'expand-thumb' }); placeAt(thumb, card); thumb.style.opacity = '0'; kids.push(thumb); }
  L.replaceChildren(...kids);
  L.style.opacity = '1';
  L.style.clipPath = insetClip(area, vw, vh, 0);
  L.hidden = false;
  if (!card || reducedMotion.matches) {
    await fade(L, 1, 0);
    releaseLayer(true);
    return;
  }
  const s = coverScale(area.w, area.h, card.w, card.h);
  const t = coverTransform(full, area, card, s);
  const moving = kids[0];
  const anims = [
    springTo(L, [{ clipPath: insetClip(area, vw, vh, 0) }, { clipPath: insetClip(card, vw, vh, card.radius) }], { token: 'smooth' }),
    springTo(moving, [{ transform: 'translate(0px, 0px) scale(1)' }, { transform: `translate(${t.x}px, ${t.y}px) scale(${s})` }], { token: 'smooth' }),
  ];
  if (thumb) anims.push(springTo(thumb, [{ opacity: 0, offset: 0 }, { opacity: 0, offset: 0.6 }, { opacity: 1 }], { token: 'smooth' }));
  await track(Promise.all(anims.map((a) => a.finished)));
  releaseLayer(true);
}

/** Fade the expand layer away (the live view is ready under it) or drop it at once. */
export async function releaseLayer(now = false) {
  const L = layer();
  if (L.hidden) return;
  if (!now) await fade(L, Number(L.style.opacity || 1), 0);
  L.hidden = true;
  L.replaceChildren();
  L.style.clipPath = '';
  L.style.opacity = '';
}

// ── Scans ───────────────────────────────────────────────────────────────────

/**
 * @param opts {getScene(): TrenchScene|null, theme(): 'light'|'dark', onOpen(id)}
 */
export function createHome(opts) {
  const grid = $('scan-grid');
  const library = $('scan-library');
  const scroller = $('home-scroll');
  const bar = $('home-bar');
  const count = $('scan-count');
  const stateEl = $('home-state');
  const featureImage = $('feature-image');
  const featurePreview = featureImage.parentElement;
  const featureLink = $('feature-link');
  const featureName = $('feature-name');
  const featurePoints = $('feature-points');
  const featureStatus = $('feature-status');
  const S = {
    scans: [], cards: new Map(), analyses: new Map(), loaded: false, pollTimer: 0, error: null,
    urls: new Map(), queue: [], running: null, paused: false, waiters: [], visible: new Set(), failed: new Set(),
  };
  const featuredScan = () => S.scans.find((scan) => scan.status === 'done' && !scan.filename?.toLowerCase().endsWith('.synthetic'))
    || S.scans.find((scan) => scan.status === 'done');
  featureImage.addEventListener('load', () => featureImage.classList.add('loaded'));

  scroller.addEventListener('scroll', () => {
    bar.classList.toggle('scrolled', scroller.scrollTop > 4);
  }, { passive: true });

  featureLink.addEventListener('click', (e) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    opts.onOpen(featureLink.dataset.id);
  });

  function renderFeature() {
    const summary = featuredScan();
    const url = summary && S.urls.get(thumbKey(summary, opts.theme()));
    const empty = $('feature-empty');
    featureImage.hidden = !url;
    empty.hidden = !!url;
    if (!url) {
      featureImage.removeAttribute('src');
      const unavailable = summary && (!opts.getScene() || S.failed.has(thumbKey(summary, opts.theme())));
      empty.textContent = unavailable ? 'Preview unavailable' : summary ? 'Preparing scan preview…' : 'Import a point cloud to see it here.';
    } else if (featureImage.getAttribute('src') !== url) {
      featureImage.classList.remove('loaded');
      featureImage.src = url;
    }
    featureLink.hidden = !summary;
    $('btn-home-demo').hidden = !!summary || !!S.error;
    $('welcome-note').hidden = !!summary || !!S.error;
    featureName.textContent = summary?.name || 'Scan preview';
    featurePoints.hidden = !summary?.n_points;
    featurePoints.textContent = summary?.n_points ? `${fmtInt(summary.n_points)} points` : '';
    featureStatus.hidden = !summary;
    if (summary) featureStatus.replaceChildren(badge(cardFacts(summary, S.analyses.get(summary.id)).badge));
    if (!summary) { featureLink.removeAttribute('href'); delete featureLink.dataset.id; return; }
    featureLink.href = `#${summary.id}`;
    featureLink.dataset.id = summary.id;
  }

  const io = 'IntersectionObserver' in window ? new IntersectionObserver((entries) => {
    for (const e of entries) {
      const id = e.target.dataset.id;
      if (e.isIntersecting) S.visible.add(id); else S.visible.delete(id);
    }
  }, { root: scroller, rootMargin: '200px' }) : null;

  // ── cards ──
  function cardFor(summary) {
    let item = S.cards.get(summary.id);
    if (!item) {
      const thumb = h('div', { class: 'card-thumb' }, h('span', { class: 'thumb-art', 'aria-hidden': 'true' }, icon('trench', 96, { stroke: 1.5 })));
      const body = h('div', { class: 'card-body' });
      const link = h('a', { class: 'card', href: `#${summary.id}`, 'data-id': summary.id }, thumb, body);
      link.addEventListener('click', (e) => {
        if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
        e.preventDefault();
        opts.onOpen(summary.id);
      });
      item = { el: h('div', { role: 'listitem', class: 'card-item', 'data-id': summary.id }, link), link, thumb, body, sig: '' };
      S.cards.set(summary.id, item);
      io?.observe(item.el);
    }
    fillCard(item, summary);
    return item;
  }

  function fillCard(item, summary) {
    const f = cardFacts(summary, S.analyses.get(summary.id) || null);
    const sig = JSON.stringify([f, summary.status]);
    if (sig === item.sig) return;
    item.sig = sig;
    item.body.replaceChildren(
      h('div', { class: 'card-row' }, h('span', { class: 'card-name', text: f.name }), badge(f.badge)),
      h('p', { class: 'footnote card-foot', text: f.footnote }),
      f.chips.length ? h('div', { class: 'chips' }, f.chips.map((c) => h('span', { class: 'chip', text: c }))) : null,
      h('p', { class: 'footnote card-action', 'aria-hidden': 'true', text: 'Open scan ↗' }),
    );
    item.thumb.querySelectorAll('.thumb-note, .indeterminate').forEach((n) => n.remove());
    if (busy(summary)) item.thumb.append(h('span', { class: 'thumb-note', text: 'Analysing…' }), h('span', { class: 'indeterminate', 'aria-hidden': 'true' }));
    else if (summary.status === 'failed') item.thumb.append(h('span', { class: 'thumb-note fail', text: 'Couldn’t analyse' }));
    showThumb(item, summary);
  }

  function showThumb(item, summary) {
    const url = summary.status === 'done' ? S.urls.get(thumbKey(summary, opts.theme())) : null;
    let img = item.thumb.querySelector('img');
    if (!url) { img?.remove(); return; }
    if (img && img.getAttribute('src') === url) return;
    if (!img) {
      img = h('img', { alt: '', decoding: 'async' });
      img.addEventListener('load', () => img.classList.add('loaded'));
      item.thumb.append(img);
    }
    img.classList.remove('loaded');
    img.src = url;
  }

  function render({ enter = true } = {}) {
    const featured = featuredScan();
    const others = S.scans.filter((s) => s.id !== featured?.id);
    const ids = new Set(others.map((s) => s.id));
    for (const [id, item] of S.cards) {
      if (!ids.has(id)) { io?.unobserve(item.el); item.el.remove(); S.cards.delete(id); }
    }
    const fresh = [];
    others.forEach((s, i) => {
      const isNew = !S.cards.has(s.id);
      const item = cardFor(s);
      if (grid.children[i] !== item.el) grid.insertBefore(item.el, grid.children[i] || null);
      if (isNew && S.loaded && enter) fresh.push(item.el);
    });
    for (const el of fresh) springTo(el, [{ opacity: 0, transform: 'translate3d(0, 8px, 0)' }, { opacity: 1, transform: 'translate3d(0, 0, 0)' }], { token: 'snappy' });
    renderState(others.length);
    renderFeature();
    S.loaded = true;
    if (featured) wantThumb(featured);
    for (const s of others) if (s.status === 'done') wantThumb(s);
    kick();
  }

  function renderState(librarySize = 0) {
    library.hidden = librarySize === 0;
    count.textContent = `${librarySize} ${librarySize === 1 ? 'scan' : 'scans'}`;
    if (S.error && !S.scans.length) {
      stateEl.replaceChildren(
        h('p', { text: S.error }),
        h('button', { type: 'button', class: 'btn-filled auto', text: 'Try again', onclick: () => load() }));
      stateEl.hidden = false;
    } else {
      stateEl.hidden = true;
    }
  }

  async function load() {
    clearTimeout(S.pollTimer);
    try {
      const list = await api('/api/scans', { messageFor: apiErrorMessage });
      S.error = null;
      S.scans = Array.isArray(list) ? list.filter((s) => s && SCAN_ID_RE.test(s.id || '')) : [];
      const first = !S.loaded;
      render();
      if (first) pruneCache();
    } catch (err) {
      S.error = err.message;
      if (!S.scans.length) { S.loaded = true; renderState(); renderFeature(); }
    }
    if (S.scans.some(busy)) S.pollTimer = setTimeout(load, 1000);
    return !S.error;
  }

  function upsert(meta) {
    if (!meta || !SCAN_ID_RE.test(meta.id || '')) return;
    const { analysis, ...summary } = meta;
    if (analysis) S.analyses.set(meta.id, analysis);
    const i = S.scans.findIndex((s) => s.id === meta.id);
    if (i >= 0) S.scans[i] = { ...S.scans[i], ...summary };
    else S.scans.unshift(summary);
    render();
    if (S.scans.some(busy) && !S.pollTimer) S.pollTimer = setTimeout(load, 1000);
  }

  // ── thumbnails ──
  function wantThumb(s) {
    const key = thumbKey(s, opts.theme());
    if (S.urls.has(key) || S.failed.has(key) || S.queue.some((q) => q.key === key) || S.running?.key === key) return;
    const job = { key, summary: s, cached: null };
    S.queue.push(job);
  }

  function pickNext() {
    const featured = featuredScan()?.id;
    const first = S.queue.findIndex((j) => j.summary.id === featured);
    const i = first >= 0 ? first : S.queue.findIndex((j) => S.visible.has(j.summary.id));
    return S.queue.splice(i >= 0 ? i : 0, 1)[0];
  }

  function kick() {
    if (S.running || S.paused || !S.queue.length) { settleWaiters(); return; }
    const job = pickNext();
    const ctrl = new AbortController();
    S.running = { key: job.key, ctrl };
    const done = () => { S.running = null; renderFeature(); settleWaiters(); if (!S.paused) idle(kick); };
    (async () => {
      const cached = await idb.get(job.key);
      if (cached && cached.data) {
        setUrl(job.key, new Blob([cached.data], { type: cached.type || 'image/jpeg' }));
        return;
      }
      const scene = opts.getScene();
      if (!scene) { S.failed.add(job.key); return; }
      await new Promise((r) => idle(r));
      if (ctrl.signal.aborted) throw new DOMException('paused', 'AbortError');
      const id = job.summary.id;
      let analysis = S.analyses.get(id);
      if (!analysis) {
        const meta = await api(`/api/scans/${id}`, { signal: ctrl.signal });
        analysis = meta.analysis || null;
        if (analysis) S.analyses.set(id, analysis);
      }
      const featured = featuredScan()?.id === id;
      const budget = featured ? FEATURE_POINTS : THUMB_POINTS;
      const resp = await fetch(`/api/scans/${id}/points?max_points=${budget}`, { signal: ctrl.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const buffer = await resp.arrayBuffer();
      if (ctrl.signal.aborted || S.paused) throw new DOMException('paused', 'AbortError');
      const model = trenchModel(analysis);
      const prepared = prepareCloud(parsePointBuffer(buffer), model);
      const blob = await scene.renderSnapshot(prepared, model, { theme: job.key.includes('|dark|') ? 'dark' : 'light' });
      await saveThumb(job.key, blob);
      const item = S.cards.get(id);
      if (item) fillCard(item, S.scans.find((s) => s.id === id) || job.summary);
    })().catch((err) => {
      if (err?.name === 'AbortError') S.queue.unshift(job);
      else S.failed.add(job.key);
    }).finally(done);
  }

  function setUrl(key, blob) {
    const old = S.urls.get(key);
    if (old) URL.revokeObjectURL(old);
    S.urls.set(key, URL.createObjectURL(blob));
    const id = key.split('|')[0];
    const item = S.cards.get(id);
    const s = S.scans.find((x) => x.id === id);
    if (item && s) showThumb(item, s);
    renderFeature();
  }

  async function saveThumb(key, blob) {
    setUrl(key, blob);
    try { await idb.put(key, { type: blob.type, data: await blob.arrayBuffer() }); } catch { /* memory only */ }
  }

  async function pruneCache() {
    const keys = await idb.keys();
    if (!Array.isArray(keys)) return;
    const ids = new Set(S.scans.map((s) => s.id));
    for (const k of keys) if (!ids.has(String(k).split('|')[0])) idb.del(k);
  }

  function thumbsDone() {
    if (!opts.getScene()) return true;
    return !S.running && !S.queue.length;
  }
  function settleWaiters() {
    if (!thumbsDone()) return;
    const w = S.waiters.splice(0);
    w.forEach((r) => r());
  }

  return {
    load,
    upsert,
    get scans() { return S.scans; },
    summary: (id) => S.scans.find((s) => s.id === id) || null,
    card: (id) => featureLink.dataset.id === id ? featureLink : S.cards.get(id)?.link || null,
    /** Viewport rect of a card's thumbnail, scrolled into view first (null when it is not listed). */
    thumbRect(id) {
      if (featureLink.dataset.id === id) {
        const r = featureImage.hidden ? { width: 0 } : featurePreview.getBoundingClientRect();
        const radius = parseFloat(getComputedStyle(featurePreview.parentElement).borderTopLeftRadius);
        return r.width > 0 ? { x: r.left, y: r.top, w: r.width, h: r.height, radius } : null;
      }
      const item = S.cards.get(id);
      if (!item || library.hidden) return null;
      const r0 = item.thumb.getBoundingClientRect();
      if (r0.top < bar.offsetHeight || r0.bottom > window.innerHeight) item.el.scrollIntoView({ block: 'center', behavior: 'instant' });
      const r = item.thumb.getBoundingClientRect();
      const radius = parseFloat(getComputedStyle(item.link).borderTopLeftRadius);
      return r.width > 0 ? { x: r.left, y: r.top, w: r.width, h: r.height, radius } : null;
    },
    thumbUrl(id) {
      const s = S.scans.find((x) => x.id === id);
      return s && s.status === 'done' ? S.urls.get(thumbKey(s, opts.theme())) || null : null;
    },
    /** Render a missing thumbnail from a cloud already loaded by the scan view. */
    async snapshotFrom(id, prepared, model) {
      const s = S.scans.find((x) => x.id === id);
      const scene = opts.getScene();
      if (!s || s.status !== 'done' || !scene || !prepared) return;
      const key = thumbKey(s, opts.theme());
      if (S.urls.has(key)) return;
      try {
        S.queue = S.queue.filter((j) => j.key !== key);
        await saveThumb(key, await scene.renderSnapshot(prepared, model, { theme: opts.theme() }));
      } catch { /* the queue will try again */ }
    },
    pauseThumbs() { S.paused = true; S.running?.ctrl.abort(); },
    resumeThumbs() { S.paused = false; idle(kick); },
    thumbsReady() {
      return new Promise((r) => { S.waiters.push(r); settleWaiters(); });
    },
    thumbState() { return { ready: S.urls.size, pending: S.queue.length + (S.running ? 1 : 0) }; },
    setTheme() {
      renderFeature();
      for (const s of S.scans) {
        const item = S.cards.get(s.id);
        if (item) showThumb(item, s);
        if (s.status === 'done') wantThumb(s);
      }
      if (!S.paused) idle(kick);
    },
    setInert(on) {
      const home = $('home');
      if (on) home.setAttribute('inert', ''); else home.removeAttribute('inert');
      home.setAttribute('aria-hidden', on ? 'true' : 'false');
    },
  };
}

// ── Import sheet, upload, drop zone ─────────────────────────────────────────

/**
 * @param opts {banner(text, {kind}), onDone(meta, {fresh: true})}
 */
export function createImport(opts) {
  const dialog = $('import-sheet');
  const body = $('import-body');
  const fileInput = $('file-input');
  const sheet = modalSheet(dialog);
  const S = { limits: { ...DEFAULT_LIMITS }, xhr: null, file: null, loaded: 0, total: 0, reading: false, error: null, demo: false };

  function idleView() {
    const choose = h('button', { type: 'button', class: 'btn-filled', text: S.error ? 'Choose another file' : 'Choose file', onclick: pick });
    return [
      S.error
        ? h('p', { class: 'import-error', role: 'alert' }, icon('fail', 17), h('span', { text: S.error }))
        : h('p', { class: 'import-text', text: importSentence(S.limits) }),
      h('div', { class: 'import-actions' }, choose,
        h('button', { type: 'button', class: 'btn-text', text: 'Try the demo trench', disabled: S.demo, onclick: demo })),
    ];
  }

  function progressView() {
    const p = S.total ? S.loaded / S.total : 0;
    const bar = h('div', {
      class: `import-bar${S.reading ? ' indeterminate-bar' : ''}`, role: 'progressbar', 'aria-label': 'Upload',
      'aria-valuemin': '0', 'aria-valuemax': '100',
    }, h('i'));
    if (!S.reading) { bar.setAttribute('aria-valuenow', String(Math.round(p * 100))); bar.style.setProperty('--p', String(p)); }
    return [
      h('p', { class: 'import-file', text: S.file?.name || '' }),
      h('p', { class: 'footnote import-meta', text: S.reading ? 'Reading the file…' : `${fmtBytes(S.loaded)} of ${fmtBytes(S.total)}` }),
      bar,
      h('div', { class: 'import-actions' }, h('button', { type: 'button', class: 'btn-text', text: 'Cancel', onclick: () => S.xhr?.abort() })),
    ];
  }

  function draw() {
    const focused = body.contains(document.activeElement);
    body.replaceChildren(...(S.xhr ? progressView() : idleView()));
    if (focused) (body.querySelector('button:not(:disabled)') || dialog).focus();
  }

  function pick() {
    fileInput.accept = S.limits.formats.join(',');
    fileInput.click();
  }
  fileInput.addEventListener('change', () => {
    const f = fileInput.files && fileInput.files[0];
    fileInput.value = '';
    if (f) upload(f);
  });

  function finish(meta) {
    S.error = null;
    draw();
    sheet.close();
    opts.onDone(meta, { fresh: true });
  }

  function fail(message) {
    S.error = message;
    draw();
    announce(message);
    if (!dialog.open) sheet.show();
  }

  async function demo() {
    if (S.demo || S.xhr) return;
    S.demo = true;
    draw();
    try {
      const meta = await api('/api/scans/demo', { method: 'POST', body: { scenario: 'basic' }, messageFor: apiErrorMessage });
      S.demo = false;
      announce('Demo trench added. Analysing.');
      finish(meta);
    } catch (err) {
      S.demo = false;
      fail(err.message);
    }
  }

  function upload(file) {
    if (S.xhr) { opts.banner('An upload is already running. Wait for it or cancel it first.'); open(); return; }
    const problem = validateUpload(file, S.limits);
    if (problem) { fail(problem); return; }
    const form = new FormData();
    form.append('file', file, file.name);
    form.append('name', scanNameFromFile(file.name));
    const xhr = new XMLHttpRequest();
    Object.assign(S, { xhr, file, loaded: 0, total: file.size, reading: false, error: null });
    draw();
    if (!dialog.open) sheet.show();
    announce(`Uploading ${file.name}.`);
    let last = 0;
    xhr.upload.addEventListener('progress', (e) => {
      if (S.xhr !== xhr || !e.lengthComputable) return;
      S.loaded = e.loaded;
      S.total = e.total;
      const reading = e.loaded >= e.total;
      const now = performance.now();
      if (reading !== S.reading || now - last > 120) {
        last = now;
        if (reading && !S.reading) announce('Reading the file.');
        S.reading = reading;
        draw();
      }
    });
    xhr.addEventListener('load', () => {
      if (S.xhr !== xhr) return;
      S.xhr = null;
      if (xhr.status === 202) {
        let meta = null;
        try { meta = JSON.parse(xhr.responseText); } catch { /* below */ }
        if (!meta || !SCAN_ID_RE.test(meta.id || '')) { fail('The upload finished, but the reply was unreadable. Reload the page to see the scan.'); return; }
        announce(`Uploaded ${file.name}. Analysing.`);
        finish(meta);
      } else {
        fail(apiErrorMessage(xhr.status, xhr.responseText));
      }
    });
    xhr.addEventListener('error', () => { if (S.xhr === xhr) { S.xhr = null; fail(apiErrorMessage(0, null)); } });
    xhr.addEventListener('abort', () => {
      if (S.xhr !== xhr) return;
      S.xhr = null;
      S.error = null;
      draw();
      opts.banner('Upload cancelled.');
      announce('Upload cancelled.');
    });
    xhr.open('POST', '/api/scans');
    xhr.send(form);
  }

  function open(from) {
    if (!S.xhr) S.error = null;
    draw();
    sheet.show(from);
  }

  // Drop anywhere (desktop): a drop zone card, then the Import sheet in progress.
  let depth = 0;
  const dz = $('dropzone');
  dz.querySelector('.dropzone-icon')?.replaceChildren(icon('import', 32));
  const hasFiles = (e) => Array.from(e.dataTransfer?.types || []).includes('Files');
  window.addEventListener('dragenter', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    if (depth++ === 0) { dz.hidden = false; fade(dz, 0, 1); }
  });
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  window.addEventListener('dragleave', (e) => {
    if (!hasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (!depth) dz.hidden = true;
  });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    dz.hidden = true;
    const files = Array.from(e.dataTransfer.files || []);
    if (!files.length) return;
    if (files.length > 1) opts.banner(`${files.length} files dropped. Importing “${files[0].name}”.`);
    upload(files[0]);
  });

  return {
    open,
    upload,
    demo,
    get busy() { return !!S.xhr; },
    get open_() { return dialog.open; },
    close: () => sheet.close(),
    setLimits(l) {
      if (l && Array.isArray(l.formats) && l.formats.length) S.limits = { formats: l.formats, max_upload_mb: l.max_upload_mb ?? DEFAULT_LIMITS.max_upload_mb };
      $('dropzone-formats').textContent = importSentence(S.limits);
      if (!S.xhr) draw();
    },
  };
}
