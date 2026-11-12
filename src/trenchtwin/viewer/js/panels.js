// Sheet content: the Section group (mini plan, live section, values), the
// Trench, Pipes, Checks, Notes and Export groups, and the pipe detail page.
// Facts and words come from facts.js (pure, unit tested); this file only
// builds DOM and wires input. It never touches sheet geometry: the app moves
// the sheet and tells the panels whether the Section group is on screen.
import { fmtM, isNum, pipeFittingSkipped, profileAt, stationRange } from './core.js';
import {
  TRENCH_FOOTNOTE, checkRows, defaultStation, floorAlignmentNeedsReview, floorEvidence, floorEvidenceAt, nextFloorGap,
  offsetWords, pipeAnnouncement, pipeFacts, pipeRow, sectionSummary,
  sectionValues, sliceFootnote, stepStation, trenchRows,
} from './facts.js';
import { Spring, reducedMotion } from './motion.js';
import { MiniPlan } from './plan.js';
import { SectionView } from './section.js';
import { h, icon } from './ui.js';

/**
 * Downloads, report first: [file name, title, format, one-line description].
 * Every name is served by GET /api/scans/{id}/exports/{name} (tests/test_viewer.py).
 */
export const EXPORTS = [
  ['report.html', 'Report', 'HTML', 'Measurements, pipes and checks on one printable page'],
  ['report.pdf', 'Report', 'PDF', 'A4 as-built report: plan, section, pipes and checks'],
  ['drawing.dxf', 'Drawing', 'DXF', 'Plan, outline and pipes for CAD'],
  ['trench.geojson', 'Map', 'GeoJSON', 'Outline and pipes for GIS (local coordinates unless georeferenced)'],
  ['sections.csv', 'Sections', 'CSV', 'Width and depth at every cross-section'],
  ['profile.csv', 'Profile', 'CSV', 'Ground and floor heights along the trench'],
  ['utilities.csv', 'Pipes', 'CSV', 'Diameter, cover and position of each pipe'],
  ['classified.ply', 'Classified point cloud', 'PLY', 'Every point with its class'],
  ['analysis.json', 'Analysis data', 'JSON', 'The full analysis, for other tools'],
];

const STATUS_ICON = { pass: 'check', warn: 'warn', fail: 'fail' };
const FLOOR_STATUS = { observed: 'Floor observed', review: 'Review alignment', recapture: 'Recapture floor' };
/** Stations the user left each scan at (this page load). */
const remembered = new Map();

const title = (text, id) => h('h2', { class: 'group-title', id, text });

/** A colour dot (custom properties need setProperty; h()'s style object cannot set them). */
function dot(color) {
  const el = h('span', { class: 'dot', 'aria-hidden': 'true' });
  if (color) el.style.setProperty('--c', color);
  return el;
}
const pm = (text) => (text ? h('span', { class: 'pm', text }) : null);

/** A label/value row; `pmText` in the quieter weight next to the value. */
function row({ label, value, pm: pmText, sub }) {
  return h('div', { class: 'row' },
    h('div', { class: 'row-text' }, h('span', { class: 'row-label', text: label }), sub ? h('span', { class: 'row-sub', text: sub }) : null),
    h('span', { class: 'row-value' }, h('span', { text: value }), pm(pmText)));
}

function statusWord(status, word) {
  return h('span', { class: `status status-${status}` }, icon(STATUS_ICON[status], 13), h('span', { text: word }));
}

function checkRow(c) {
  return h('div', { class: 'row check-row' },
    h('div', { class: 'row-text' }, h('span', { class: 'row-label', text: c.title }), c.sub ? h('span', { class: 'row-sub', text: c.sub }) : null),
    h('div', { class: 'check-end' }, c.value ? h('span', { class: 'row-value', text: c.value }) : null, statusWord(c.status, c.word)));
}

function figures(list) {
  return h('div', { class: 'figures' }, list.map((f) => h('div', { class: 'figure', role: 'group', 'aria-label': f.aria },
    h('div', { class: 'figure-label', 'aria-hidden': 'true', text: f.label }),
    h('div', { class: 'figure-value', 'aria-hidden': 'true', text: f.value }),
    h('div', { class: 'figure-pm', 'aria-hidden': 'true', text: f.pm || ' ' }))));
}

/**
 * @param ctx {bus, scene, announce, selectPipe, analysis, scanId, classVisible?}
 * @param slots {section, trench, pipes, checks, notes, exportGroup, exportRows} (any may be missing)
 */
export function createPanels(ctx, slots) {
  const S = {
    meta: null, analysis: null, model: null, prepared: null,
    station: NaN, target: NaN, range: [0, 1], active: false, drawPending: 0, names: new Map(), floorEvidence: [],
  };
  const spring = new Spring(0, 'snappy');
  spring.onChange((s) => apply(s));

  // ── Section group (built once, filled per scan) ────────────────────────────
  const sec = {};
  function buildSection() {
    if (sec.root || !slots.section) return;
    sec.planEl = h('div', { class: 'plan' });
    sec.canvas = h('canvas', { class: 'section-canvas', role: 'img', 'aria-label': 'Cross-section' });
    sec.probe = h('div', { class: 'capsule section-probe', 'aria-hidden': 'true', hidden: true });
    sec.figure = h('div', { class: 'section-figure', 'data-no-sheet-drag': '' }, sec.canvas, sec.probe);
    sec.prev = h('button', { type: 'button', class: 'stepper-btn', 'aria-label': 'Previous station', title: 'Previous station', onclick: () => step(-0.25) }, icon('prev', 20));
    sec.next = h('button', { type: 'button', class: 'stepper-btn', 'aria-label': 'Next station', title: 'Next station', onclick: () => step(0.25) }, icon('next', 20));
    sec.values = [0, 1, 2, 3].map(() => ({ value: h('span', { class: 'sv-num' }), pm: h('span', { class: 'pm' }) }));
    const cell = (i, label, extra = null) => h('div', { class: 'sv' },
      h('div', { class: 'sv-text' },
        h('div', { class: 'sv-label', text: label }),
        h('div', { class: 'sv-value' }, sec.values[i].value, sec.values[i].pm)),
      extra);
    sec.foot = h('p', { class: 'footnote section-foot' });
    sec.evidenceTrack = h('div', { class: 'floor-evidence-track', 'aria-hidden': 'true' });
    sec.evidenceStatus = h('span', { id: 'floor-evidence-status', class: 'floor-evidence-status' });
    sec.evidenceNote = h('p', { class: 'floor-evidence-note' });
    sec.evidenceJump = h('button', { type: 'button', class: 'btn-text floor-evidence-jump', text: 'Next gap', onclick: goToFloorGap });
    sec.evidence = h('div', { class: 'floor-evidence', role: 'group', 'aria-label': 'Floor evidence', hidden: true },
      h('div', { class: 'floor-evidence-heading', text: 'Floor evidence' }), sec.evidenceTrack,
      h('div', { class: 'floor-evidence-controls' }, sec.evidenceStatus, sec.evidenceJump), sec.evidenceNote);
    sec.group = h('div', { class: 'group section-group' },
      sec.planEl, sec.evidence, sec.figure,
      h('div', { class: 'section-values' },
        cell(0, 'Station', h('div', { class: 'stepper' }, sec.prev, sec.next)),
        cell(1, 'Depth'), cell(2, 'Top width'), cell(3, 'Bottom width')));
    sec.root = slots.section;
    sec.root.replaceChildren(title('Section', 'h-section'), sec.group, sec.foot);
    sec.root.setAttribute('aria-labelledby', 'h-section');
    sec.plan = new MiniPlan(sec.planEl, {
      onStation: (s, { commit, animate }) => {
        if (animate) { setStation(s, { animate: true }); return; }
        S.target = s;
        spring.set(s);
        if (commit) remember();
      },
    });
    sec.view = new SectionView(sec.canvas);
    wireProbe();
    setTheme();
  }

  function goToFloorGap() {
    const target = nextFloorGap(S.floorEvidence, S.target);
    if (!isNum(target)) return;
    setStation(target, { animate: true });
    ctx.announce?.(`Floor evidence gap at ${fmtM(target, 2)}.`);
  }

  function renderFloorEvidence() {
    const evidence = S.floorEvidence;
    if (!sec.evidence) return;
    sec.evidence.hidden = !evidence.length;
    if (!evidence.length) {
      sec.plan.knob.removeAttribute('aria-describedby');
      return;
    }
    sec.plan.knob.setAttribute('aria-describedby', sec.evidenceStatus.id);
    const segments = document.createDocumentFragment();
    for (const { from, to, status } of evidence) {
      const span = h('span', { 'data-status': status });
      span.style.flexGrow = String(to - from);
      segments.append(span);
    }
    sec.evidenceTrack.replaceChildren(segments);
    sec.evidenceJump.hidden = !evidence.some((run) => run.status === 'recapture');
    sec.evidenceNote.textContent = floorAlignmentNeedsReview(S.analysis)
      ? 'Station positions are approximate. Check the trench alignment.'
      : 'Floor visibility at sampled profile stations.';
  }

  function wireProbe() {
    let pressed = null;
    const show = (e) => {
      const p = sec.view.probe(e.clientX, e.clientY);
      sec.probe.hidden = !p;
      if (!p) return;
      sec.probe.textContent = `${offsetWords(p.offset)} · Height ${fmtM(p.height, 2)}`;
      const w = sec.probe.offsetWidth, W = sec.figure.clientWidth;
      const x = Math.min(W - w - 8, Math.max(8, p.x - w / 2));
      const y = Math.max(4, p.y - 44);
      sec.probe.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
    };
    const hide = () => { sec.probe.hidden = true; pressed = null; };
    // Mouse: hover. Touch and pen: while pressed (a vertical swipe still scrolls the sheet).
    sec.canvas.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'mouse' || pressed === e.pointerId) show(e);
    });
    sec.canvas.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'mouse') return;
      pressed = e.pointerId;
      show(e);
    });
    sec.canvas.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hide(); });
    for (const t of ['pointerup', 'pointercancel']) sec.canvas.addEventListener(t, (e) => { if (e.pointerType !== 'mouse') hide(); });
  }

  function sectionData() {
    const P = S.prepared;
    const visible = (l) => (typeof ctx.classVisible === 'function' ? ctx.classVisible(l) !== false : true);
    const base = { model: S.model, names: S.names, visible };
    if (!P || !P.so) return { ...base, station: null, offset: null, positions: null, labels: null, centre: null, pipe: null };
    return {
      ...base, station: P.so.station, offset: P.so.offset, positions: P.positions, labels: P.labels,
      centre: P.centre, pipe: P.pipe,
    };
  }

  /** One station change: plan, values and plane now; the canvas on the next frame. */
  function apply(raw) {
    if (!S.model || !isNum(raw)) return;
    // The snappy spring may overshoot by millimetres: never past the trench ends.
    const s = Math.min(S.range[1], Math.max(S.range[0], raw));
    S.station = s;
    sec.plan?.setStation(s, isNum(S.target) ? S.target : s);
    const floorStatus = floorEvidenceAt(S.floorEvidence, s);
    if (floorStatus && sec.evidenceStatus && sec.evidenceStatus.dataset.status !== floorStatus) {
      sec.evidenceStatus.dataset.status = floorStatus;
      sec.evidenceStatus.textContent = FLOOR_STATUS[floorStatus];
    }
    if (sec.values) {
      const vals = sectionValues(profileAt(S.model, s), S.analysis);
      vals.forEach((v, i) => {
        sec.values[i].value.textContent = v.value;
        sec.values[i].pm.textContent = v.pm || '';
      });
    }
    if (S.active) ctx.scene?.setSectionStation(s);
    if (!S.drawPending) S.drawPending = requestAnimationFrame(draw);
    ctx.bus?.dispatchEvent(new CustomEvent('tt:station', { detail: { station: s } }));
  }

  function draw() {
    S.drawPending = 0;
    if (!sec.view || !S.model) return;
    const info = sec.view.setStation(S.station);
    if (!info) return;
    sec.foot.textContent = sliceFootnote(info);
    sec.foot.hidden = !sec.foot.textContent;
    sec.canvas.setAttribute('aria-label', sectionSummary(info, info.names));
  }

  function remember() { if (S.meta && isNum(S.station)) remembered.set(S.meta.id, S.station); }

  /** Set the station (clamped to the trench); `animate` springs there (snappy). Returns the station. */
  function setStation(m, { animate = false } = {}) {
    if (!S.model) return NaN;
    const target = stepStation(isNum(m) ? m : S.station, 0, S.range);
    S.target = target;
    if (animate && !reducedMotion.matches && isNum(S.station)) {
      // Retarget from where it is now, keeping its velocity (interruptible).
      spring.stop();
      spring.to(target).then(remember);
    } else {
      spring.set(target);
      remember();
    }
    return target;
  }

  /** Prev/next and the [ ] keys: steps add up from where the station is heading. */
  function step(delta) {
    if (!S.model) return;
    setStation(stepStation(isNum(S.target) ? S.target : S.station, delta, S.range), { animate: true });
  }

  // ── groups ──────────────────────────────────────────────────────────────────
  function show(slot, on) { if (slot) slot.hidden = !on; }

  function renderTrench() {
    if (!slots.trench) return;
    const rows = trenchRows(S.meta, S.analysis, S.model);
    slots.trench.replaceChildren(title('Trench', 'h-trench'), h('div', { class: 'group' }, rows.map(row)),
      h('p', { class: 'footnote', text: TRENCH_FOOTNOTE }));
    slots.trench.setAttribute('aria-labelledby', 'h-trench');
    show(slots.trench, rows.length > 0);
  }

  function renderPipes() {
    if (!slots.pipes) return;
    const pipes = S.model ? S.model.pipes : [];
    const empty = pipeFittingSkipped(S.analysis) ? 'Pipe fitting skipped. See Checks.' : 'No pipes found.';
    const list = pipes.length
      ? pipes.map((p) => {
        const r = pipeRow(p, S.model, S.analysis);
        return h('button', { type: 'button', class: 'row row-button pipe-row', 'aria-label': r.aria, 'data-pipe': p.id, onclick: () => ctx.selectPipe?.(p.id) },
          dot(r.color),
          h('span', { class: 'row-text' }, h('span', { class: 'row-label', text: r.name }), h('span', { class: 'row-sub', text: r.sub })),
          icon('chevronRight', 13, { stroke: 2.5 }));
      })
      : [h('div', { class: 'row' }, h('span', { class: 'row-label row-empty', text: empty }))];
    slots.pipes.replaceChildren(title('Pipes', 'h-pipes'), h('div', { class: 'group' }, list));
    slots.pipes.setAttribute('aria-labelledby', 'h-pipes');
    show(slots.pipes, true);
  }

  function renderChecks() {
    const c = checkRows(S.analysis, S.model);
    if (slots.checks) {
      slots.checks.replaceChildren(title('Checks', 'h-checks'),
        c.summary ? h('p', { class: 'footnote checks-summary', text: c.summary }) : null,
        h('div', { class: 'group' }, c.rows.length ? c.rows.map(checkRow) : h('div', { class: 'row' }, h('span', { class: 'row-label row-empty', text: 'No checks in this analysis.' }))));
      slots.checks.setAttribute('aria-labelledby', 'h-checks');
      show(slots.checks, true);
    }
    if (slots.notes) {
      slots.notes.replaceChildren(title('Notes', 'h-notes'),
        h('div', { class: 'group' }, c.notes.map((n) => h('div', { class: 'row note-row' }, h('span', { class: 'row-label', text: n })))));
      slots.notes.setAttribute('aria-labelledby', 'h-notes');
      show(slots.notes, c.notes.length > 0);
    }
  }

  function exportRows(id) {
    return EXPORTS.map(([name, label, fmt, desc]) => h('a', {
      class: 'row row-button export-row', href: `/api/scans/${encodeURIComponent(id)}/exports/${name}`, download: '',
      'aria-label': `Download ${label} (${fmt})`, 'data-export': name,
    },
    h('span', { class: 'row-text' }, h('span', { class: 'row-label', text: label }), h('span', { class: 'row-sub', text: desc })),
    h('span', { class: 'row-value export-format', text: fmt })));
  }

  function renderExports() {
    const done = S.meta && S.meta.status === 'done';
    if (slots.exportGroup) {
      slots.exportGroup.replaceChildren(...(done ? [title('Export', 'h-export'), h('div', { class: 'group' }, exportRows(S.meta.id))] : []));
      slots.exportGroup.setAttribute('aria-labelledby', 'h-export');
      show(slots.exportGroup, done);
    }
    if (slots.exportRows) {
      slots.exportRows.replaceChildren(...(done ? [h('div', { class: 'group' }, exportRows(S.meta.id))] : []));
    }
  }

  // ── pipe page ───────────────────────────────────────────────────────────────
  function pipePage(id) {
    const f = S.model ? pipeFacts(S.model, S.analysis, id) : null;
    if (!f) return h('div', { class: 'page page-pipe' }, h('div', { class: 'page-head' }), h('div', { class: 'page-body' }));
    const scanName = (S.meta && S.meta.name) || 'Scan';
    const back = h('button', { type: 'button', class: 'btn-text page-back', 'aria-label': `Back to ${scanName}`, onclick: () => ctx.selectPipe?.(null) },
      icon('chevronLeft', 20, { stroke: 2.5 }), h('span', { class: 'page-back-text', text: scanName }));
    const head = h('div', { class: 'page-head pipe-head' },
      back,
      h('h2', { class: 'page-title', tabindex: '-1' }, dot(f.color), h('span', { text: f.title })),
      figures(f.figures),
      f.line ? h('p', { class: 'page-line', text: f.line }) : null);
    const body = h('div', { class: 'page-body' },
      h('div', { class: 'group' }, f.rows.map(row)),
      f.checks.length ? title('Checks', `h-pipe-checks-${id}`) : null,
      f.checks.length ? h('div', { class: 'group' }, f.checks.map(checkRow)) : null);
    ctx.announce?.(pipeAnnouncement(f));
    return h('div', { class: 'page page-pipe', 'data-pipe': id, 'aria-label': f.title, role: 'region' }, head, body);
  }

  // ── theme ───────────────────────────────────────────────────────────────────
  function setTheme() {
    const styles = getComputedStyle(document.documentElement);
    sec.view?.setTheme(styles);
    sec.plan?.setTheme(styles);
    if (S.model) draw();
  }

  // ── public ──────────────────────────────────────────────────────────────────
  function setScan({ meta, analysis, model }) {
    if (S.meta && S.meta.id !== meta?.id) remember();
    S.meta = meta || null;
    S.analysis = analysis || null;
    S.model = model || null;
    S.prepared = null;
    S.floorEvidence = floorEvidence(S.analysis);
    S.names = new Map();
    if (S.analysis) {
      renderTrench();
      renderPipes();
      renderChecks();
    } else {
      for (const k of ['trench', 'pipes', 'checks', 'notes']) show(slots[k], false);
    }
    renderExports();
    if (!S.model) { show(slots.section, false); return; }
    for (const p of S.model.pipes) S.names.set(p.id, pipeRow(p, S.model, S.analysis).name);
    buildSection();
    renderFloorEvidence();
    show(slots.section, true);
    S.range = stationRange(S.model);
    sec.plan.setData(S.model, null);
    sec.view.setData(sectionData());
    const start = remembered.get(meta.id);
    setStation(isNum(start) ? start : defaultStation(S.model));
  }

  function setPoints(prepared) {
    S.prepared = prepared || null;
    if (!S.model || !sec.view) return;
    sec.plan.setData(S.model, S.prepared);
    sec.view.setData(sectionData());
    draw();
  }

  function clear() {
    remember();
    spring.stop();
    if (S.active) ctx.scene?.setSectionStation(null);
    S.meta = S.analysis = S.model = S.prepared = null;
    S.floorEvidence = [];
    S.station = S.target = NaN;
    S.active = false;
    for (const k of ['section', 'trench', 'pipes', 'checks', 'notes', 'exportGroup']) show(slots[k], false);
    for (const k of ['trench', 'pipes', 'checks', 'notes', 'exportGroup', 'exportRows']) slots[k]?.replaceChildren();
    sec.view?.setData(null);
    sec.plan?.setData(null);
  }

  function setSectionActive(active) {
    S.active = !!active && !!S.model;
    ctx.scene?.setSectionStation(S.active ? S.station : null);
  }

  return {
    setScan, setPoints, clear, pipePage, setStation, step, setSectionActive, setTheme,
    get station() { return S.station; },
    get sectionActive() { return S.active; },
    focusSection() { sec.plan?.knob.focus(); },
    /** Redraw the section (after a point class was shown or hidden). */
    redraw() { if (sec.view && S.model) { sec.view.setData(sectionData()); draw(); } },
  };
}
