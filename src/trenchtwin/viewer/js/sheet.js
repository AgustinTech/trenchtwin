// The scan view's sheet: an Apple-Maps bottom sheet with three detents on
// phones (< 900 px) and a solid right inspector on desktops, built on the same
// DOM so state survives a resize across the breakpoint. Also the View options
// component (mounted twice: popover and the sheet's View group) and the modal
// sheets (Import, Export, Keyboard shortcuts).
//
// Motion: detents are WAAPI transforms with a velocity-matched spring easing
// (compositor, 120 Hz on ProMotion); a JS frame callback samples the same curve
// so the 3D view's projection centre follows the sheet without layout reads.
import { chooseDetent, rubberband, sampleCurve, sheetDetents, velocityFromSamples } from './core.js';
import { onFrame, reducedMotion, springEasing, springTo, track } from './motion.js';
import { fine, h, icon } from './ui.js';

const wideMq = window.matchMedia('(min-width: 900px)');
const SLOP = 6;
const ORDER = ['collapsed', 'medium', 'large'];

/** Safe-area insets in px (env() is only readable through layout). */
function safeInsets() {
  const probe = h('div', { style: { position: 'fixed', visibility: 'hidden', pointerEvents: 'none', top: '0', left: '0', paddingTop: 'env(safe-area-inset-top, 0px)', paddingBottom: 'env(safe-area-inset-bottom, 0px)' } });
  document.body.append(probe);
  const cs = getComputedStyle(probe);
  const out = { top: parseFloat(cs.paddingTop) || 0, bottom: parseFloat(cs.paddingBottom) || 0 };
  probe.remove();
  return out;
}

const ty = (y) => `translate3d(0, ${Math.round(y * 100) / 100}px, 0)`;

export class Sheet {
  /**
   * @param root #sheet
   * @param hooks {onOcclusion({right, bottom}), onDetent(name), onDrag(), onMode(mode)}
   */
  constructor(root, hooks = {}) {
    this.root = root;
    this.hooks = hooks;
    this.pagesEl = root.querySelector('#sheet-pages');
    this.grabber = root.querySelector('#grabber');
    this.stack = [root.querySelector('#page-main')];
    this.stack[0].classList.add('current');
    this.mode = wideMq.matches ? 'inspector' : 'sheet';
    this.detent = 'collapsed';
    this.shown = false;
    this.visible = 0;
    this.anim = null;
    this.drag = null;
    this.insets = safeInsets();
    this.heights = this.measure();
    root.dataset.mode = this.mode;
    root.dataset.detent = this.detent;
    this.place(0);

    this.grabber.addEventListener('click', () => this.cycle());
    root.addEventListener('touchstart', (e) => this.touchStart(e), { passive: true });
    root.addEventListener('touchmove', (e) => this.touchMove(e), { passive: false });
    root.addEventListener('touchend', (e) => this.touchEnd(e));
    root.addEventListener('touchcancel', (e) => this.touchEnd(e));
    root.addEventListener('pointerdown', (e) => this.pointerDown(e));
    wideMq.addEventListener('change', () => this.setMode(wideMq.matches ? 'inspector' : 'sheet'));
    let pending = 0;
    window.addEventListener('resize', () => {
      if (pending) return;
      pending = requestAnimationFrame(() => { pending = 0; this.relayout(); });
    });
  }

  // ── geometry ──────────────────────────────────────────────────────────────

  get page() { return this.stack.length > 1 ? 'detail' : 'main'; }
  get current() { return this.stack[this.stack.length - 1]; }

  measure() {
    const head = this.current.querySelector('.page-head');
    const grab = this.grabber.offsetHeight || 20;
    return sheetDetents({
      viewportH: window.innerHeight,
      safeTop: this.insets.top,
      safeBottom: this.insets.bottom,
      head: grab + (head ? head.offsetHeight : 160),
    });
  }

  /** Visible heights of the three detents (px). */
  detentHeights() { return { ...this.heights }; }

  relayout() {
    this.insets = safeInsets();
    this.heights = this.measure();
    this.root.style.setProperty('--sheet-h', `${this.heights.large}px`);
    if (this.mode === 'sheet' && this.shown && !this.anim && !this.drag) this.place(this.heights[this.detent]);
    else if (this.mode === 'inspector') this.place(0);
    this.emitOcclusion();
  }

  /** Put the sheet at a visible height (sheet mode) or in/out (inspector), no motion. */
  place(visible) {
    this.visible = visible;
    if (this.mode === 'inspector') {
      this.root.style.transform = this.shown ? 'translate3d(0, 0, 0)' : 'translate3d(100%, 0, 0)';
    } else {
      this.root.style.setProperty('--sheet-h', `${this.heights.large}px`);
      this.root.style.transform = ty(this.heights.large - visible);
    }
  }

  emitOcclusion() {
    const { medium } = this.heights;
    if (this.mode === 'inspector') {
      this.hooks.onOcclusion?.({ right: this.shown ? this.root.offsetWidth || 380 : 0, bottom: 0, visible: 0, mode: 'inspector', medium });
    } else {
      const v = Math.max(0, this.visible);
      this.hooks.onOcclusion?.({ right: 0, bottom: Math.min(v, medium), visible: v, mode: 'sheet', medium });
    }
  }

  setMode(mode) {
    if (mode === this.mode) return;
    this.stopAnim();
    this.drag = null;
    this.mode = mode;
    this.root.dataset.mode = mode;
    this.heights = this.measure();
    this.place(this.shown && mode === 'sheet' ? this.heights[this.detent] : 0);
    this.updateScroll();
    this.emitOcclusion();
    this.hooks.onMode?.(mode);
  }

  // ── animation ─────────────────────────────────────────────────────────────

  /** Stop a running detent animation where it is; returns its current velocity (px/s, visible). */
  stopAnim() {
    const a = this.anim;
    if (!a) return 0;
    this.anim = null;
    const t = a.wa.currentTime || 0;
    const s = a.e.points ? sampleCurve(a.e.points, a.e.ms, t) : { x: Math.min(1, t / a.e.ms), v: 0 };
    a.wa.cancel();
    this.root.style.willChange = '';
    this.place(a.from + (a.to - a.from) * s.x);
    this.emitOcclusion();
    a.resolve();
    return (a.to - a.from) * s.v;
  }

  /** Spring the visible height to `to` from where it is, continuing `velocity` (px/s). */
  animateTo(to, velocity = 0) {
    this.stopAnim();
    const from = this.visible;
    const dist = to - from;
    if (Math.abs(dist) < 0.5 || reducedMotion.matches) {
      this.place(to);
      this.emitOcclusion();
      return Promise.resolve();
    }
    const v0 = Math.max(-40, Math.min(40, velocity / dist));
    const e = springEasing('snappy', v0);
    const H = this.heights.large;
    this.root.style.willChange = 'transform';
    const wa = this.root.animate([{ transform: ty(H - from) }, { transform: ty(H - to) }], { duration: e.ms, easing: e.easing, fill: 'forwards' });
    let resolve;
    const done = new Promise((r) => { resolve = r; });
    const a = { wa, from, to, e, resolve };
    this.anim = a;
    onFrame(() => {
      if (this.anim !== a) return false;
      const t = wa.currentTime || 0;
      const x = e.points ? sampleCurve(e.points, e.ms, t).x : Math.min(1, t / e.ms);
      this.visible = from + (to - from) * x;
      this.emitOcclusion();
      return t < e.ms;
    });
    wa.finished.then(() => {
      if (this.anim !== a) return;
      this.anim = null;
      this.place(to);
      wa.cancel();
      this.root.style.willChange = '';
      this.emitOcclusion();
      resolve();
    }, () => {});
    return track(done);
  }

  /** Go to a detent; desktop resolves at once. */
  setDetent(name, { velocity = 0, animate = true } = {}) {
    if (!ORDER.includes(name)) return Promise.resolve();
    const prev = this.detent;
    this.detent = name;
    this.root.dataset.detent = name;
    this.grabber.setAttribute('aria-label', name === 'large' ? 'Collapse sheet' : 'Expand sheet');
    this.updateScroll();
    if (prev !== name) this.hooks.onDetent?.(name);
    if (this.mode === 'inspector' || !this.shown) return Promise.resolve();
    this.heights = this.measure();
    if (!animate) { this.stopAnim(); this.place(this.heights[name]); this.emitOcclusion(); return Promise.resolve(); }
    return this.animateTo(this.heights[name], velocity);
  }

  cycle() {
    const next = ORDER[(ORDER.indexOf(this.detent) + 1) % ORDER.length];
    return this.setDetent(next);
  }

  /** Only the large detent (and the inspector) scrolls; below it the whole sheet moves. */
  updateScroll() {
    for (const p of this.stack) {
      if (this.mode === 'sheet' && this.detent !== 'large') p.scrollTop = 0;
    }
  }

  show({ animate = true } = {}) {
    if (this.shown && !this.anim) return Promise.resolve();
    this.shown = true;
    this.root.hidden = false;
    this.root.removeAttribute('inert');
    this.heights = this.measure();
    if (this.mode === 'inspector') {
      this.stopAnim();
      this.emitOcclusion();
      if (!animate) { this.place(0); return Promise.resolve(); }
      const anim = springTo(this.root, [{ transform: 'translate3d(100%, 0, 0)' }, { transform: 'translate3d(0, 0, 0)' }], { token: 'snappy' });
      return anim.finished.then(() => this.place(0));
    }
    if (!animate) { this.place(this.heights[this.detent]); this.emitOcclusion(); return Promise.resolve(); }
    return this.animateTo(this.heights[this.detent]);
  }

  hide({ animate = true } = {}) {
    if (!this.shown) return Promise.resolve();
    this.shown = false;
    this.root.setAttribute('inert', '');
    if (this.mode === 'inspector') {
      this.emitOcclusion();
      if (!animate) { this.place(0); return Promise.resolve(); }
      const anim = springTo(this.root, [{ transform: 'translate3d(0, 0, 0)' }, { transform: 'translate3d(100%, 0, 0)' }], { token: 'snappy' });
      return anim.finished.then(() => this.place(0));
    }
    if (!animate) { this.stopAnim(); this.place(0); this.emitOcclusion(); return Promise.resolve(); }
    return this.animateTo(0);
  }

  // ── pages ─────────────────────────────────────────────────────────────────

  /** Push a detail page (a second push replaces the detail page). */
  async push(pageEl) {
    const old = this.current;
    pageEl.classList.add('page');
    this.pagesEl.append(pageEl);
    this.stack.push(pageEl);
    await this.slide(old, pageEl, 1);
    if (this.stack.length > 2) {
      const stale = this.stack.splice(1, this.stack.length - 2);
      stale.forEach((p) => p.remove());
    }
    this.afterPage();
  }

  /** Back to the main page. */
  async pop() {
    if (this.stack.length < 2) return;
    const top = this.stack.pop();
    const under = this.current;
    under.hidden = false;
    await this.slide(top, under, -1);
    top.remove();
    this.afterPage();
  }

  /** Remove the detail page without motion (closing the scan). */
  reset() {
    while (this.stack.length > 1) this.stack.pop().remove();
    const main = this.current;
    main.hidden = false;
    main.removeAttribute('inert');
    main.classList.add('current');
    main.style.transform = '';
    main.style.opacity = '';
    main.scrollTop = 0;
    this.heights = this.measure();
  }

  async slide(from, to, dir) {
    from.classList.remove('current');
    from.setAttribute('inert', '');
    to.classList.add('current');
    to.removeAttribute('inert');
    to.hidden = false;
    this.updateScroll();
    const inbound = dir > 0;
    const a = springTo(to, inbound
      ? [{ transform: 'translate3d(100%, 0, 0)' }, { transform: 'translate3d(0, 0, 0)' }]
      : [{ transform: 'translate3d(-30%, 0, 0)', opacity: 0.6 }, { transform: 'translate3d(0, 0, 0)', opacity: 1 }], { token: 'smooth' });
    const b = springTo(from, inbound
      ? [{ transform: 'translate3d(0, 0, 0)', opacity: 1 }, { transform: 'translate3d(-30%, 0, 0)', opacity: 0.6 }]
      : [{ transform: 'translate3d(0, 0, 0)' }, { transform: 'translate3d(100%, 0, 0)' }], { token: 'smooth' });
    // The collapsed height follows the new page's header while the pages slide.
    const heights = this.measure();
    this.heights = heights;
    if (this.mode === 'sheet' && this.shown) {
      const target = this.detent === 'collapsed' ? heights.collapsed : heights[this.detent];
      if (Math.abs(target - this.visible) > 0.5) this.animateTo(target);
    }
    await Promise.all([a.finished, b.finished]);
    to.style.transform = '';
    to.style.opacity = '';
    from.style.transform = '';
    from.style.opacity = '';
    if (inbound) from.hidden = true;
  }

  afterPage() {
    this.heights = this.measure();
    this.hooks.onPage?.(this.page);
  }

  // ── gestures ──────────────────────────────────────────────────────────────

  canDragFrom(target) {
    return !(target instanceof Element && target.closest('[data-no-sheet-drag], input, select, textarea, .slider, .switch'));
  }

  begin(y, x, target, kind) {
    if (this.mode !== 'sheet' || !this.shown || !this.canDragFrom(target)) { this.drag = null; return; }
    const caught = !!this.anim;
    this.stopAnim();
    this.drag = {
      kind, x0: x, y0: y, yEngage: y, start: this.visible, engaged: false, decided: false, caught,
      scroller: this.current, inBody: target instanceof Element && !!target.closest('.page-body'),
      samples: [],
    };
  }

  /** Returns true when the move belongs to the sheet (caller prevents the default). */
  move(y, x, t) {
    const d = this.drag;
    if (!d) return false;
    if (!d.decided) {
      const dy = y - d.y0, dx = x - d.x0;
      if (Math.abs(dy) < SLOP && Math.abs(dx) < SLOP) return d.caught;
      d.decided = true;
      if (Math.abs(dx) > Math.abs(dy)) { this.drag = null; if (d.caught) this.settle(0); return false; }
      if (this.detent === 'large' && d.inBody) {
        // Large: the content scrolls; only a pull down at the very top moves the sheet.
        if (d.scroller.scrollTop > 0 || dy < 0) { this.drag = null; return false; }
      }
      d.engaged = true;
      d.yEngage = y;
      this.root.classList.add('dragging');
      this.hooks.onDrag?.();
    }
    if (!d.engaged) return false;
    const { collapsed, large } = this.heights;
    const vh = window.innerHeight;
    let v = d.start - (y - d.yEngage);
    if (v > large) v = large + rubberband(v - large, vh);
    else if (v < collapsed) v = collapsed - rubberband(collapsed - v, vh);
    this.place(v);
    this.emitOcclusion();
    d.samples.push({ t, y: v });
    if (d.samples.length > 30) d.samples.shift();
    return true;
  }

  end(t) {
    const d = this.drag;
    this.drag = null;
    if (!d) return false;
    this.root.classList.remove('dragging');
    if (!d.engaged) {
      if (d.caught) this.settle(0);
      return false;
    }
    // A finger held still before lifting has no velocity left.
    const last = d.samples[d.samples.length - 1];
    const vel = last && t - last.t > 100 ? 0 : velocityFromSamples(d.samples);
    this.settle(vel);
    return true;
  }

  settle(velocity) {
    const name = chooseDetent(this.visible, velocity, this.heights);
    return this.setDetent(name, { velocity });
  }

  touchStart(e) {
    if (e.touches.length !== 1) { if (this.drag?.engaged) this.end(e.timeStamp); this.drag = null; return; }
    const t = e.touches[0];
    this.begin(t.clientY, t.clientX, e.target, 'touch');
  }

  touchMove(e) {
    if (!this.drag) return;
    const t = e.touches[0];
    if (!t) return;
    if (this.move(t.clientY, t.clientX, e.timeStamp) && e.cancelable) e.preventDefault();
  }

  touchEnd(e) {
    if (!this.drag) return;
    if (this.end(e.timeStamp)) this.swallowClick();
  }

  /** Mouse and pen: drag by the grabber or the page header. */
  pointerDown(e) {
    if (e.pointerType === 'touch' || e.button !== 0) return;
    if (!(e.target instanceof Element) || !e.target.closest('#grabber, .page-head')) return;
    this.begin(e.clientY, e.clientX, e.target, 'pointer');
    if (!this.drag) return;
    const id = e.pointerId;
    const onMove = (ev) => { if (ev.pointerId === id && this.move(ev.clientY, ev.clientX, ev.timeStamp)) ev.preventDefault(); };
    const onUp = (ev) => {
      if (ev.pointerId !== id) return;
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      if (this.end(ev.timeStamp)) this.swallowClick();
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  }

  /** A drag that ends over a button must not also press it. */
  swallowClick() {
    const stop = (ev) => { ev.stopPropagation(); ev.preventDefault(); };
    window.addEventListener('click', stop, { capture: true, once: true });
    setTimeout(() => window.removeEventListener('click', stop, { capture: true }), 400);
  }
}

// ── View options (popover + the sheet's View group) ─────────────────────────

const COLOUR_MODES = [['class', 'Class'], ['height', 'Height'], ['rgb', 'Scan']];
const THEMES = [['auto', 'Automatic'], ['light', 'Light'], ['dark', 'Dark']];
const LAYERS = [['outline', 'Trench outline'], ['pipes', 'Fitted pipes'], ['grid', 'Grid']];

let uid = 0;

/**
 * One View options panel. `state()` returns {colorMode, hasRgb, layers,
 * classes: [{id, name, count, visible}], pointSizeMm, themeSetting}; `actions`
 * has setColorMode, setLayer, setClass, setPointSize, setTheme, topView, shortcuts.
 * Both mounted instances re-sync from the same state after any change.
 */
export class ViewOptions {
  constructor(container, state, actions) {
    this.el = container;
    this.state = state;
    this.actions = actions;
    this.id = `vo${++uid}`;
    this.classKey = '';
    this.render();
  }

  segmented(label, options, onPick) {
    const wrap = h('div', { class: 'segmented', role: 'group', 'aria-label': label });
    for (const [value, text] of options) {
      wrap.append(h('button', { type: 'button', class: 'seg', 'data-value': value, 'aria-pressed': 'false', text, onclick: () => onPick(value) }));
    }
    return wrap;
  }

  switchRow(label, key, onToggle, count = null) {
    const id = `${this.id}-${key}`;
    const input = h('input', { type: 'checkbox', role: 'switch', class: 'switch', id, 'data-key': key, onchange: (e) => onToggle(e.target.checked) });
    return h('div', { class: 'row' },
      h('label', { class: 'row-label', for: id, text: label }),
      count != null ? h('span', { class: 'row-value secondary num', text: count, 'aria-hidden': 'true' }) : null,
      input);
  }

  render() {
    const s = this.state();
    const sub = (text) => h('h3', { class: 'subhead', text });
    this.colour = this.segmented('Analysis colour', COLOUR_MODES, (m) => this.actions.setColorMode(m));
    this.noRgb = h('p', { class: 'footnote vo-note', text: 'This scan has no colour' });
    this.classes = h('div', { class: 'group' });
    this.size = h('input', {
      type: 'range', class: 'slider', min: '5', max: '80', step: '1', 'aria-label': 'Point size',
      oninput: (e) => this.actions.setPointSize(Number(e.target.value) / 1000),
    });
    this.sizeValue = h('span', { class: 'row-value secondary num', 'aria-hidden': 'true' });
    this.theme = this.segmented('Appearance', THEMES, (t) => this.actions.setTheme(t));
    const rows = [h('button', { type: 'button', class: 'row row-button', onclick: () => this.actions.topView() },
      h('span', { class: 'row-label', text: 'Top view' }))];
    if (fine()) {
      rows.push(h('button', { type: 'button', class: 'row row-button', 'aria-haspopup': 'dialog', onclick: () => this.actions.shortcuts() },
        h('span', { class: 'row-label', text: 'Keyboard shortcuts' }), icon('chevronRight', 13, { stroke: 2.5 })));
    }
    this.el.replaceChildren(h('div', { class: 'view-options' },
      sub('Analysis colour'), h('div', { class: 'group seg-group' }, this.colour), this.noRgb,
      sub('Analysis overlays'), h('div', { class: 'group' }, LAYERS.map(([key, label]) => this.switchRow(label, key, (on) => this.actions.setLayer(key, on)))),
      this.classesTitle = sub('Analysis point classes'), this.classes,
      sub('Point size'), h('div', { class: 'group' }, h('div', { class: 'slider-row' },
        h('div', { class: 'row-head' }, h('span', { class: 'row-label', text: 'Size', 'aria-hidden': 'true' }), this.sizeValue), this.size)),
      sub('Appearance'), h('div', { class: 'group seg-group' }, this.theme),
      h('div', { class: 'group vo-actions' }, rows)));
    this.classKey = '';
    this.sync(s);
  }

  /** Update every control from the state without rebuilding (keeps focus). */
  sync(s = this.state()) {
    for (const b of this.colour.children) {
      const v = b.dataset.value;
      b.setAttribute('aria-pressed', String(v === s.colorMode));
      b.disabled = v === 'rgb' && !s.hasRgb;
      if (b.disabled) b.title = 'This scan has no colour'; else b.removeAttribute('title');
    }
    this.noRgb.hidden = !!s.hasRgb;
    for (const input of this.el.querySelectorAll('.switch[data-key]')) {
      const key = input.dataset.key;
      if (key in s.layers) input.checked = !!s.layers[key];
    }
    const key = s.classes.map((c) => `${c.id}:${c.count}`).join(',');
    if (key !== this.classKey) {
      this.classKey = key;
      this.classes.replaceChildren(...s.classes.map((c) => this.switchRow(c.name, `class-${c.id}`, (on) => this.actions.setClass(c.id, on), c.countText)));
      this.classes.hidden = !s.classes.length;
      this.classesTitle.hidden = !s.classes.length;
    }
    for (const c of s.classes) {
      const input = this.classes.querySelector(`[data-key="class-${c.id}"]`);
      if (input) input.checked = c.visible;
    }
    const mm = Math.round(s.pointSizeMm);
    if (document.activeElement !== this.size) this.size.value = String(mm);
    this.size.setAttribute('aria-valuetext', `${mm} millimetres`);
    this.size.style.setProperty('--fill-pct', `${((mm - 5) / 75) * 100}%`);
    this.sizeValue.textContent = `${mm} mm`;
    for (const b of this.theme.children) b.setAttribute('aria-pressed', String(b.dataset.value === s.themeSetting));
  }
}

// ── modal sheets ────────────────────────────────────────────────────────────

/**
 * A <dialog> shown as a bottom sheet (phone) or a centred card (desktop), with
 * spring motion, Esc and scrim-tap to close, and focus back to the opener.
 */
export function modalSheet(dialog, { onClose } = {}) {
  let opener = null;
  let closing = null;
  const keyframes = () => (wideMq.matches
    ? [{ transform: 'scale(0.96)', opacity: 0 }, { transform: 'scale(1)', opacity: 1 }]
    : [{ transform: 'translate3d(0, 100%, 0)' }, { transform: 'translate3d(0, 0, 0)' }]);
  const api = {
    get open() { return dialog.open; },
    show(from = document.activeElement) {
      if (dialog.open) return;
      opener = from instanceof HTMLElement ? from : null;
      dialog.classList.remove('closing');
      dialog.showModal();
      dialog.querySelector('[autofocus]')?.focus({ preventScroll: true });
      springTo(dialog, keyframes(), { token: 'snappy' });
    },
    async close() {
      if (!dialog.open) return;
      if (closing) return closing;
      dialog.classList.add('closing');
      closing = springTo(dialog, keyframes().reverse(), { token: 'snappy' }).finished.then(() => {
        dialog.close();
        dialog.classList.remove('closing');
        dialog.style.transform = '';
        dialog.style.opacity = '';
        closing = null;
        onClose?.();
        if (opener?.isConnected) opener.focus({ preventScroll: true });
      });
      return closing;
    },
  };
  dialog.addEventListener('cancel', (e) => { e.preventDefault(); api.close(); });
  dialog.addEventListener('click', (e) => { if (e.target === dialog) api.close(); });
  dialog.querySelector('.modal-close')?.replaceChildren(icon('close', 15, { stroke: 2.5 }));
  dialog.querySelector('.modal-close')?.addEventListener('click', () => api.close());
  return api;
}
