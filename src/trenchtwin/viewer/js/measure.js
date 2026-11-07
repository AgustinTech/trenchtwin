// Measuring distances in the 3D view: two picks that snap to scan points,
// a live line and distance label while aiming, finished lines with their
// label, the Distances group in the sheet, the hint capsule and the keyboard
// crosshair. Mouse: click, click (the line follows the pointer in between).
// Touch: tap, tap; or press and hold, then drag to aim (orbit suspended) and
// lift to set the point. Keyboard (canvas focused): Return picks under the
// crosshair. Emits tt:measure {active, count} on ctx.bus.
import * as core from './core.js';
import { springTo } from './motion.js';
import { coarse, h, icon } from './ui.js';

const SNAP_PX = 10; // the scene widens to 2.5 × when nothing is that close
const HOLD_MS = 250;
const HOLD_SLOP_PX = 10;
const AIM_LIFT_PX = 44; // touch aiming targets a point above the finger, so the finger never hides it
const HOVER_PX = 4;
const END_PX = 5;

export class MeasureTool {
  /**
   * @param scene TrenchScene (null without WebGL: the tool stays off)
   * @param ctx {bus, announce(text), banner(text, opts)}
   * @param els {list: #slot-distances, hint: #measure-hint, crosshair: #crosshair, canvas: #gl}
   */
  constructor(scene, ctx, { list, hint, crosshair, canvas }) {
    this.scene = scene;
    this.ctx = ctx || {};
    this.list = list;
    this.hint = hint;
    this.crosshair = crosshair;
    this.canvas = canvas;
    this.on = false;
    this.analysis = null;
    this.pm = null;
    this.records = []; // {n, a, b, r, pm, gfx: {line, markers, label}}
    this.seq = 0;
    this.pending = null; // {position, marker}
    this.hover = null; // {marker, position}
    this.live = null; // {line, label, value, pm}
    this.hold = null; // touch press-and-hold: {id, x, y, timer, aiming, aim}
    this.keyboard = false;
    this.hoverRaf = 0;
    this.hoverAt = null;
    this.buildHint();
    this.renderList();
    if (!scene || !canvas) return;

    scene.setTapInterceptor((e) => this.onTap(e));
    scene.onView?.(() => this.placeCrosshair());
    canvas.addEventListener('pointermove', (e) => this.onPointerMove(e));
    canvas.addEventListener('pointerdown', (e) => this.onPointerDown(e));
    canvas.addEventListener('pointerup', (e) => this.onPointerUp(e, false));
    canvas.addEventListener('pointercancel', (e) => this.onPointerUp(e, true));
    canvas.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') this.setHover(null); });
    canvas.addEventListener('keydown', (e) => this.onKey(e));
    canvas.addEventListener('focus', () => this.refresh());
    canvas.addEventListener('blur', () => this.refresh());
    // The crosshair belongs to keyboard use only: any pointer input hides it again.
    window.addEventListener('keydown', (e) => {
      if (!['Shift', 'Meta', 'Control', 'Alt', 'Tab'].includes(e.key)) this.setKeyboard(true);
    }, true);
    window.addEventListener('pointerdown', () => this.setKeyboard(false), true);
  }

  // ── public API ───────────────────────────────────────────────────────────

  get active() { return this.on; }

  get items() {
    return this.records.map(({ n, r, pm }) => ({ n, distance: r.distance, horizontal: r.horizontal, vertical: r.vertical, pm }));
  }

  /** New scan (or null when the scan closes): clears every distance and turns the tool off. */
  setScan(analysis) {
    this.toggle(false);
    for (const rec of this.records) this.removeGfx(rec.gfx);
    this.records = [];
    this.seq = 0;
    this.analysis = analysis || null;
    const u = analysis ? core.uncertaintyOf(analysis, 'distance') : null;
    this.pm = u ? u.m : null;
    this.renderList();
    this.emit();
  }

  toggle(force) {
    const on = typeof force === 'boolean' ? force : !this.on;
    if (on && !this.scene?.content) return;
    if (on === this.on) return;
    this.on = on;
    this.canvas?.classList.toggle('measuring', on);
    if (!on) {
      this.cancelPending({ quiet: true });
      this.endHold();
      this.setHover(null);
    }
    this.refresh({ appear: on });
    this.emit();
  }

  /** Drop a first pick that has no second one yet. */
  cancelPending({ quiet = false } = {}) {
    if (!this.pending) return false;
    this.scene?.disposeExtra(this.pending.marker);
    this.pending = null;
    this.clearLive();
    if (!quiet) this.ctx.announce?.('Point cleared.');
    this.refresh();
    return true;
  }

  clear() {
    this.cancelPending({ quiet: true });
    for (const rec of this.records) this.removeGfx(rec.gfx);
    const had = this.records.length;
    this.records = [];
    this.seq = 0;
    this.renderList();
    if (had) this.ctx.announce?.('All distances removed.');
    this.emit();
  }

  removeLast() {
    const last = this.records[this.records.length - 1];
    if (last) this.remove(last);
    return !!last;
  }

  // ── picking ──────────────────────────────────────────────────────────────

  /** Tap on the canvas (from the scene's tap routing): measuring gets it first. */
  onTap(e) {
    if (!this.on) return false;
    if (this.hold && this.hold.id === e.pointerId && this.hold.aiming) return true; // the hold sets the point on lift
    this.pickAt(e.clientX, e.clientY, e.pointerType);
    return true;
  }

  pickAt(clientX, clientY, pointerType = 'mouse') {
    const hit = this.scene.pick(clientX, clientY, SNAP_PX);
    if (!hit) {
      const verb = pointerType === 'touch' || (pointerType !== 'mouse' && coarse()) ? 'Tap' : 'Click';
      this.ctx.banner?.(`No point there. ${verb} closer to the scan.`);
      return;
    }
    this.place(hit.position);
  }

  place(position) {
    if (!this.pending) {
      this.pending = { position: position.clone(), marker: this.scene.addMarker(position, END_PX) };
      this.ctx.announce?.(`First point set. ${this.verb()} a second point.`);
      this.refresh();
      return;
    }
    const a = this.pending.position;
    const b = position.clone();
    this.scene.disposeExtra(this.pending.marker);
    this.pending = null;
    this.clearLive();
    if (a.distanceToSquared(b) < 1e-12) {
      this.ctx.banner?.('Both picks snapped to the same point.');
      this.refresh();
      return;
    }
    this.add(a, b);
    this.refresh();
  }

  add(a, b) {
    const r = core.measureBetween(a.toArray(), b.toArray());
    const n = ++this.seq;
    const pm = this.pm;
    const fig = core.fmtFigure(r.distance, pm);
    const line = this.scene.addLine([a, b], { width: 2.5 });
    const markers = [this.scene.addMarker(a, END_PX), this.scene.addMarker(b, END_PX)];
    const label = this.scene.addLabel(this.tagEl(fig), a.clone().lerp(b, 0.5), 'measure');
    const rec = { n, a, b, r, pm, gfx: { line, markers, label } };
    this.records.push(rec);
    this.renderList();
    const d = core.figureDecimals(pm);
    this.ctx.announce?.(`Distance ${n}: ${fig.aria}. Horizontal ${core.fmtM(r.horizontal, d, '')} metres, vertical ${core.fmtM(r.vertical, d, '')} metres.`);
    this.emit();
  }

  remove(rec) {
    this.removeGfx(rec.gfx);
    this.records = this.records.filter((x) => x !== rec);
    if (!this.records.length) this.seq = 0;
    this.renderList();
    this.ctx.announce?.(`Distance ${rec.n} removed.`);
    this.emit();
  }

  removeGfx(gfx) {
    if (!gfx || !this.scene) return;
    this.scene.disposeExtra(gfx.line);
    gfx.markers.forEach((m) => this.scene.disposeExtra(m));
    this.scene.removeLabel(gfx.label);
  }

  tagEl(fig, live = false) {
    const el = h('div', { class: `tag tag-measure${live ? ' tag-live' : ''}` },
      h('span', { class: 'tag-value', text: fig.value }), fig.pm ? h('span', { class: 'pm', text: fig.pm }) : null);
    return el;
  }

  // ── hover and the live line ──────────────────────────────────────────────

  /** Snapped point under the pointer (mouse hover or touch aim): marker plus the live line from the first pick. */
  setHover(position) {
    const s = this.scene;
    if (!s) return;
    if (!position) {
      if (this.hover) { s.disposeExtra(this.hover.marker); this.hover = null; }
      this.clearLive();
      return;
    }
    if (!this.hover) this.hover = { marker: s.addMarker(position, HOVER_PX, { opacity: 0.75 }) };
    this.hover.marker.position.copy(position);
    this.hover.position = position;
    s.requestRender();
    this.updateLive(position);
  }

  updateLive(position) {
    const s = this.scene;
    if (!this.pending || !position) { this.clearLive(); return; }
    const a = this.pending.position;
    const r = core.measureBetween(a.toArray(), position.toArray());
    const fig = core.fmtFigure(r.distance, this.pm);
    const mid = a.clone().lerp(position, 0.5);
    if (!this.live) {
      const el = this.tagEl(fig, true);
      this.live = { line: s.addLine([a, position], { width: 2, opacity: 0.85 }), label: s.addLabel(el, mid, 'measure'), el };
    } else {
      s.updateLine(this.live.line, [a, position]);
      this.live.label.position.copy(mid);
      this.live.el.firstChild.textContent = fig.value;
      const pmEl = this.live.el.querySelector('.pm');
      if (pmEl) pmEl.textContent = fig.pm;
      s.requestRender();
    }
  }

  clearLive() {
    if (!this.live) return;
    this.scene.disposeExtra(this.live.line);
    this.scene.removeLabel(this.live.label);
    this.live = null;
  }

  onPointerMove(e) {
    if (!this.on) return;
    const hold = this.hold;
    if (hold && hold.id === e.pointerId) {
      if (hold.aiming) {
        e.preventDefault();
        this.aim(e.clientX, e.clientY);
      } else if (Math.hypot(e.clientX - hold.x, e.clientY - hold.y) > HOLD_SLOP_PX) {
        this.endHold(); // a drag: the camera orbits
      }
      return;
    }
    if (e.pointerType !== 'mouse' || e.buttons) return;
    // One pick per frame at most; the scene keeps a screen-space index while the camera is still.
    this.hoverAt = [e.clientX, e.clientY];
    if (this.hoverRaf) return;
    this.hoverRaf = requestAnimationFrame(() => {
      this.hoverRaf = 0;
      if (!this.on || !this.hoverAt) return;
      const hit = this.scene.pick(this.hoverAt[0], this.hoverAt[1], SNAP_PX);
      this.setHover(hit ? hit.position : null);
    });
  }

  // Touch: press and hold to aim with a live line, lift to set the point.
  onPointerDown(e) {
    if (!this.on || e.pointerType === 'mouse') return;
    if (this.hold) { this.endHold(); return; } // a second finger: pinch or pan, not aiming
    if (!e.isPrimary) return;
    const hold = { id: e.pointerId, x: e.clientX, y: e.clientY, aiming: false, aim: null };
    hold.timer = setTimeout(() => {
      hold.timer = 0;
      hold.aiming = true;
      this.scene.controls.enabled = false; // orbit suspended while aiming
      this.canvas.classList.add('aiming');
      this.aim(hold.x, hold.y);
    }, HOLD_MS);
    this.hold = hold;
  }

  aim(clientX, clientY) {
    const hold = this.hold;
    const hit = this.scene.pick(clientX, clientY - AIM_LIFT_PX, SNAP_PX);
    hold.aim = hit ? hit.position : null;
    this.setHover(hold.aim);
  }

  onPointerUp(e, cancelled) {
    const hold = this.hold;
    if (!hold || hold.id !== e.pointerId) return;
    const aim = hold.aiming && !cancelled ? hold.aim : null;
    const aimed = hold.aiming;
    this.endHold();
    if (!aimed || cancelled) return;
    if (aim) this.place(aim);
    else this.ctx.banner?.('No point there. Tap closer to the scan.');
  }

  endHold() {
    const hold = this.hold;
    if (!hold) return;
    if (hold.timer) clearTimeout(hold.timer);
    this.hold = null;
    if (hold.aiming) {
      if (this.scene) this.scene.controls.enabled = true;
      this.canvas?.classList.remove('aiming');
      this.setHover(null);
    }
  }

  // ── keyboard ─────────────────────────────────────────────────────────────

  setKeyboard(on) {
    if (on === this.keyboard) return;
    this.keyboard = on;
    if (this.on) this.refresh();
  }

  onKey(e) {
    if (!this.on || e.defaultPrevented) return;
    if (e.key === 'Enter' && !e.metaKey && !e.ctrlKey && !e.altKey) {
      e.preventDefault();
      const c = this.scene.visibleCentreClient();
      this.pickAt(c.x, c.y, 'keyboard');
      return;
    }
    if (e.key.startsWith('Arrow') && this.pending) {
      // The camera moves under the crosshair; the live line follows once it has.
      requestAnimationFrame(() => {
        if (!this.crosshairShown()) return;
        const c = this.scene.visibleCentreClient();
        const hit = this.scene.pick(c.x, c.y, SNAP_PX);
        this.updateLive(hit ? hit.position : null);
      });
    }
  }

  crosshairShown() {
    return core.crosshairVisible({
      tool: this.on ? 'measure' : null, keyboard: this.keyboard, focused: document.activeElement === this.canvas, ready: !!this.scene?.content,
    });
  }

  placeCrosshair() {
    const ch = this.crosshair;
    if (!ch) return;
    const show = this.crosshairShown();
    if (ch.hidden === show) ch.hidden = !show;
    if (!show) return;
    const c = this.scene.visibleCentreClient();
    ch.style.transform = `translate3d(${c.x.toFixed(1)}px, ${c.y.toFixed(1)}px, 0)`;
  }

  // ── hint capsule and the Distances group ─────────────────────────────────

  verb() {
    return coarse() ? 'Tap' : 'Click';
  }

  buildHint() {
    if (!this.hint) return;
    this.hintText = h('span', { class: 'hint-text' });
    const done = h('button', { type: 'button', class: 'btn-text', text: 'Done', onclick: () => this.toggle(false) });
    this.hint.replaceChildren(this.hintText, done);
  }

  /** Hint text, crosshair and canvas cursor for the current state. */
  refresh({ appear = false } = {}) {
    this.placeCrosshair();
    if (!this.hint) return;
    if (!this.on) {
      this.hint.hidden = true;
      return;
    }
    const text = this.crosshairShown()
      ? 'Press Return to pick the point under the crosshair'
      : `${this.verb()} ${this.pending ? 'a second point' : 'a point'}`;
    if (this.hintText.textContent !== text) this.hintText.textContent = text;
    if (this.hint.hidden) {
      this.hint.hidden = false;
      if (appear) springTo(this.hint, [{ opacity: 0, transform: 'translateY(-6px) scale(0.96)' }, { opacity: 1, transform: 'none' }], { token: 'snappy' });
    }
  }

  renderList() {
    const list = this.list;
    if (!list) return;
    if (!this.records.length) {
      list.replaceChildren();
      list.hidden = true;
      return;
    }
    list.hidden = false;
    const rows = this.records.map((rec) => {
      const fig = core.fmtFigure(rec.r.distance, rec.pm);
      const d = core.figureDecimals(rec.pm);
      return h('div', { class: 'row measure-row' },
        h('span', { class: 'measure-n', 'aria-hidden': 'true', text: String(rec.n) }),
        h('span', { class: 'row-text' },
          h('span', { class: 'row-label' }, h('span', { class: 'num', text: fig.value }), fig.pm ? h('span', { class: 'pm', text: fig.pm }) : null),
          h('span', { class: 'row-sub', text: `Horizontal ${core.fmtM(rec.r.horizontal, d)} · Vertical ${core.fmtM(rec.r.vertical, d)}` })),
        h('button', { type: 'button', class: 'icon-btn', 'aria-label': `Remove distance ${rec.n}`, onclick: () => this.remove(rec) }, icon('close', 17)));
    });
    list.replaceChildren(
      h('h2', { class: 'group-title', id: 'h-distances' }, h('span', { text: 'Distances' }),
        h('button', { type: 'button', class: 'btn-text', 'aria-label': 'Clear all distances', text: 'Clear', onclick: () => this.clear() })),
      h('div', { class: 'group', role: 'list', 'aria-labelledby': 'h-distances' }, rows.map((r) => { r.setAttribute('role', 'listitem'); return r; })));
  }

  emit() {
    this.ctx.bus?.dispatchEvent(new CustomEvent('tt:measure', { detail: { active: this.on, count: this.records.length } }));
  }
}
