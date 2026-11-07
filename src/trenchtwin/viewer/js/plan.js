// Mini plan: a top view of the trench (axis horizontal, station growing to the
// right) with the pipes, and an orange handle that picks the section station.
//
// The drawing is a canvas painted only when the data, theme or size changes;
// the handle is DOM moved with transforms, so dragging it is compositor work.
// The knob is the accessible control: role=slider, arrow/Page/Home/End keys.
import { fmtM, isNum } from './core.js';
import { keyStep, planTransform, stationValueText } from './facts.js';

const FONT = '13px -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif';
const PAD_X = 22;
const LABEL_H = 20;
const KNOB_ROOM = 22; // below the drawing: half the knob plus a little air

export class MiniPlan {
  /**
   * @param container element to fill (gets the canvas, line and knob)
   * @param onStation (station, {commit}) => void; commit is true on release and keys
   */
  constructor(container, { onStation }) {
    this.el = container;
    this.onStation = onStation;
    this.model = null;
    this.station = NaN;
    this.t = null;
    this.colors = {};
    this.drag = null;

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'plan-canvas';
    this.canvas.setAttribute('aria-hidden', 'true');
    this.line = document.createElement('div');
    this.line.className = 'plan-line';
    this.knob = document.createElement('div');
    this.knob.className = 'plan-knob';
    this.knob.tabIndex = 0;
    this.knob.setAttribute('role', 'slider');
    this.knob.setAttribute('aria-label', 'Station');
    this.knob.setAttribute('aria-orientation', 'horizontal');
    this.knob.setAttribute('aria-keyshortcuts', 'ArrowLeft ArrowRight Shift+ArrowLeft Shift+ArrowRight PageUp PageDown Home End');
    const dot = document.createElement('span');
    dot.className = 'plan-knob-dot';
    this.knob.append(dot);
    container.append(this.canvas, this.line, this.knob);
    container.dataset.noSheetDrag = '';

    container.addEventListener('pointerdown', (e) => this.down(e));
    container.addEventListener('pointermove', (e) => this.move(e));
    container.addEventListener('pointerup', (e) => this.up(e));
    container.addEventListener('pointercancel', (e) => this.up(e));
    container.addEventListener('lostpointercapture', (e) => this.up(e));
    this.knob.addEventListener('keydown', (e) => this.key(e));
    new ResizeObserver(() => this.layout()).observe(container);
  }

  setTheme(styles) {
    const v = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
    this.colors = {
      fill: v('--fill', 'rgba(120,120,128,.12)'), stroke: v('--separator', 'rgba(60,60,67,.29)'),
      text2: v('--text-2', '#6C6C70'),
    };
    this.paint();
  }

  /** `prepared` is accepted for symmetry with the other views; the plan draws from the model. */
  setData(model, prepared = null) {
    this.model = model;
    this.prepared = prepared;
    this.layout();
  }

  setStation(s) {
    this.station = s;
    this.place();
  }

  get range() { return this.t ? this.t.range : [0, 1]; }

  layout() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!this.model || !w || !h) { this.t = null; this.paint(); this.place(); return; }
    // Drawing box between the station labels (top) and the knob (bottom edge).
    const boxH = h - LABEL_H - KNOB_ROOM;
    const t = planTransform(this.model, w, boxH, { x: PAD_X, y: 2 });
    this.t = { ...t, top: LABEL_H, cyAbs: LABEL_H + t.cy, bottom: LABEL_H + boxH };
    this.knob.setAttribute('aria-valuemin', t.range[0].toFixed(2));
    this.knob.setAttribute('aria-valuemax', t.range[1].toFixed(2));
    this.paint();
    this.place();
  }

  paint() {
    const { canvas } = this;
    const ctx = canvas.getContext('2d');
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const t = this.t, m = this.model, C = this.colors;
    if (!t || !m) return;
    const XY = (p) => { const [x, y] = t.toXY(p); return [x, y + t.top]; };

    // Station labels at the trench ends.
    ctx.font = FONT;
    ctx.fillStyle = C.text2;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const [lo, hi] = t.range;
    const label = (s) => (Math.abs(s) < 0.005 ? '0 m' : fmtM(s, 1));
    ctx.fillText(label(lo), t.x0 - 2, LABEL_H / 2);
    ctx.textAlign = 'right';
    ctx.fillText(label(hi), t.x1 + 2, LABEL_H / 2);

    ctx.save();
    ctx.beginPath();
    ctx.rect(0, t.top, w, t.bottom - t.top);
    ctx.clip();
    // Trench outline (top edge); a rectangle from the profile when there is none.
    const outline = m.outline.length >= 3 ? m.outline.map(XY) : null;
    ctx.beginPath();
    if (outline) {
      outline.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
    } else {
      const hh = t.half * t.k;
      ctx.rect(t.x0, t.cyAbs - hh, t.x1 - t.x0, 2 * hh);
    }
    ctx.fillStyle = C.fill;
    ctx.fill();
    ctx.lineWidth = 1;
    ctx.strokeStyle = C.stroke;
    ctx.lineJoin = 'round';
    ctx.stroke();

    // Pipes in their colours.
    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    for (const p of m.pipes) {
      const [ax, ay] = XY(p.start), [bx, by] = XY(p.end);
      ctx.strokeStyle = p.color;
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
      ctx.stroke();
    }
    ctx.restore();
  }

  place() {
    const t = this.t;
    const ok = !!t && isNum(this.station);
    this.line.hidden = !ok;
    this.knob.hidden = !ok;
    if (!ok) return;
    const x = t.toX(Math.min(t.range[1], Math.max(t.range[0], this.station)));
    this.line.style.transform = `translate3d(${(x - 1).toFixed(2)}px, ${t.top}px, 0)`;
    this.line.style.height = `${t.bottom - t.top}px`;
    this.knob.style.transform = `translate3d(${(x - 22).toFixed(2)}px, ${(t.bottom - 22).toFixed(2)}px, 0)`;
    this.knob.setAttribute('aria-valuenow', this.station.toFixed(2));
    this.knob.setAttribute('aria-valuetext', stationValueText(this.station, t.range));
  }

  stationAt(clientX) {
    const r = this.el.getBoundingClientRect();
    const s = this.t.toStation(clientX - r.left - (this.drag ? this.drag.grab : 0));
    return Math.min(this.t.range[1], Math.max(this.t.range[0], Math.round(s * 1000) / 1000));
  }

  down(e) {
    if (!this.t || (e.pointerType === 'mouse' && e.button !== 0)) return;
    const r = this.el.getBoundingClientRect();
    // Grabbing the knob keeps the finger where it is on it; anywhere else jumps there.
    const onKnob = e.target === this.knob || this.knob.contains(e.target);
    const grab = onKnob ? (e.clientX - r.left) - this.t.toX(this.station) : 0;
    this.drag = { id: e.pointerId, grab };
    this.el.setPointerCapture(e.pointerId);
    this.el.classList.add('is-dragging');
    this.knob.focus({ preventScroll: true });
    if (!onKnob) this.onStation(this.stationAt(e.clientX), { commit: false });
    e.preventDefault();
  }

  move(e) {
    if (!this.drag || e.pointerId !== this.drag.id) return;
    this.onStation(this.stationAt(e.clientX), { commit: false });
  }

  /** Release, cancel (the browser took the touch to scroll) or lost capture: settle where it is. */
  up(e) {
    if (!this.drag || e.pointerId !== this.drag.id) return;
    this.drag = null;
    this.el.classList.remove('is-dragging');
    if (this.el.hasPointerCapture?.(e.pointerId)) this.el.releasePointerCapture(e.pointerId);
    this.onStation(this.station, { commit: true });
  }

  key(e) {
    if (!this.t || e.altKey || e.metaKey || e.ctrlKey) return;
    const s = keyStep(e.key, e.shiftKey, this.station, this.t.range);
    if (s === null) return;
    e.preventDefault();
    e.stopPropagation();
    this.onStation(s, { commit: true, key: true });
  }
}
