// Cross-section view: the points within a thin slice across the trench,
// drawn at true scale (1:1 aspect) against offset across the axis and height
// relative to the ground at that station, with the fitted trench profile,
// dimension lines and the pipes cut by the plane.
//
// It is seen looking along the trench (station increasing into the screen),
// so the left of the axis (+v, "0.25 m left" on the pipe page) is on the left.
//
// The plot window is fixed per scan (deepest and widest station), so the
// drawing keeps its scale while the station is scrubbed and the profile morphs
// in place instead of jumping between zoom levels.
import {
  LABELS, adaptiveHalfThickness, fmtM, isNum, layoutTags, niceStep, pipeSectionEllipse, profileAt,
  sliceIndices,
} from './core.js';

const FONT = '13px -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui, sans-serif';
const FONT_BOLD = `600 ${FONT}`;
const MARGIN = { left: 44, right: 12, top: 24, bottom: 24 };
const QUIET_ALPHA = 0.4;

const quiet = (label) => {
  const l = LABELS[label];
  return l && typeof l.quiet === 'boolean' ? l.quiet : label === 0 || label === 5;
};

export class SectionView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.data = null;
    this.window = null;
    this.station = NaN;
    this.colors = {};
    this.transform = null;
    this.info = null;
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  /** Theme colours come from CSS custom properties so canvas and UI agree. */
  setTheme(styles) {
    const v = (name, fallback) => styles.getPropertyValue(name).trim() || fallback;
    this.colors = {
      text: v('--text', '#1D1D1F'), text2: v('--text-2', '#6C6C70'), grid: v('--separator', 'rgba(60,60,67,.29)'),
      trench: v('--measurement', '#FF9500'), tagBg: v('--surface', '#FFFFFF'),
    };
    this.draw();
  }

  /**
   * @param data {model, station: Float32Array|null, offset: Float32Array|null,
   *   positions (centred) | null, labels, centre, pipe: Int8Array|null,
   *   visible: (label) => boolean, names: Map<pipeId, string>}
   * Points are optional: without them the fitted profile and pipes still draw.
   */
  setData(data) {
    if (!this.data || !data || this.data.model !== data.model) this.window = data && data.model ? scanWindow(data.model) : null;
    this.data = data;
    return this.draw();
  }

  setStation(station) {
    this.station = station;
    return this.draw();
  }

  /** Map a client position to (offset, +left, and height) in metres, or null outside the plot. */
  probe(clientX, clientY) {
    const t = this.transform;
    if (!t) return null;
    const r = this.canvas.getBoundingClientRect();
    const x = clientX - r.left, y = clientY - r.top;
    if (x < t.x0 || x > t.x1 || y < t.y0 || y > t.y1) return null;
    return { offset: (t.ox - x) / t.k, height: (t.oy - y) / t.k, x, y };
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return this.info;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const d = this.data;
    if (!d || !d.model || !this.window || !isNum(this.station)) { this.transform = null; this.info = null; return null; }
    const C = this.colors;
    const m = d.model;
    const p = profileAt(m, this.station);
    const ground = isNum(p.groundZ) ? p.groundZ : m.origin[2];
    const depth = isNum(p.depth) ? p.depth : this.window.depth;
    const halfTop = (isNum(p.widthTop) ? p.widthTop : 2 * this.window.halfTop) / 2;
    const halfBottom = (isNum(p.widthBottom) ? p.widthBottom : 2 * halfTop) / 2;

    // True-scale window: the binding axis sets the scale, the other one grows to fill.
    const { xHalf, hTop, hBottom } = this.window;
    const x0 = MARGIN.left, x1 = w - MARGIN.right, y0 = MARGIN.top, y1 = h - MARGIN.bottom;
    const pw = x1 - x0, ph = y1 - y0;
    const k = Math.min(pw / (2 * xHalf), ph / (hTop - hBottom));
    const ox = x0 + pw / 2;
    const oy = y0 + (ph - k * (hTop - hBottom)) / 2 + k * hTop;
    // Mirrored: +v (left of the axis) draws to the left.
    const X = (o) => ox - o * k, Y = (z) => oy - z * k;
    this.transform = { k, ox, oy, x0, x1, y0, y1 };

    // Grid and tick labels (same step on both axes: the plot is true scale).
    const step = niceStep(Math.max(pw / k, ph / k) / 6);
    const dec = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
    ctx.font = FONT;
    ctx.lineWidth = 1;
    ctx.strokeStyle = C.grid;
    ctx.fillStyle = C.text2;
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    const xTicks = [];
    for (let o = Math.ceil(((ox - x1) / k) / step) * step; X(o) >= x0 - 0.5; o += step) {
      const px = Math.round(X(o)) + 0.5;
      ctx.moveTo(px, y0); ctx.lineTo(px, y1);
      xTicks.push([o, px]);
    }
    const yTicks = [];
    for (let z = Math.ceil(((oy - y1) / k) / step) * step; Y(z) >= y0 - 0.5; z += step) {
      const py = Math.round(Y(z)) + 0.5;
      ctx.moveTo(x0, py); ctx.lineTo(x1, py);
      yTicks.push([z, py]);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
    // Across: distances from the axis, unsigned, with the side named at each end.
    ctx.textBaseline = 'top';
    ctx.textAlign = 'left';
    ctx.fillText('Left', x0, y1 + 5);
    const leftEnd = x0 + ctx.measureText('Left').width + 12;
    ctx.textAlign = 'right';
    ctx.fillText('Right', x1, y1 + 5);
    const rightStart = x1 - ctx.measureText('Right').width - 12;
    ctx.textAlign = 'center';
    for (const [o, px] of xTicks) {
      const label = fmtM(Math.abs(o) < step / 1e3 ? 0 : Math.abs(o), dec, '').trim();
      const half = ctx.measureText(label).width / 2;
      if (px - half < leftEnd || px + half > rightStart) continue;
      ctx.fillText(label, px, y1 + 5);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const [z, py] of yTicks) ctx.fillText(fmtM(z, dec, ''), x0 - 6, py);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillText('Height (m)', 4, 4);

    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, x1 - x0, y1 - y0);
    ctx.clip();

    // Fitted trench profile (what the analysis reports at this station), drawn
    // under the points so where scan and fit disagree, both stay visible.
    ctx.strokeStyle = C.trench;
    ctx.globalAlpha = 0.85;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(X(-xHalf * 3), Y(0));
    ctx.lineTo(X(-halfTop), Y(0));
    ctx.lineTo(X(-halfBottom), Y(-depth));
    ctx.lineTo(X(halfBottom), Y(-depth));
    ctx.lineTo(X(halfTop), Y(0));
    ctx.lineTo(X(xHalf * 3), Y(0));
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Points in the slice, by class (pipe points in their pipe's colour);
    // runs are contiguous, so the colour changes a handful of times per draw.
    let half = NaN, count = 0;
    if (d.station && d.offset && d.positions) {
      half = adaptiveHalfThickness(d.station, this.station);
      const idx = sliceIndices(d.station, this.station, half, d.labels, d.visible);
      count = idx.length;
      const r = Math.max(1.1, Math.min(1.8, k * 0.012));
      let key = '';
      const flush = () => { if (key) ctx.fill(); };
      for (let j = 0; j < idx.length; j++) {
        const i = idx[j];
        const label = d.labels[i];
        const pi = d.pipe ? d.pipe[i] : -1;
        const nextKey = `${label}:${pi}`;
        if (nextKey !== key) {
          flush();
          key = nextKey;
          const pipe = label === 4 && pi >= 0 ? m.pipes[pi] : null;
          ctx.fillStyle = pipe ? pipe.color : (LABELS[label] || LABELS[0]).hex;
          ctx.globalAlpha = quiet(label) ? QUIET_ALPHA : 1;
          ctx.beginPath();
        }
        const px = X(d.offset[i]), py = Y(d.positions[i * 3 + 2] + d.centre[2] - ground);
        ctx.moveTo(px + r, py);
        ctx.arc(px, py, r, 0, Math.PI * 2);
      }
      flush();
      ctx.globalAlpha = 1;
    }

    // Pipes cut by the plane.
    const cuts = [];
    for (const pipe of m.pipes) {
      const e = pipeSectionEllipse(m, pipe, this.station);
      if (!e) continue;
      cuts.push({ pipe, e });
      ctx.beginPath();
      // Both axes are mirrored against the frame (x by the view, y by the canvas), so the tilt keeps its sign.
      ctx.ellipse(X(e.offset), Y(e.z - ground), e.ra * k, e.rb * k, e.rotation, 0, Math.PI * 2);
      ctx.fillStyle = pipe.color;
      ctx.globalAlpha = 0.2;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.lineWidth = 2;
      ctx.strokeStyle = pipe.color;
      ctx.stroke();
    }
    ctx.restore();

    // Dimension lines: top width above the trench, depth beside it.
    ctx.strokeStyle = C.text;
    ctx.fillStyle = C.text;
    ctx.lineWidth = 1;
    ctx.font = FONT_BOLD;
    const dimY = Y(Math.min(hTop * 0.5, 0.18));
    dimLine(ctx, X(-halfTop), dimY, X(halfTop), dimY);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmtM(2 * halfTop), (X(-halfTop) + X(halfTop)) / 2, dimY - 3);
    const depthText = fmtM(depth);
    const rightEdge = Math.max(X(halfTop), X(-halfTop));
    const dimX = Math.min(rightEdge + 14, x1 - ctx.measureText(depthText).width - 8);
    dimLine(ctx, dimX, Y(0), dimX, Y(-depth));
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(depthText, dimX + 5, Y(-depth / 2));
    ctx.font = FONT;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = C.text2;
    if (Y(-depth) + 20 < y1) ctx.fillText(`Bottom ${fmtM(2 * halfBottom)}`, X(0), Y(-depth) + 4);

    // Pipe tags above their cut: text in the UI colour (readable in both
    // themes) after a dot in the pipe colour; lifted apart where they collide,
    // never over another pipe's cut.
    ctx.font = FONT_BOLD;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const dot = 10;
    const names = d.names || new Map();
    const tags = layoutTags(cuts.map(({ pipe, e }) => {
      const text = names.get(pipe.id) || `DN ${Math.round(pipe.diameterMm)}`;
      return {
        x: X(e.offset), y: Y(e.z - ground) - e.rb * k - 12, w: dot + ctx.measureText(text).width, h: 16,
        text, color: pipe.color, anchorY: Y(e.z - ground) - e.rb * k,
      };
    }), 3, cuts.map(({ e }) => {
      const c = Math.cos(e.rotation), s = Math.sin(e.rotation);
      const bw = 2 * k * Math.hypot(e.ra * c, e.rb * s), bh = 2 * k * Math.hypot(e.ra * s, e.rb * c);
      return { x: X(e.offset), y: Y(e.z - ground), w: bw, h: bh };
    }));
    const lefts = tags.map((t) => Math.min(Math.max(t.x - t.w / 2, x0 + 4), x1 - t.w - 4));
    // Leaders first, every pill after: a leader then runs under a neighbouring
    // tag instead of striking through its text.
    tags.forEach((t, i) => {
      if (t.anchorY - t.y <= 16) return;
      ctx.strokeStyle = t.color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lefts[i] + 4, t.y + 5);
      ctx.lineTo(t.x, t.anchorY - 2);
      ctx.stroke();
    });
    tags.forEach((t, i) => {
      const left = lefts[i];
      ctx.fillStyle = C.tagBg;
      ctx.globalAlpha = 0.92;
      ctx.beginPath();
      ctx.roundRect(left - 5, t.y - t.h / 2 - 1, t.w + 10, t.h + 2, (t.h + 2) / 2);
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = t.color;
      ctx.beginPath();
      ctx.arc(left + 3, t.y, 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = C.text;
      ctx.fillText(t.text, left + dot, t.y + 0.5);
    });
    this.info = {
      halfThickness: half, count, profile: p,
      pipes: cuts.map((c) => c.pipe.id), names: cuts.map((c) => names.get(c.pipe.id) || `DN ${Math.round(c.pipe.diameterMm)}`),
    };
    return this.info;
  }
}

/**
 * Plot window for the whole scan: the deepest and widest fitted station plus
 * a margin of ground either side, so scrubbing never changes the scale.
 */
function scanWindow(model) {
  const max = (series, fallback) => {
    const vals = series.filter(isNum);
    return vals.length ? Math.max(...vals) : fallback;
  };
  const depth = Math.max(0.3, max(model.depth, isNum(model.depthMean) ? model.depthMean : 1));
  const top = Math.max(0.2, max(model.widthTop, isNum(model.widthTopMean) ? model.widthTopMean : 1));
  const halfTop = top / 2;
  let pipeLow = 0;
  for (const p of model.pipes) pipeLow = Math.max(pipeLow, p.radius || 0);
  return {
    depth, halfTop,
    xHalf: halfTop + Math.max(0.35, 0.45 * halfTop),
    hTop: Math.max(0.3, 0.2 * depth),
    hBottom: -depth - Math.max(0.2, 0.12 * depth, pipeLow),
  };
}

/** A dimension line with perpendicular end ticks. */
function dimLine(ctx, ax, ay, bx, by) {
  const len = Math.hypot(bx - ax, by - ay) || 1;
  const nx = -(by - ay) / len * 4, ny = (bx - ax) / len * 4;
  ctx.beginPath();
  ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
  ctx.moveTo(ax - nx, ay - ny); ctx.lineTo(ax + nx, ay + ny);
  ctx.moveTo(bx - nx, by - ny); ctx.lineTo(bx + nx, by + ny);
  ctx.stroke();
}
