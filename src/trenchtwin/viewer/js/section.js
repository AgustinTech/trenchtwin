// Cross-section view: the points within a thin slice across the trench,
// drawn at true scale (1:1 aspect) against offset across the axis and height
// relative to the ground at that station, with the fitted trench profile,
// dimension lines and the pipes cut by the plane.
import {
  LABELS, adaptiveHalfThickness, fmtM, isNum, layoutTags, niceStep, pipeSectionEllipse, profileAt,
  sliceIndices,
} from './core.js';

const MARGIN = { left: 46, right: 14, top: 14, bottom: 40 };
const FONT = '11px -apple-system, BlinkMacSystemFont, system-ui, sans-serif';
const FONT_BOLD = `600 ${FONT}`;

export class SectionView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.data = null;
    this.station = NaN;
    this.colors = {};
    this.transform = null;
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  /** Theme colours come from CSS custom properties so canvas and UI agree. */
  setTheme(styles) {
    const v = (name) => styles.getPropertyValue(name).trim();
    this.colors = {
      text: v('--text-2'), faint: v('--text-3'), grid: v('--stroke-soft'), axis: v('--stroke'),
      trench: v('--accent'), dim: v('--text'), tagBg: v('--panel-solid'),
    };
    this.draw();
  }

  /**
   * @param data {model, station: Float32Array, offset: Float32Array, positions (centred),
   *              labels, centre, visible: (label) => boolean}
   */
  setData(data) {
    this.data = data;
    this.draw();
  }

  setStation(station) {
    this.station = station;
    return this.draw();
  }

  /** Map a client position to (offset, height) in metres, or null outside the plot. */
  probe(clientX, clientY) {
    const t = this.transform;
    if (!t) return null;
    const r = this.canvas.getBoundingClientRect();
    const x = clientX - r.left, y = clientY - r.top;
    if (x < t.x0 || x > t.x1 || y < t.y0 || y > t.y1) return null;
    return { offset: (x - t.ox) / t.k, height: (t.oy - y) / t.k };
  }

  draw() {
    const { canvas, ctx } = this;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return null;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const d = this.data;
    if (!d || !d.model || !isNum(this.station)) { this.transform = null; return null; }

    const m = d.model;
    const p = profileAt(m, this.station);
    const ground = isNum(p.groundZ) ? p.groundZ : m.origin[2];
    const depth = isNum(p.depth) ? p.depth : 1;
    const halfTop = (isNum(p.widthTop) ? p.widthTop : 1) / 2;
    const halfBottom = (isNum(p.widthBottom) ? p.widthBottom : 2 * halfTop) / 2;

    // Data window: trench plus a margin of ground either side, at 1:1 scale.
    const xHalf = halfTop + Math.max(0.35, 0.45 * halfTop);
    const hTop = Math.max(0.3, 0.18 * depth);
    const hBottom = -depth - Math.max(0.2, 0.12 * depth);
    const pw = w - MARGIN.left - MARGIN.right, ph = h - MARGIN.top - MARGIN.bottom;
    const k = Math.min(pw / (2 * xHalf), ph / (hTop - hBottom));
    const ox = MARGIN.left + pw / 2;
    const oy = MARGIN.top + (ph - k * (hTop - hBottom)) / 2 + k * hTop;
    const X = (o) => ox + o * k, Y = (z) => oy - z * k;
    const x0 = MARGIN.left, x1 = w - MARGIN.right, y0 = MARGIN.top, y1 = h - MARGIN.bottom;
    this.transform = { k, ox, oy, x0, x1, y0, y1 };

    // Grid and axis labels (same step on both axes: the plot is true scale).
    const step = niceStep(Math.max((x1 - x0) / k, (y1 - y0) / k) / 7);
    const dec = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
    ctx.font = FONT;
    ctx.lineWidth = 1;
    ctx.strokeStyle = this.colors.grid;
    ctx.fillStyle = this.colors.faint;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.beginPath();
    for (let o = Math.ceil(((x0 - ox) / k) / step) * step; X(o) <= x1 + 0.5; o += step) {
      const px = Math.round(X(o)) + 0.5;
      ctx.moveTo(px, y0); ctx.lineTo(px, y1);
      ctx.fillText(fmtM(o, dec, ''), px, y1 + 6);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let z = Math.ceil(((oy - y1) / k) / step) * step; Y(z) >= y0 - 0.5; z += step) {
      const py = Math.round(Y(z)) + 0.5;
      ctx.moveTo(x0, py); ctx.lineTo(x1, py);
      ctx.fillText(fmtM(z, dec, ''), x0 - 6, py);
    }
    ctx.stroke();
    ctx.save();
    ctx.translate(11, (y0 + y1) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillText('height to ground (m)', 0, 0);
    ctx.restore();
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.fillText('offset across the axis (m) →', x1, y1 + 21);

    ctx.save();
    ctx.beginPath();
    ctx.rect(x0, y0, x1 - x0, y1 - y0);
    ctx.clip();

    // Fitted trench profile (what the analysis reports at this station), drawn
    // under the points so where scan and fit disagree, both stay visible.
    ctx.strokeStyle = this.colors.trench;
    ctx.globalAlpha = 0.75;
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(X(-xHalf * 2), Y(0));
    ctx.lineTo(X(-halfTop), Y(0));
    ctx.lineTo(X(-halfBottom), Y(-depth));
    ctx.lineTo(X(halfBottom), Y(-depth));
    ctx.lineTo(X(halfTop), Y(0));
    ctx.lineTo(X(xHalf * 2), Y(0));
    ctx.stroke();
    ctx.globalAlpha = 1;

    // Points in the slice, coloured by class (runs are contiguous by label).
    const half = adaptiveHalfThickness(d.station, this.station);
    const idx = sliceIndices(d.station, this.station, half, d.labels, d.visible);
    const size = Math.max(1.6, Math.min(3, k * 0.012));
    let current = -1;
    for (let j = 0; j < idx.length; j++) {
      const i = idx[j];
      const label = d.labels[i];
      if (label !== current) {
        current = label;
        ctx.fillStyle = (LABELS[label] || LABELS[0]).hex;
      }
      const zr = d.positions[i * 3 + 2] + d.centre[2] - ground;
      ctx.fillRect(X(d.offset[i]) - size / 2, Y(zr) - size / 2, size, size);
    }

    // Pipes cut by the plane.
    const cuts = [];
    for (const pipe of m.pipes) {
      const e = pipeSectionEllipse(m, pipe, this.station);
      if (!e) continue;
      cuts.push({ pipe, e });
      ctx.beginPath();
      ctx.ellipse(X(e.offset), Y(e.z - ground), e.ra * k, e.rb * k, -e.rotation, 0, Math.PI * 2);
      ctx.fillStyle = pipe.color + '33';
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = pipe.color;
      ctx.stroke();
    }
    ctx.restore();

    // Dimension lines: top width above the trench, depth on the right.
    ctx.strokeStyle = this.colors.dim;
    ctx.fillStyle = this.colors.dim;
    ctx.lineWidth = 1;
    ctx.font = FONT_BOLD;
    const dimY = Y(Math.min(hTop * 0.55, 0.16));
    dimLine(ctx, X(-halfTop), dimY, X(halfTop), dimY);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.fillText(fmtM(2 * halfTop), (X(-halfTop) + X(halfTop)) / 2, dimY - 3);
    const dimX = Math.min(X(halfTop) + 16, x1 - 40);
    dimLine(ctx, dimX, Y(0), dimX, Y(-depth));
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(fmtM(depth), dimX + 5, Y(-depth / 2));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = this.colors.text;
    ctx.font = FONT;
    ctx.fillText(`bottom ${fmtM(2 * halfBottom)}`, X(0), Y(-depth) + 5);

    // Pipe tags above their cut: text in the UI colour (readable in both
    // themes) after a dot in the pipe colour; lifted apart where they collide.
    ctx.font = FONT_BOLD;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'left';
    const dot = 9;
    const tags = layoutTags(cuts.map(({ pipe, e }) => {
      const text = `${pipe.id} · DN ${Math.round(pipe.diameterMm)}`;
      return {
        x: X(e.offset), y: Y(e.z - ground) - e.rb * k - 10, w: dot + ctx.measureText(text).width, h: 13,
        text, color: pipe.color, anchorY: Y(e.z - ground) - e.rb * k,
      };
    }), 3, cuts.map(({ e }) => {
      // A tag must not hide another pipe's cut: each cut's bounding box is an obstacle.
      const c = Math.cos(e.rotation), s = Math.sin(e.rotation);
      const w = 2 * k * Math.hypot(e.ra * c, e.rb * s), h = 2 * k * Math.hypot(e.ra * s, e.rb * c);
      return { x: X(e.offset), y: Y(e.z - ground), w, h };
    }));
    const lefts = tags.map((t) => Math.min(Math.max(t.x - t.w / 2, x0 + 2), x1 - t.w - 2));
    // Leaders first, every pill after: a leader then runs under a neighbouring tag
    // instead of striking through its text.
    tags.forEach((t, i) => {
      if (t.anchorY - t.y <= 14) return;
      // Lifted clear of a neighbour: a leader line keeps it tied to its pipe.
      ctx.strokeStyle = t.color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(lefts[i] + 3, t.y + 4);
      ctx.lineTo(t.x, t.anchorY - 2);
      ctx.stroke();
    });
    tags.forEach((t, i) => {
      const left = lefts[i];
      // A pill behind the text keeps it legible where it crosses a wall, points or a leader.
      ctx.fillStyle = this.colors.tagBg;
      ctx.globalAlpha = 0.92;
      ctx.beginPath();
      ctx.roundRect(left - 4, t.y - t.h / 2 - 1, t.w + 8, t.h + 2, (t.h + 2) / 2);
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.fillStyle = t.color;
      ctx.beginPath();
      ctx.arc(left + 3, t.y, 3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = this.colors.dim;
      ctx.fillText(t.text, left + dot, t.y);
    });
    return { halfThickness: half, count: idx.length, profile: p, pipes: cuts.map((c) => c.pipe.id) };
  }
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
