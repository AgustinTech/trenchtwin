// Pure viewer logic: no DOM, no three.js. Everything here is unit tested under
// Node (tests/viewer/*.test.mjs), so keep it free of browser globals.
//
// Coordinates: the point buffer and every "*_local" field of the analysis are
// LOCAL metres (world minus cloud offset), z up. The trench frame has u along
// the axis, v across it (left of u is +v) and w up; see trenchtwin/model.py.

/** System orange: the one accent (selection, section plane, handles, measuring). `text` passes 4.5:1 on white. */
export const ACCENT = Object.freeze({ light: '#FF9500', dark: '#FF9F0A', text: '#C2410C' });

/**
 * Label ids (must match trenchtwin.model), UI names and scene colours: ground
 * muted taupe, walls cool grey, floor warm sand. Pipe points take the colour of
 * their fitted pipe (runColor); #8E8E93 is for pipe points no pipe claims.
 * Unclassified and noise are "quiet": drawn faded toward the background.
 */
export const LABELS = Object.freeze([
  { id: 0, name: 'Unclassified', hex: '#C4BDB4', quiet: true },
  { id: 1, name: 'Ground', hex: '#A0958A', quiet: false },
  { id: 2, name: 'Walls', hex: '#8797AA', quiet: false },
  { id: 3, name: 'Floor', hex: '#D8B47A', quiet: false },
  { id: 4, name: 'Pipes', hex: '#8E8E93', quiet: false },
  { id: 5, name: 'Noise', hex: '#C4BDB4', quiet: true },
]);

/** Measuring line colour: the accent (light theme value; scene.js switches per theme). */
export const MEASURE_HEX = ACCENT.light;

/**
 * Fitted pipe colours, cycled by pipe index: saturated and distinct from each
 * other, from every class colour and from the accent (ΔE76 bounds are unit tested).
 */
export const PIPE_COLORS = Object.freeze(['#0A84FF', '#30C35A', '#E2369B', '#9B5DF0', '#00C7BE', '#B4F000']);

/** Hex colour of a point run ({label, pipe}): its pipe's colour, else the class colour. */
export function runColor(run) {
  if (run && Number.isInteger(run.pipe) && run.pipe >= 0) return PIPE_COLORS[run.pipe % PIPE_COLORS.length];
  return (LABELS[run?.label] || LABELS[0]).hex;
}

const MAGIC_TTP1 = 0x54545031;

export const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

/** `null`/NaN/strings → NaN, so JSON nulls (NaN on the server) read as "no data". */
export const num = (v) => (isNum(v) ? v : NaN);

function vec3(v) {
  return Array.isArray(v) && v.length >= 3 && v.slice(0, 3).every(isNum) ? [v[0], v[1], v[2]] : null;
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const addScaled = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);

// ── binary point buffer ──────────────────────────────────────────────────────

/**
 * Parse a TTP1 point buffer (docs/api.md). Validates the header against the
 * byte length so a truncated download fails loudly instead of rendering junk.
 * @param {ArrayBuffer} buffer
 */
export function parsePointBuffer(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 16) throw new Error('Point data is truncated.');
  const dv = new DataView(buffer);
  if (dv.getUint32(0, true) !== MAGIC_TTP1) throw new Error('Point data has an unknown format.');
  const n = dv.getUint32(4, true);
  const flags = dv.getUint32(8, true);
  const hasRgb = (flags & 1) !== 0;
  const hasIntensity = (flags & 2) !== 0;
  const expected = 16 + n * 13 + (hasRgb ? n * 3 : 0) + (hasIntensity ? n : 0);
  if (buffer.byteLength !== expected) {
    throw new Error(`Point data is ${buffer.byteLength} bytes, expected ${expected} for ${n} points.`);
  }
  let off = 16;
  // float32 view needs 4-byte alignment: 16 is aligned, labels follow the floats.
  const positions = new Float32Array(buffer, off, n * 3);
  off += n * 12;
  const labels = new Uint8Array(buffer, off, n);
  off += n;
  const rgb = hasRgb ? new Uint8Array(buffer, off, n * 3) : null;
  if (hasRgb) off += n * 3;
  const intensity = hasIntensity ? new Uint8Array(buffer, off, n) : null;
  return { n, positions, labels, rgb, intensity };
}

/**
 * Reorder points so each label is one contiguous run (counting sort, stable).
 * Lets the renderer draw one object per label and hide a class by toggling
 * visibility, with no per-point recolouring and no picking of hidden points.
 * Positions are shifted by `-centre` (float32-safe around the origin).
 */
export function groupByLabel(cloud, centre = [0, 0, 0]) {
  const { n, positions, labels, rgb } = cloud;
  const counts = new Uint32Array(256);
  for (let i = 0; i < n; i++) counts[labels[i]]++;
  const start = new Uint32Array(257);
  for (let k = 0; k < 256; k++) start[k + 1] = start[k] + counts[k];
  const cursor = start.slice(0, 256);
  const pos = new Float32Array(n * 3);
  const lab = new Uint8Array(n);
  const col = rgb ? new Uint8Array(n * 3) : null;
  const [cx, cy, cz] = centre;
  for (let i = 0; i < n; i++) {
    const l = labels[i];
    const j = cursor[l]++;
    pos[j * 3] = positions[i * 3] - cx;
    pos[j * 3 + 1] = positions[i * 3 + 1] - cy;
    pos[j * 3 + 2] = positions[i * 3 + 2] - cz;
    lab[j] = l;
    if (col) {
      col[j * 3] = rgb[i * 3];
      col[j * 3 + 1] = rgb[i * 3 + 1];
      col[j * 3 + 2] = rgb[i * 3 + 2];
    }
  }
  const runs = [];
  for (let k = 0; k < 256; k++) if (counts[k]) runs.push({ label: k, start: start[k], count: counts[k] });
  return { n, positions: pos, labels: lab, rgb: col, runs };
}

/** Robust [lo, hi] percentiles of one coordinate from an evenly strided sample. */
export function robustRange(positions, axis, lo = 0.01, hi = 0.99, maxSamples = 20000) {
  const n = positions.length / 3;
  if (!n) return [0, 0];
  const step = Math.max(1, Math.floor(n / maxSamples));
  const s = [];
  for (let i = 0; i < n; i += step) s.push(positions[i * 3 + axis]);
  s.sort((a, b) => a - b);
  const q = (p) => s[Math.min(s.length - 1, Math.max(0, Math.round(p * (s.length - 1))))];
  return [q(lo), q(hi)];
}

// ── colour ramps ─────────────────────────────────────────────────────────────

/** Viridis stops: perceptually uniform and colour-vision-deficiency safe. */
export const HEIGHT_STOPS = Object.freeze([
  [0, [68, 1, 84]], [0.25, [59, 82, 139]], [0.5, [33, 145, 140]], [0.75, [94, 201, 98]], [1, [253, 231, 37]],
]);

export function rampColor(t) {
  const x = Math.min(1, Math.max(0, isNum(t) ? t : 0));
  let k = 1;
  while (k < HEIGHT_STOPS.length - 1 && x > HEIGHT_STOPS[k][0]) k++;
  const [t0, c0] = HEIGHT_STOPS[k - 1];
  const [t1, c1] = HEIGHT_STOPS[k];
  const u = (x - t0) / (t1 - t0);
  return [0, 1, 2].map((c) => Math.round(c0[c] + (c1[c] - c0[c]) * u));
}

export function hexToRgb(hex) {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

/** Uint8 RGB per point from labels (class colours). */
export function classColors(labels) {
  const lut = new Uint8Array(256 * 3);
  for (let k = 0; k < 256; k++) {
    const [r, g, b] = hexToRgb((LABELS[k] || LABELS[0]).hex);
    lut[k * 3] = r; lut[k * 3 + 1] = g; lut[k * 3 + 2] = b;
  }
  const out = new Uint8Array(labels.length * 3);
  for (let i = 0; i < labels.length; i++) {
    const o = labels[i] * 3;
    out[i * 3] = lut[o]; out[i * 3 + 1] = lut[o + 1]; out[i * 3 + 2] = lut[o + 2];
  }
  return out;
}

/** Uint8 RGB per point from z (centred positions), mapped over [zLo, zHi]. */
export function heightColors(positions, zLo, zHi) {
  const n = positions.length / 3;
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) lut.set(rampColor(i / 255), i * 3);
  const span = zHi - zLo;
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const t = span > 1e-9 ? (positions[i * 3 + 2] - zLo) / span : 0.5;
    const k = Math.round(Math.min(1, Math.max(0, t)) * 255) * 3;
    out[i * 3] = lut[k]; out[i * 3 + 1] = lut[k + 1]; out[i * 3 + 2] = lut[k + 2];
  }
  return out;
}

// ── trench model from the analysis JSON ─────────────────────────────────────

/**
 * Normalise the analysis JSON into what the overlays and the section view
 * need. Returns null when there is no usable frame (e.g. a failed analysis).
 * All coordinates stay LOCAL; callers subtract their render centre.
 */
export function trenchModel(analysis) {
  if (!analysis || typeof analysis !== 'object') return null;
  const fr = analysis.frame || {};
  const origin = vec3(fr.origin_local) || vec3(fr.origin);
  const u = vec3(fr.u);
  const v = vec3(fr.v);
  if (!origin || !u || !v) return null;
  const g = analysis.geometry || {};
  const p = g.profile || {};
  const stations = (p.stations || []).map(num);
  const centerline = (g.centerline_local || g.centerline || []).map(vec3);
  // Stations are reported from the trench start; recover the shift between
  // the frame's along-axis coordinate and the reported station from the
  // centerline, so this works whatever the frame origin convention is.
  let s0 = 0;
  if (centerline.length && centerline[0] && isNum(stations[0])) s0 = stations[0] - dot(sub(centerline[0], origin), u);
  const series = (key) => stations.map((_, i) => num((p[key] || [])[i]));
  const outline = (g.outline_local || g.outline || []).map(vec3).filter(Boolean);

  const pipes = (analysis.utilities || []).map((ut, i) => {
    const ap = vec3(ut.axis_point_local) || vec3(ut.axis_point);
    const dir = vec3(ut.direction);
    const r = num(ut.radius);
    if (!ap || !dir || !(r > 0) || norm(dir) < 1e-9) return null;
    const d = dir.map((c) => c / norm(dir));
    const half = Math.max(num(ut.visible_length), 0) / 2;
    return {
      id: String(ut.id ?? `U${i + 1}`),
      color: PIPE_COLORS[i % PIPE_COLORS.length],
      axisPoint: ap,
      direction: d,
      radius: r,
      diameterMm: isNum(ut.diameter_mm) ? ut.diameter_mm : r * 2000,
      start: addScaled(ap, d, -half),
      end: addScaled(ap, d, half),
      length: 2 * half,
      station: num(ut.station),
      cover: num(ut.cover),
      crossingDeg: num(ut.crossing_angle_deg),
      confidence: num(ut.confidence),
      rmse: num(ut.rmse),
      inliers: num(ut.inliers),
      visibleLength: num(ut.visible_length),
    };
  }).filter(Boolean);

  // Utility parts: boxes with a vertical axis around sure utility points no pipe explains.
  const parts = (analysis.utility_parts || []).map((q, i) => {
    const center = vec3(q?.center_local) || vec3(q?.center);
    const dir = vec3(q?.direction);
    const size = vec3(q?.size);
    if (!center || !dir || !size || Math.hypot(dir[0], dir[1]) < 1e-9 || !size.every((x) => x > 0)) return null;
    const h = Math.hypot(dir[0], dir[1]);
    return {
      id: String(q.id ?? `P${i + 1}`),
      center,
      direction: [dir[0] / h, dir[1] / h, 0],
      size,
      cover: num(q.cover),
      station: num(q.station),
      points: num(q.points),
    };
  }).filter(Boolean);

  return {
    origin, u, v, w: [0, 0, 1], s0,
    length: num(g.length),
    stations,
    groundZ: series('ground_z'),
    floorZ: series('floor_z'),
    depth: series('depth'),
    widthTop: series('width_top'),
    widthBottom: series('width_bottom'),
    centerline,
    outline,
    widthTopMean: num(g.width_top),
    widthBottomMean: num(g.width_bottom),
    depthMean: num(g.depth_mean),
    pipes,
    parts,
  };
}

/**
 * The eight LOCAL corners of a utility part's box: the bottom four counter-clockwise
 * in plan from the back left one, then the top four (as UtilityPart.corners).
 */
export function partCorners(part) {
  const [ax, ay] = part.direction;
  const [hx, hy, hz] = part.size.map((x) => x / 2);
  const out = [];
  for (const z of [-1, 1]) {
    for (const [a, c] of [[-1, 1], [-1, -1], [1, -1], [1, 1]]) {
      out.push([
        part.center[0] + a * hx * ax - c * hy * ay,
        part.center[1] + a * hx * ay + c * hy * ax,
        part.center[2] + z * hz,
      ]);
    }
  }
  return out;
}

/** Station (m from trench start) and across-offset of a LOCAL point. */
export function toStationOffset(model, p) {
  const d = sub(p, model.origin);
  return { station: dot(d, model.u) + model.s0, offset: dot(d, model.v) };
}

/** LOCAL point at (station, offset) on the frame axis, z left to the caller. */
export function fromStationOffset(model, station, offset, z = 0) {
  const s = station - model.s0;
  return [
    model.origin[0] + model.u[0] * s + model.v[0] * offset,
    model.origin[1] + model.u[1] * s + model.v[1] * offset,
    z,
  ];
}

/**
 * Linear interpolation of a profile series at `station`, ignoring NaN
 * samples. Outside the sampled range the nearest valid value is returned.
 */
export function interpProfile(stations, values, station) {
  let lo = -1, hi = -1;
  for (let i = 0; i < stations.length; i++) {
    if (!isNum(values[i]) || !isNum(stations[i])) continue;
    if (stations[i] <= station) lo = i;
    if (stations[i] >= station) { hi = i; break; }
  }
  if (lo < 0 && hi < 0) return NaN;
  if (lo < 0) return values[hi];
  if (hi < 0 || hi === lo) return values[lo];
  const t = (station - stations[lo]) / (stations[hi] - stations[lo]);
  return values[lo] + (values[hi] - values[lo]) * t;
}

/** Everything the section view shows about the fitted trench at a station. */
export function profileAt(model, station) {
  const at = (series, fallback) => {
    const val = interpProfile(model.stations, series, station);
    return isNum(val) ? val : fallback;
  };
  const groundZ = at(model.groundZ, NaN);
  const floorZ = at(model.floorZ, NaN);
  return {
    station,
    groundZ,
    floorZ,
    depth: isNum(groundZ) && isNum(floorZ) ? groundZ - floorZ : at(model.depth, model.depthMean),
    widthTop: at(model.widthTop, model.widthTopMean),
    widthBottom: at(model.widthBottom, model.widthBottomMean),
  };
}

/** Station range covered by the profile, falling back to [0, length]. */
export function stationRange(model) {
  const valid = model.stations.filter(isNum);
  if (valid.length >= 2) return [Math.min(...valid), Math.max(...valid)];
  return [0, isNum(model.length) && model.length > 0 ? model.length : 1];
}

/**
 * Precompute (station, offset) per point once per cloud, so moving the
 * section slider is a single linear scan with no trigonometry.
 * `positions` are centred by `centre` (as produced by groupByLabel).
 */
export function stationOffsetArrays(model, positions, centre = [0, 0, 0]) {
  const n = positions.length / 3;
  const st = new Float32Array(n);
  const of = new Float32Array(n);
  const ox = model.origin[0] - centre[0], oy = model.origin[1] - centre[1];
  const [ux, uy] = model.u, [vx, vy] = model.v;
  for (let i = 0; i < n; i++) {
    const dx = positions[i * 3] - ox, dy = positions[i * 3 + 1] - oy;
    st[i] = dx * ux + dy * uy + model.s0;
    of[i] = dx * vx + dy * vy;
  }
  return { station: st, offset: of };
}

/**
 * Indices of the points within ±half of `station`. `visible(label)` filters
 * hidden classes. Returns a typed array (no per-point objects).
 */
export function sliceIndices(stationArr, station, half, labels = null, visible = null) {
  const out = new Uint32Array(stationArr.length);
  let k = 0;
  const lo = station - half, hi = station + half;
  for (let i = 0; i < stationArr.length; i++) {
    const s = stationArr[i];
    if (s < lo || s > hi) continue;
    if (visible && labels && !visible(labels[i])) continue;
    out[k++] = i;
  }
  return out.subarray(0, k);
}

/**
 * Smallest half-thickness from `steps` whose slice holds at least `minPoints`
 * (so sparse phone scans still show a readable profile), else the largest.
 */
export function adaptiveHalfThickness(stationArr, station, minPoints = 400, steps = [0.025, 0.05, 0.1, 0.2]) {
  const widest = steps[steps.length - 1];
  const counts = new Array(steps.length).fill(0);
  for (let i = 0; i < stationArr.length; i++) {
    const d = Math.abs(stationArr[i] - station);
    if (d > widest) continue;
    for (let k = 0; k < steps.length; k++) if (d <= steps[k]) counts[k]++;
  }
  for (let k = 0; k < steps.length; k++) if (counts[k] >= minPoints) return steps[k];
  return widest;
}

/**
 * Where a pipe cuts the section plane at `station`: an ellipse in
 * (offset, z) with semi-axes `ra` (along the in-plane axis direction) and
 * `rb` = radius. Null when the pipe runs (almost) along the plane, where the
 * cut is not a closed curve, or when the cut lies outside the visible pipe.
 */
export function pipeSectionEllipse(model, pipe, station) {
  const cosA = dot(pipe.direction, model.u);
  if (Math.abs(cosA) < 0.2) return null;
  const s = station - model.s0;
  const apRel = sub(pipe.axisPoint, model.origin);
  const t = (s - dot(apRel, model.u)) / cosA;
  if (Math.abs(t) > pipe.length / 2 + pipe.radius) return null;
  const c = addScaled(pipe.axisPoint, pipe.direction, t);
  const offset = dot(sub(c, model.origin), model.v);
  // In-plane direction of the axis projection, in (offset, z) coordinates.
  const pv = dot(pipe.direction, model.v), pw = pipe.direction[2];
  const rotation = Math.hypot(pv, pw) < 1e-9 ? 0 : Math.atan2(pw, pv);
  return { offset, z: c[2], ra: pipe.radius / Math.abs(cosA), rb: pipe.radius, rotation };
}

// ── measuring ────────────────────────────────────────────────────────────────

/** Distance and its horizontal/vertical components between two points. */
export function measureBetween(a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
  return { distance: Math.hypot(dx, dy, dz), horizontal: Math.hypot(dx, dy), vertical: Math.abs(dz), dz };
}

// ── axes / formatting ────────────────────────────────────────────────────────

/** 1, 2 or 5 × 10^k at or above `raw` (tick and grid spacing). */
export function niceStep(raw) {
  if (!(raw > 0) || !isFinite(raw)) return 1;
  const p = Math.pow(10, Math.floor(Math.log10(raw)));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p;
}

/** Thousands separated by a narrow no-break space (U+202F). */
export function fmtInt(n) {
  return isNum(n) ? Math.round(n).toLocaleString('en-US').replace(/,/g, ' ') : '—';
}

/** Metres with `d` decimals and a real minus sign; '—' for missing values. */
export function fmtM(v, d = 2, unit = 'm') {
  if (!isNum(v)) return '—';
  const s = Math.abs(v) < 0.5 * 10 ** -d ? (0).toFixed(d) : v.toFixed(d);
  // A no-break space before the unit, none before the degree sign.
  const sep = unit === '°' ? '' : '\u00A0';
  return s.replace('-', '\u2212') + (unit ? sep + unit : '');
}

/** Centimetres with at most one decimal ('2.5 cm', '5 cm'); '—' for missing values. */
export function fmtCm(m) {
  if (!isNum(m)) return '—';
  return `${String(Number((m * 100).toFixed(1)))}\u00A0cm`;
}

export function fmtBytes(b) {
  if (!isNum(b)) return '—';
  if (b < 1024) return `${b} B`;
  if (b < 1048576) return `${(b / 1024).toFixed(0)} KB`;
  if (b < 1073741824) return `${(b / 1048576).toFixed(1)} MB`;
  return `${(b / 1073741824).toFixed(2)} GB`;
}

/**
 * Move overlapping text tags apart. Each tag is a box centred on (x, y) with
 * size w × h (pixels). Tags are placed in the given order; one that overlaps
 * an already placed tag or one of the fixed `obstacles` (same box shape, e.g.
 * the pipe cuts in a section) moves up (never sideways, so it stays above what
 * it labels) until it fits. Returns new objects; inputs are not changed.
 */
export function layoutTags(tags, gap = 2, obstacles = []) {
  const placed = [];
  const hits = (p, t, y) => Math.abs(p.x - t.x) * 2 < p.w + t.w + 2 * gap && Math.abs(p.y - y) * 2 < p.h + t.h + 2 * gap;
  for (const t of tags) {
    let y = t.y;
    for (let guard = 0; guard < tags.length + obstacles.length + 1; guard++) {
      const hit = placed.find((p) => hits(p, t, y)) || obstacles.find((o) => hits(o, t, y));
      if (!hit) break;
      y = hit.y - (hit.h + t.h) / 2 - gap;
    }
    placed.push({ ...t, y });
  }
  return placed;
}

// ── QA ───────────────────────────────────────────────────────────────────────

const QA_RANK = { fail: 0, warn: 1, pass: 2 };

/** QA checks sorted worst first (stable), with counts per status. */
export function qaSummary(checks) {
  const list = (Array.isArray(checks) ? checks : [])
    .filter((c) => c && typeof c === 'object')
    .map((c, i) => ({
      id: String(c.id ?? `check-${i}`),
      title: String(c.title ?? c.id ?? 'Check'),
      status: c.status in QA_RANK ? c.status : 'warn',
      value: c.value === null ? null : num(c.value),
      unit: typeof c.unit === 'string' ? c.unit : '',
      limit: typeof c.limit === 'string' ? c.limit : '',
      message: typeof c.message === 'string' ? c.message : '',
      order: i,
    }));
  list.sort((a, b) => QA_RANK[a.status] - QA_RANK[b.status] || a.order - b.order);
  const counts = { pass: 0, warn: 0, fail: 0 };
  for (const c of list) counts[c.status]++;
  const overall = counts.fail ? 'fail' : counts.warn ? 'warn' : 'pass';
  return { list, counts, overall };
}

/** "1.39 m", "225 994 pts", "90.2 %": a QA value with its unit (units as in core QA). */
export function fmtQaValue(value, unit) {
  if (!isNum(value)) return '—';
  switch (unit) {
    case 'fraction': return fmtM(value * 100, 1, '%');
    case 'count': return fmtInt(value);
    case 'pts':
    case 'pts/m²': return `${fmtInt(value)} ${unit}`;
    case 'm': return fmtM(value, Math.abs(value) < 0.1 ? 3 : 2, 'm');
    case '%': return fmtM(value, 2, '%');
    case '°':
    case 'deg': return fmtM(value, 1, '°');
    default: return fmtM(value, 2, unit || '');
  }
}

// ── upload ───────────────────────────────────────────────────────────────────

export const DEFAULT_LIMITS = Object.freeze({
  formats: ['.xyz', '.txt', '.csv', '.pts', '.ply', '.las', '.laz', '.obj'],
  max_upload_mb: 2048,
});

/** Lower-case extension including the dot, '' when there is none. */
export function fileSuffix(name) {
  const base = String(name || '').split(/[\\/]/).pop();
  const i = base.lastIndexOf('.');
  return i > 0 ? base.slice(i).toLowerCase() : '';
}

/**
 * Check a file against the server's limits before uploading.
 * @returns {string|null} a user-facing error, or null when it can be sent.
 */
export function validateUpload(file, limits = DEFAULT_LIMITS) {
  if (!file) return 'No file selected.';
  const suffix = fileSuffix(file.name);
  const formats = limits.formats || DEFAULT_LIMITS.formats;
  if (!formats.includes(suffix)) {
    const what = suffix ? `“${suffix}” files` : 'Files without an extension';
    return `${what} can’t be analysed. Use ${formats.map((f) => f.slice(1).toUpperCase()).join(', ')}.`;
  }
  if (file.size === 0) return 'The file is empty.';
  const maxMb = limits.max_upload_mb ?? DEFAULT_LIMITS.max_upload_mb;
  if (file.size > maxMb * 1048576) return `The file is ${fmtBytes(file.size)}; the server accepts up to ${fmtBytes(maxMb * 1048576)}.`;
  return null;
}

/** Scan name from a file name: without directories and extension. */
export function scanNameFromFile(name) {
  const base = String(name || '').split(/[\\/]/).pop() || 'Scan';
  const i = base.lastIndexOf('.');
  return (i > 0 ? base.slice(0, i) : base).slice(0, 120) || 'Scan';
}

/**
 * A readable message for a failed API call: the server's own message when it
 * sent one ({"detail": {"error": {...}}}), otherwise one based on the status.
 */
export function apiErrorMessage(status, body) {
  let parsed = body;
  if (typeof body === 'string') {
    try { parsed = JSON.parse(body); } catch { parsed = null; }
  }
  const err = parsed && typeof parsed === 'object' ? (parsed.detail && parsed.detail.error) || parsed.error : null;
  if (err && typeof err.message === 'string' && err.message) return err.message;
  if (status === 0) return 'The server could not be reached. Check that TrenchTwin is running.';
  if (status === 413) return 'The file is larger than the server accepts.';
  if (status === 415) return 'This file type is not supported.';
  if (status === 422) return 'The file could not be read as a point cloud.';
  if (status >= 500) return `The server hit an error (HTTP ${status}). Try again; if it persists, check the server log.`;
  return `Request failed (HTTP ${status}).`;
}

/**
 * Whether the keyboard-measuring crosshair is shown: measure tool on, canvas focused and
 * the last input a key. After a mouse or touch pick it would sit on the new measurement.
 */
export function crosshairVisible({ tool, keyboard, focused, ready }) {
  return tool === 'measure' && keyboard && focused && ready;
}

// ── springs and gestures (pure maths; js/motion.js runs them) ───────────────

/**
 * SwiftUI-style spring from a perceptual duration and a bounce, mass 1:
 * k = (2π/d)², c = 4π(1 − bounce)/d, so the damping ratio is 1 − bounce
 * (bounce 0 is critically damped: no overshoot).
 */
export function springParams({ duration, bounce = 0 }) {
  const d = Math.max(duration, 1e-3);
  return { k: (2 * Math.PI / d) ** 2, c: (4 * Math.PI * (1 - bounce)) / d };
}

/**
 * Advance a spring state {x, v} toward `target` by dt seconds. Uses the
 * closed-form solution of the damped oscillator, so any frame length (a
 * dropped frame, a 120 Hz frame) gives the exact state, with no drift.
 */
export function springStep(s, target, p, dt) {
  const y0 = s.x - target, v0 = s.v;
  const w0 = Math.sqrt(p.k);
  const zeta = p.c / (2 * w0);
  let y, v;
  if (Math.abs(zeta - 1) < 1e-6) {
    const e = Math.exp(-w0 * dt), B = v0 + w0 * y0;
    y = e * (y0 + B * dt);
    v = e * (v0 - w0 * B * dt);
  } else if (zeta < 1) {
    const a = zeta * w0, wd = w0 * Math.sqrt(1 - zeta * zeta);
    const e = Math.exp(-a * dt), cos = Math.cos(wd * dt), sin = Math.sin(wd * dt);
    const B = (v0 + a * y0) / wd;
    y = e * (y0 * cos + B * sin);
    v = e * (v0 * cos - (a * B + y0 * wd) * sin);
  } else {
    const r = Math.sqrt(zeta * zeta - 1);
    const r1 = -w0 * (zeta - r), r2 = -w0 * (zeta + r);
    const C2 = (v0 - r1 * y0) / (r2 - r1), C1 = y0 - C2;
    const e1 = Math.exp(r1 * dt), e2 = Math.exp(r2 * dt);
    y = C1 * e1 + C2 * e2;
    v = r1 * C1 * e1 + r2 * C2 * e2;
  }
  return { x: target + y, v };
}

/**
 * Progress 0 → 1 of a spring sampled every 1/60 s until it rests within `eps`
 * (position and velocity in progress units), for CSS/WAAPI linear() easings.
 * `v0` is the initial velocity in progress units per second (a fling).
 * @returns {{points: number[], ms: number}}
 */
export function springCurve(token, v0 = 0, { eps = 0.001, maxMs = 1500 } = {}) {
  const p = springParams(token);
  const dt = 1 / 60;
  let s = { x: 0, v: v0 };
  const points = [0];
  let t = 0;
  while (t * 1000 < maxMs) {
    s = springStep(s, 1, p, dt);
    t += dt;
    points.push(s.x);
    if (Math.abs(1 - s.x) < eps && Math.abs(s.v) < eps * 20) break;
  }
  points[points.length - 1] = 1;
  return { points, ms: Math.round(t * 1000) };
}

/** CSS `linear()` easing from evenly spaced progress samples. */
export function cssLinear(points) {
  return `linear(${points.map((x) => String(Math.round(x * 10000) / 10000)).join(', ')})`;
}

/** Where a released drag would come to rest (iOS deceleration rate 0.998 per ms ⇒ pos + 0.499 · velocity). */
export function projectRelease(pos, vel, rate = 0.998) {
  return pos + ((vel / 1000) * rate) / (1 - rate);
}

/**
 * Detent a sheet settles on after a release: the one nearest to the projected
 * rest position (so a fling can skip a detent), clamped to the existing ones.
 * `visible` and `velocity` are in visible-height px (upward positive).
 */
export function chooseDetent(visible, velocity, detents) {
  const target = projectRelease(visible, velocity);
  let best = null;
  for (const [name, h] of Object.entries(detents)) {
    if (!isNum(h)) continue;
    if (best === null || Math.abs(h - target) < Math.abs(detents[best] - target)) best = name;
  }
  return best;
}

/** Rubber-band resistance past an edge (Apple's formula): ≈ c·x for small x, never reaching `dimension`. */
export function rubberband(overshoot, dimension, c = 0.55) {
  const x = Math.abs(overshoot);
  if (!(dimension > 0)) return 0;
  const r = (1 - 1 / ((x * c) / dimension + 1)) * dimension;
  return Math.sign(overshoot) * r;
}

/** Velocity (px/s) over the last `windowMs` of pointer samples [{t ms, y px}]; 0 with fewer than two. */
export function velocityFromSamples(samples, windowMs = 100) {
  if (!Array.isArray(samples) || samples.length < 2) return 0;
  const last = samples[samples.length - 1];
  let first = null;
  for (let i = samples.length - 2; i >= 0; i--) {
    if (last.t - samples[i].t > windowMs) break;
    first = samples[i];
  }
  if (!first || last.t - first.t < 1) return 0;
  return ((last.y - first.y) / (last.t - first.t)) * 1000;
}

export const easeOutCubic = (t) => 1 - (1 - Math.min(1, Math.max(0, t))) ** 3;

// ── figures with ± ───────────────────────────────────────────────────────────

const NB = ' ';
const UNIT_TEXT = { m: 'm', m3: 'm³', deg: '°', '%': '%' };
const UNIT_WORDS = { m: 'metres', m3: 'cubic metres', deg: 'degrees', '%': 'per cent' };
const ceilTo = (x, step) => Math.ceil(x / step - 1e-9) * step;

/**
 * "± 42 mm", "± 12 cm", "± 1.2 m³", "± 2°", "± 0.4 %": an uncertainty
 * rounded UP (never claims more precision than it has); '' when unknown.
 */
export function fmtPm(m, unit = 'm') {
  if (!isNum(m) || m <= 0) return '';
  if (unit === 'm') {
    if (m < 0.1) return `±${NB}${Math.max(1, Math.round(ceilTo(m * 1000, 1)))}${NB}mm`;
    return `±${NB}${Math.round(ceilTo(m * 100, 1))}${NB}cm`;
  }
  if (unit === 'deg') return `±${NB}${Math.max(1, Math.round(ceilTo(m, 1)))}°`;
  const v = ceilTo(m, 0.1);
  return `±${NB}${v.toFixed(1)}${NB}${UNIT_TEXT[unit] || unit}`;
}

/** Decimals of a figure so its last digit is not finer than its ± (metres; 2 when unknown). */
export function figureDecimals(pm) {
  if (!isNum(pm) || pm <= 0) return 2;
  if (pm < 0.01) return 3;
  if (pm < 0.1) return 2;
  return 1;
}

function decimalsFor(pm, unit) {
  if (unit === 'm') return figureDecimals(pm);
  if (!isNum(pm) || pm <= 0) return 1;
  if (unit === 'deg') return pm < 1 ? 1 : 0;
  return pm < 0.1 ? 2 : pm < 1 ? 1 : 0;
}

/**
 * A measured figure and its uncertainty: {value: '1.64 m', pm: '± 42 mm',
 * text: '1.64 m ± 42 mm', aria: '1.64 metres, plus or minus 42 millimetres'}.
 */
export function fmtFigure(value, pm, unit = 'm') {
  if (!isNum(value)) return { value: '—', pm: '', text: '—', aria: 'not available' };
  const d = decimalsFor(pm, unit);
  const v = fmtM(value, d, UNIT_TEXT[unit] ?? unit);
  const p = fmtPm(pm, unit);
  const num1 = fmtM(value, d, '').trim().replace('−', 'minus ');
  let aria = `${num1} ${UNIT_WORDS[unit] || unit}`;
  if (p) {
    const m = p.replace(/^±\s*/, '').replace(/ /g, ' ');
    const spoken = m.replace(/ mm$/, ' millimetres').replace(/ cm$/, ' centimetres').replace(/ m³$/, ' cubic metres')
      .replace(/°$/, ' degrees').replace(/ %$/, ' per cent');
    aria += `, plus or minus ${spoken}`;
  }
  return { value: v, pm: p, text: p ? `${v} ${p}` : v, aria };
}

/** Card chip: one decimal coarser than the figure would show ("10.0 m long"). */
export function fmtChip(value, pm, suffix) {
  if (!isNum(value)) return '';
  const d = Math.max(0, figureDecimals(isNum(pm) && pm > 0 ? pm : 0.05) - 1);
  return `${fmtM(value, d, 'm')} ${suffix}`;
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** '6 Nov 2026' in local time; '' for an unreadable date. */
export function fmtDate(iso) {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return `${d.getDate()} ${MONTHS[d.getMonth()]} ${d.getFullYear()}`;
}

/** 'DN 110'; 'DN 110 at 3.2 m' when another pipe rounds to the same DN. No internal ids. */
export function pipeName(pipe, pipes = []) {
  if (!pipe) return '';
  const dn = Math.round(isNum(pipe.diameterMm) ? pipe.diameterMm : pipe.radius * 2000);
  const same = pipes.filter((p) => p && p !== pipe && Math.round(isNum(p.diameterMm) ? p.diameterMm : p.radius * 2000) === dn);
  if (!same.length || !isNum(pipe.station)) return `DN ${dn}`;
  return `DN ${dn} at ${fmtM(pipe.station, 1)}`;
}

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

/** QA counts {pass, warn, fail} from the summary (new servers) or the analysis; null when neither has them. */
function qaCounts(summary, analysis) {
  const c = summary?.metrics?.qa_counts;
  if (c && typeof c === 'object' && [c.pass, c.warn, c.fail].every((x) => Number.isInteger(x))) return c;
  if (analysis && Array.isArray(analysis.qa)) return qaSummary(analysis.qa).counts;
  return null;
}

/** QA badge for a scan: a status for the colour and always a word. */
export function qaBadge(summary, analysis = null) {
  const status = summary?.status;
  if (status === 'queued') return { status: 'busy', text: 'Queued' };
  if (status === 'processing') return { status: 'busy', text: 'Analysing' };
  if (status === 'failed') return { status: 'failed', text: 'Analysis failed' };
  const c = qaCounts(summary, analysis);
  if (c) {
    if (c.fail) return { status: 'fail', text: `${c.fail} failed` };
    if (c.warn) return { status: 'warn', text: plural(c.warn, 'warning', 'warnings') };
    return { status: 'pass', text: 'Pass' };
  }
  const q = summary?.qa_status;
  if (q === 'fail') return { status: 'fail', text: 'Failed' };
  if (q === 'warn') return { status: 'warn', text: 'Warning' };
  if (q === 'pass') return { status: 'pass', text: 'Pass' };
  return { status: 'busy', text: 'Queued' };
}

export function pipeFittingSkipped(analysis) {
  return Array.isArray(analysis?.qa) && analysis.qa.some((c) => c?.id === 'utilities.detected' && c.value === null);
}

/** What a scan card shows: name, "6 Nov 2026 · 2 pipes", up to three chips, the QA badge. */
export function cardFacts(summary, analysis = null) {
  const m = summary?.metrics || {};
  const g = analysis?.geometry || {};
  const done = summary?.status === 'done';
  const nPipes = Number.isInteger(m.utilities) ? m.utilities : Array.isArray(analysis?.utilities) ? analysis.utilities.length : null;
  const parts = [fmtDate(summary?.created_at)];
  if (done && (m.pipe_fitting_skipped || pipeFittingSkipped(analysis))) parts.push('Pipe fitting skipped');
  else if (done && nPipes !== null) parts.push(nPipes === 0 ? 'No pipes' : plural(nPipes, 'pipe', 'pipes'));
  const pm = (key) => uncertaintyOf(analysis, key)?.m ?? null;
  const chips = done ? [
    fmtChip(num(m.length_m ?? g.length), pm('length'), 'long'),
    fmtChip(num(m.depth_max_m ?? g.depth_max), pm('depthMax'), 'deep'),
    fmtChip(num(m.width_bottom_m ?? g.width_bottom), pm('widthBottom'), 'wide'),
  ].filter(Boolean) : [];
  return {
    name: String(summary?.name || 'Scan'),
    footnote: parts.filter(Boolean).join(' · '),
    chips: chips.slice(0, 3),
    badge: qaBadge(summary, analysis),
  };
}

// ── uncertainty (±) ──────────────────────────────────────────────────────────

const UNC_KEYS = {
  length: 'length_m', depthMax: 'depth_max_m', depthMean: 'depth_mean_m', depthMin: 'depth_min_m', depth: 'depth_m',
  widthTop: 'width_top_m', widthBottom: 'width_bottom_m', volume: 'volume_m3', slope: 'slope_pct',
  wallAngle: 'wall_angle_deg', distance: 'distance_m',
  'pipe.diameter': 'diameter_m', 'pipe.cover': 'cover_m', 'pipe.invert': 'invert_m', 'pipe.offset': 'offset_m',
};

/**
 * Uncertainty (k = 2, ≈ 95 %) of a figure, in its own unit (m, m³, %, °).
 * 1. An explicit value in the analysis wins: `analysis.uncertainty[key]` or
 *    `utility.uncertainty[key]` (snake_case keys, see UNC_KEYS) → provisional: false.
 * 2. Otherwise a conservative placeholder from point spacing, floor roughness
 *    and pipe fit residuals → provisional: true.
 *    PROVISIONAL until the precision track lands (docs/viewer.md, "Uncertainty").
 * @returns {{m: number, provisional: boolean} | null}
 */
export function uncertaintyOf(analysis, key, pipeId = null) {
  if (!analysis || typeof analysis !== 'object' || !(key in UNC_KEYS)) return null;
  const snake = UNC_KEYS[key];
  const isPipe = key.startsWith('pipe.');
  const ut = isPipe ? (analysis.utilities || []).find((u) => u && String(u.id) === String(pipeId)) : null;
  if (isPipe && !ut) return null;
  const explicit = (isPipe ? ut : analysis).uncertainty;
  if (explicit && isNum(explicit[snake]) && explicit[snake] >= 0) return { m: explicit[snake], provisional: false };

  // PROVISIONAL until the precision track lands: placeholder model, docs/viewer.md "Uncertainty".
  const cl = analysis.cloud || {};
  const g = analysis.geometry || {};
  let s = isNum(cl.density_pts_m2) && cl.density_pts_m2 > 0 ? 1 / Math.sqrt(cl.density_pts_m2) : num(cl.spacing_m);
  if (!isNum(s) || s <= 0) return null;
  s = Math.min(0.25, Math.max(0.003, s));
  const rough = isNum(g.floor_roughness) && g.floor_roughness > 0 ? g.floor_roughness : 0;
  const sigma = Math.max(Math.hypot(s / 2, rough), 0.005);
  const surf = 2 * Math.SQRT2 * sigma; // two independent surface locations
  const ends = Math.SQRT2 * s; // two end points located to half a spacing each
  const out = (m) => (isNum(m) && m >= 0 ? { m, provisional: true } : null);
  if (isPipe) {
    const rmse = Math.max(isNum(ut.rmse) ? ut.rmse : 0, 0.002);
    const dDiam = 4 * rmse;
    const dCover = Math.hypot(2 * sigma, 2 * rmse);
    if (key === 'pipe.diameter') return out(dDiam);
    if (key === 'pipe.cover') return out(dCover);
    if (key === 'pipe.invert') return out(Math.hypot(dCover, dDiam));
    return out(2 * Math.max(rmse, s / 2));
  }
  switch (key) {
    case 'length':
    case 'distance': return out(ends);
    case 'volume': {
      const L = num(g.length), V = num(g.volume), D = num(g.depth_mean);
      const W = (num(g.width_top) + num(g.width_bottom)) / 2;
      if (![L, V, D, W].every((x) => isNum(x) && x > 0)) return null;
      return out(V * Math.hypot(ends / L, surf / W, surf / D));
    }
    case 'slope': {
      const L = num(g.length);
      return isNum(L) && L > 0 ? out((100 * surf) / L) : null;
    }
    case 'wallAngle': {
      const D = num(g.depth_mean);
      return isNum(D) && D > 0 ? out((Math.atan(surf / D) * 180) / Math.PI) : null;
    }
    default: return out(surf);
  }
}

// ── cloud preparation (the `Prepared` contract used by scene, section and plan) ─

/** Squared distance from p to segment ab (arrays of 3). */
function segDist2(px, py, pz, a, b) {
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  const apx = px - a[0], apy = py - a[1], apz = pz - a[2];
  const len2 = abx * abx + aby * aby + abz * abz;
  const t = len2 > 0 ? Math.min(1, Math.max(0, (apx * abx + apy * aby + apz * abz) / len2)) : 0;
  const dx = apx - abx * t, dy = apy - aby * t, dz = apz - abz * t;
  return dx * dx + dy * dy + dz * dz;
}

/**
 * Pipe index per point: label-4 points within radius + 0.05 m of a fitted
 * pipe's axis segment get the nearest such pipe (by distance to its surface),
 * everything else −1. `positions` are centred by `centre`.
 */
export function assignPipes(positions, labels, model, centre = [0, 0, 0]) {
  const n = labels.length;
  const out = new Int8Array(n).fill(-1);
  const pipes = (model?.pipes || []).slice(0, 127).map((p) => ({
    a: sub(p.start, centre), b: sub(p.end, centre), r: p.radius, reach2: (p.radius + 0.05) ** 2,
  }));
  if (!pipes.length) return out;
  for (let i = 0; i < n; i++) {
    if (labels[i] !== 4) continue;
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    let best = -1, bestGap = Infinity;
    for (let k = 0; k < pipes.length; k++) {
      const d2 = segDist2(x, y, z, pipes[k].a, pipes[k].b);
      if (d2 > pipes[k].reach2) continue;
      const gap = Math.abs(Math.sqrt(d2) - pipes[k].r);
      if (gap < bestGap) { bestGap = gap; best = k; }
    }
    out[i] = best;
  }
  return out;
}

/**
 * Turn a parsed point buffer into what every view draws from: positions
 * centred on the trench frame origin (float32-safe), points reordered into
 * contiguous runs by label then pipe, colour ranges, per-point station/offset
 * and a robust sample for camera framing.
 * @param {{n, positions, labels, rgb}} cloud  parsePointBuffer output (LOCAL metres)
 * @param {object|null} model  trenchModel(analysis)
 */
export function prepareCloud(cloud, model) {
  const { n, positions, labels, rgb } = cloud;
  const centre = model
    ? model.origin.slice()
    : [0, 1, 2].map((a) => { const [lo, hi] = robustRange(positions, a, 0.01, 0.99); return (lo + hi) / 2; });
  const centred = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    centred[i * 3] = positions[i * 3] - centre[0];
    centred[i * 3 + 1] = positions[i * 3 + 1] - centre[1];
    centred[i * 3 + 2] = positions[i * 3 + 2] - centre[2];
  }
  const pipeOf = assignPipes(centred, labels, model, centre);
  // Counting sort on (label, pipe): pipe −1 first within a label.
  const P = (model?.pipes?.length || 0) + 1;
  const keyOf = (i) => labels[i] * P + (pipeOf[i] + 1);
  const counts = new Uint32Array(256 * P);
  for (let i = 0; i < n; i++) counts[keyOf(i)]++;
  const start = new Uint32Array(256 * P + 1);
  for (let k = 0; k < 256 * P; k++) start[k + 1] = start[k] + counts[k];
  const cursor = start.slice(0, 256 * P);
  const pos = new Float32Array(n * 3);
  const lab = new Uint8Array(n);
  const pipe = new Int8Array(n);
  const col = rgb ? new Uint8Array(n * 3) : null;
  for (let i = 0; i < n; i++) {
    const j = cursor[keyOf(i)]++;
    pos[j * 3] = centred[i * 3]; pos[j * 3 + 1] = centred[i * 3 + 1]; pos[j * 3 + 2] = centred[i * 3 + 2];
    lab[j] = labels[i];
    pipe[j] = pipeOf[i];
    if (col) { col[j * 3] = rgb[i * 3]; col[j * 3 + 1] = rgb[i * 3 + 1]; col[j * 3 + 2] = rgb[i * 3 + 2]; }
  }
  const runs = [];
  const labelCounts = {};
  for (let k = 0; k < 256 * P; k++) {
    if (!counts[k]) continue;
    const label = Math.floor(k / P), p = (k % P) - 1;
    runs.push({ key: p < 0 ? `${label}` : `${label}:${p}`, label, pipe: p, start: start[k], count: counts[k] });
    labelCounts[label] = (labelCounts[label] || 0) + counts[k];
  }
  const zRange = robustRange(pos, 2, 0.01, 0.99);
  const ranges = [0, 1, 2].map((a) => robustRange(pos, a, 0.005, 0.995));
  const fitPts = [];
  const step = Math.max(1, Math.floor(n / 3000));
  for (let i = 0; i < n && fitPts.length < 9000; i += step) {
    const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
    if (x < ranges[0][0] || x > ranges[0][1] || y < ranges[1][0] || y > ranges[1][1] || z < ranges[2][0] || z > ranges[2][1]) continue;
    fitPts.push(x, y, z);
  }
  return {
    n, positions: pos, labels: lab, rgb: col, pipe, runs, centre,
    zRange, heightRange: [zRange[0] + centre[2], zRange[1] + centre[2]],
    so: model ? stationOffsetArrays(model, pos, centre) : null,
    fit: {
      points: new Float32Array(fitPts),
      radius: 0.5 * Math.hypot(ranges[0][1] - ranges[0][0], ranges[1][1] - ranges[1][0], ranges[2][1] - ranges[2][0]),
    },
    counts: labelCounts,
  };
}

/** Position and velocity (progress units per second) of a springCurve at `t` ms. */
export function sampleCurve(points, ms, t) {
  const n = Array.isArray(points) ? points.length : 0;
  if (n < 2 || !(ms > 0) || t >= ms) return { x: 1, v: 0 };
  const rate = (n - 1) / (ms / 1000); // samples per second
  const f = Math.max(0, t / ms) * (n - 1);
  const i = Math.min(n - 2, Math.floor(f));
  const k = f - i;
  return { x: points[i] + (points[i + 1] - points[i]) * k, v: (points[i + 1] - points[i]) * rate };
}

// ── shell: routes, sheet detents, card ↔ full-screen geometry, copy ─────────

export const SCAN_ID_RE = /^[0-9a-f]{10}$/;

/** '#<scan>' opens a scan, '#<scan>/pipe/<pipe>' its pipe detail; anything else is the Scans list. */
export function parseRoute(hash) {
  const s = String(hash || '').replace(/^#/, '');
  const m = /^([0-9a-f]{10})(?:\/pipe\/([A-Za-z0-9_.~%-]{1,96}))?$/.exec(s);
  if (!m) return { scanId: null, pipeId: null };
  let pipeId = null;
  if (m[2]) {
    try { pipeId = decodeURIComponent(m[2]); } catch { pipeId = null; }
  }
  return { scanId: m[1], pipeId };
}

/** Inverse of parseRoute ('' for the Scans list). */
export function routeHash({ scanId = null, pipeId = null } = {}) {
  if (!scanId || !SCAN_ID_RE.test(scanId)) return '';
  return pipeId ? `#${scanId}/pipe/${encodeURIComponent(pipeId)}` : `#${scanId}`;
}

/**
 * Visible heights (px) of the bottom sheet's detents, as in Apple Maps:
 * collapsed shows the page header, medium a little over half the screen,
 * large leaves the floating top controls visible. Always collapsed ≤ medium ≤ large.
 */
export function sheetDetents({ viewportH, safeTop = 0, safeBottom = 0, head = 180 }) {
  const large = Math.max(120, Math.round(viewportH - safeTop - 60));
  const collapsed = Math.min(Math.round(head + safeBottom), large);
  const medium = Math.min(large, Math.max(collapsed, Math.round(0.56 * viewportH)));
  return { collapsed, medium, large };
}

/** Scale that makes a w × h box cover a W × H box (object-fit: cover). */
export function coverScale(w, h, W, H) {
  return Math.max(W / Math.max(w, 1e-6), H / Math.max(h, 1e-6));
}

/**
 * Transform (origin 0 0) for an element laid out at rect R so that its area A
 * appears scaled by `s` and centred on rect K: translate(x, y) scale(s).
 * Rects are {x, y, w, h} in viewport px.
 */
export function coverTransform(R, A, K, s) {
  const ax = A.x + A.w / 2 - R.x, ay = A.y + A.h / 2 - R.y;
  return { x: K.x + K.w / 2 - R.x - s * ax, y: K.y + K.h / 2 - R.y - s * ay, s };
}

/** clip-path that shows only rect K of a vw × vh layer, with corner radius r. */
export function insetClip(K, vw, vh, r = 0) {
  const px = (v) => `${Math.round(v * 100) / 100}px`;
  return `inset(${px(K.y)} ${px(vw - K.x - K.w)} ${px(vh - K.y - K.h)} ${px(K.x)} round ${px(r)})`;
}

const FORMAT_ORDER = ['.ply', '.las', '.laz', '.obj', '.e57', '.xyz', '.txt', '.csv', '.pts'];

/** "PLY, LAS, LAZ, OBJ, XYZ, TXT, CSV or PTS, up to 2 GB." from GET /api/limits. */
export function importSentence(limits = DEFAULT_LIMITS) {
  const formats = [...new Set((limits?.formats?.length ? limits.formats : DEFAULT_LIMITS.formats).map((f) => String(f).toLowerCase()))];
  const rank = (f) => { const i = FORMAT_ORDER.indexOf(f); return i < 0 ? FORMAT_ORDER.length : i; };
  formats.sort((a, b) => rank(a) - rank(b));
  const names = formats.map((f) => f.replace(/^\./, '').toUpperCase());
  const list = names.length > 1 ? `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]}` : names[0] || '';
  const mb = isNum(limits?.max_upload_mb) && limits.max_upload_mb > 0 ? limits.max_upload_mb : DEFAULT_LIMITS.max_upload_mb;
  const size = mb >= 1024 ? `${Number((mb / 1024).toFixed(1))}\u00a0GB` : `${Math.round(mb)}\u00a0MB`;
  return `${list}, up to ${size}.`;
}

/** IndexedDB key of a scan thumbnail (re-rendered when the scan or the theme changes). */
export function thumbKey(summary, theme) {
  return `${summary?.id}|${summary?.created_at || ''}|${theme === 'dark' ? 'dark' : 'light'}|t5`;
}

/**
 * The three figures of the collapsed sheet: Length, Max depth and Width (at
 * the floor), each with its ± from uncertaintyOf. Falls back to the summary's
 * metrics before the analysis is in. `format(v)` formats an intermediate value
 * (count-up) with the final decimals.
 */
export function headerFigures(analysis, summary = null) {
  const g = analysis?.geometry || {};
  const m = summary?.metrics || {};
  const spec = [
    ['Length', 'length', g.length, m.length_m],
    ['Max depth', 'depthMax', g.depth_max, m.depth_max_m],
    ['Width', 'widthBottom', g.width_bottom, m.width_bottom_m],
  ];
  return spec.map(([label, key, a, b]) => {
    const value = isNum(a) ? a : num(b);
    const pm = uncertaintyOf(analysis, key)?.m ?? NaN;
    const f = fmtFigure(value, pm);
    const d = figureDecimals(pm);
    return {
      label, key, value, pmM: pm, text: f.value, pm: f.pm, aria: `${label}: ${f.aria}`,
      format: (v) => fmtM(v, d, 'm'),
    };
  });
}

const LEGEND_CLASSES = [3, 2, 1]; // Floor, Walls, Ground (quiet classes and pipe points stay out)

/**
 * The one-line legend under the figures: classes present then pipes by station
 * ('class'), the height ramp ends ('height'), or a plain note ('rgb').
 * `heightRange` is LOCAL z; `offsetZ` turns it into the scan's own heights.
 */
export function legendItems({ mode = 'class', counts = null, pipes = [], heightRange = null, offsetZ = 0 } = {}) {
  if (mode === 'height' && Array.isArray(heightRange) && heightRange.every(isNum)) {
    return { kind: 'ramp', lo: fmtM(heightRange[0] + (isNum(offsetZ) ? offsetZ : 0), 2), hi: fmtM(heightRange[1] + (isNum(offsetZ) ? offsetZ : 0), 2) };
  }
  if (mode === 'rgb') return { kind: 'text', text: 'Scan colours' };
  const items = LEGEND_CLASSES
    .filter((id) => !counts || (counts[id] || 0) > 0)
    .map((id) => ({ label: LABELS[id].name, color: LABELS[id].hex }));
  const sorted = (pipes || []).filter(Boolean).slice().sort((a, b) => (isNum(a.station) ? a.station : 0) - (isNum(b.station) ? b.station : 0));
  for (const p of sorted) items.push({ label: pipeName(p, pipes), color: p.color });
  return { kind: 'items', items };
}
