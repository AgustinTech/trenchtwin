// Pure viewer logic: no DOM, no three.js. Everything here is unit tested under
// Node (tests/viewer/*.test.mjs), so keep it free of browser globals.
//
// Coordinates: the point buffer and every "*_local" field of the analysis are
// LOCAL metres (world minus cloud offset), z up. The trench frame has u along
// the axis, v across it (left of u is +v) and w up; see trenchtwin/model.py.

/** Label ids, names and display colours (must match trenchtwin.model). */
export const LABELS = Object.freeze([
  { id: 0, name: 'Unclassified', hex: '#8E8E93' },
  { id: 1, name: 'Ground', hex: '#A2845E' },
  { id: 2, name: 'Wall', hex: '#C7A27C' },
  { id: 3, name: 'Floor', hex: '#5E5CE6' },
  { id: 4, name: 'Utility', hex: '#FF9F0A' },
  { id: 5, name: 'Noise', hex: '#FF453A' },
]);

/** Measuring tool colour (dark theme; scene.js and the CSS use the same value). */
export const MEASURE_HEX = '#FFD60A';

/**
 * Pipe overlay colours: each differs from every point class colour and from
 * the measuring colour by ΔE76 ≥ 35 (and from each other by ≥ 30), so a pipe
 * never reads as Noise/Utility points or as a measurement (tests check it).
 */
export const PIPE_COLORS = Object.freeze(['#40C8E0', '#FF2D92', '#30D158', '#E879F9', '#B4F000', '#7CFFCB']);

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
  };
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
      value: num(c.value),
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
