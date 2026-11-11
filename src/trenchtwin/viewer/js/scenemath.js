// Pure 3D-scene maths: picking, camera framing and springs, the reveal timeline.
// No DOM and no three.js, so everything here runs under Node
// (tests/viewer/scenemath.test.mjs). Vectors are plain [x, y, z] arrays,
// z up, in the scene's centred coordinates.

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const addScaled = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a) => Math.hypot(a[0], a[1], a[2]);
const normalize = (a) => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const DEG = Math.PI / 180;

// ── picking ──────────────────────────────────────────────────────────────────

/**
 * Closest approach between a ray (origin `ro`, unit direction `rd`, t ≥ 0)
 * and the segment a–b. Returns the distance, the ray parameter `t` of the
 * closest point and the segment parameter `s` in [0, 1]. Parallel rays and
 * zero-length segments are handled by also testing the end candidates.
 */
export function raySegmentDistance(ro, rd, a, b) {
  const d2 = sub(b, a);
  const r = sub(ro, a);
  const a11 = dot(rd, rd) || 1;
  const a22 = dot(d2, d2);
  const a12 = dot(rd, d2);
  const b1 = dot(rd, r);
  const b2 = dot(d2, r);
  const at = (t, s) => {
    const p = addScaled(ro, rd, t);
    const q = addScaled(a, d2, s);
    return { distance: len(sub(p, q)), t, s };
  };
  const tFor = (s) => Math.max(0, (s * a12 - b1) / a11);
  const sFor = (t) => (a22 > 1e-18 ? clamp((t * a12 + b2) / a22, 0, 1) : 0);
  const candidates = [at(tFor(0), 0), at(tFor(1), 1), at(0, sFor(0))];
  const denom = a11 * a22 - a12 * a12;
  if (denom > 1e-12 * a11 * Math.max(a22, 1e-18)) {
    const s = clamp((a11 * b2 - a12 * b1) / denom, 0, 1);
    const t = tFor(s);
    candidates.push(at(t, sFor(t)));
  }
  return candidates.reduce((best, c) => (c.distance < best.distance - 1e-12 ? c : best));
}

/**
 * Which fitted pipe a ray hits. `pipes` = [{id, start, end, radius}] (centred
 * scene coordinates); `tol` is the extra reach in world units, a number or a
 * function of the ray distance t (a fixed number of screen pixels converted
 * at that depth). A ray that passes through a cylinder is a direct hit and
 * the nearest one along the ray wins; otherwise the pipe the ray passes
 * closest to (relative to its tolerance) wins. Null when nothing is in reach.
 */
export function pickPipeAlongRay(ro, rd, pipes, tol) {
  const tolAt = typeof tol === 'function' ? tol : () => tol;
  let direct = null;
  let near = null;
  for (const p of pipes || []) {
    if (!p || !(p.radius > 0)) continue;
    const hit = raySegmentDistance(ro, rd, p.start, p.end);
    const reach = Math.max(0, tolAt(hit.t));
    if (hit.distance <= p.radius) {
      if (!direct || hit.t < direct.t) direct = { id: p.id, t: hit.t, distance: hit.distance };
    } else if (hit.distance <= p.radius + reach) {
      const score = (hit.distance - p.radius) / Math.max(reach, 1e-9);
      if (!near || score < near.score) near = { id: p.id, t: hit.t, distance: hit.distance, score };
    }
  }
  if (direct) return direct;
  if (near) return { id: near.id, t: near.t, distance: near.distance };
  return null;
}

// ── reveal ───────────────────────────────────────────────────────────────────

const REVEAL_BASE = { sweep: [0, 700], floor: [450, 800], walls: [600, 950], pipes: [750, 1100] };

/**
 * When each part of the processing reveal runs, in ms from its start.
 * Floor, walls and pipes take their colours in that order behind the sweep;
 * the whole reveal never exceeds 1.2 s and compresses to fit `budgetMs`.
 * Reduced motion: everything is one 150 ms fade.
 */
export function revealTimeline(reduced = false, budgetMs = 1200) {
  if (reduced) return { sweep: [0, 150], floor: [0, 150], walls: [0, 150], pipes: [0, 150], total: 150 };
  const base = REVEAL_BASE.pipes[1];
  const budget = clamp(Number.isFinite(budgetMs) ? budgetMs : 1200, 150, 1200);
  const k = Math.min(1, budget / base);
  const scale = ([a, b]) => [Math.round(a * k), Math.round(b * k)];
  const out = {};
  for (const [key, span] of Object.entries(REVEAL_BASE)) out[key] = scale(span);
  out.total = out.pipes[1];
  return out;
}

/** 0..1 progress of `span` at time `t` (ms). */
export function spanProgress(span, t) {
  const [a, b] = span;
  if (b <= a) return t >= b ? 1 : 0;
  return clamp((t - a) / (b - a), 0, 1);
}

export function easeInOutCubic(t) {
  const x = clamp(t, 0, 1);
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

/**
 * Position of the reveal sweep front over time: close to constant speed (a
 * scanner), with soft ends so it neither jumps in nor stops dead.
 */
export function sweepEase(t) {
  const x = clamp(t, 0, 1);
  return 0.6 * x + 0.4 * easeInOutCubic(x);
}

export const SURFACE_SWEEP_MS = 1760;

/** A scan front with soft acceleration, constant travel, and a short exit. */
export function surfaceSweep(t) {
  const time = spanProgress([95, 1480], t);
  const ramp = 0.22;
  const edge = Math.min(time, 1 - time);
  const x = edge / ramp;
  // Integral of smoothstep velocity for the acceleration and braking ramps.
  const distance = edge < ramp ? ramp * x ** 3 * (1 - 0.5 * x) : edge - ramp / 2;
  const halfTravel = distance / (1 - ramp);
  const front = -0.08 + 1.16 * (time <= 0.5 ? halfTravel : 1 - halfTravel);
  const strength = easeInOutCubic(spanProgress([0, 210], t))
    * (1 - easeInOutCubic(spanProgress([1430, SURFACE_SWEEP_MS], t)));
  return [front, strength];
}

// ── projection ───────────────────────────────────────────────────────────────

/**
 * Vertical FOV (degrees) for a projection frame extended by `bottom` px below
 * a canvas `h` px tall, such that world units per pixel stay what `fovDeg`
 * gives on the canvas alone. The sheet can move without the scene zooming.
 */
export function occlusionFov(fovDeg, h, bottom) {
  const hh = Math.max(1, h);
  const t = Math.tan((fovDeg * DEG) / 2) * (hh + Math.max(0, bottom)) / hh;
  return (2 * Math.atan(t)) / DEG;
}

/** World units per CSS pixel at distance `dist` for a vertical FOV over `h` px. */
export function worldPerPixel(fovDeg, h, dist) {
  return (2 * Math.tan((fovDeg * DEG) / 2) * dist) / Math.max(1, h);
}

/**
 * Point size in pixels for a world size `size` at view depth `depth`, as the
 * point shader computes it (`scale` = pixels per world unit at depth 1).
 */
export function pointSizePx(size, scale, depth, minPx, maxPx) {
  return clamp((size * scale) / Math.max(depth, 1e-6), minPx, maxPx);
}

/** Per-frame damping factor that keeps OrbitControls' inertia the same at any frame rate. */
export function dampingForDt(base60, dtSeconds) {
  const dt = clamp(Number.isFinite(dtSeconds) ? dtSeconds : 1 / 60, 1 / 240, 0.1);
  return 1 - Math.pow(1 - base60, dt * 60);
}

// ── framing ──────────────────────────────────────────────────────────────────

/**
 * Unit vector from the orbit target toward the camera for the home view:
 * 3/4 aerial (elevation ≈ 35°), looking across into the trench from its −v
 * side and a little along −u. Narrow (portrait) frames look more along the
 * trench so it runs into the depth of the picture instead of shrinking to a
 * thin horizontal strip.
 */
export function homeDirection(axis, aspect = 1.6, { elevationDeg = 35 } = {}) {
  const u = normalize([axis[0], axis[1], 0]);
  const v = [-u[1], u[0], 0];
  const a = clamp(Number.isFinite(aspect) ? aspect : 1.6, 0.4, 3);
  const k = clamp((a - 0.7) / (1.4 - 0.7), 0, 1);
  const yaw = (50 + (25 - 50) * k) * DEG; // 50° off the perpendicular on a phone, 25° on a desktop
  const el = elevationDeg * DEG;
  const h = Math.cos(el);
  return normalize([
    h * (-v[0] * Math.cos(yaw) - u[0] * Math.sin(yaw)),
    h * (-v[1] * Math.cos(yaw) - u[1] * Math.sin(yaw)),
    Math.sin(el),
  ]);
}

/** Direction for the plan view: straight down with the trench axis horizontal on screen. */
export function topDirection(axis) {
  const u = normalize([axis[0], axis[1], 0]);
  const v = [-u[1], u[0], 0];
  return normalize([-v[0] * 0.002, -v[1] * 0.002, 1]);
}

/** Camera basis for a view direction (target → camera), z up: {right, up, forward}. */
export function viewBasis(dir) {
  const f = normalize([-dir[0], -dir[1], -dir[2]]);
  let right = cross(f, [0, 0, 1]);
  if (len(right) < 1e-9) right = [1, 0, 0];
  right = normalize(right);
  const up = cross(right, f);
  return { right, up, forward: f };
}

/**
 * Camera distance along `dir` (target → camera) at which every point
 * (relative to `target`) lies inside the half-angle tangents tanH × tanV.
 * `points` is a flat xyz array or a list of [x, y, z].
 */
export function fitDistance(points, dir, tanH, tanV, target = [0, 0, 0]) {
  const { right, up, forward } = viewBasis(dir);
  let dist = 0;
  const visit = (x, y, z) => {
    const c = [x - target[0], y - target[1], z - target[2]];
    const depth = dot(c, forward);
    dist = Math.max(dist, Math.abs(dot(c, right)) / tanH - depth, Math.abs(dot(c, up)) / tanV - depth);
  };
  if (points && typeof points[0] === 'number') {
    for (let i = 0; i + 2 < points.length; i += 3) visit(points[i], points[i + 1], points[i + 2]);
  } else {
    for (const p of points || []) visit(p[0], p[1], p[2]);
  }
  return dist;
}

/**
 * Orbit target that centres the points in the view along `dir`: the middle
 * of their extent in the camera's right/up directions, at their mean depth.
 */
export function fitTarget(points, dir) {
  const { right, up, forward } = viewBasis(dir);
  let rLo = Infinity, rHi = -Infinity, uLo = Infinity, uHi = -Infinity, fSum = 0, n = 0;
  const visit = (x, y, z) => {
    const c = [x, y, z];
    const r = dot(c, right), q = dot(c, up);
    rLo = Math.min(rLo, r); rHi = Math.max(rHi, r);
    uLo = Math.min(uLo, q); uHi = Math.max(uHi, q);
    fSum += dot(c, forward); n++;
  };
  if (points && typeof points[0] === 'number') {
    for (let i = 0; i + 2 < points.length; i += 3) visit(points[i], points[i + 1], points[i + 2]);
  } else {
    for (const p of points || []) visit(p[0], p[1], p[2]);
  }
  if (!n) return [0, 0, 0];
  const r = (rLo + rHi) / 2, q = (uLo + uHi) / 2, f = fSum / n;
  return [0, 1, 2].map((i) => right[i] * r + up[i] * q + forward[i] * f);
}

/**
 * Side view of a pipe: perpendicular to it in plan, on the side the camera
 * already looks from (least rotation), elevated 30° for a crossing pipe and
 * steeper for a pipe along the trench so the wall does not hide it.
 */
export function pipeViewDirection(pipeDir, currentDir, alongTrench = false) {
  let p = [-pipeDir[1], pipeDir[0], 0];
  if (len(p) < 1e-9) p = [1, 0, 0];
  p = normalize(p);
  if (p[0] * currentDir[0] + p[1] * currentDir[1] < 0) p = [-p[0], -p[1], 0];
  const el = (alongTrench ? 55 : 30) * DEG;
  return normalize([p[0] * Math.cos(el), p[1] * Math.cos(el), Math.sin(el)]);
}

// ── orbit coordinates and springs ────────────────────────────────────────────

/** Signed smallest rotation from angle a to angle b, in (−π, π]. */
export function shortestAngle(a, b) {
  let d = (b - a) % (2 * Math.PI);
  if (d > Math.PI) d -= 2 * Math.PI;
  if (d <= -Math.PI) d += 2 * Math.PI;
  return d;
}

/** Orbit coordinates (z up) of `pos` around `target`: distance, azimuth and polar angle from +z. */
export function toOrbit(target, pos) {
  const d = sub(pos, target);
  const dist = Math.max(len(d), 1e-9);
  return { dist, az: Math.atan2(d[1], d[0]), pol: Math.acos(clamp(d[2] / dist, -1, 1)) };
}

export function fromOrbit(target, dist, az, pol) {
  const s = Math.sin(pol);
  return [target[0] + dist * s * Math.cos(az), target[1] + dist * s * Math.sin(az), target[2] + dist * Math.cos(pol)];
}

/** Angular frequency of a critically damped spring with SwiftUI's perceptual duration (k = (2π/d)²). */
export const springOmega = (duration) => (2 * Math.PI) / Math.max(duration, 1e-3);

/**
 * Exact step of a critically damped spring (bounce 0) toward `target` over
 * `dt` seconds: frame-rate independent, never overshoots from rest, and
 * keeps the current velocity, so a new target mid-flight is seamless.
 */
export function criticalStep(x, v, target, omega, dt) {
  const e = x - target;
  const w = omega;
  const decay = Math.exp(-w * dt);
  const c = v + w * e;
  return [target + (e + c * dt) * decay, (v - w * c * dt) * decay];
}

/**
 * The sweep interrupted `sinceMs` after it was at `t`: the front keeps its
 * speed and coasts to rest on a critically damped spring (no stop, no
 * overshoot) while the highlight fades out on the same spring, from its own
 * velocity. Returns [front, strength].
 */
export function releaseSweep(t, sinceMs, omega = springOmega(0.35)) {
  const [front, strength] = surfaceSweep(t);
  const [frontAhead, strengthAhead] = surfaceSweep(t + 1);
  const dt = Math.max(sinceMs, 0) / 1000;
  // Per-second velocities of the live sweep at the moment of release.
  const vFront = (frontAhead - front) * 1000;
  const vStrength = (strengthAhead - strength) * 1000;
  const [x] = criticalStep(front, vFront, front + vFront / omega, omega, dt);
  const [s] = criticalStep(strength, vStrength, 0, omega, dt);
  return [x, Math.min(Math.max(s, 0), 1)];
}

// ── screen-space point index (picking and hover snapping) ───────────────────

/**
 * Project the points of the visible runs once and bucket them on a grid of
 * `cell` CSS px, so every pick or hover afterwards is a small lookup.
 * `m` = projection × view matrix (16 numbers, column-major as three.js keeps
 * them); `w` × `h` the canvas in CSS px; `keep(x, y)` optionally drops points
 * (e.g. faded out at the scan border). Points behind the camera are skipped.
 */
export function buildScreenIndex(positions, ranges, m, w, h, { cell = 24, keep = null } = {}) {
  const n = positions.length / 3;
  const cols = Math.ceil(w / cell) + 1, rows = Math.ceil(h / cell) + 1;
  const sx = new Float32Array(n), sy = new Float32Array(n), dep = new Float32Array(n);
  const bucket = new Int32Array(n).fill(-1);
  const starts = new Int32Array(cols * rows + 1);
  for (const [start, count] of ranges) {
    for (let i = start; i < start + count; i++) {
      const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
      const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
      if (cw <= 1e-6) continue;
      const px = ((m[0] * x + m[4] * y + m[8] * z + m[12]) / cw * 0.5 + 0.5) * w;
      const py = (-(m[1] * x + m[5] * y + m[9] * z + m[13]) / cw * 0.5 + 0.5) * h;
      if (px < -cell || py < -cell || px > w + cell || py > h + cell) continue;
      if (keep && !keep(x, y)) continue;
      const b = clamp(Math.floor(px / cell), 0, cols - 1) + cols * clamp(Math.floor(py / cell), 0, rows - 1);
      sx[i] = px; sy[i] = py; dep[i] = cw; bucket[i] = b;
      starts[b + 1]++;
    }
  }
  for (let b = 0; b < cols * rows; b++) starts[b + 1] += starts[b];
  const fill = starts.slice(0, cols * rows);
  const items = new Int32Array(starts[cols * rows]);
  for (let i = 0; i < n; i++) if (bucket[i] >= 0) items[fill[bucket[i]]++] = i;
  return { cell, cols, rows, sx, sy, dep, starts, items };
}

/**
 * Index of the point to snap to within `rad` px of (x, y), or −1: among the
 * candidates, only those within `slab(frontDepth)` (world units) behind the
 * front-most one count (the surface you are pointing at, not one behind
 * it), and of those the nearest on screen wins.
 */
export function nearestInIndex(idx, x, y, rad, slab = () => Infinity) {
  const found = [];
  const c0 = Math.max(0, Math.floor((x - rad) / idx.cell)), c1 = Math.min(idx.cols - 1, Math.floor((x + rad) / idx.cell));
  const r0 = Math.max(0, Math.floor((y - rad) / idx.cell)), r1 = Math.min(idx.rows - 1, Math.floor((y + rad) / idx.cell));
  for (let row = r0; row <= r1; row++) {
    for (let col = c0; col <= c1; col++) {
      const b = col + row * idx.cols;
      for (let k = idx.starts[b]; k < idx.starts[b + 1]; k++) {
        const i = idx.items[k];
        const d = Math.hypot(idx.sx[i] - x, idx.sy[i] - y);
        if (d <= rad) found.push(i, d);
      }
    }
  }
  if (!found.length) return -1;
  let front = Infinity;
  for (let k = 0; k < found.length; k += 2) front = Math.min(front, idx.dep[found[k]]);
  const limit = front + slab(front);
  let best = -1, bestD = Infinity;
  for (let k = 0; k < found.length; k += 2) {
    if (idx.dep[found[k]] <= limit && found[k + 1] < bestD) { best = found[k]; bestD = found[k + 1]; }
  }
  return best;
}
