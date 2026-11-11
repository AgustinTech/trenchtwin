// Unit tests for the 3D scene's pure maths (src/trenchtwin/viewer/js/scenemath.js).
// Run: node --test tests/viewer/   (pytest runs them via tests/test_viewer.py)
import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  buildScreenIndex, criticalStep, dampingForDt, easeInOutCubic, fitDistance, fitTarget, fromOrbit, homeDirection, occlusionFov,
  pickPipeAlongRay, pipeViewDirection, pointSizePx, releaseSweep, raySegmentDistance, revealTimeline, shortestAngle, nearestInIndex,
  spanProgress, springOmega, surfaceSweep, SURFACE_SWEEP_MS, sweepEase, toOrbit, topDirection, viewBasis, worldPerPixel,
} from '../../src/trenchtwin/viewer/js/scenemath.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} ${a} vs ${b} (±${tol})`);
const DEG = Math.PI / 180;

// ── picking ──────────────────────────────────────────────────────────────────

test('raySegmentDistance: crossing, endpoint, behind the origin, parallel, degenerate', () => {
  // Ray down the z axis from z = 5 over a segment along x at height 0, offset 0.3 in y.
  let r = raySegmentDistance([0, 0, 5], [0, 0, -1], [-1, 0.3, 0], [1, 0.3, 0]);
  close(r.distance, 0.3, 1e-9);
  close(r.t, 5, 1e-9);
  close(r.s, 0.5, 1e-9);
  // Closest point beyond the segment end: clamps to the endpoint.
  r = raySegmentDistance([3, 0, 5], [0, 0, -1], [-1, 0, 0], [1, 0, 0]);
  close(r.distance, 2, 1e-9);
  close(r.s, 1, 1e-12);
  // Segment behind the ray origin: t clamps to 0, distance is from the origin.
  r = raySegmentDistance([0, 0, 5], [0, 0, 1], [-1, 0, 0], [1, 0, 0]);
  close(r.t, 0, 1e-12);
  close(r.distance, 5, 1e-9);
  // Parallel ray and segment, 0.2 apart.
  r = raySegmentDistance([-5, 0.2, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0]);
  close(r.distance, 0.2, 1e-9);
  assert.ok(r.t >= 5 - 1e-9 && r.t <= 7 + 1e-9, `t on the overlap, got ${r.t}`);
  // Parallel but the segment lies behind: nearest is the segment end to the origin.
  r = raySegmentDistance([5, 0.2, 0], [1, 0, 0], [0, 0, 0], [2, 0, 0]);
  close(r.distance, Math.hypot(3, 0.2), 1e-9);
  // Zero-length segment = distance from a point to the ray.
  r = raySegmentDistance([0, 0, 0], [1, 0, 0], [3, 4, 0], [3, 4, 0]);
  close(r.distance, 4, 1e-9);
  close(r.t, 3, 1e-9);
});

test('pickPipeAlongRay: tolerance hit/miss, direct hits beat near misses, nearest along the ray', () => {
  const pipes = [
    { id: 'A', start: [-2, 0, 0], end: [2, 0, 0], radius: 0.05 },
    { id: 'B', start: [-2, 0.5, -1], end: [2, 0.5, -1], radius: 0.08 },
  ];
  const down = [0, 0, -1];
  // Straight onto A (0.03 off its axis): direct hit.
  assert.equal(pickPipeAlongRay([0, 0.03, 5], down, pipes, 0.05)?.id, 'A');
  // 0.09 off A's axis: outside the radius, inside radius + tolerance.
  assert.equal(pickPipeAlongRay([0, 0.09, 5], down, pipes, 0.05)?.id, 'A');
  // 0.2 off A's axis with 0.05 tolerance: miss; B is 0.3 away: miss.
  assert.equal(pickPipeAlongRay([0, 0.2, 5], down, pipes, 0.05), null);
  // A tolerance that grows with depth (pixels converted at that depth) reaches B, which is deeper.
  assert.equal(pickPipeAlongRay([0, 0.3, 5], down, pipes, (t) => 0.04 * t)?.id, 'B');
  // Both cylinders on the ray: the nearer one along the ray wins.
  const stacked = [
    { id: 'deep', start: [-2, 0, -2], end: [2, 0, -2], radius: 0.1 },
    { id: 'shallow', start: [-2, 0, 0], end: [2, 0, 0], radius: 0.1 },
  ];
  assert.equal(pickPipeAlongRay([0, 0, 5], down, stacked, 0.05)?.id, 'shallow');
  // A direct hit wins over a nearer near-miss.
  const mixed = [
    { id: 'near-miss', start: [-2, 0.13, 1], end: [2, 0.13, 1], radius: 0.1 },
    { id: 'direct', start: [-2, 0, -1], end: [2, 0, -1], radius: 0.1 },
  ];
  assert.equal(pickPipeAlongRay([0, 0, 5], down, mixed, 0.1)?.id, 'direct');
  // Off the end of the pipe: miss.
  assert.equal(pickPipeAlongRay([3, 0, 5], down, pipes, 0.05), null);
  assert.equal(pickPipeAlongRay([0, 0, 5], down, [], 1), null);
});

// ── reveal ───────────────────────────────────────────────────────────────────

test('revealTimeline: at most 1.2 s, floor before walls before pipes, compresses, reduced = 150 ms fade', () => {
  const t = revealTimeline(false);
  assert.ok(t.total <= 1200);
  assert.equal(t.total, t.pipes[1]);
  assert.ok(t.sweep[0] === 0 && t.sweep[1] > 0);
  assert.ok(t.floor[0] < t.walls[0] && t.walls[0] < t.pipes[0], 'starts in order');
  assert.ok(t.floor[1] < t.walls[1] && t.walls[1] < t.pipes[1], 'ends in order');
  for (const k of ['sweep', 'floor', 'walls', 'pipes']) assert.ok(t[k][0] < t[k][1], k);
  // Fast analysis: a 600 ms budget compresses everything.
  const fast = revealTimeline(false, 600);
  assert.ok(fast.total <= 600);
  assert.ok(fast.floor[0] < fast.walls[0] && fast.walls[0] < fast.pipes[0]);
  // Larger budgets never stretch it beyond 1.2 s.
  assert.ok(revealTimeline(false, 5000).total <= 1200);
  const r = revealTimeline(true);
  assert.equal(r.total, 150);
  for (const k of ['sweep', 'floor', 'walls', 'pipes']) assert.deepEqual(r[k], [0, 150]);
});

test('surface sweep crosses the mesh and leaves the original RGB visible', () => {
  const [start, initialStrength] = surfaceSweep(0);
  const [middle, peakStrength] = surfaceSweep(SURFACE_SWEEP_MS / 2);
  const [end, finalStrength] = surfaceSweep(SURFACE_SWEEP_MS);
  assert.ok(start < 0);
  assert.ok(middle > 0 && middle < 1);
  assert.ok(end > 1);
  assert.equal(initialStrength, 0);
  assert.equal(peakStrength, 1);
  assert.equal(finalStrength, 0);
});

test('surface sweep eases into and out of its steady travel', () => {
  const travel = (from, to) => surfaceSweep(to)[0] - surfaceSweep(from)[0];
  const steady = travel(700, 710);
  assert.ok(steady > 0);
  assert.ok(travel(100, 110) < steady / 10);
  assert.ok(travel(1460, 1470) < steady / 10);
});

test('spanProgress and easeInOutCubic', () => {
  assert.equal(spanProgress([100, 200], 50), 0);
  assert.equal(spanProgress([100, 200], 150), 0.5);
  assert.equal(spanProgress([100, 200], 250), 1);
  assert.equal(spanProgress([100, 100], 100), 1);
  assert.equal(easeInOutCubic(0), 0);
  assert.equal(easeInOutCubic(1), 1);
  close(easeInOutCubic(0.5), 0.5, 1e-12);
  assert.ok(easeInOutCubic(0.25) < 0.25 && easeInOutCubic(0.75) > 0.75);
});

// ── projection ───────────────────────────────────────────────────────────────

test('occlusionFov keeps world units per pixel constant while the sheet moves', () => {
  const fov = 45, h = 844, dist = 12;
  const base = worldPerPixel(fov, h, dist);
  for (const bottom of [0, 120, 200, 473, 700]) {
    const f = occlusionFov(fov, h, bottom);
    // The projection frame is h + bottom tall; the scale over it must match the canvas alone.
    close(worldPerPixel(f, h + bottom, dist), base, 1e-12, `bottom ${bottom}`);
  }
  assert.equal(occlusionFov(fov, h, 0), fov);
  assert.ok(occlusionFov(fov, h, 300) > fov);
});

test('pointSizePx attenuates with depth and clamps', () => {
  close(pointSizePx(0.02, 1000, 4, 1.5, 12), 5, 1e-12);
  assert.equal(pointSizePx(0.02, 1000, 0.1, 1.5, 12), 12);
  assert.equal(pointSizePx(0.02, 1000, 1000, 1.5, 12), 1.5);
});

test('dampingForDt matches the 60 Hz factor and keeps the decay per second at 120 Hz', () => {
  close(dampingForDt(0.08, 1 / 60), 0.08, 1e-12);
  const f120 = dampingForDt(0.08, 1 / 120);
  close((1 - f120) ** 2, 1 - 0.08, 1e-12);
});

// ── framing ──────────────────────────────────────────────────────────────────

test('homeDirection: 3/4 aerial from the −v side, a little along −u, more along on portrait', () => {
  for (const yaw of [0, 0.7, 2.4, -2]) {
    const axis = [Math.cos(yaw), Math.sin(yaw)];
    const u = [axis[0], axis[1], 0], v = [-axis[1], axis[0], 0];
    for (const aspect of [0.46, 1, 1.6]) {
      const d = homeDirection(axis, aspect);
      close(Math.hypot(...d), 1, 1e-12);
      close(Math.asin(d[2]) / DEG, 35, 1e-9, 'elevation');
      const dv = d[0] * v[0] + d[1] * v[1], du = d[0] * u[0] + d[1] * u[1];
      assert.ok(dv < 0, 'camera on the −v side');
      assert.ok(du < 0, 'camera displaced toward −u');
    }
    const along = (aspect) => {
      const d = homeDirection(axis, aspect);
      return Math.abs(d[0] * u[0] + d[1] * u[1]) / Math.hypot(d[0], d[1]);
    };
    assert.ok(along(0.46) > along(1.6) + 0.2, 'portrait looks more along the trench');
  }
});

test('topDirection looks straight down with the axis horizontal on screen', () => {
  const axis = [Math.cos(0.6), Math.sin(0.6)];
  const d = topDirection(axis);
  assert.ok(d[2] > 0.9999);
  const { right, up } = viewBasis(d);
  close(right[0] * axis[0] + right[1] * axis[1], 1, 1e-6, 'screen right = +u');
  close(up[0] * -axis[1] + up[1] * axis[0], 1, 1e-3, 'screen up = +v');
});

test('fitDistance puts every point inside the frustum, tightly', () => {
  const pts = [];
  for (let i = 0; i < 200; i++) pts.push([Math.sin(i) * 5, Math.cos(i * 1.7) * 1.2, Math.sin(i * 0.3) * 0.8 - 0.7]);
  const dir = homeDirection([1, 0], 1.6);
  const tanV = Math.tan(22.5 * DEG), tanH = tanV * 1.6;
  const target = fitTarget(pts, dir);
  const dist = fitDistance(pts, dir, tanH, tanV, target);
  const { right, up, forward } = viewBasis(dir);
  const cam = target.map((t, i) => t + dir[i] * dist);
  let worst = 0;
  for (const p of pts) {
    const c = [p[0] - cam[0], p[1] - cam[1], p[2] - cam[2]];
    const depth = c[0] * forward[0] + c[1] * forward[1] + c[2] * forward[2];
    assert.ok(depth > 0, 'in front of the camera');
    const x = Math.abs(c[0] * right[0] + c[1] * right[1] + c[2] * right[2]) / depth / tanH;
    const y = Math.abs(c[0] * up[0] + c[1] * up[1] + c[2] * up[2]) / depth / tanV;
    assert.ok(x <= 1 + 1e-9 && y <= 1 + 1e-9, `inside: ${x}, ${y}`);
    worst = Math.max(worst, x, y);
  }
  close(worst, 1, 1e-6, 'some point touches the frame edge');
  // Flat xyz arrays give the same answer.
  close(fitDistance(new Float32Array(pts.flat()), dir, tanH, tanV, target), dist, 1e-4);
});

test('fitTarget centres a symmetric cloud and follows an offset one', () => {
  const box = [];
  for (const x of [-2, 2]) for (const y of [-1, 1]) for (const z of [-1, 1]) box.push([x + 3, y, z]);
  const t = fitTarget(box, homeDirection([1, 0], 1.6));
  close(t[0], 3, 1e-9);
  close(t[1], 0, 1e-9);
  close(t[2], 0, 1e-9);
  assert.deepEqual(fitTarget([], [0, 0, 1]), [0, 0, 0]);
});

test('pipeViewDirection: perpendicular in plan, on the current side, steeper for along-trench pipes', () => {
  const pipeDir = [1, 0, 0];
  const d1 = pipeViewDirection(pipeDir, [0.2, -0.9, 0.4], false);
  close(d1[0], 0, 1e-12);
  assert.ok(d1[1] < 0, 'stays on the camera side');
  close(Math.asin(d1[2]) / DEG, 30, 1e-9);
  const d2 = pipeViewDirection(pipeDir, [0, 1, 0.4], true);
  assert.ok(d2[1] > 0);
  close(Math.asin(d2[2]) / DEG, 55, 1e-9);
});

// ── orbit coordinates and springs ────────────────────────────────────────────

test('shortestAngle crosses ±π the short way', () => {
  close(shortestAngle(170 * DEG, -170 * DEG), 20 * DEG, 1e-12);
  close(shortestAngle(-170 * DEG, 170 * DEG), -20 * DEG, 1e-12);
  close(shortestAngle(0, Math.PI), Math.PI, 1e-12);
  close(shortestAngle(0.3, 0.3 + 4 * Math.PI), 0, 1e-9);
  close(shortestAngle(1, 1 - 2.5 * Math.PI), -0.5 * Math.PI, 1e-9);
});

test('toOrbit / fromOrbit round trip', () => {
  const target = [1, -2, 0.5];
  for (const [dist, az, pol] of [[5, 0.3, 0.9], [12, -2.8, 0.2], [0.7, 3.0, 1.6]]) {
    const p = fromOrbit(target, dist, az, pol);
    const o = toOrbit(target, p);
    close(o.dist, dist, 1e-9);
    close(shortestAngle(o.az, az), 0, 1e-9);
    close(o.pol, pol, 1e-9);
  }
});

test('criticalStep: settles from rest without overshoot, frame-rate independent, keeps velocity', () => {
  const omega = springOmega(0.6);
  close(omega, (2 * Math.PI) / 0.6, 1e-12);
  const run = (dt, seconds) => {
    let x = 0, v = 0, peak = 0;
    for (let t = 0; t < seconds - 1e-9; t += dt) {
      [x, v] = criticalStep(x, v, 1, omega, dt);
      peak = Math.max(peak, x);
    }
    return { x, v, peak };
  };
  const at60 = run(1 / 60, 0.9), at120 = run(1 / 120, 0.9);
  assert.ok(at60.peak <= 1 + 1e-12, 'no overshoot');
  assert.ok(Math.abs(1 - at60.x) < 2e-3, `settled by 0.9 s: ${at60.x}`);
  close(at60.x, at120.x, 1e-9, 'same curve at 60 and 120 Hz');
  // Half way through the perceptual duration it has covered most of the move.
  assert.ok(run(1 / 60, 0.3).x > 0.75);
  // Initial velocity carries: a step with v0 > 0 moves further than from rest.
  const [xa] = criticalStep(0, 0, 1, omega, 1 / 60);
  const [xb] = criticalStep(0, 5, 1, omega, 1 / 60);
  assert.ok(xb > xa);
  // At the target with no velocity it stays put.
  assert.deepEqual(criticalStep(1, 0, 1, omega, 1 / 60), [1, 0]);
});

// ── screen-space point index ─────────────────────────────────────────────────

// A matrix that maps x, y in [-1, 1] straight to NDC with clip w = z (depth), so
// screen x = (x / z · 0.5 + 0.5) · w. Column-major like three.js.
const persp = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];

test('buildScreenIndex projects visible runs only and skips points behind the camera', () => {
  const pos = new Float32Array([
    0, 0, 1, //  0 → centre (100, 100), depth 1
    0.5, 0, 1, // 1 → (150, 100)
    0, 0, -1, // 2 behind the camera
    0.2, 0, 1, // 3 hidden run
  ]);
  const idx = buildScreenIndex(pos, [[0, 3]], persp, 200, 200, { cell: 24 });
  assert.equal(idx.items.length, 2);
  close(idx.sx[0], 100, 1e-4);
  close(idx.sy[0], 100, 1e-4);
  close(idx.sx[1], 150, 1e-4);
  close(idx.dep[1], 1, 1e-6);
  const kept = buildScreenIndex(pos, [[0, 4]], persp, 200, 200, { keep: (x) => x < 0.4 });
  assert.equal(kept.items.length, 2, 'keep() drops the point at x = 0.5');
});

test('nearestInIndex: nearest on screen within the radius, front surface first, misses', () => {
  const pos = new Float32Array([
    0, 0, 1, //     0 at (100, 100), depth 1
    0.06, 0, 1, //  1 at (106, 100), depth 1
    0.01, 0, 0.5, // 2 at (102, 100), depth 0.5: in front
    0.004, 0, 3, //  3 at (≈100.13, 100), depth 3: far behind
  ]);
  const idx = buildScreenIndex(pos, [[0, 4]], persp, 200, 200);
  // Without a slab limit the screen-nearest wins: the far point under the cursor.
  assert.equal(nearestInIndex(idx, 100.13, 100, 10), 3);
  // A slab of 0.1 behind the front-most candidate (depth 0.5) keeps only point 2.
  assert.equal(nearestInIndex(idx, 100.13, 100, 10, () => 0.1), 2);
  // A slab that reaches depth 1 but not 3: point 0 is nearest among 0, 1, 2.
  assert.equal(nearestInIndex(idx, 100.13, 100, 10, () => 0.6), 0);
  assert.equal(nearestInIndex(idx, 160, 160, 10), -1, 'nothing within 10 px');
  assert.equal(nearestInIndex(idx, 112, 100, 10), 1, 'across a bucket edge');
});

test('sweepEase: 0 → 1, monotonic, never stops dead in the middle', () => {
  assert.equal(sweepEase(0), 0);
  assert.equal(sweepEase(1), 1);
  let prev = 0;
  for (let i = 1; i <= 100; i++) {
    const v = sweepEase(i / 100);
    assert.ok(v >= prev, 'monotonic');
    prev = v;
  }
  assert.ok(sweepEase(0.1) > 0.06, 'the front is moving early on');
  assert.ok(sweepEase(0.5) > 0.49 && sweepEase(0.5) < 0.51, 'symmetric');
});

test('releaseSweep carries the front velocity into the interruption and fades the highlight to zero', () => {
  const t = 900;
  const [f0, s0] = surfaceSweep(t);
  const [r0, rs0] = releaseSweep(t, 0);
  assert.equal(r0, f0);
  assert.equal(rs0, s0);
  // Same speed one millisecond on: no stop, no jump.
  const live = surfaceSweep(t + 1)[0] - f0;
  const released = releaseSweep(t, 1)[0] - r0;
  assert.ok(Math.abs(released - live) < 0.02 * live, `${released} vs ${live}`);
  // The front coasts forward, never backwards, and the highlight ends at 0.
  let prev = r0;
  for (let ms = 0; ms <= 1000; ms += 8) {
    const [f, s] = releaseSweep(t, ms);
    assert.ok(f >= prev - 1e-12 && s >= 0 && s <= 1);
    prev = f;
  }
  assert.ok(releaseSweep(t, 1000)[1] < 0.01);
});
