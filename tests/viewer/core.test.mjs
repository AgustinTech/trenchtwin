// Unit tests for the viewer's pure logic (src/trenchtwin/viewer/js/core.js).
// Run: node --test tests/viewer/   (pytest runs them via tests/test_viewer.py)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  ACCENT, LABELS, MEASURE_HEX, PIPE_COLORS,
  assignPipes, cardFacts, chooseDetent, cssLinear, easeOutCubic, figureDecimals, fmtChip, fmtDate, fmtFigure, fmtPm,
  pipeName, prepareCloud, projectRelease, qaBadge, rubberband, runColor, springCurve, springParams, springStep,
  uncertaintyOf, velocityFromSamples,
  coverScale, coverTransform, headerFigures, importSentence, insetClip, legendItems, parseRoute, routeHash,
  sampleCurve, sheetDetents, thumbKey,
  adaptiveHalfThickness, apiErrorMessage, classColors, crosshairVisible, fileSuffix, fmtCm, fmtInt, fmtM, fmtQaValue,
  fromStationOffset, groupByLabel, heightColors, hexToRgb, interpProfile, layoutTags, measureBetween,
  niceStep, parsePointBuffer, partCorners, pipeSectionEllipse, profileAt, qaSummary, rampColor, robustRange,
  scanNameFromFile, sliceIndices, stationOffsetArrays, stationRange, toStationOffset,
  trenchModel, validateUpload,
} from '../../src/trenchtwin/viewer/js/core.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} ${a} vs ${b} (±${tol})`);

/** Build a TTP1 buffer like api/_app.py::_build_point_buffer. */
function ttp1(xyz, labels, rgb = null) {
  const n = labels.length;
  const size = 16 + n * 13 + (rgb ? n * 3 : 0);
  const buf = new ArrayBuffer(size);
  const dv = new DataView(buf);
  dv.setUint32(0, 0x54545031, true);
  dv.setUint32(4, n, true);
  dv.setUint32(8, rgb ? 1 : 0, true);
  new Float32Array(buf, 16, n * 3).set(xyz);
  new Uint8Array(buf, 16 + n * 12, n).set(labels);
  if (rgb) new Uint8Array(buf, 16 + n * 13, n * 3).set(rgb);
  return buf;
}

// A trench 10 m long at 17° yaw, frame origin at its CENTRE (as the pipeline
// does) while stations run 0..10 from the start.
const YAW = (17 * Math.PI) / 180;
const U = [Math.cos(YAW), Math.sin(YAW), 0];
const V = [-Math.sin(YAW), Math.cos(YAW), 0];
const ORIGIN = [13.7, -23.0, -1.8];
const at = (s, o, z) => [ORIGIN[0] + U[0] * s + V[0] * o, ORIGIN[1] + U[1] * s + V[1] * o, z];

function syntheticAnalysis() {
  const stations = Array.from({ length: 41 }, (_, i) => i * 0.25);
  const ground = stations.map(() => -1.8);
  const floor = stations.map(() => -3.3);
  floor[7] = null; // a gap without floor data (NaN on the server)
  return {
    frame: { origin_local: ORIGIN, u: U, v: V, w: [0, 0, 1] },
    geometry: {
      length: 10, width_top: 1.2, width_bottom: 1.0, depth_mean: 1.5,
      centerline_local: stations.map((s) => at(s - 5, 0, -3.3)),
      outline_local: [at(-5, -0.6, -1.8), at(5, -0.6, -1.8), at(5, 0.6, -1.8), at(-5, 0.6, -1.8), at(-5, -0.6, -1.8)],
      profile: {
        stations, ground_z: ground, floor_z: floor,
        depth: stations.map(() => 1.5), width_top: stations.map(() => 1.2),
        width_bottom: stations.map((s) => (s < 5 ? 1.0 : 0.8)),
      },
    },
    utilities: [
      { id: 'U1', axis_point_local: at(0, 0.25, -3.2), direction: U, radius: 0.055, diameter_mm: 110, station: 5, visible_length: 10, cover: 1.35 },
      // Crossing at 90°: cuts no cross-section plane in a closed curve.
      { id: 'U2', axis_point_local: at(2, 0, -2.5), direction: V, radius: 0.08, station: 7, visible_length: 1.2 },
      { id: 'bad', axis_point_local: [0, 0], direction: U, radius: 0.1 },
    ],
    qa: [],
  };
}

test('parsePointBuffer reads TTP1 and rejects truncated or foreign data', () => {
  const xyz = [1, 2, 3, 4, 5, 6];
  const buf = ttp1(xyz, [1, 4], [10, 20, 30, 40, 50, 60]);
  const c = parsePointBuffer(buf);
  assert.equal(c.n, 2);
  assert.deepEqual(Array.from(c.positions), xyz);
  assert.deepEqual(Array.from(c.labels), [1, 4]);
  assert.deepEqual(Array.from(c.rgb), [10, 20, 30, 40, 50, 60]);
  assert.equal(c.intensity, null);
  assert.throws(() => parsePointBuffer(buf.slice(0, buf.byteLength - 1)), /expected/);
  const bad = ttp1(xyz, [1, 4]);
  new DataView(bad).setUint32(0, 0xdeadbeef, true);
  assert.throws(() => parsePointBuffer(bad), /unknown format/);
  assert.throws(() => parsePointBuffer(new ArrayBuffer(4)), /truncated/);
});

test('groupByLabel makes contiguous, stable, centred runs with colours following points', () => {
  const xyz = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
  const labels = [3, 1, 3, 1, 0];
  const rgb = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4];
  const g = groupByLabel({ n: 5, positions: new Float32Array(xyz), labels: new Uint8Array(labels), rgb: new Uint8Array(rgb) }, [1, 1, 1]);
  assert.deepEqual(Array.from(g.labels), [0, 1, 1, 3, 3]);
  assert.deepEqual(g.runs, [{ label: 0, start: 0, count: 1 }, { label: 1, start: 1, count: 2 }, { label: 3, start: 3, count: 2 }]);
  // Stable within a label: original order 1 then 3 for label 1.
  assert.deepEqual(Array.from(g.positions.slice(3, 9)), [0, 0, 0, 2, 2, 2]);
  assert.deepEqual(Array.from(g.rgb.slice(3, 9)), [1, 1, 1, 3, 3, 3]);
});

test('trenchModel recovers stations from the centerline whatever the origin convention', () => {
  const m = trenchModel(syntheticAnalysis());
  assert.ok(m);
  close(m.s0, 5, 1e-9, 's0');
  const so = toStationOffset(m, at(-1, 0.3, 0)); // 1 m before the centre, 0.3 m to the left
  close(so.station, 4, 1e-9);
  close(so.offset, 0.3, 1e-9);
  const p = fromStationOffset(m, 4, 0.3, 0);
  const q = at(-1, 0.3, 0);
  close(p[0], q[0], 1e-9); close(p[1], q[1], 1e-9);
  assert.deepEqual(stationRange(m), [0, 10]);
  // Invalid utilities are dropped; valid ones get distinct colours and end points.
  assert.deepEqual(m.pipes.map((x) => x.id), ['U1', 'U2']);
  assert.notEqual(m.pipes[0].color, m.pipes[1].color);
  close(measureBetween(m.pipes[0].start, m.pipes[0].end).distance, 10, 1e-9, 'visible length');
  assert.equal(trenchModel({ frame: {} }), null);
  assert.equal(trenchModel(null), null);
});

test('trenchModel keeps valid utility parts and partCorners matches the Python corners', () => {
  const a = syntheticAnalysis();
  const c = [10, 20, -3];
  a.utility_parts = [
    { id: 'P1', center: [9e5, 9e5, 9e5], center_local: c, direction: [0, 2, 0], size: [0.4, 0.2, 0.1], cover: 1.2, station: 3, points: 50 },
    { id: 'flat', center_local: c, direction: [0, 1, 0], size: [0.4, 0, 0.1] },
    { id: 'up', center_local: c, direction: [0, 0, 1], size: [0.4, 0.2, 0.1] },
  ];
  const m = trenchModel(a);
  assert.deepEqual(m.parts.map((q) => q.id), ['P1']);
  assert.deepEqual(m.parts[0].center, c); // local, not world
  assert.deepEqual(m.parts[0].direction, [0, 1, 0]);
  assert.deepEqual(trenchModel(syntheticAnalysis()).parts, []);
  // Along +y, so across (to the left) is -x; values from UtilityPart.corners in Python.
  const k = partCorners(m.parts[0]);
  assert.equal(k.length, 8);
  const want = [[-0.1, -0.2], [0.1, -0.2], [0.1, 0.2], [-0.1, 0.2]];
  for (let i = 0; i < 8; i++) {
    const w = want[i % 4];
    close(k[i][0], c[0] + w[0], 1e-12); close(k[i][1], c[1] + w[1], 1e-12);
    close(k[i][2], c[2] + (i < 4 ? -0.05 : 0.05), 1e-12);
  }
});

test('profile interpolation skips gaps and clamps outside the sampled range', () => {
  const st = [0, 1, 2, 3];
  assert.equal(interpProfile(st, [0, 10, NaN, 30], 0.5), 5);
  close(interpProfile(st, [0, 10, NaN, 30], 2), 20, 1e-12); // across the gap
  assert.equal(interpProfile(st, [0, 10, NaN, 30], -4), 0);
  assert.equal(interpProfile(st, [0, 10, NaN, 30], 9), 30);
  assert.ok(Number.isNaN(interpProfile(st, [NaN, NaN, NaN, NaN], 1)));
  const m = trenchModel(syntheticAnalysis());
  const p = profileAt(m, 1.75); // the floor gap at index 7
  close(p.floorZ, -3.3, 1e-9);
  close(p.depth, 1.5, 1e-9);
  close(profileAt(m, 7).widthBottom, 0.8, 1e-9);
});

test('pipe/section intersection: along-axis circle, oblique ellipse, crossing none', () => {
  const m = trenchModel(syntheticAnalysis());
  const e = pipeSectionEllipse(m, m.pipes[0], 3);
  close(e.offset, 0.25, 1e-9);
  close(e.z, -3.2, 1e-9);
  close(e.ra, 0.055, 1e-12);
  close(e.rb, 0.055, 1e-12);
  assert.equal(pipeSectionEllipse(m, m.pipes[1], 7), null); // perpendicular to the axis
  assert.equal(pipeSectionEllipse(m, m.pipes[0], 12), null); // beyond the visible pipe
  // 60° to the axis: the cut is r / cos 60° = 2r wide.
  const d60 = [Math.cos(YAW + Math.PI / 3), Math.sin(YAW + Math.PI / 3), 0];
  const oblique = { ...m.pipes[0], direction: d60, axisPoint: at(0, 0, -3), length: 4 };
  const o = pipeSectionEllipse(m, oblique, 5);
  close(o.ra, 0.11, 1e-9);
  close(o.offset, 0, 1e-9);
});

test('section slicing selects by station and respects hidden classes', () => {
  const m = trenchModel(syntheticAnalysis());
  const pts = [];
  const labels = [];
  for (let i = 0; i <= 100; i++) { pts.push(...at(-5 + i * 0.1, 0, -2)); labels.push(i % 2 ? 1 : 2); }
  const centre = [10, -20, -2];
  const centred = new Float32Array(pts.map((x, i) => x - centre[i % 3]));
  const { station, offset } = stationOffsetArrays(m, centred, centre);
  close(station[30], 3, 1e-4);
  close(offset[30], 0, 1e-4);
  const idx = sliceIndices(station, 3, 0.15);
  assert.deepEqual(Array.from(idx), [29, 30, 31]);
  const onlyWalls = sliceIndices(station, 3, 0.15, new Uint8Array(labels), (l) => l === 2);
  assert.deepEqual(Array.from(onlyWalls), [30]);
  assert.equal(adaptiveHalfThickness(station, 3, 3, [0.025, 0.05, 0.15, 0.3]), 0.15);
  assert.equal(adaptiveHalfThickness(station, 3, 1000, [0.025, 0.2]), 0.2);
});

test('upload validation mirrors the server limits', () => {
  const limits = { formats: ['.ply', '.las', '.obj'], max_upload_mb: 1 };
  assert.equal(validateUpload({ name: 'scan.PLY', size: 10 }, limits), null);
  assert.equal(validateUpload({ name: 'a/b/c.obj', size: 10 }, limits), null);
  assert.match(validateUpload({ name: 'scan.e57', size: 10 }, limits), /“\.e57” files can’t be analysed\. Use PLY, LAS, OBJ\./);
  assert.match(validateUpload({ name: 'README', size: 10 }, limits), /without an extension/);
  assert.match(validateUpload({ name: 'x.ply', size: 0 }, limits), /empty/);
  assert.match(validateUpload({ name: 'x.ply', size: 2 * 1048576 }, limits), /2\.0 MB.*1\.0 MB/);
  assert.equal(fileSuffix('.hidden'), '');
  assert.equal(fileSuffix('C:\\scans\\trench.LAZ'), '.laz');
  assert.equal(scanNameFromFile('/x/Trench A.v2.ply'), 'Trench A.v2');
});

test('API errors show the server message, else a status-based one', () => {
  const body = JSON.stringify({ detail: { error: { code: 'upload_too_large', message: 'Upload exceeds 1 MB.' } } });
  assert.equal(apiErrorMessage(413, body), 'Upload exceeds 1 MB.');
  assert.equal(apiErrorMessage(422, { detail: { error: { message: 'Bad PLY.' } } }), 'Bad PLY.');
  assert.match(apiErrorMessage(413, '<html>'), /larger than the server accepts/);
  assert.match(apiErrorMessage(0, null), /could not be reached/);
  assert.match(apiErrorMessage(500, ''), /HTTP 500/);
});

test('QA summary sorts worst first and formats values with their units', () => {
  const s = qaSummary([
    { id: 'a', title: 'A', status: 'pass', value: 1, unit: 'm' },
    { id: 'b', title: 'B', status: 'fail', value: 0.4, unit: 'm' },
    { id: 'c', title: 'C', status: 'warn', value: null, unit: '' },
    { id: 'd', title: 'D', status: 'bogus' },
    null,
  ]);
  assert.deepEqual(s.list.map((c) => c.id), ['b', 'c', 'd', 'a']);
  assert.deepEqual(s.counts, { pass: 1, warn: 2, fail: 1 });
  assert.equal(s.overall, 'fail');
  assert.equal(qaSummary([]).overall, 'pass');
  assert.equal(fmtQaValue(0.9024, 'fraction'), '90.2\u00A0%');
  assert.equal(fmtQaValue(225994, 'pts'), '225\u202F994\u00A0pts');
  assert.equal(fmtQaValue(2, 'count'), '2');
  assert.equal(fmtQaValue(1.39, 'm'), '1.39\u00A0m');
  assert.equal(fmtQaValue(0.0004, 'm'), '0.000\u00A0m');
  assert.equal(fmtQaValue(null, 'm'), '—');
});

test('formatting: real minus, no negative zero, thin-space thousands', () => {
  assert.equal(fmtM(-0.25), '\u22120.25\u00A0m');
  assert.equal(fmtM(-0.001), '0.00\u00A0m');
  assert.equal(fmtM(NaN), '—');
  // Angles take no space before the degree sign (SI / ISO 80000-1); other units do.
  assert.equal(fmtM(89.6, 0, '°'), '90°');
  assert.equal(fmtQaValue(-12.34, 'deg'), '−12.3°');
  assert.equal(fmtInt(1234567), '1\u202F234\u202F567');
  assert.equal(niceStep(0.7), 1);
  assert.equal(niceStep(0.13), 0.2);
  assert.equal(niceStep(3), 5);
  assert.equal(niceStep(-1), 1);
});

test('colour helpers: viridis ends, class LUT, height ramp clamps', () => {
  assert.deepEqual(rampColor(0), [68, 1, 84]);
  assert.deepEqual(rampColor(1), [253, 231, 37]);
  assert.deepEqual(rampColor(7), [253, 231, 37]);
  assert.deepEqual(Array.from(classColors(new Uint8Array([4, 99]))), [142, 142, 147, 196, 189, 180]);
  const h = heightColors(new Float32Array([0, 0, -10, 0, 0, 10]), 0, 1);
  assert.deepEqual(Array.from(h), [68, 1, 84, 253, 231, 37]);
  const [lo, hi] = robustRange(new Float32Array([0, 0, 1, 0, 0, 2, 0, 0, 3]), 2, 0, 1);
  assert.deepEqual([lo, hi], [1, 3]);
});

/** CIE76 colour difference of two sRGB hex colours (D65). */
function deltaE(a, b) {
  const lab = (hex) => {
    const [r, g, bl] = hexToRgb(hex).map((x) => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
    const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
    const X = (r * 0.4124 + g * 0.3576 + bl * 0.1805) / 0.95047;
    const Y = r * 0.2126 + g * 0.7152 + bl * 0.0722;
    const Z = (r * 0.0193 + g * 0.1192 + bl * 0.9505) / 1.08883;
    return [116 * f(Y) - 16, 500 * (f(X) - f(Y)), 200 * (f(Y) - f(Z))];
  };
  const p = lab(a), q = lab(b);
  return Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

test('scene palette: pipes distinct from each other, every class colour and the accent', () => {
  // A pipe drawn in (almost) the colour of a point class or of the measuring/selection
  // accent would be misread; ΔE76 ≥ 35 is a clearly visible difference.
  const reserved = [...LABELS.map((l) => l.hex), ACCENT.light, ACCENT.dark, MEASURE_HEX];
  for (const c of PIPE_COLORS) {
    for (const r of reserved) assert.ok(deltaE(c, r) >= 35, `${c} vs reserved ${r}: ΔE ${deltaE(c, r).toFixed(0)}`);
  }
  PIPE_COLORS.forEach((a, i) => PIPE_COLORS.slice(i + 1).forEach((b) => assert.ok(deltaE(a, b) >= 30, `${a} vs ${b}`)));
  // Ground, walls and floor stay apart (≥ 15) while all reading as earth tones.
  const [ground, walls, floor] = [1, 2, 3].map((k) => LABELS[k].hex);
  for (const [a, b] of [[ground, walls], [ground, floor], [walls, floor]]) assert.ok(deltaE(a, b) >= 15, `${a} vs ${b}`);
  assert.deepEqual(LABELS.map((l) => l.name), ['Unclassified', 'Ground', 'Walls', 'Floor', 'Pipes', 'Noise']);
  assert.deepEqual(LABELS.filter((l) => l.quiet).map((l) => l.id), [0, 5]);
  assert.equal(MEASURE_HEX, '#FF9500');
  assert.equal(runColor({ label: 4, pipe: 1 }), PIPE_COLORS[1]);
  assert.equal(runColor({ label: 4, pipe: -1 }), '#8E8E93');
  assert.equal(runColor({ label: 3, pipe: -1 }), '#D8B47A');
  assert.equal(runColor({ label: 99, pipe: -1 }), LABELS[0].hex);
});

test('centimetre formatting keeps the half millimetre a slice thickness needs', () => {
  assert.equal(fmtCm(0.025), '2.5 cm');
  assert.equal(fmtCm(0.05), '5 cm');
  assert.equal(fmtCm(0.2), '20 cm');
  assert.equal(fmtCm(NaN), '—');
});

test('tag layout lifts overlapping labels until none overlap, leaves free ones alone', () => {
  const overlaps = (a, b) => Math.abs(a.x - b.x) * 2 < a.w + b.w && Math.abs(a.y - b.y) * 2 < a.h + b.h;
  // Two pipes 3 cm apart at the same height: their tags would print on top of each other.
  const tags = [
    { x: 100, y: 200, w: 70, h: 14 },
    { x: 120, y: 202, w: 70, h: 14 },
    { x: 125, y: 199, w: 70, h: 14 },
    { x: 400, y: 200, w: 70, h: 14 },
  ];
  const out = layoutTags(tags, 2);
  for (let i = 0; i < out.length; i++) for (let j = i + 1; j < out.length; j++) assert.ok(!overlaps(out[i], out[j]), `${i} overlaps ${j}`);
  assert.equal(out[0].y, 200); // first placed tag keeps its spot
  assert.equal(out[3].y, 200); // no neighbour, no move
  assert.ok(out[1].y < 200 && out[2].y < out[1].y); // the others move up, never down
  assert.deepEqual(out.map((t) => t.x), tags.map((t) => t.x));
});

test('tag layout keeps tags off fixed obstacles such as other pipes\' cuts', () => {
  const overlaps = (a, b) => Math.abs(a.x - b.x) * 2 < a.w + b.w && Math.abs(a.y - b.y) * 2 < a.h + b.h;
  // DN 110 tag centred above its pipe; the DN 160 cut 30 px to the right sits under the tag's right end.
  const tag = { x: 100, y: 190, w: 80, h: 14 };
  const ownCut = { x: 100, y: 205, w: 12, h: 12 };
  const otherCut = { x: 130, y: 190, w: 16, h: 16 };
  const [out] = layoutTags([tag], 2, [ownCut, otherCut]);
  assert.ok(!overlaps(out, otherCut) && !overlaps(out, ownCut));
  assert.ok(out.y < 190);
  assert.equal(out.x, 100);
  // Without obstacles nothing moves.
  assert.equal(layoutTags([tag], 2)[0].y, 190);
});

// Contract with the Python side: real analysis JSON written by tests/test_viewer.py.
const fixtures = (process.env.TT_ANALYSIS_FIXTURES || '').split(process.platform === 'win32' ? ';' : ':').filter(Boolean);
test('contract: trenchModel on real analysis JSON matches the reported stations', { skip: !fixtures.length && 'no fixtures (run via pytest)' }, () => {
  for (const path of fixtures) {
    const a = JSON.parse(readFileSync(path, 'utf8'));
    const m = trenchModel(a);
    assert.ok(m, `${path}: model`);
    assert.equal(m.pipes.length, a.utilities.length);
    m.centerline.forEach((c, i) => {
      const so = toStationOffset(m, c);
      close(so.station, a.geometry.profile.stations[i], 1e-6, `${path} centerline ${i}`);
      close(so.offset, 0, 1e-6, `${path} centerline offset ${i}`);
    });
    m.pipes.forEach((p, i) => {
      close(toStationOffset(m, p.axisPoint).station, a.utilities[i].station, 1e-6, `${path} ${p.id} station`);
    });
    // The fitted top outline sits at ±width_top/2 across the axis.
    for (const q of m.outline) close(Math.abs(toStationOffset(m, q).offset), a.geometry.width_top / 2, 0.02, `${path} outline`);
  }
});

test('keyboard crosshair: only for the measure tool on a focused canvas after a key press', () => {
  const on = { tool: 'measure', keyboard: true, focused: true, ready: true };
  assert.equal(crosshairVisible(on), true);
  // A mouse or touch pick focuses the canvas too, but the crosshair would cover the new measurement.
  assert.equal(crosshairVisible({ ...on, keyboard: false }), false);
  assert.equal(crosshairVisible({ ...on, focused: false }), false);
  assert.equal(crosshairVisible({ ...on, tool: null }), false);
  assert.equal(crosshairVisible({ ...on, ready: false }), false);
});

// ── springs and gestures ─────────────────────────────────────────────────────

const settle = (token, eps = 0.001) => {
  const p = springParams(token);
  let s = { x: 0, v: 0 }, t = 0, peak = 0, settled = null;
  while (t < 3) {
    s = springStep(s, 1, p, 1 / 240);
    t += 1 / 240;
    peak = Math.max(peak, s.x);
    if (settled === null && Math.abs(1 - s.x) < eps) settled = t;
    if (settled !== null && Math.abs(1 - s.x) >= eps) settled = null;
  }
  return { settled, overshoot: peak - 1 };
};

test('springParams: SwiftUI parameterisation, damping ratio = 1 − bounce', () => {
  const zeta = ({ k, c }) => c / (2 * Math.sqrt(k));
  close(zeta(springParams({ duration: 0.5, bounce: 0 })), 1, 1e-12, 'smooth critically damped');
  close(zeta(springParams({ duration: 0.35, bounce: 0.1 })), 0.9, 1e-12, 'snappy');
  close(springParams({ duration: 0.5 }).k, (2 * Math.PI / 0.5) ** 2, 1e-9);
});

test('springStep settles within 1.5 × duration; no overshoot at bounce 0, ≤ 3 % at 0.1', () => {
  for (const token of [{ duration: 0.5, bounce: 0 }, { duration: 0.6, bounce: 0 }, { duration: 0.35, bounce: 0.1 }]) {
    const r = settle(token);
    assert.ok(r.settled !== null && r.settled <= 1.5 * token.duration, `${JSON.stringify(token)} settled at ${r.settled}`);
    if (token.bounce === 0) assert.ok(r.overshoot <= 1e-9, `overshoot ${r.overshoot}`);
    else assert.ok(r.overshoot <= 0.03, `overshoot ${r.overshoot}`);
  }
  // Closed form: one long step equals many short ones (a dropped frame changes nothing).
  const p = springParams({ duration: 0.35, bounce: 0.1 });
  let a = { x: 0, v: 3 };
  for (let i = 0; i < 30; i++) a = springStep(a, 1, p, 0.01);
  const b = springStep({ x: 0, v: 3 }, 1, p, 0.3);
  close(a.x, b.x, 1e-9); close(a.v, b.v, 1e-9);
  const over = springStep({ x: 0, v: 0 }, 1, springParams({ duration: 0.5, bounce: -0.5 }), 0.2); // overdamped branch
  assert.ok(over.x > 0 && over.x < 1 && over.v > 0);
});

test('springCurve: 0 → 1, monotonic without bounce, initial slope follows v0', () => {
  const c = springCurve({ duration: 0.5, bounce: 0 });
  assert.equal(c.points[0], 0);
  assert.equal(c.points.at(-1), 1);
  for (let i = 1; i < c.points.length; i++) assert.ok(c.points[i] >= c.points[i - 1] - 1e-12, `step ${i}`);
  assert.ok(c.ms > 400 && c.ms <= 1000, `ms ${c.ms}`);
  close(c.ms, (c.points.length - 1) * 1000 / 60, 1.5);
  const fling = springCurve({ duration: 0.35, bounce: 0.1 }, 6);
  close(fling.points[1] * 60, 6, 1.2, 'slope ≈ v0 over the first sample');
  const loose = springCurve({ duration: 0.5, bounce: 0 }, 0, { eps: 0.005 });
  assert.ok(loose.ms < c.ms && loose.ms <= 620, `eps 0.005 ends sooner: ${loose.ms}`);
  assert.equal(cssLinear([0, 0.123456, 1]), 'linear(0, 0.1235, 1)');
});

test('release projection, detent choice and rubber band', () => {
  close(projectRelease(100, 1000), 100 + 499, 1e-9);
  close(projectRelease(0, -2000), -998, 1e-9);
  const d = { collapsed: 200, medium: 473, large: 760 };
  assert.equal(chooseDetent(250, 0, d), 'collapsed'); // slow drag: nearest
  assert.equal(chooseDetent(400, 0, d), 'medium');
  assert.equal(chooseDetent(650, 0, d), 'large');
  assert.equal(chooseDetent(220, 1600, d), 'large'); // fling skips medium
  assert.equal(chooseDetent(700, -1700, d), 'collapsed');
  assert.equal(chooseDetent(220, 600, d), 'medium');
  assert.equal(chooseDetent(-100, -5000, d), 'collapsed'); // clamps
  assert.equal(chooseDetent(5000, 5000, d), 'large');
  let prev = 0;
  for (let x = 1; x < 2000; x += 37) {
    const r = rubberband(x, 800);
    assert.ok(r > prev && r < 800, `monotonic and bounded at ${x}`);
    prev = r;
  }
  close(rubberband(2, 800), 0.55 * 2, 0.01);
  close(rubberband(-2, 800), -0.55 * 2, 0.01);
  assert.equal(rubberband(10, 0), 0);
});

test('velocityFromSamples uses the last window only; too few samples give 0', () => {
  assert.equal(velocityFromSamples([]), 0);
  assert.equal(velocityFromSamples([{ t: 0, y: 0 }]), 0);
  const s = [{ t: 0, y: 0 }, { t: 100, y: 0 }, { t: 150, y: 50 }, { t: 200, y: 100 }];
  close(velocityFromSamples(s, 100), 1000, 1e-9); // the pause before t=100 is outside the window
  close(velocityFromSamples(s, 60), 1000, 1e-9);
  assert.equal(velocityFromSamples([{ t: 0, y: 0 }, { t: 500, y: 100 }], 100), 0); // stale
  assert.equal(easeOutCubic(0), 0);
  assert.equal(easeOutCubic(1), 1);
  assert.ok(easeOutCubic(0.5) > 0.5);
});

// ── figures with ± ───────────────────────────────────────────────────────────

const sp = (s) => s.replace(/[  ]/g, ' ');

test('fmtPm rounds up and switches mm → cm; other units', () => {
  assert.equal(sp(fmtPm(0.0421)), '± 43 mm');
  assert.equal(sp(fmtPm(0.042)), '± 42 mm');
  assert.equal(sp(fmtPm(0.0004)), '± 1 mm');
  assert.equal(sp(fmtPm(0.0999)), '± 100 mm');
  assert.equal(sp(fmtPm(0.1)), '± 10 cm');
  assert.equal(sp(fmtPm(0.111)), '± 12 cm');
  assert.equal(sp(fmtPm(1.13, 'm3')), '± 1.2 m³');
  assert.equal(sp(fmtPm(1.2, 'deg')), '± 2°');
  assert.equal(sp(fmtPm(0.31, '%')), '± 0.4 %');
  assert.equal(fmtPm(null), '');
  assert.equal(fmtPm(0), '');
});

test('figure decimals never finer than the ±; aria spells units out', () => {
  assert.equal(figureDecimals(0.008), 3);
  assert.equal(figureDecimals(0.042), 2);
  assert.equal(figureDecimals(0.12), 1);
  assert.equal(figureDecimals(null), 2);
  const f = fmtFigure(1.6433, 0.042);
  assert.equal(sp(f.text), '1.64 m ± 42 mm');
  assert.equal(sp(f.value), '1.64 m');
  assert.equal(f.aria, '1.64 metres, plus or minus 42 millimetres');
  assert.equal(sp(fmtFigure(1.6433, 0.15).text), '1.6 m ± 15 cm');
  assert.equal(sp(fmtFigure(1.6433, 0.004).value), '1.643 m');
  assert.equal(sp(fmtFigure(17.9972, 1.13, 'm3').text), '18 m³ ± 1.2 m³');
  assert.equal(sp(fmtFigure(17.9972, 0.53, 'm3').text), '18.0 m³ ± 0.6 m³');
  assert.equal(sp(fmtFigure(89.95, 2.3, 'deg').text), '90° ± 3°');
  assert.equal(fmtFigure(89.95, 2.3, 'deg').aria, '90 degrees, plus or minus 3 degrees');
  assert.equal(fmtFigure(NaN, 0.04).value, '—');
  assert.equal(sp(fmtFigure(2.4, null).text), '2.40 m');
});

test('chips are one decimal coarser than the figure; dates; pipe names without ids', () => {
  assert.equal(sp(fmtChip(10.0002, 0.043, 'long')), '10.0 m long');
  assert.equal(sp(fmtChip(1.6433, 0.043, 'deep')), '1.6 m deep');
  assert.equal(sp(fmtChip(1.6433, 0.15, 'deep')), '2 m deep');
  assert.equal(sp(fmtChip(1.2, null, 'wide')), '1.2 m wide');
  assert.equal(fmtChip(NaN, 0.04, 'wide'), '');
  assert.equal(fmtDate('2026-11-06T12:00:00'), '6 Nov 2026');
  assert.equal(fmtDate('2026-09-30T12:00:00'), '30 Sep 2026');
  assert.equal(fmtDate('nope'), '');
  const a = { diameterMm: 110.2, station: 3.24 }, b = { diameterMm: 109.8, station: 7.06 }, c = { diameterMm: 159.75, station: 5 };
  assert.equal(pipeName(c, [a, b, c]), 'DN 160');
  assert.equal(sp(pipeName(a, [a, b, c])), 'DN 110 at 3.2 m');
  assert.equal(sp(pipeName(b, [a, b, c])), 'DN 110 at 7.1 m');
  assert.equal(pipeName(null), '');
});

test('QA badge and card facts for every status', () => {
  const done = (qa_counts, extra = {}) => ({ status: 'done', name: 'Demo', created_at: '2026-11-06T12:00:00', qa_status: 'warn',
    metrics: { length_m: 10.0002, depth_max_m: 1.6433, width_bottom_m: 1.2, utilities: 2, qa_counts, ...extra } });
  assert.deepEqual(qaBadge(done({ pass: 12, warn: 0, fail: 0 })), { status: 'pass', text: 'Pass' });
  assert.deepEqual(qaBadge(done({ pass: 11, warn: 1, fail: 0 })), { status: 'warn', text: '1 warning' });
  assert.deepEqual(qaBadge(done({ pass: 9, warn: 3, fail: 0 })), { status: 'warn', text: '3 warnings' });
  assert.deepEqual(qaBadge(done({ pass: 9, warn: 3, fail: 1 })), { status: 'fail', text: '1 failed' });
  assert.deepEqual(qaBadge(done({ pass: 9, warn: 0, fail: 2 })), { status: 'fail', text: '2 failed' });
  assert.deepEqual(qaBadge({ status: 'processing' }), { status: 'busy', text: 'Analysing' });
  assert.deepEqual(qaBadge({ status: 'queued' }), { status: 'busy', text: 'Queued' });
  assert.deepEqual(qaBadge({ status: 'failed' }), { status: 'failed', text: 'Analysis failed' });
  // Old summaries without counts: from the analysis, else from qa_status.
  const old = { status: 'done', qa_status: 'warn', metrics: { length_m: 8 } };
  assert.deepEqual(qaBadge(old, { qa: [{ status: 'warn' }, { status: 'warn' }, { status: 'pass' }] }), { status: 'warn', text: '2 warnings' });
  assert.deepEqual(qaBadge(old), { status: 'warn', text: 'Warning' });
  assert.deepEqual(qaBadge({ status: 'done', qa_status: 'pass' }), { status: 'pass', text: 'Pass' });

  const f = cardFacts(done({ pass: 11, warn: 1, fail: 0 }));
  assert.equal(f.name, 'Demo');
  assert.equal(f.footnote, '6 Nov 2026 · 2 pipes');
  assert.deepEqual(f.chips.map(sp), ['10.0 m long', '1.6 m deep', '1.2 m wide']);
  assert.equal(f.badge.text, '1 warning');
  assert.equal(cardFacts(done({ pass: 1, warn: 0, fail: 0 }, { utilities: 1 })).footnote, '6 Nov 2026 · 1 pipe');
  assert.equal(cardFacts(done({ pass: 1, warn: 0, fail: 0 }, { utilities: 0 })).footnote, '6 Nov 2026 · No pipes');
  assert.equal(cardFacts(done({ pass: 1, warn: 1, fail: 1 }, { utilities: 0, pipe_fitting_skipped: true })).footnote,
    '6 Nov 2026 · Pipe fitting skipped');
  const busy = cardFacts({ status: 'processing', name: 'Up', created_at: '2026-11-06T12:00:00', metrics: null });
  assert.deepEqual(busy.chips, []);
  assert.equal(busy.footnote, '6 Nov 2026');
  // A summary without max depth: the chip comes from the analysis when it is known.
  const noMax = { ...done({ pass: 1, warn: 0, fail: 0 }), metrics: { length_m: 10, width_bottom_m: 1.2, utilities: 0 } };
  assert.equal(cardFacts(noMax).chips.length, 2);
  assert.equal(cardFacts(noMax, { geometry: { depth_max: 1.64 }, cloud: { density_pts_m2: 1130 } }).chips.length, 3);
});

// ── uncertainty ──────────────────────────────────────────────────────────────

const demoAnalysis = () => ({
  cloud: { density_pts_m2: 1130.0067, spacing_m: 0.1308 },
  geometry: { length: 10.0002, width_top: 1.2, width_bottom: 1.2, depth_mean: 1.4998, depth_max: 1.6433, volume: 17.9972, floor_roughness: 0.0004 },
  utilities: [
    { id: 'U1', diameter_mm: 110.2, rmse: 0.002956, cover: 1.39 },
    { id: 'U2', diameter_mm: 159.8, rmse: 0.0029, cover: 1.34, uncertainty: { cover_m: 0.02 } },
  ],
});

test('uncertaintyOf: provisional placeholder matches the documented basic-demo numbers', () => {
  const a = demoAnalysis();
  const mm = (k, id) => uncertaintyOf(a, k, id).m * 1000;
  close(mm('length'), 42, 1, 'length');
  close(mm('depthMax'), 42, 1, 'depth');
  close(mm('widthBottom'), 42, 1, 'width');
  close(mm('distance'), 42, 1, 'distance');
  close(mm('pipe.diameter', 'U1'), 12, 1, 'diameter');
  close(mm('pipe.cover', 'U1'), 31, 1, 'cover');
  assert.equal(uncertaintyOf(a, 'length').provisional, true);
  assert.equal(sp(fmtPm(uncertaintyOf(a, 'pipe.cover', 'U1').m)), '± 31 mm');
  const inv = uncertaintyOf(a, 'pipe.invert', 'U1').m;
  close(inv, Math.hypot(uncertaintyOf(a, 'pipe.cover', 'U1').m, uncertaintyOf(a, 'pipe.diameter', 'U1').m), 1e-12);
  assert.ok(uncertaintyOf(a, 'volume').m > 0.5 && uncertaintyOf(a, 'volume').m < 2, 'volume');
  assert.ok(uncertaintyOf(a, 'slope').m > 0 && uncertaintyOf(a, 'wallAngle').m > 1);
});

test('uncertaintyOf: explicit values win; placeholder grows with spacing, roughness and rmse; floor 5 mm; null without data', () => {
  const a = demoAnalysis();
  assert.deepEqual(uncertaintyOf(a, 'pipe.cover', 'U2'), { m: 0.02, provisional: false });
  assert.deepEqual(uncertaintyOf({ ...a, uncertainty: { length_m: 0.01 } }, 'length'), { m: 0.01, provisional: false });
  const sparse = { ...a, cloud: { density_pts_m2: 200 } };
  assert.ok(uncertaintyOf(sparse, 'depthMax').m > uncertaintyOf(a, 'depthMax').m);
  const rough = { ...a, geometry: { ...a.geometry, floor_roughness: 0.03 } };
  assert.ok(uncertaintyOf(rough, 'depthMax').m > uncertaintyOf(a, 'depthMax').m);
  const noisyPipe = { ...a, utilities: [{ id: 'U1', rmse: 0.01 }] };
  assert.ok(uncertaintyOf(noisyPipe, 'pipe.diameter', 'U1').m > uncertaintyOf(a, 'pipe.diameter', 'U1').m);
  const dense = { ...a, cloud: { density_pts_m2: 1e7 }, geometry: { ...a.geometry, floor_roughness: 0 } };
  close(uncertaintyOf(dense, 'depthMax').m, 2 * Math.SQRT2 * 0.005, 1e-12, 'σ floor 5 mm');
  assert.equal(uncertaintyOf(null, 'length'), null);
  assert.equal(uncertaintyOf({ geometry: {} }, 'length'), null);
  assert.equal(uncertaintyOf(a, 'pipe.cover', 'nope'), null);
  assert.equal(uncertaintyOf(a, 'unknownKey'), null);
  // Fallback to spacing when density is missing.
  assert.ok(uncertaintyOf({ ...a, cloud: { spacing_m: 0.03 } }, 'length').m > 0);
});

// ── cloud preparation ────────────────────────────────────────────────────────

test('assignPipes / prepareCloud: runs contiguous by label then pipe, pipe points assigned by reach', () => {
  const an = syntheticAnalysis();
  an.utilities = an.utilities.slice(0, 2);
  const m = trenchModel(an);
  const pts = [], labels = [];
  const add = (p, l) => { pts.push(...p); labels.push(l); };
  add(at(-1, 0.25, -3.2 + 0.05), 4); // on U1's surface → pipe 0
  add(at(2, 0.3, -2.5 + 0.08), 4); // on U2 (crossing at station 7) → pipe 1
  add(at(-4, -0.5, -2.0), 4); // far from both → -1
  add(at(0, 0, -3.3), 3);
  add(at(1, 0.6, -2.5), 2);
  add(at(3, 0.25, -3.2 + 0.055 + 0.03), 4); // within radius + 5 cm → pipe 0
  add(at(0, 0, -1.8), 1);
  const cloud = { n: labels.length, positions: new Float32Array(pts), labels: new Uint8Array(labels), rgb: null };
  const direct = assignPipes(cloud.positions, cloud.labels, m, [0, 0, 0]);
  assert.deepEqual(Array.from(direct), [0, 1, -1, -1, -1, 0, -1]);
  const p = prepareCloud(cloud, m);
  assert.deepEqual(p.centre, m.origin);
  assert.deepEqual(p.runs.map((r) => r.key), ['1', '2', '3', '4', '4:0', '4:1']);
  let next = 0;
  for (const r of p.runs) { assert.equal(r.start, next); next += r.count; }
  assert.equal(next, p.n);
  assert.deepEqual(Array.from(p.labels), [1, 2, 3, 4, 4, 4, 4]);
  assert.deepEqual(Array.from(p.pipe), [-1, -1, -1, -1, 0, 0, 1]);
  assert.deepEqual(p.counts, { 1: 1, 2: 1, 3: 1, 4: 4 });
  // Positions are centred on the frame origin and the station of the floor point survives.
  close(p.positions[2 * 3 + 2], -3.3 - m.origin[2], 1e-5);
  close(p.so.station[2], 5, 1e-4);
  close(p.heightRange[0] - p.zRange[0], m.origin[2], 1e-6);
  assert.ok(p.fit.points.length % 3 === 0 && p.fit.radius > 0);
  // Without a trench model there are no pipes, no stations, and the centre is the robust middle.
  const q = prepareCloud(cloud, null);
  assert.equal(q.so, null);
  assert.ok(q.pipe.every((x) => x === -1));
  assert.deepEqual(q.runs.map((r) => r.key), ['1', '2', '3', '4']);
});

test('sampleCurve follows the curve WAAPI plays (same samples) and ends at rest', () => {
  const c = springCurve({ duration: 0.35, bounce: 0.1 }, 0, { eps: 0.004 });
  assert.deepEqual(sampleCurve(c.points, c.ms, 0), { x: 0, v: sampleCurve(c.points, c.ms, 0).v });
  assert.deepEqual(sampleCurve(c.points, c.ms, c.ms), { x: 1, v: 0 });
  // At sample instants it returns the sample itself.
  const i = 5;
  close(sampleCurve(c.points, c.ms, (i / (c.points.length - 1)) * c.ms).x, c.points[i], 1e-9);
  // Velocity is the slope between samples: positive early on.
  assert.ok(sampleCurve(c.points, c.ms, 30).v > 0);
  assert.deepEqual(sampleCurve([], 0, 10), { x: 1, v: 0 });
});

test('routes: scan and pipe detail round-trip; junk is the Scans list', () => {
  assert.deepEqual(parseRoute('#abcdef0123'), { scanId: 'abcdef0123', pipeId: null });
  assert.deepEqual(parseRoute('#abcdef0123/pipe/U1'), { scanId: 'abcdef0123', pipeId: 'U1' });
  for (const junk of ['', '#', '#xyz', '#ABCDEF0123', '#abcdef0123/pipe/', '#abcdef0123/other/U1', '#abcdef0123/pipe/<b>']) {
    assert.deepEqual(parseRoute(junk), { scanId: null, pipeId: null }, junk);
  }
  assert.equal(routeHash({ scanId: 'abcdef0123' }), '#abcdef0123');
  assert.equal(routeHash({ scanId: 'abcdef0123', pipeId: 'U 2' }), '#abcdef0123/pipe/U%202');
  assert.deepEqual(parseRoute(routeHash({ scanId: 'abcdef0123', pipeId: 'U 2' })), { scanId: 'abcdef0123', pipeId: 'U 2' });
  assert.equal(routeHash({ scanId: 'nope' }), '');
  assert.equal(routeHash({}), '');
});

test('sheet detents: header + safe area, 56 %, below the top controls; always ordered', () => {
  assert.deepEqual(sheetDetents({ viewportH: 844, safeTop: 47, safeBottom: 34, head: 166 }), { collapsed: 200, medium: 473, large: 737 });
  for (const [h, head] of [[320, 260], [500, 400], [1000, 120]]) {
    const d = sheetDetents({ viewportH: h, safeTop: 20, safeBottom: 20, head });
    assert.ok(d.collapsed <= d.medium && d.medium <= d.large, JSON.stringify(d));
  }
});

test('card ↔ full screen: cover scale and transform map the area onto the card', () => {
  assert.equal(coverScale(16, 10, 390, 844), 84.4);
  assert.equal(coverScale(390, 844, 358, 224), Math.max(358 / 390, 224 / 844));
  const R = { x: 0, y: 0, w: 390, h: 844 }, K = { x: 16, y: 120, w: 358, h: 224 };
  const s = coverScale(R.w, R.h, K.w, K.h);
  const t = coverTransform(R, R, K, s);
  // The centre of the area lands on the centre of the card.
  close(t.x + s * (R.w / 2), K.x + K.w / 2, 1e-9);
  close(t.y + s * (R.h / 2), K.y + K.h / 2, 1e-9);
  // Identity when the area already is the card.
  assert.deepEqual(coverTransform(K, K, K, 1), { x: 0, y: 0, s: 1 });
  assert.equal(insetClip(K, 390, 844, 12), 'inset(120px 16px 500px 16px round 12px)');
});

test('import sentence lists formats best first and the size in plain units', () => {
  assert.equal(importSentence({ formats: ['.xyz', '.txt', '.csv', '.pts', '.ply', '.las', '.laz', '.obj'], max_upload_mb: 2048 }),
    'PLY, LAS, LAZ, OBJ, XYZ, TXT, CSV or PTS, up to 2\u00a0GB.');
  assert.equal(importSentence({ formats: ['.xyz'], max_upload_mb: 500 }), 'XYZ, up to 500\u00a0MB.');
  assert.equal(importSentence({ formats: ['.ply', '.foo'], max_upload_mb: 1536 }), 'PLY or FOO, up to 1.5\u00a0GB.');
  assert.match(importSentence(null), /^PLY, .* or PTS, up to 2\u00a0GB\.$/);
  assert.equal(thumbKey({ id: 'abcdef0123', created_at: 'T' }, 'dark'), 'abcdef0123|T|dark|t5');
  assert.equal(thumbKey({ id: 'abcdef0123', created_at: 'T' }, 'whatever'), 'abcdef0123|T|light|t5');
});

test('header figures: Length, Max depth, Width with ± from the analysis, else the summary', () => {
  const analysis = {
    cloud: { density_pts_m2: 1130, spacing_m: 0.13 },
    geometry: { length: 10.0002, depth_max: 1.6433, width_bottom: 1.2, depth_mean: 1.5, floor_roughness: 0.0004 },
  };
  const sp = (t) => t.replace(/\s/g, ' ');
  const f = headerFigures(analysis);
  assert.deepEqual(f.map((x) => x.label), ['Length', 'Max depth', 'Width']);
  assert.equal(sp(f[0].text), '10.00 m');
  assert.equal(sp(f[0].pm), '± 43 mm');
  assert.equal(sp(f[1].text), '1.64 m');
  assert.match(sp(f[1].aria), /^Max depth: 1\.64 metres, plus or minus 4\d millimetres$/);
  assert.equal(sp(f[1].format(0.5)), '0.50 m');
  const fromSummary = headerFigures(null, { metrics: { length_m: 7.25, depth_max_m: 1.1, width_bottom_m: 0.6 } });
  assert.equal(sp(fromSummary[0].text), '7.25 m');
  assert.equal(fromSummary[0].pm, '');
  assert.equal(headerFigures(null, null)[2].text, '—');
});

test('legend: classes present, then pipes by station; height ramp ends; scan colours', () => {
  const pipes = [
    { id: 'U2', diameterMm: 160, radius: 0.08, station: 7, color: PIPE_COLORS[1] },
    { id: 'U1', diameterMm: 110, radius: 0.055, station: 3, color: PIPE_COLORS[0] },
  ];
  const l = legendItems({ counts: { 1: 10, 2: 5, 3: 7, 4: 2, 5: 1 }, pipes });
  assert.deepEqual(l.items.map((i) => i.label), ['Floor', 'Walls', 'Ground', 'DN 110', 'DN 160']);
  assert.equal(l.items[3].color, PIPE_COLORS[0]);
  assert.deepEqual(legendItems({ counts: { 1: 3 }, pipes: [] }).items.map((i) => i.label), ['Ground']);
  assert.deepEqual(legendItems({ mode: 'height', heightRange: [-1.5, 0.25], offsetZ: 100 }), { kind: 'ramp', lo: '98.50 m', hi: '100.25 m' });
  assert.deepEqual(legendItems({ mode: 'rgb' }), { kind: 'text', text: 'Scan colours' });
});
