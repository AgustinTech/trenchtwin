// Unit tests for the viewer's pure logic (src/trenchtwin/viewer/js/core.js).
// Run: node --test tests/viewer/   (pytest runs them via tests/test_viewer.py)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import {
  LABELS, MEASURE_HEX, PIPE_COLORS,
  adaptiveHalfThickness, apiErrorMessage, classColors, crosshairVisible, fileSuffix, fmtCm, fmtInt, fmtM, fmtQaValue,
  fromStationOffset, groupByLabel, heightColors, hexToRgb, interpProfile, layoutTags, measureBetween,
  niceStep, parsePointBuffer, pipeSectionEllipse, profileAt, qaSummary, rampColor, robustRange,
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
  assert.deepEqual(Array.from(classColors(new Uint8Array([4, 99]))), [255, 159, 10, 142, 142, 147]);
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

test('pipe overlay colours stay distinct from point classes, the measure colour and each other', () => {
  // A pipe drawn in (almost) the colour of Noise or Utility points, or of the
  // measuring tool, would be misread; ΔE76 ≥ 35 is a clearly visible difference.
  const reserved = [...LABELS.map((l) => l.hex), MEASURE_HEX];
  for (const c of PIPE_COLORS) {
    for (const r of reserved) assert.ok(deltaE(c, r) >= 35, `${c} vs reserved ${r}: ΔE ${deltaE(c, r).toFixed(0)}`);
  }
  PIPE_COLORS.forEach((a, i) => PIPE_COLORS.slice(i + 1).forEach((b) => assert.ok(deltaE(a, b) >= 30, `${a} vs ${b}`)));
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
