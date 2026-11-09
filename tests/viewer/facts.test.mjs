// Unit tests for the sheet panels' pure logic (src/trenchtwin/viewer/js/facts.js).
// Run: node --test tests/viewer/   (pytest runs them via tests/test_viewer.py)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import { trenchModel } from '../../src/trenchtwin/viewer/js/core.js';
import {
  checkConcernsPipe, checkRows, defaultStation, directionWords, floorAlignmentNeedsReview,
  floorEvidence, floorEvidenceAt, keyStep, nextFloorGap,
  offsetWords, pipeAnnouncement,
  pipeClearance, pipeFacts, pipeRow, planTransform, sectionSummary, sectionValues, sliceFootnote,
  stationValueText, stepStation, trenchRows,
} from '../../src/trenchtwin/viewer/js/facts.js';

const close = (a, b, tol, msg) => assert.ok(Math.abs(a - b) <= tol, `${msg ?? ''} ${a} vs ${b} (±${tol})`);
const plain = (s) => String(s).replace(/[  ]/g, ' ');

// A 10 m trench at 17° yaw, frame origin at its centre; two pipes along it
// (U1 left of the axis, U2 right) and one crossing (U3), with QA checks as the
// pipeline writes them.
function analysisAt(yawDeg = 17, utilities = null) {
  const yaw = (yawDeg * Math.PI) / 180;
  const U = [Math.cos(yaw), Math.sin(yaw), 0];
  const V = [-Math.sin(yaw), Math.cos(yaw), 0];
  const O = [13.7, -23.0, -1.8];
  const at = (s, o, z) => [O[0] + U[0] * s + V[0] * o, O[1] + U[1] * s + V[1] * o, z];
  const stations = Array.from({ length: 41 }, (_, i) => i * 0.25);
  return {
    frame: { origin_local: O, u: U, v: V, w: [0, 0, 1] },
    cloud: { n_points: 225994, density_pts_m2: 1130, spacing_m: 0.13, crs: null },
    geometry: {
      length: 10, width_top: 1.2, width_bottom: 1.0, depth_mean: 1.5, depth_min: 1.36, depth_max: 1.64,
      volume: 18, floor_slope_pct: 0.4, floor_roughness: 0.0004, wall_angle_left_deg: 88.2, wall_angle_right_deg: 86.9,
      floor_coverage: 0.902,
      centerline_local: stations.map((s) => at(s - 5, 0, -3.3)),
      outline_local: [at(-5, -0.6, -1.8), at(5, -0.6, -1.8), at(5, 0.6, -1.8), at(-5, 0.6, -1.8), at(-5, -0.6, -1.8)],
      profile: {
        stations, ground_z: stations.map(() => -1.8), floor_z: stations.map(() => -3.3),
        depth: stations.map(() => 1.5), width_top: stations.map(() => 1.2), width_bottom: stations.map(() => 1.0),
      },
    },
    utilities: utilities ?? [
      { id: 'U1', axis_point_local: at(0, 0.25, -3.2), direction: U, radius: 0.055, diameter_mm: 110, station: 5,
        visible_length: 10, cover: 1.39, crossing_angle_deg: 0.4, rmse: 0.003, inliers: 2023, confidence: 0.911 },
      { id: 'U2', axis_point_local: at(0, -0.3, -3.2), direction: U, radius: 0.08, diameter_mm: 160, station: 5,
        visible_length: 10, cover: 1.34, crossing_angle_deg: 0.2, rmse: 0.0029, inliers: 2885, confidence: 0.912 },
      { id: 'U3', axis_point_local: at(2, 0.004, -2.5), direction: V, radius: 0.05, diameter_mm: 100, station: 7,
        visible_length: 1.2, cover: 0.55, crossing_angle_deg: 63.4, rmse: 0.004, inliers: 300, confidence: 0.6 },
    ],
    qa: [
      { id: 'points.count', title: 'Point count', status: 'pass', value: 225994, limit: '≥ 1000', unit: 'pts', message: 'OK' },
      { id: 'safety.shoring', title: 'Shoring required', status: 'warn', value: 1.6433, limit: '≤ 1.30 m with vertical walls', unit: 'm', message: 'Depth 1.64 m with near-vertical walls: shoring required.' },
      { id: 'utilities.detected', title: 'Utilities detected', status: 'pass', value: 3, limit: 'informational', unit: 'count', message: '3 utility/utilities detected.' },
      { id: 'utility.U1.cover', title: 'U1 cover', status: 'pass', value: 1.39, limit: '≥ 0.60 m', unit: 'm', message: 'OK' },
      { id: 'utility.U3.cover', title: 'U3 cover', status: 'fail', value: 0.55, limit: '≥ 0.60 m', unit: 'm', message: 'U3 cover 0.55 m < min.' },
      { id: 'utility.U1-U2.clearance', title: 'U1–U2 clearance', status: 'pass', value: 0.4155, limit: '≥ 0.20 m', unit: 'm', message: 'OK' },
      { id: 'utility.U1-U3.clearance', title: 'U1–U3 clearance', status: 'pass', value: 0.62, limit: '≥ 0.20 m', unit: 'm', message: 'OK' },
      { id: 'utility.U2-U3.clearance', title: 'U2–U3 clearance', status: 'warn', value: 0.12, limit: '≥ 0.20 m', unit: 'm', message: 'Clearance 0.12 m < min.' },
    ],
    warnings: ['Pipe U3 is only partly visible.'],
  };
}

/** Every string a facts object would put on screen. */
function strings(x) {
  if (x == null) return [];
  if (typeof x === 'string') return [x];
  if (Array.isArray(x)) return x.flatMap(strings);
  if (typeof x === 'object') return Object.entries(x).filter(([k]) => k !== 'id' && k !== 'color').flatMap(([, v]) => strings(v));
  return [];
}

test('offset words: sides of the axis and the 1 cm centreline threshold', () => {
  assert.equal(offsetWords(0), 'On the centreline');
  assert.equal(offsetWords(0.0099), 'On the centreline');
  assert.equal(offsetWords(-0.0099), 'On the centreline');
  assert.equal(plain(offsetWords(0.01)), '0.01 m left');
  assert.equal(plain(offsetWords(0.254)), '0.25 m left');
  assert.equal(plain(offsetWords(-0.12)), '0.12 m right');
  assert.equal(offsetWords(NaN), '—');
});

test('direction words: along below 20°, crossing from 20°', () => {
  assert.equal(directionWords(0), 'Along the trench');
  assert.equal(directionWords(19.9), 'Along the trench');
  assert.equal(directionWords(20), 'Crosses at 20°');
  assert.equal(directionWords(63.4), 'Crosses at 63°');
  assert.equal(directionWords(null), '');
});

test('pipe page: title, figures with ±, invert = cover + diameter', () => {
  const a = analysisAt();
  const m = trenchModel(a);
  const f = pipeFacts(m, a, 'U1');
  assert.equal(f.title, 'DN 110 pipe');
  assert.deepEqual(f.figures.map((x) => x.label), ['Diameter', 'Cover', 'Invert depth']);
  for (const x of f.figures) assert.match(x.pm, /^±\s\d/, `${x.label} has a ±`);
  assert.equal(plain(f.figures[0].value), '110 mm');
  // Cover 1.39 + outside diameter 0.110 = invert 1.50 (decimals follow the ±).
  assert.equal(plain(f.figures[2].value), '1.50 m');
  assert.match(f.figures[0].aria, /^Diameter: 110 millimetres, plus or minus \d+ millimetres$/);
  assert.equal(plain(f.line), 'Station 5.00 m · Along the trench');
  const rows = Object.fromEntries(f.rows.map((r) => [r.label, r]));
  assert.equal(plain(rows['Offset from centreline'].value), '0.25 m left');
  assert.match(rows['Offset from centreline'].pm, /^±/);
  assert.equal(rows.Direction.value, 'Along the trench');
  assert.equal(plain(rows['Visible length'].value), '10.0 m');
  assert.equal(plain(rows['Fit error'].value), '3 mm');
  assert.equal(plain(rows.Points.value), '2 023');
  assert.equal(plain(rows.Confidence.value), '91 %');
  for (const label of ['Station', 'Direction', 'Fit error', 'Points', 'Confidence', 'Clearance']) assert.equal(rows[label].pm, '', label);
  assert.equal(pipeFacts(m, a, 'nope'), null);
  assert.match(pipeAnnouncement(f), /^DN 110 pipe: cover 1\.39 metres, at station 5\.00 metres\.$/);
});

test('pipe page: right side, crossing direction and the centreline', () => {
  const a = analysisAt();
  const m = trenchModel(a);
  const u2 = Object.fromEntries(pipeFacts(m, a, 'U2').rows.map((r) => [r.label, r]));
  assert.equal(plain(u2['Offset from centreline'].value), '0.30 m right');
  const u3 = pipeFacts(m, a, 'U3');
  const r3 = Object.fromEntries(u3.rows.map((r) => [r.label, r]));
  assert.equal(r3.Direction.value, 'Crosses at 63°');
  assert.equal(r3['Offset from centreline'].value, 'On the centreline');
  assert.equal(r3['Offset from centreline'].pm, '', 'no ± on "On the centreline"');
  assert.equal(plain(u3.line), 'Station 7.00 m · Crosses at 63°');
});

test('clearance: nearest pipe from the QA pair checks, hidden with one pipe', () => {
  const a = analysisAt();
  const m = trenchModel(a);
  // U2 pairs: U1 0.42 m, U3 0.12 m → U3 (DN 100) is nearest.
  const c = pipeClearance(m, a, 'U2');
  close(c.m, 0.12, 1e-9);
  assert.equal(c.other.id, 'U3');
  const rows = Object.fromEntries(pipeFacts(m, a, 'U1').rows.map((r) => [r.label, r]));
  assert.equal(plain(rows.Clearance.value), '0.42 m to DN 160');
  const one = analysisAt(17, [analysisAt().utilities[0]]);
  const f = pipeFacts(trenchModel(one), one, 'U1');
  assert.ok(!f.rows.some((r) => r.label === 'Clearance'));
});

test('pipe checks: own checks and pairs that include the pipe, worst first', () => {
  const a = analysisAt();
  const m = trenchModel(a);
  assert.ok(checkConcernsPipe('utility.U1.cover', 'U1', m));
  assert.ok(checkConcernsPipe('utility.U1-U2.clearance', 'U2', m));
  assert.ok(!checkConcernsPipe('utility.U1-U3.clearance', 'U2', m));
  assert.ok(!checkConcernsPipe('utility.U12.cover', 'U1', m));
  const f = pipeFacts(m, a, 'U3');
  assert.deepEqual(f.checks.map((c) => c.status), ['fail', 'warn', 'pass']);
  assert.deepEqual(f.checks.map((c) => c.title), ['DN 100 cover', 'Clearance DN 160 to DN 100', 'Clearance DN 110 to DN 100']);
});

test('checks: worst first, a word for every status, plain titles without ids', () => {
  const a = analysisAt();
  const c = checkRows(a);
  assert.deepEqual(c.rows.map((r) => r.status), ['fail', 'warn', 'warn', 'pass', 'pass', 'pass', 'pass', 'pass']);
  assert.deepEqual([...new Set(c.rows.map((r) => r.word))], ['Failed', 'Warning', 'Pass']);
  assert.equal(c.summary, '5 passed · 2 warnings · 1 failed');
  assert.equal(c.overall, 'fail');
  const first = c.rows[0];
  assert.equal(first.title, 'DN 100 cover');
  assert.equal(plain(first.sub), 'Limit ≥ 0.60 m · DN 100 cover 0.55 m < min.');
  assert.equal(plain(first.value), '0.55 m');
  const shoring = c.rows.find((r) => r.id === 'safety.shoring');
  assert.equal(shoring.sub, 'Limit ≤ 1.30 m with vertical walls · Depth 1.64 m with near-vertical walls: shoring required.');
  const pipes = c.rows.find((r) => r.id === 'utilities.detected');
  assert.equal(pipes.title, 'Pipes found');
  assert.equal(pipes.sub, '', 'no "informational" limit and no clumsy count message');
  assert.equal(pipes.value, '3');
  assert.equal(c.rows.find((r) => r.id === 'points.count').sub, 'Limit ≥ 1000', '"OK" is not shown');
  assert.deepEqual(c.notes, ['Pipe DN 100 is only partly visible.']);
  for (const s of strings(c)) assert.ok(!/\bU\d+\b/.test(s), `internal id in "${s}"`);
  assert.deepEqual(checkRows(null), { summary: '', counts: { pass: 0, warn: 0, fail: 0 }, overall: 'pass', rows: [], notes: [] });
  assert.equal(checkRows({ qa: [{ id: 'x', title: 'X', status: 'warn' }] }).summary, '1 warning');
  // One spacing for percentages, whatever the limit string says.
  const cov = checkRows({ qa: [{ id: 'floor.coverage', title: 'Floor coverage', status: 'pass', value: 90.2, unit: '%', limit: '≥ 90%', message: 'OK' }] });
  assert.equal(plain(cov.rows[0].sub), 'Limit ≥ 90 %');
});

test('checks distinguish skipped pipe fitting from a completed search', () => {
  const c = checkRows({ qa: [{ id: 'utilities.detected', title: 'Utility detection', status: 'warn',
    value: null, limit: 'informational', message: 'Pipe fitting was skipped.' }] });
  assert.equal(c.rows[0].title, 'Pipe fitting');
  assert.equal(c.rows[0].sub, 'Pipe fitting was skipped.');
});

test('floor evidence marks gaps from observations even when the profile has an interpolated height', () => {
  const analysis = { geometry: { profile: {
    stations: [0, 1, 3, 4, 6], floor_z: [-1.1, -1.1, -1.15, -1.2, -1.2],
    floor_observed: [true, false, false, true, false],
  } } };
  const evidence = floorEvidence(analysis);
  assert.deepEqual(evidence, [
    { from: 0, to: 0.5, status: 'observed' },
    { from: 0.5, to: 3.5, status: 'recapture' },
    { from: 3.5, to: 5, status: 'observed' },
    { from: 5, to: 6, status: 'recapture' },
  ]);
  assert.equal(floorEvidenceAt(evidence, 3.5), 'observed');
  assert.equal(floorEvidenceAt(evidence, 6), 'recapture');
  assert.equal(floorEvidenceAt(evidence, NaN), null);
  assert.equal(nextFloorGap(evidence, 3), 5.5);
  assert.equal(nextFloorGap(evidence, 6), 2);
  assert.equal(nextFloorGap([], 0), null);
});

test('floor evidence reserves review for approximate alignment and leaves old scans unclassified', () => {
  const profile = { stations: [0, 1, 2], floor_observed: [true, false, true] };
  const analysis = { geometry: { profile }, qa: [{ id: 'geometry.footprint', status: 'fail' }] };
  assert.deepEqual(floorEvidence(analysis).map((run) => run.status), ['review', 'recapture', 'review']);
  assert.equal(floorAlignmentNeedsReview({ qa: [{ id: 'geometry.straight_axis', status: 'warn' }] }), true);
  assert.equal(floorAlignmentNeedsReview({ qa: [{ id: 'geometry.straight_axis', status: 'pass' }] }), false);
  assert.deepEqual(floorEvidence({ geometry: { profile: { stations: [0, 1, 2] } } }), []);
  assert.deepEqual(floorEvidence({ geometry: { profile: { ...profile, floor_observed: [true, true] } } }), []);
  assert.deepEqual(floorEvidence({ geometry: { profile: { ...profile, stations: [0, 2, 1] } } }), []);
});

test('trench rows carry ± exactly on measured figures', () => {
  const a = analysisAt();
  const rows = trenchRows({ n_points: 225994, crs: null }, a, trenchModel(a));
  const by = Object.fromEntries(rows.map((r) => [r.label, r]));
  assert.deepEqual(rows.map((r) => r.label), [
    'Length', 'Max depth', 'Mean depth', 'Top width', 'Bottom width', 'Volume', 'Floor slope', 'Wall angles',
    'Floor coverage', 'Points', 'Point density', 'Coordinates',
  ]);
  for (const l of ['Length', 'Max depth', 'Mean depth', 'Top width', 'Bottom width', 'Volume', 'Floor slope', 'Wall angles']) {
    assert.match(by[l].pm, /^±\s/, `${l} has a ±`);
  }
  for (const l of ['Floor coverage', 'Points', 'Point density', 'Coordinates']) assert.equal(by[l].pm, '', `${l} has no ±`);
  assert.equal(plain(by['Mean depth'].sub), 'Range 1.36–1.64 m');
  assert.match(plain(by.Volume.value), /^18(\.0)? m³$/);
  assert.equal(plain(by['Wall angles'].value), '88° left · 87° right');
  assert.equal(plain(by['Floor coverage'].value), '90 %');
  assert.equal(plain(by.Points.value), '225 994');
  assert.equal(plain(by['Point density'].value), '1 130 per m²');
  assert.equal(by.Coordinates.value, 'Local (not georeferenced)');
  assert.equal(trenchRows({ crs: 'EPSG:25832' }, a).at(-1).value, 'EPSG:25832');
  // A summary without the analysis still gives the figures it has (no ± without cloud data).
  const s = trenchRows({ metrics: { length_m: 10, depth_mean_m: 1.5, width_bottom_m: 1.2 } }, null);
  assert.deepEqual(s.map((r) => r.label), ['Length', 'Mean depth', 'Bottom width', 'Coordinates']);
});

test('pipe rows: name, cover with ± and direction, no ids', () => {
  const a = analysisAt();
  const m = trenchModel(a);
  const r = pipeRow(m.pipes[0], m, a);
  assert.equal(r.name, 'DN 110');
  assert.match(plain(r.sub), /^Cover 1\.39 m ± \d+ mm · Along the trench$/);
  assert.match(r.aria, /^DN 110 pipe, cover 1\.39 metres, plus or minus \d+ millimetres, along the trench$/);
  assert.equal(r.color, m.pipes[0].color);
});

test('plan transform: round trip and axis orientation for any heading', () => {
  for (const yaw of [0, 17, 90, 135, -100, 200]) {
    const a = analysisAt(yaw);
    const m = trenchModel(a);
    const t = planTransform(m, 358, 40, { x: 20, y: 4 });
    for (const s of [0, 2.5, 7.75, 10]) close(t.toStation(t.toX(s)), s, 1e-9, `yaw ${yaw} round trip`);
    // Station grows left to right, the left side of the axis (+v) is up.
    const [ax, ay] = t.toXY(m.centerline[4]);
    const [bx, by] = t.toXY(m.centerline[36]);
    assert.ok(bx > ax + 100, `yaw ${yaw}: station grows to the right`);
    close(ay, by, 1e-6, `yaw ${yaw}: axis horizontal`);
    const left = t.toXY(a.utilities[0].axis_point_local);
    const right = t.toXY(a.utilities[1].axis_point_local);
    assert.ok(left[1] < ay && right[1] > ay, `yaw ${yaw}: left of the axis is up`);
    // Along the axis the plan fills the width (it is a scrubber); across it fits the height.
    close(t.x0, 20, 1e-9);
    close(t.x1, 338, 1e-9);
    close(t.x1 - t.x0, t.kx * 10, 1e-9);
    assert.ok(t.ky <= 4 * t.kx + 1e-9, 'never widened more than 4×');
    assert.ok(t.cy - t.half * t.ky >= 4 - 1e-9 && t.cy + t.half * t.ky <= 36 + 1e-9, 'inside the box');
    close(t.half * t.ky * 2, 32, 1e-6, 'fills the height');
  }
});

test('station steps clamp to the trench; Shift and Page keys move 1 m', () => {
  const range = [0, 10];
  assert.equal(stepStation(4.25, 0.25, range), 4.5);
  assert.equal(stepStation(9.9, 0.25, range), 10);
  assert.equal(stepStation(0.1, -1, range), 0);
  // No float drift after many steps.
  let s = 0;
  for (let i = 0; i < 13; i++) s = stepStation(s, 0.1, range);
  assert.equal(s, 1.3);
  assert.equal(keyStep('ArrowRight', false, 4, range), 4.25);
  assert.equal(keyStep('ArrowLeft', false, 4, range), 3.75);
  assert.equal(keyStep('ArrowRight', true, 4, range), 5);
  assert.equal(keyStep('PageDown', false, 4, range), 3);
  assert.equal(keyStep('PageUp', false, 9.5, range), 10);
  assert.equal(keyStep('Home', false, 4, range), 0);
  assert.equal(keyStep('End', false, 4, range), 10);
  assert.equal(keyStep('a', false, 4, range), null);
});

test('default station: the first pipe, else mid-trench', () => {
  const a = analysisAt();
  assert.equal(defaultStation(trenchModel(a)), 5);
  const none = analysisAt(17, []);
  assert.equal(defaultStation(trenchModel(none)), 5);
  const off = analysisAt(17, [{ ...analysisAt().utilities[2] }]);
  assert.equal(defaultStation(trenchModel(off)), 7);
});

test('section words: values with ±, slice footnote, slider text, summary', () => {
  const a = analysisAt();
  const profile = { station: 4.25, depth: 1.52, widthTop: 1.2, widthBottom: 1.0 };
  const v = sectionValues(profile, a);
  assert.deepEqual(v.map((x) => x.label), ['Station', 'Depth', 'Top width', 'Bottom width']);
  assert.equal(v[0].pm, '');
  assert.equal(plain(v[0].value), '4.25 m');
  for (const x of v.slice(1)) assert.match(x.pm, /^±\s/);
  assert.equal(plain(sliceFootnote({ halfThickness: 0.025, count: 1234 })), 'Slice ± 2.5 cm · 1 234 points');
  assert.equal(plain(sliceFootnote({ halfThickness: 0.1, count: 1 })), 'Slice ± 10 cm · 1 point');
  assert.equal(sliceFootnote({ halfThickness: NaN, count: 0 }), '');
  assert.equal(stationValueText(4.25, [0, 10]), '4.25 m of 10.00 m');
  assert.equal(sectionSummary({ profile }, ['DN 110', 'DN 160']),
    'Cross-section at station 4.25 m: depth 1.52 m, top width 1.20 m, bottom width 1.00 m, pipes DN 110, DN 160.');
  assert.equal(sectionSummary({ profile }), 'Cross-section at station 4.25 m: depth 1.52 m, top width 1.20 m, bottom width 1.00 m.');
});

// Real analysis JSON (written by tests/test_viewer.py from the hand-built sample
// and a real pipeline run): every pipe gets a page, no internal id leaks.
const fixtures = (process.env.TT_ANALYSIS_FIXTURES || '').split(/[:;]/).filter(Boolean);
test('fixtures: panels on real analysis JSON', { skip: !fixtures.length && 'no fixtures (run via pytest)' }, () => {
  for (const path of fixtures) {
    const a = JSON.parse(readFileSync(path, 'utf8'));
    const m = trenchModel(a);
    const rows = trenchRows({ n_points: a.cloud.n_points }, a, m);
    for (const l of ['Length', 'Max depth', 'Mean depth', 'Top width', 'Bottom width']) {
      assert.match(rows.find((r) => r.label === l).pm, /^±\s/, `${path}: ${l}`);
    }
    for (const p of m.pipes) {
      const f = pipeFacts(m, a, p.id);
      assert.ok(f, `${path}: ${p.id}`);
      for (const x of f.figures) assert.notEqual(x.value, '—', `${path} ${p.id} ${x.label}`);
      for (const s of strings(f)) assert.ok(!/\bU\d+\b/.test(s), `${path}: internal id in "${s}"`);
    }
    const c = checkRows(a, m);
    assert.equal(c.rows.length, a.qa.length);
    for (const s of strings(c)) assert.ok(!/\bU\d+\b/.test(s), `${path}: internal id in "${s}"`);
  }
});
