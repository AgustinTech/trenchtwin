// three.js scene: the classified point cloud (one Points object per run, one
// shared point shader), neutral overlays (outline, fitted pipes, grid), the
// orange section plane, the processing reveal, selection dimming, picking,
// thumbnails. Renders on demand only: the rAF loop runs while something
// moves and stops when the view is still.
import * as THREE from 'three';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';

import * as core from './core.js';
import { CameraRig } from './camera.js';
import { TOKENS } from './motion.js';
import {
  buildScreenIndex, criticalStep, easeInOutCubic, fitDistance, fitTarget, homeDirection, nearestInIndex, occlusionFov,
  pickPipeAlongRay, pipeViewDirection, releaseSweep, revealTimeline, spanProgress, springOmega, surfaceSweep, SURFACE_SWEEP_MS,
  sweepEase, toOrbit, topDirection, worldPerPixel,
} from './scenemath.js';

// Colours are sRGB hex values shown exactly as given (same as the CSS).
THREE.ColorManagement.enabled = false;

const FOV = 45; // vertical, over the canvas height (the occluded frame widens it, scale stays)
const PIPE_HIT_PX = 22;
const MIN_POINT_PX = 2; // CSS px: below this a surface of points reads as noise
const FIT_GROUND_STRIP = 0.6; // m of ground beside the trench that the home view keeps in frame
const CAPTURE_MARGIN = 1.22;
const CAPTURE_ELEVATION_DEG = 49;
export const CAPTURE_POINT_SIZE = 0.009;
const CAPTURE_MIN_PX = 1.5;
const CAPTURE_MAX_PX = 6;
const DIM_SPRING_S = 0.5; // motion token `smooth`

/** Scene palettes; bg matches the --scene-bg token. Class colours come from core.LABELS. */
const PALETTES = {
  light: { bg: '#F5F5F7', line: '#1D1D1F', grid: '#000000', gridAlpha: 0.06, accent: '#FF9500', unlit: '#B9B4AE', none: '#8E8E93' },
  dark: { bg: '#0E0E10', line: '#F5F5F7', grid: '#FFFFFF', gridAlpha: 0.07, accent: '#FF9F0A', unlit: '#57534F', none: '#8E8E93' },
};
const CAPTURE_BG = PALETTES.light.bg;

const labelInfo = (label) => (core.LABELS || [])[label] || { name: 'Points', hex: '#8E8E93' };
const isQuiet = (label) => labelInfo(label).quiet ?? (label === 0 || label === 5);
const LIT_BEHIND = new Set([0, 1, 5]); // ground family takes its colour right behind the sweep
const PHASE = { 3: 'floor', 2: 'walls', 4: 'pipes' };
const isNum = (v) => typeof v === 'number' && Number.isFinite(v);

// ── point shader ─────────────────────────────────────────────────────────────

const POINT_VS = /* glsl */ `
uniform float uSize, uScale, uMinPx, uMaxPx;
uniform vec3 uColor, uBg, uUnlit;
uniform int uMode;
uniform bool uCapture;
uniform vec2 uZRange;
uniform float uQuiet, uDim, uLit, uLitBehind, uAlpha;
uniform vec3 uOrigin;   // trench frame origin (scene coords)
uniform vec3 uAxis;     // u.xy, s0
uniform vec4 uFade;     // half width where the fade starts, station lo, station hi, fade length (0 = off)
uniform vec2 uDepth;    // ground z, 1 / max depth (0 = off)
uniform vec3 uSweep;    // front station, band width, active
attribute vec3 rgb;
varying vec3 vColor;
varying float vVis;

vec3 viridis(float t) {
  vec3 c0 = vec3(0.267, 0.004, 0.329), c1 = vec3(0.231, 0.322, 0.545), c2 = vec3(0.129, 0.569, 0.549);
  vec3 c3 = vec3(0.369, 0.788, 0.384), c4 = vec3(0.992, 0.906, 0.145);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.5) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.5) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

void main() {
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  // Quiet classes (unclassified, noise) are drawn smaller: a soft haze, not a carpet.
  float q = !uCapture && uQuiet > 0.0 ? 0.7 : 1.0;
  float px = clamp(q * uSize * uScale / max(-mv.z, 1e-4), q * uMinPx, uMaxPx);

  vec3 c = uColor;
  if (uMode == 1) c = viridis(clamp((position.z - uZRange.x) / max(uZRange.y - uZRange.x, 1e-6), 0.0, 1.0));
  else if (uMode == 2) c = rgb;

  vec2 d = position.xy - uOrigin.xy;
  float s = dot(d, uAxis.xy) + uAxis.z;
  float o = dot(d, vec2(-uAxis.y, uAxis.x));

  // Deeper is slightly darker: reads the trench's depth without lights.
  if (!uCapture && uDepth.y > 0.0) c *= 1.0 - 0.25 * clamp((uDepth.x - position.z) * uDepth.y, 0.0, 1.0);

  // Processing reveal: nothing ahead of the sweep, a soft light band, unlit grey behind it.
  float vis = uAlpha;
  float lit = uLit;
  float band = 0.0;
  if (uSweep.z > 0.5) {
    float ahead = s - uSweep.x;
    float hw = 0.5 * uSweep.y;
    vis *= 1.0 - smoothstep(hw * 0.6, hw, ahead);
    band = 1.0 - smoothstep(0.0, hw, abs(ahead));
    lit = max(lit, uLitBehind * smoothstep(hw, hw + uSweep.y, -ahead));
  }
  c = mix(uUnlit, c, lit);
  c = mix(c, vec3(1.0), 0.35 * band);
  gl_PointSize = px * (1.0 + 0.6 * band); // points swell as the scanning band passes

  if (!uCapture) {
    c = mix(c, uBg, uQuiet);
    c = mix(c, uBg, 0.7 * uDim);
  }

  // Soft border: the scan fades into the background away from the trench.
  if (!uCapture && uFade.w > 0.0) {
    float fa = smoothstep(uFade.x, uFade.x + uFade.w, abs(o));
    float fs = max(smoothstep(uFade.z, uFade.z + uFade.w, s), 1.0 - smoothstep(uFade.y - uFade.w, uFade.y, s));
    vis *= 1.0 - max(fa, fs);
  }
  vColor = mix(uBg, c, vis);
  vVis = vis;
}`;

const POINT_FS = /* glsl */ `
uniform bool uCapture;
varying vec3 vColor;
varying float vVis;
void main() {
  if (vVis < 0.02) discard;
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);
  float aa = max(fwidth(r), 1e-3);
  if (uCapture) aa = min(aa, 0.2);
  // Flat round disc with an antialiased rim (alpha to coverage): small points stay
  // clean instead of turning into grain.
  gl_FragColor = vec4(vColor, 1.0 - smoothstep(1.0 - 1.5 * aa, 1.0, r));
}`;

const GRID_VS = /* glsl */ `
varying vec2 vXY;
void main() { vXY = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const GRID_FS = /* glsl */ `
uniform vec3 uColor; uniform float uAlpha; uniform vec2 uCentre; uniform vec2 uRadius;
varying vec2 vXY;
void main() {
  float a = uAlpha * (1.0 - smoothstep(uRadius.x, uRadius.y, length(vXY - uCentre)));
  if (a < 0.002) discard;
  gl_FragColor = vec4(uColor, a);
}`;

// ── scan content (shared by the live view and thumbnails) ───────────────────

/**
 * Points, overlays and the uniforms that drive them, for one scan and one
 * palette. `withLabels` adds HTML tags for the pipes (live view only).
 */
class ScanContent {
  constructor(prepared, model, palette, { lineRes, pointScale }) {
    this.prepared = prepared;
    this.model = model;
    this.palette = palette;
    this.group = new THREE.Group();
    this.overlays = { outline: new THREE.Group(), pipes: new THREE.Group(), grid: new THREE.Group() };
    Object.values(this.overlays).forEach((g) => this.group.add(g));
    this.lineMaterials = new Set();
    this.lineRes = lineRes;
    this.centre = prepared.centre || [0, 0, 0];
    this.preview = new THREE.Group();
    this.group.add(this.preview);
    this.detail = null;
    this.surface = null;
    this.runs = [];
    this.pipes = [];
    const frame = this.frameInfo();
    this.frame = frame;
    this.shared = {
      uSize: { value: 0.025 }, uScale: { value: pointScale }, uMinPx: { value: 1.5 }, uMaxPx: { value: 12 },
      uBg: { value: new THREE.Color(palette.bg) }, uUnlit: { value: new THREE.Color(palette.unlit) },
      uMode: { value: 0 }, uCapture: { value: false },
      uZRange: { value: new THREE.Vector2(...(prepared.zRange || [-2, 0])) },
      uAlpha: { value: 1 },
      uOrigin: { value: new THREE.Vector3(...frame.origin) },
      uAxis: { value: new THREE.Vector3(frame.u[0], frame.u[1], frame.s0) },
      uFade: { value: new THREE.Vector4(frame.halfAcross, frame.sLo, frame.sHi, frame.fadeLen) },
      uDepth: { value: new THREE.Vector2(frame.groundZ, frame.invDepth) },
      uSweep: { value: new THREE.Vector3(0, 1, 0) },
    };
    this.buildPoints();
    if (model) { this.buildOutline(); this.buildPipes(); this.buildParts(); }
    this.buildGrid();
  }

  local(p) { return [p[0] - this.centre[0], p[1] - this.centre[1], p[2] - this.centre[2]]; }

  /** Trench frame in scene coordinates for the shader (station/offset, fade, depth shading). */
  frameInfo() {
    const m = this.model;
    if (!m) return { origin: [0, 0, 0], u: [1, 0], s0: 0, halfAcross: 0, sLo: 0, sHi: 0, fadeLen: 0, groundZ: 0, invDepth: 0 };
    const [sLo, sHi] = core.stationRange(m);
    const widths = (m.widthTop || []).filter(isNum);
    const wTop = widths.length ? Math.max(...widths) : isNum(m.widthTopMean) ? m.widthTopMean : 1;
    const ground = (m.groundZ || []).filter(isNum);
    const groundZ = ground.length ? ground.reduce((a, b) => a + b, 0) / ground.length : m.origin[2];
    const depths = (m.depth || []).filter(isNum);
    const maxDepth = depths.length ? Math.max(...depths) : isNum(m.depthMean) ? m.depthMean : 0;
    return {
      origin: this.local(m.origin), u: [m.u[0], m.u[1]], s0: m.s0,
      halfAcross: wTop / 2 + 1, sLo, sHi, fadeLen: 1.5,
      groundZ: groundZ - this.centre[2], invDepth: maxDepth > 0.05 ? 1 / maxDepth : 0,
    };
  }

  runColor(run) {
    if (run.label === 4) {
      const pipe = this.model?.pipes?.[run.pipe];
      return pipe ? pipe.color : this.palette.none;
    }
    return labelInfo(run.label).hex;
  }

  buildPoints() {
    const p = this.prepared;
    for (const run of p.runs) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(p.positions.subarray(run.start * 3, (run.start + run.count) * 3), 3));
      if (p.rgb) g.setAttribute('rgb', new THREE.BufferAttribute(p.rgb.subarray(run.start * 3, (run.start + run.count) * 3), 3, true));
      g.computeBoundingSphere();
      const own = {
        uColor: { value: new THREE.Color(this.runColor(run)) },
        uQuiet: { value: isQuiet(run.label) ? 0.55 : 0 },
        uDim: { value: 0 }, uLit: { value: 1 }, uLitBehind: { value: LIT_BEHIND.has(run.label) ? 1 : 0 },
      };
      const pts = this.pointMesh(g, own);
      pts.userData = { run, own };
      this.preview.add(pts);
      this.runs.push(pts);
    }
  }

  pointMesh(geometry, uniforms) {
    return new THREE.Points(geometry, new THREE.ShaderMaterial({
      uniforms: { ...this.shared, ...uniforms }, vertexShader: POINT_VS, fragmentShader: POINT_FS,
      alphaToCoverage: true,
      // Alpha only controls sample coverage. Keep the framebuffer opaque.
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor, blendDst: THREE.ZeroFactor,
      blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
    }));
  }

  setDetail(cloud) {
    if (this.detail) {
      this.group.remove(this.detail);
      this.detail.geometry.dispose();
      this.detail.material.dispose();
      this.detail = null;
    }
    this.preview.visible = true;
    if (!cloud) return;
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(cloud.positions, 3));
    geometry.setAttribute('rgb', new THREE.BufferAttribute(cloud.rgb, 3, true));
    const detail = this.pointMesh(geometry, {
      uColor: { value: new THREE.Color() }, uQuiet: { value: 0 },
      uDim: { value: 0 }, uLit: { value: 1 }, uLitBehind: { value: 0 },
    });
    // TTP1 coordinates precede the preview's scene centring. Translate on the GPU.
    detail.position.set(-this.centre[0], -this.centre[1], -this.centre[2]);
    detail.frustumCulled = false;
    detail.visible = false;
    this.detail = detail;
    this.group.add(detail);
  }

  setSurface(geometry, axis) {
    const material = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
    const { array } = geometry.getAttribute('position');
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < array.length; i += 3) {
      const station = array[i] * axis[0] + array[i + 1] * axis[1];
      lo = Math.min(lo, station);
      hi = Math.max(hi, station);
    }
    this.surfaceSweep = { value: new THREE.Vector2(0, 0) };
    material.onBeforeCompile = (shader) => {
      shader.uniforms.uSurfaceSweep = this.surfaceSweep;
      shader.uniforms.uSurfaceFrame = { value: new THREE.Vector4(...axis, lo, Math.max(hi - lo, 0.001)) };
      shader.vertexShader = 'varying vec3 vSurfacePosition;\n' + shader.vertexShader.replace(
        '#include <begin_vertex>', '#include <begin_vertex>\nvSurfacePosition = position;',
      );
      shader.fragmentShader = /* glsl */ `
        uniform vec2 uSurfaceSweep;
        uniform vec4 uSurfaceFrame;
        varying vec3 vSurfacePosition;

        float scanLine(float metres, float spacing) {
          float coord = metres / spacing;
          float width = max(.001, fwidth(coord));
          float dist = abs(fract(coord + .5) - .5);
          return (1. - smoothstep(.025, .025 + width, dist)) * (1. - smoothstep(.18, .5, width));
        }
      ` + shader.fragmentShader.replace('#include <color_fragment>', /* glsl */ `
        #include <color_fragment>
        if (uSurfaceSweep.y > 0.) {
          float station = dot(vSurfacePosition.xy, uSurfaceFrame.xy) - uSurfaceFrame.z;
          float along = station / uSurfaceFrame.w;
          float delta = along - uSurfaceSweep.x;
          float distanceToFront = abs(delta);
          float pixel = clamp(fwidth(along), .00025, .012);
          float beam = 1. - smoothstep(.002 + .45 * pixel, .002 + 1.7 * pixel, distanceToFront);
          float core = 1. - smoothstep(.001, .001 + .8 * pixel, distanceToFront);
          float halo = 1. - smoothstep(.005, .046, distanceToFront);
          // The guides follow the surface and only persist near the passing front.
          float lateral = dot(vSurfacePosition.xy, vec2(-uSurfaceFrame.y, uSurfaceFrame.x));
          float guides = max(scanLine(station, .24), .70 * scanLine(lateral + .45 * vSurfacePosition.z, .24));
          float trail = smoothstep(-.22, -.055, delta) * (1. - smoothstep(.008, .05, delta));
          vec3 original = diffuseColor.rgb;
          vec3 trace = vec3(.07, .44, .89);
          vec3 scanning = mix(original, trace, .10 * halo + .40 * guides * trail);
          scanning = mix(scanning, trace, .70 * beam);
          scanning = mix(scanning, vec3(.84, .95, 1.), .82 * core);
          diffuseColor.rgb = mix(original, scanning, uSurfaceSweep.y);
        }
      `);
    };
    const surface = new THREE.Mesh(geometry, material);
    surface.position.set(-this.centre[0], -this.centre[1], -this.centre[2]);
    surface.visible = false;
    this.surface = surface;
    this.group.add(surface);
  }

  lineMaterial(opts, role) {
    const m = new LineMaterial({ transparent: true, ...opts });
    m.resolution.copy(this.lineRes);
    m.userData.role = role;
    m.userData.baseOpacity = m.opacity;
    this.lineMaterials.add(m);
    return m;
  }

  /** Top edge (the exported outline polygon), floor edges and end walls. */
  buildOutline() {
    const m = this.model;
    const color = this.palette.line;
    if (m.outline.length >= 2) {
      const pos = m.outline.flatMap((p) => this.local(p));
      const top = new Line2(new LineGeometry().setPositions(pos), this.lineMaterial({ color, linewidth: 1.5, opacity: 0.45, depthTest: false }, 'line'));
      top.renderOrder = 5;
      this.overlays.outline.add(top);
    }
    const segs = [];
    const corner = (i, side) => {
      const s = m.stations[i];
      if (!m.centerline[i] || ![s, m.widthBottom[i], m.floorZ[i]].every(isNum)) return null;
      return this.local(core.fromStationOffset(m, s, (side * m.widthBottom[i]) / 2, m.floorZ[i]));
    };
    for (const side of [-1, 1]) {
      for (let i = 0; i + 1 < m.centerline.length; i++) {
        const a = corner(i, side), b = corner(i + 1, side);
        if (a && b) segs.push(...a, ...b);
      }
    }
    const [sLo, sHi] = core.stationRange(m);
    for (const s of [sLo, sHi]) {
      const p = core.profileAt(m, s);
      if (![p.floorZ, p.groundZ, p.widthBottom, p.widthTop].every(isNum)) continue;
      for (const side of [-1, 1]) {
        segs.push(...this.local(core.fromStationOffset(m, s, (side * p.widthBottom) / 2, p.floorZ)),
          ...this.local(core.fromStationOffset(m, s, (side * p.widthTop) / 2, p.groundZ)));
      }
    }
    if (segs.length) {
      const lines = new LineSegments2(new LineSegmentsGeometry().setPositions(segs),
        this.lineMaterial({ color, linewidth: 1.5, opacity: 0.45, depthTest: false }, 'line'));
      lines.renderOrder = 4;
      this.overlays.outline.add(lines);
    }
  }

  /** Fitted pipes: quiet translucent cylinders in the pipe colour (no edge lines). */
  buildPipes() {
    const up = new THREE.Vector3(0, 1, 0);
    this.model.pipes.forEach((pipe, index) => {
      if (!(pipe.length > 1e-3)) return;
      const a = new THREE.Vector3(...this.local(pipe.start)), b = new THREE.Vector3(...this.local(pipe.end));
      const mesh = new THREE.Mesh(new THREE.CylinderGeometry(pipe.radius, pipe.radius, pipe.length, 40, 1, true),
        new THREE.MeshBasicMaterial({ color: new THREE.Color(pipe.color), transparent: true, opacity: 0.18, depthWrite: false, side: THREE.DoubleSide }));
      mesh.position.copy(a).add(b).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(up, b.clone().sub(a).normalize());
      mesh.renderOrder = 3;
      this.overlays.pipes.add(mesh);
      this.pipes.push({ id: pipe.id, index, pipe, mesh, a, b, start: a.toArray(), end: b.toArray(), radius: pipe.radius });
    });
  }

  /** Utility parts: box edges in the line colour, in the pipes layer, kept for framing. */
  buildParts() {
    const segs = [];
    this.partCorners = [];
    for (const part of this.model.parts || []) {
      const c = core.partCorners(part).map((p) => this.local(p));
      for (let k = 0; k < 4; k++) segs.push(...c[k], ...c[(k + 1) % 4], ...c[k + 4], ...c[((k + 1) % 4) + 4], ...c[k], ...c[k + 4]);
      this.partCorners.push(...c.flat());
    }
    if (!segs.length) return;
    const lines = new LineSegments2(new LineSegmentsGeometry().setPositions(segs),
      this.lineMaterial({ color: this.palette.line, linewidth: 1, opacity: 0.55, depthTest: false }, 'line'));
    lines.renderOrder = 4;
    this.overlays.pipes.add(lines);
  }

  /** Metric grid at floor level on world-aligned multiples of the step, fading out radially. */
  buildGrid() {
    const fit = this.prepared.fit || {};
    const radius = Math.max(fit.radius || 5, 1);
    const span = Math.max(radius * 2.4, 4);
    const step = core.niceStep(span / 18);
    const half = Math.ceil(span / 2 / step) * step;
    const m = this.model;
    let z = this.prepared.zRange ? this.prepared.zRange[0] : -1;
    if (m) {
      const floors = m.floorZ.filter(isNum);
      if (floors.length) z = Math.min(...floors) - this.centre[2] - 0.01;
    }
    const c = this.centre;
    const cx = Math.round(c[0] / step) * step - c[0], cy = Math.round(c[1] / step) * step - c[1];
    const pos = [];
    for (let k = -half; k <= half + 1e-9; k += step) {
      pos.push(cx + k, cy - half, z, cx + k, cy + half, z, cx - half, cy + k, z, cx + half, cy + k, z);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uColor: { value: new THREE.Color(this.palette.grid) }, uAlpha: { value: this.palette.gridAlpha },
        uCentre: { value: new THREE.Vector2(this.frame.origin[0], this.frame.origin[1]) },
        uRadius: { value: new THREE.Vector2(radius * 0.55, radius * 1.15) },
      },
      vertexShader: GRID_VS, fragmentShader: GRID_FS, transparent: true, depthWrite: false,
    });
    const lines = new THREE.LineSegments(g, mat);
    lines.renderOrder = -1;
    this.overlays.grid.add(lines);
    this.grid = lines;
  }

  setPalette(palette) {
    this.palette = palette;
    this.shared.uBg.value.set(palette.bg);
    this.shared.uUnlit.value.set(palette.unlit);
    for (const pts of this.runs) pts.userData.own.uColor.value.set(this.runColor(pts.userData.run));
    this.lineMaterials.forEach((m) => { if (m.userData.role === 'line') m.color.set(palette.line); });
    if (this.grid) {
      this.grid.material.uniforms.uColor.value.set(palette.grid);
      this.grid.material.uniforms.uAlpha.value = palette.gridAlpha;
    }
  }

  /**
   * What the camera frames (flat xyz, scene coords): the trench itself (top
   * edges with a strip of ground on both sides, floor edges, fitted pipes)
   * when there is a trench model, else the robust cloud sample.
   */
  fitPoints() {
    if (this.shared.uCapture.value) return this.cloudFitPoints();
    const m = this.model;
    if (m) {
      const out = [];
      const [sLo, sHi] = core.stationRange(m);
      for (let k = 0; k <= 16; k++) {
        const s = sLo + ((sHi - sLo) * k) / 16;
        const p = core.profileAt(m, s);
        if (![p.groundZ, p.floorZ, p.widthTop, p.widthBottom].every(isNum)) continue;
        for (const side of [-1, 1]) {
          out.push(...this.local(core.fromStationOffset(m, s, side * (p.widthTop / 2 + FIT_GROUND_STRIP), p.groundZ)));
          out.push(...this.local(core.fromStationOffset(m, s, (side * p.widthBottom) / 2, p.floorZ)));
        }
      }
      for (const p of this.pipes) out.push(...p.start, ...p.end);
      out.push(...(this.partCorners || []));
      if (out.length >= 12) return out;
    }
    return this.cloudFitPoints();
  }

  /** The robust cloud sample, with overlay bounds when they are shown. */
  cloudFitPoints() {
    const out = [];
    const fit = this.prepared.fit;
    if (fit?.points?.length) out.push(...fit.points);
    else {
      const p = this.prepared.positions;
      const n = p.length / 3, step = Math.max(1, Math.floor(n / 3000));
      for (let i = 0; i < n; i += step) out.push(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
    }
    if (this.shared.uCapture.value) return out;
    if (this.model) {
      for (const q of this.model.outline) out.push(...this.local(q));
    }
    for (const p of this.pipes) out.push(...p.start, ...p.end);
    out.push(...(this.partCorners || []));
    return out;
  }

  dispose() {
    this.group.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose();
    });
    this.group.clear();
  }
}

// ── live scene ───────────────────────────────────────────────────────────────

export class TrenchScene {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {HTMLElement} labelLayer absolutely positioned layer for HTML tags
   * @param ctx {bus: EventTarget}
   */
  constructor(canvas, labelLayer, ctx = {}) {
    this.canvas = canvas;
    this.labelLayer = labelLayer;
    this.ctx = ctx;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(this.pixelRatio);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.01, 1000);
    this.camera.up.set(0, 0, 1); // data is z-up
    this.camera.position.set(8, -8, 6);
    this.extras = new THREE.Group(); // measurement graphics, section plane, selection rings
    this.scene.add(this.extras);

    this.themeName = 'light';
    this.palette = PALETTES.light;
    this.content = null;
    this.size = { w: 1, h: 1 };
    this.occlusion = { right: 0, bottom: 0 };
    this.lineRes = new THREE.Vector2(1, 1);
    this.extraLineMaterials = new Set();
    this.labels = new Set(); // {el, position: Vector3, layer, hidden}
    this.layerVisible = { outline: true, pipes: true, grid: true };
    this.classVisible = new Map();
    this.colorMode = 'class';
    this.capture = false;
    this.surfaceMode = false;
    this.measuring = false;
    this.detailTimer = 0;
    this.pointSize = 0.025;
    this.reduced = false;
    this.moved = false;
    this.viewKind = 'home';
    this.selected = null;
    this.dim = { x: 0, v: 0, goal: 0, active: false };
    this.revealState = 'idle';
    this.revealAnim = null;
    this.sectionPlane = null;
    this.tapInterceptor = null;
    this.markers = new Set();
    this.sphereGeo = new THREE.SphereGeometry(1, 16, 12);
    this.frames = 0;
    this.raf = 0;
    this.inTick = false;
    this.lastT = 0;
    this.pickCache = null;
    this.hoverRaf = 0;
    this.viewListeners = new Set();
    this.tick = this.tick.bind(this);

    canvas.setAttribute('role', canvas.getAttribute('role') || 'application');
    if (!canvas.hasAttribute('aria-roledescription')) canvas.setAttribute('aria-roledescription', '3D view');
    if (!canvas.hasAttribute('aria-label')) canvas.setAttribute('aria-label', '3D view');
    if (!canvas.hasAttribute('tabindex')) canvas.tabIndex = 0;

    this.rig = new CameraRig(this.camera, canvas, {
      onChange: () => this.requestRender(),
      onUserMove: () => this.setMoved(true),
      onTap: (e) => this.onTap(e),
      onPointerDown: () => this.interruptReveal(),
      pixelWorld: (dist) => worldPerPixel(FOV, this.size.h, dist),
    });
    this.controls = this.rig.controls;
    this.controls.addEventListener('end', () => { if (this.content?.detail) this.requestRender(); });
    canvas.addEventListener('wheel', () => {
      this.interruptReveal();
      this.deferDetail();
    }, { passive: true });
    canvas.addEventListener('pointermove', (e) => this.onHover(e));
    canvas.addEventListener('keydown', () => this.interruptReveal());

    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.setTheme('light');
  }

  // ── events, loop ─────────────────────────────────────────────────────────

  emit(type, detail = {}) {
    this.ctx.bus?.dispatchEvent(new CustomEvent(type, { detail }));
  }

  requestRender() {
    this.dirty = true;
    if (!this.raf && !this.inTick) this.raf = requestAnimationFrame(this.tick);
  }

  deferDetail() {
    if (!this.content?.detail) return;
    clearTimeout(this.detailTimer);
    this.detailTimer = setTimeout(() => {
      this.detailTimer = 0;
      this.requestRender();
    }, 120);
  }

  tick(now) {
    this.raf = 0;
    this.inTick = true;
    const dt = this.lastT ? Math.min(0.1, Math.max(0.001, (now - this.lastT) / 1000)) : 1 / 60;
    this.lastT = now;
    let more = false;
    try {
      more = this.rig.tick(dt) || more;
      more = this.stepDim(dt) || more;
      more = this.stepReveal(now) || more;
      this.render();
    } finally {
      this.inTick = false;
    }
    if (more) this.raf = requestAnimationFrame(this.tick);
    else this.lastT = 0;
  }

  render() {
    this.dirty = false;
    const content = this.content;
    if (content) {
      const presenting = this.capture && !this.measuring;
      if (content.surface) content.surface.visible = presenting && this.surfaceMode;
      if (content.detail) {
        content.detail.visible = presenting && !content.surface?.visible
          && !this.rig.pointers.size && !this.rig.animating && !this.detailTimer;
      }
      content.preview.visible = !content.detail?.visible && !content.surface?.visible;
    }
    this.updateScreenSized();
    this.renderer.render(this.scene, this.camera);
    this.frames++;
    for (const fn of this.viewListeners) fn();
  }

  /** Call `fn` after every rendered frame (view or projection changed); returns an unsubscribe function. */
  onView(fn) {
    this.viewListeners.add(fn);
    return () => this.viewListeners.delete(fn);
  }

  setReducedMotion(reduced) {
    this.reduced = !!reduced;
    this.rig.setReducedMotion(this.reduced);
    if (this.reduced) this.finishReveal();
  }

  get animating() {
    return this.rig.animating || this.dim.active || !!this.revealAnim;
  }

  get stats() {
    let points = 0;
    if (this.content?.detail?.visible) points = this.content.detail.geometry.attributes.position.count;
    else if (this.content?.preview.visible) {
      for (const pts of this.content.runs) if (pts.visible) points += pts.userData.run.count;
    }
    return { frames: this.frames, points, animating: this.animating, moved: this.moved, reveal: this.revealState, edl: false };
  }

  // ── size and projection ──────────────────────────────────────────────────

  resize() {
    const r = this.canvas.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return; // hidden (scan view closed): keep the last size and view
    const w = Math.round(r.width), h = Math.round(r.height);
    if (w === this.size.w && h === this.size.h) return;
    this.size = { w, h };
    this.renderer.setSize(w, h, false);
    this.lineRes.set(w * this.pixelRatio, h * this.pixelRatio);
    this.forLineMaterials((m) => m.resolution.copy(this.lineRes));
    this.applyProjection();
    if (this.content && !this.moved && !this.selected && !this.rig.animating) this.frame(this.viewKind, { animate: false });
    this.requestRender();
  }

  forLineMaterials(fn) {
    this.extraLineMaterials.forEach(fn);
    this.content?.lineMaterials.forEach(fn);
  }

  /**
   * Part of the canvas covered by UI (inspector on the right, sheet at the
   * bottom), in CSS px. The projection centre moves to the middle of what is
   * still visible; the scale does not change, so nothing zooms while the
   * sheet moves.
   */
  setOcclusion({ right = 0, bottom = 0 } = {}) {
    const r = Math.max(0, Math.min(right, this.size.w * 0.7));
    const b = Math.max(0, Math.min(bottom, this.size.h * 0.85));
    if (Math.abs(r - this.occlusion.right) < 0.25 && Math.abs(b - this.occlusion.bottom) < 0.25) return;
    this.occlusion = { right: r, bottom: b };
    this.deferDetail();
    this.applyProjection();
    this.requestRender();
  }

  applyProjection() {
    const { w, h } = this.size;
    const { right, bottom } = this.occlusion;
    const fullW = w + right, fullH = h + bottom;
    this.camera.fov = occlusionFov(FOV, h, bottom);
    this.camera.aspect = fullW / fullH;
    this.camera.setViewOffset(fullW, fullH, right, bottom, w, h);
    this.camera.updateProjectionMatrix();
    if (this.content) this.content.shared.uScale.value = this.pointScale();
  }

  /** Drawing-buffer pixels per world unit at depth 1 (constant under occlusion). */
  pointScale(h = this.size.h, pr = this.pixelRatio) {
    return (pr * h) / (2 * Math.tan((FOV * Math.PI) / 360));
  }

  wpp(dist) { return worldPerPixel(FOV, this.size.h, dist); }

  // ── theme ────────────────────────────────────────────────────────────────

  setTheme(theme) {
    this.themeName = theme === 'dark' ? 'dark' : 'light';
    this.palette = PALETTES[this.themeName];
    this.content?.setPalette(this.palette);
    this.setBackdrop();
    this.extraLineMaterials.forEach((m) => { if (m.userData.role === 'accent') m.color.set(this.palette.accent); });
    this.extras.traverse((o) => { if (o.userData.role === 'accent' && o.material?.color) o.material.color.set(this.palette.accent); });
    this.requestRender();
  }

  setBackdrop() {
    const bg = this.capture || !this.content ? CAPTURE_BG : this.palette.bg;
    this.scene.background = new THREE.Color(bg);
    this.renderer.setClearColor(bg);
    this.content?.shared.uBg.value.set(bg);
  }

  // ── scan ─────────────────────────────────────────────────────────────────

  /** Build points and overlays for a prepared cloud; frames the home view without animation. */
  setScan(prepared, model, analysis = null) {
    this.clearScan();
    this.analysis = analysis;
    this.model = model;
    const content = new ScanContent(prepared, model, this.palette, { lineRes: this.lineRes, pointScale: this.pointScale() });
    content.shared.uSize.value = this.pointSize;
    content.shared.uMinPx.value = MIN_POINT_PX * this.pixelRatio;
    content.shared.uMaxPx.value = 12 * this.pixelRatio;
    this.content = content;
    this.scene.add(content.group);
    this.classVisible = new Map(prepared.runs.map((r) => [r.label, true]));
    for (const [name, on] of Object.entries(this.layerVisible)) content.overlays[name].visible = on;
    if (!this.setColorMode(this.colorMode)) this.setColorMode('class');
    this.addPipeTags();

    const fit = prepared.fit || {};
    this.fitRadius = Math.max(fit.radius || 5, 0.25);
    this.axis = model ? [model.u[0], model.u[1]] : [1, 0];
    this.controls.minDistance = this.fitRadius * 0.02;
    this.controls.maxDistance = this.fitRadius * 14;
    this.camera.near = Math.max(this.fitRadius / 2000, 0.002);
    this.camera.far = this.controls.maxDistance + this.fitRadius * 4;
    this.applyProjection();
    this.revealState = 'idle';
    this.frame('home', { animate: false });
    this.requestRender();
  }

  clearScan() {
    this.finishReveal();
    clearTimeout(this.detailTimer);
    this.detailTimer = 0;
    this.rig.stop();
    this.setSectionStation(null);
    this.clearSelection();
    for (const l of [...this.labels]) if (l.layer === 'pipes') this.removeLabel(l);
    if (this.content) {
      this.scene.remove(this.content.group);
      this.content.dispose();
      this.content = null;
    }
    this.model = null;
    this.capture = false;
    this.surfaceMode = false;
    this.setBackdrop();
    this.pickCache = null;
    this.revealState = 'idle';
    this.setMoved(false);
    this.requestRender();
  }

  addPipeTags() {
    const c = this.content;
    const n = c.pipes.length;
    c.pipes.forEach((p, i) => {
      // Spread the tags along the pipes so parallel pipes never stack their labels.
      const f = n > 1 ? 0.25 + 0.5 * (i / (n - 1)) : 0.5;
      const at = p.a.clone().lerp(p.b, f).add(new THREE.Vector3(0, 0, p.radius * 1.6));
      const el = document.createElement('div');
      el.className = 'tag tag-pipe';
      const dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.setProperty('--c', p.pipe.color);
      dot.style.background = p.pipe.color;
      el.append(dot, document.createTextNode(this.pipeName(p.pipe)));
      p.label = this.addLabel(el, at, 'pipes');
    });
  }

  pipeName(pipe) {
    if (typeof core.pipeName === 'function') return core.pipeName(pipe, this.model?.pipes || []);
    return `DN ${Math.round(pipe.diameterMm)}`;
  }

  // ── appearance ───────────────────────────────────────────────────────────

  setCaptureDetail(cloud) {
    this.content?.setDetail(cloud);
    this.requestRender();
  }

  setSurface(geometry) {
    this.content.setSurface(geometry, this.axis);
    this.requestRender();
  }

  setSurfaceMode(on) {
    if (!on && this.revealAnim?.surface) this.finishReveal();
    this.surfaceMode = on;
    this.requestRender();
  }

  setMeasuring(on) {
    if (on && this.revealAnim?.surface) this.finishReveal();
    this.measuring = on;
    this.requestRender();
  }

  setCapture(on) {
    if (!this.content) return;
    this.capture = !!on && !!this.content.prepared.rgb;
    const u = this.content.shared;
    u.uCapture.value = this.capture;
    u.uMinPx.value = (this.capture ? CAPTURE_MIN_PX : MIN_POINT_PX) * this.pixelRatio;
    u.uMaxPx.value = (this.capture ? CAPTURE_MAX_PX : 12) * this.pixelRatio;
    this.setBackdrop();
    this.pickCache = null;
    this.canvas.classList.remove('over-pipe');
    this.requestRender();
  }

  setColorMode(mode) {
    const modes = { class: 0, height: 1, rgb: 2 };
    if (!(mode in modes)) return false;
    if (mode === 'rgb' && !this.content?.prepared.rgb) return false;
    this.colorMode = mode;
    if (this.content) this.content.shared.uMode.value = modes[mode];
    this.requestRender();
    return true;
  }

  setClassVisible(label, visible) {
    this.classVisible.set(label, !!visible);
    for (const pts of this.content?.runs || []) if (pts.userData.run.label === label) pts.visible = !!visible;
    this.pickCache = null;
    this.requestRender();
  }

  setLayerVisible(name, visible) {
    if (!(name in this.layerVisible)) return;
    this.layerVisible[name] = !!visible;
    if (this.content) this.content.overlays[name].visible = !!visible;
    for (const l of this.labels) if (l.layer === name) l.layerHidden = !visible;
    this.requestRender();
  }

  setPointSize(metres) {
    this.pointSize = Math.max(0.001, Number(metres) || 0.025);
    if (this.content) this.content.shared.uSize.value = this.pointSize;
    this.requestRender();
  }

  // ── camera ───────────────────────────────────────────────────────────────

  setMoved(moved) {
    if (this.moved === moved) return;
    this.moved = moved;
    this.emit('tt:camera-moved', { moved });
  }

  /** Tangents of the visible half-angles (inside the occlusion). */
  visibleTangents() {
    const { w, h } = this.size;
    const t = Math.tan((FOV * Math.PI) / 360);
    return { tanH: (t * Math.max(w - this.occlusion.right, 40)) / h, tanV: (t * Math.max(h - this.occlusion.bottom, 40)) / h };
  }

  /** Orbit view that fits flat xyz `points` seen along `dir`, with a margin. */
  fitView(points, dir, margin = 1.08, minDist = 0) {
    const { tanH, tanV } = this.visibleTangents();
    const target = fitTarget(points, dir);
    const dist = Math.max(fitDistance(points, dir, tanH, tanV, target) * margin, minDist, this.fitRadius * 0.15);
    const o = toOrbit(target, target.map((t, i) => t + dir[i]));
    return { target, dist, az: o.az, pol: o.pol };
  }

  /** Home (3/4 aerial) or top (plan) view fitted to the visible area. */
  frame(kind = 'home', { animate = true } = {}) {
    if (!this.content) return Promise.resolve(false);
    this.viewKind = kind === 'top' ? 'top' : 'home';
    const { w, h } = this.size;
    const aspect = Math.max(w - this.occlusion.right, 1) / Math.max(h - this.occlusion.bottom, 1);
    const dir = this.viewKind === 'top' ? topDirection(this.axis) : homeDirection(this.axis, aspect,
      this.capture ? { elevationDeg: CAPTURE_ELEVATION_DEG } : undefined);
    const margin = this.capture ? CAPTURE_MARGIN : this.viewKind === 'top' ? 1.06 : 1.04;
    const view = this.fitView(this.content.fitPoints(), dir, margin);
    this.setMoved(false);
    return this.rig.animateTo(view, { animate });
  }

  /** Frame one fitted pipe from its side, inside the visible area. */
  framePipe(id) {
    const p = this.content?.pipes.find((q) => q.id === id);
    if (!p) return Promise.resolve(false);
    const cur = this.rig.current();
    const camDir = this.camera.position.clone().sub(this.controls.target).toArray();
    const along = !(Math.abs(p.pipe.crossingDeg) >= 20);
    const dir = pipeViewDirection(p.pipe.direction, camDir, along);
    const r = p.radius;
    const pts = [...p.start, ...p.end, p.start[0], p.start[1], p.start[2] + 2 * r, p.end[0], p.end[1], p.end[2] - 2 * r];
    const view = this.fitView(pts, dir, 1.3, Math.max(1.2, cur.dist * 0.15));
    this.setMoved(false); // a framed view: no Reset view button until the user moves it
    return this.rig.animateTo(view);
  }

  saveView() {
    const v = this.rig.current();
    return { ...v, target: [...v.target], moved: this.moved, kind: this.viewKind };
  }

  restoreView(view, { animate = true } = {}) {
    if (!view) return Promise.resolve(false);
    this.viewKind = view.kind || this.viewKind;
    const done = this.rig.animateTo(view, { animate });
    this.setMoved(!!view.moved);
    return done;
  }

  /** Dolly by `factor` (< 1 moves closer), animated; a user move. */
  zoomBy(factor) {
    if (!(factor > 0)) return;
    const v = this.rig.spring ? { ...this.rig.spring.goal } : null;
    const cur = this.rig.current();
    const base = v ? { target: [v.tx, v.ty, v.tz], dist: Math.exp(v.logD), az: v.az, pol: v.pol } : cur;
    const dist = Math.min(this.controls.maxDistance, Math.max(this.controls.minDistance, base.dist * factor));
    this.rig.animateTo({ ...base, dist });
    this.setMoved(true);
  }

  // ── selection ────────────────────────────────────────────────────────────

  /** Dim everything but one pipe (its points and fitted cylinder); null clears. */
  selectPipe(id) {
    const p = id == null ? null : this.content?.pipes.find((q) => q.id === id);
    this.clearSelection({ keepDim: !!p });
    if (!p) { this.animateDim(0); return; }
    this.selected = p;
    for (const pts of this.content.runs) {
      const mine = pts.userData.run.label === 4 && pts.userData.run.pipe === p.index;
      pts.userData.selected = mine;
      // The selected pipe draws over the dimmed cloud so the trench wall cannot hide it.
      pts.material.depthTest = !mine;
      pts.renderOrder = mine ? 8 : 0;
    }
    for (const q of this.content.pipes) q.mesh.visible = q === p;
    p.mesh.material.opacity = 0.3;
    p.mesh.material.depthTest = false;
    p.mesh.renderOrder = 7;
    const rings = new THREE.Group();
    for (const end of [p.a, p.b]) {
      const pos = [];
      const dir = p.b.clone().sub(p.a).normalize();
      const e1 = new THREE.Vector3().crossVectors(dir, Math.abs(dir.z) < 0.9 ? new THREE.Vector3(0, 0, 1) : new THREE.Vector3(1, 0, 0)).normalize();
      const e2 = new THREE.Vector3().crossVectors(dir, e1);
      for (let k = 0; k <= 48; k++) {
        const t = (k / 48) * Math.PI * 2;
        pos.push(...end.clone().addScaledVector(e1, Math.cos(t) * p.radius).addScaledVector(e2, Math.sin(t) * p.radius).toArray());
      }
      const ring = new Line2(new LineGeometry().setPositions(pos), this.extraLine({ color: this.palette.accent, linewidth: 2, depthTest: false }, 'accent'));
      ring.renderOrder = 9;
      rings.add(ring);
    }
    this.extras.add(rings);
    this.selectionRings = rings;
    for (const l of this.labels) if (l.layer === 'pipes') l.selHidden = l !== p.label;
    this.animateDim(1);
  }

  clearSelection({ keepDim = false } = {}) {
    if (this.selectionRings) { this.disposeExtra(this.selectionRings); this.selectionRings = null; }
    for (const pts of this.content?.runs || []) {
      pts.userData.selected = false;
      pts.material.depthTest = true;
      pts.renderOrder = 0;
    }
    for (const q of this.content?.pipes || []) {
      q.mesh.visible = true;
      q.mesh.material.opacity = 0.18;
      q.mesh.material.depthTest = true;
      q.mesh.renderOrder = 3;
    }
    for (const l of this.labels) l.selHidden = false;
    this.selected = null;
    if (!keepDim) this.applyDim(this.dim.x);
    this.requestRender();
  }

  animateDim(goal) {
    this.dim.goal = goal;
    if (this.reduced) { this.dim.x = goal; this.dim.v = 0; this.applyDim(goal); this.requestRender(); return; }
    this.dim.active = true;
    this.requestRender();
  }

  stepDim(dt) {
    const d = this.dim;
    if (!d.active) return false;
    [d.x, d.v] = criticalStep(d.x, d.v, d.goal, springOmega(DIM_SPRING_S), dt);
    if (Math.abs(d.x - d.goal) < 0.002 && Math.abs(d.v) < 0.01) { d.x = d.goal; d.v = 0; d.active = false; }
    this.applyDim(d.x);
    return d.active;
  }

  applyDim(x) {
    for (const pts of this.content?.runs || []) pts.userData.own.uDim.value = pts.userData.selected ? 0 : x;
  }

  // ── section plane ────────────────────────────────────────────────────────

  /** Translucent orange cutting plane across the trench at `station` (null hides it). */
  setSectionStation(station) {
    const m = this.model;
    if (!m || !isNum(station)) {
      if (this.sectionPlane) this.sectionPlane.group.visible = false;
      this.requestRender();
      return;
    }
    if (!this.sectionPlane) {
      const group = new THREE.Group();
      const fill = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({
        color: this.palette.accent, transparent: true, opacity: 0.14, depthWrite: false, side: THREE.DoubleSide,
      }));
      fill.userData.role = 'accent';
      fill.renderOrder = 2;
      const edge = new Line2(new LineGeometry().setPositions([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0, -0.5, -0.5, 0]),
        this.extraLine({ color: this.palette.accent, linewidth: 1.5, opacity: 0.95 }, 'accent'));
      edge.renderOrder = 2;
      group.add(fill, edge);
      const basis = new THREE.Matrix4().makeBasis(new THREE.Vector3(...m.v), new THREE.Vector3(0, 0, 1), new THREE.Vector3(...m.u));
      group.quaternion.setFromRotationMatrix(basis);
      this.extras.add(group);
      this.sectionPlane = { group };
    }
    const p = core.profileAt(m, station);
    const halfW = (isNum(p.widthTop) ? p.widthTop : 1) / 2 + 0.45;
    const top = (isNum(p.groundZ) ? p.groundZ : m.origin[2]) + 0.3;
    const bottom = (isNum(p.floorZ) ? p.floorZ : m.origin[2] - 2) - 0.2;
    const c = this.content.local(core.fromStationOffset(m, station, 0, (top + bottom) / 2));
    const g = this.sectionPlane.group;
    g.position.set(...c);
    g.scale.set(2 * halfW, top - bottom, 1);
    g.visible = true;
    this.sectionPlane.station = station;
    this.requestRender();
  }

  // ── reveal ───────────────────────────────────────────────────────────────

  /**
   * 'surface': a short scan preview on the triangle mesh.
   * 'sweep': points appear behind a soft light band along
   * the trench axis, then floor, walls and pipes take their colours (≤ 1.2 s,
   * compressed to `budgetMs`). 'fade': a 150 ms fade. 'none': shown at once.
   * Reduced motion and scans without a trench frame fade. Any canvas input
   * finishes it. Emits tt:reveal {state}.
   */
  reveal(kind = 'sweep', { budgetMs = 1200 } = {}) {
    this.finishReveal();
    const c = this.content;
    if (!c || kind === 'none') { this.revealState = 'done'; return Promise.resolve(); }
    if (kind === 'surface') {
      if (this.reduced || !c.surface || !this.surfaceMode || this.measuring) return Promise.resolve();
      return new Promise((resolve) => {
        this.revealAnim = { surface: true, t0: performance.now(), resolve };
        this.revealState = 'running';
        this.emit('tt:reveal', { state: 'running', kind: 'surface' });
        this.requestRender();
      });
    }
    const sweep = kind === 'sweep' && !this.reduced && !!this.model && c.frame.sHi > c.frame.sLo;
    const tl = sweep ? revealTimeline(false, budgetMs) : revealTimeline(true);
    const f = c.frame;
    const band = Math.max(0.6, 0.06 * (f.sHi - f.sLo));
    return new Promise((resolve) => {
      this.revealAnim = { sweep, tl, t0: performance.now(), band, from: f.sLo - band, to: f.sHi + f.fadeLen + band, resolve };
      this.revealState = 'running';
      this.applyReveal(0);
      this.emit('tt:reveal', { state: 'running' });
      this.requestRender();
    });
  }

  stepReveal(now) {
    const r = this.revealAnim;
    if (!r) return false;
    const t = now - r.t0;
    if (r.surface) {
      const sweep = this.content.surfaceSweep.value;
      if (r.release) {
        const since = now - r.release.start;
        const [front, strength] = releaseSweep(r.release.t, since);
        if (strength < 0.002) { this.finishReveal(); return false; }
        sweep.set(front, strength);
      } else {
        if (t >= SURFACE_SWEEP_MS) { this.finishReveal(); return false; }
        sweep.set(...surfaceSweep(t));
      }
      return true;
    }
    if (t >= r.tl.total) { this.finishReveal(); return false; }
    this.applyReveal(t);
    return true;
  }

  /** Uniforms and overlay opacities at `t` ms into the reveal. */
  applyReveal(t) {
    const r = this.revealAnim;
    const c = this.content;
    if (!r || !c) return;
    const u = c.shared;
    const ease = (span) => easeInOutCubic(spanProgress(span, t));
    if (r.sweep) {
      const p = sweepEase(spanProgress(r.tl.sweep, t));
      u.uSweep.value.set(r.from + (r.to - r.from) * p, r.band, 1);
      u.uAlpha.value = 1;
    } else {
      u.uSweep.value.z = 0;
      u.uAlpha.value = ease([0, r.tl.total]);
    }
    const lit = { floor: ease(r.tl.floor), walls: ease(r.tl.walls), pipes: ease(r.tl.pipes) };
    for (const pts of c.runs) {
      const phase = PHASE[pts.userData.run.label];
      pts.userData.own.uLit.value = !r.sweep ? 1 : phase ? lit[phase] : 0;
    }
    const pipes = r.sweep ? lit.pipes : u.uAlpha.value;
    for (const q of c.pipes) if (q !== this.selected) q.mesh.material.opacity = 0.18 * pipes;
    const lines = r.sweep ? lit.walls : u.uAlpha.value;
    c.lineMaterials.forEach((m) => { m.opacity = m.userData.baseOpacity * lines; });
    c.grid.material.uniforms.uAlpha.value = this.palette.gridAlpha * (r.sweep ? ease(r.tl.sweep) : u.uAlpha.value);
    for (const l of this.labels) if (l.layer === 'pipes') l.revealHidden = pipes < 0.6;
  }

  /** Release the highlight while the camera responds to the gesture. */
  interruptReveal() {
    const r = this.revealAnim;
    if (!r?.surface || this.reduced) { this.finishReveal(); return; }
    if (r.release) return;
    const start = performance.now();
    if (!this.content.surfaceSweep.value.y) { this.finishReveal(); return; }
    r.release = { start, t: Math.min(start - r.t0, SURFACE_SWEEP_MS) };
    this.requestRender();
  }

  /** Jump to the end when the scene or display mode changes. */
  finishReveal() {
    const r = this.revealAnim;
    if (!r) return;
    this.revealAnim = null;
    const c = this.content;
    if (r.surface) {
      c.surfaceSweep.value.y = 0;
    } else if (c) {
      c.shared.uSweep.value.z = 0;
      c.shared.uAlpha.value = 1;
      for (const pts of c.runs) pts.userData.own.uLit.value = 1;
      for (const q of c.pipes) if (q !== this.selected) q.mesh.material.opacity = 0.18;
      c.lineMaterials.forEach((m) => { m.opacity = m.userData.baseOpacity; });
      c.grid.material.uniforms.uAlpha.value = this.palette.gridAlpha;
    }
    for (const l of this.labels) l.revealHidden = false;
    this.revealState = 'done';
    this.emit('tt:reveal', { state: 'done', kind: r.surface ? 'surface' : 'points' });
    this.requestRender();
    r.resolve();
  }

  // ── taps and picking ─────────────────────────────────────────────────────

  /** Measure gets the first say on a tap (returns true when it used it). */
  setTapInterceptor(fn) { this.tapInterceptor = fn; }

  onTap(e) {
    if (!this.content) return;
    if (this.tapInterceptor?.(e)) return;
    const id = this.pickPipe(e.clientX, e.clientY);
    if (id) this.emit('tt:pipe-tap', { id });
    else this.emit('tt:empty-tap', {});
  }

  /** Mouse over a fitted pipe: pointer cursor (one ray test per frame at most). */
  onHover(e) {
    if (e.pointerType !== 'mouse' || e.buttons) return;
    this.hoverAt = [e.clientX, e.clientY];
    if (this.hoverRaf) return;
    this.hoverRaf = requestAnimationFrame(() => {
      this.hoverRaf = 0;
      const over = !!this.content && !!this.pickPipe(this.hoverAt[0], this.hoverAt[1]);
      this.canvas.classList.toggle('over-pipe', over);
    });
  }

  clientToNdc(clientX, clientY) {
    const r = this.canvas.getBoundingClientRect();
    return new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
  }

  ray(clientX, clientY) {
    const rc = new THREE.Raycaster();
    rc.setFromCamera(this.clientToNdc(clientX, clientY), this.camera);
    return rc.ray;
  }

  /** Fitted pipe under a screen position (generous reach: 22 px at that depth, at least 5 cm). */
  pickPipe(clientX, clientY) {
    const c = this.content;
    if (this.capture || !c?.pipes.length) return null;
    if (!this.layerVisible.pipes && this.classVisible.get(4) === false) return null;
    const ray = this.ray(clientX, clientY);
    const hit = pickPipeAlongRay(ray.origin.toArray(), ray.direction.toArray(), c.pipes,
      (t) => Math.max(PIPE_HIT_PX * this.wpp(t), 0.05));
    return hit ? hit.id : null;
  }

  /** Border-fade visibility of a scene point, as the shader computes it. */
  fadeAt(x, y) {
    const f = this.content?.frame;
    if (this.capture || !f || !(f.fadeLen > 0)) return 1;
    const dx = x - f.origin[0], dy = y - f.origin[1];
    const s = dx * f.u[0] + dy * f.u[1] + f.s0, o = -dx * f.u[1] + dy * f.u[0];
    const ss = (e0, e1, v) => { const k = Math.min(1, Math.max(0, (v - e0) / (e1 - e0))); return k * k * (3 - 2 * k); };
    const fa = ss(f.halfAcross, f.halfAcross + f.fadeLen, Math.abs(o));
    const fs = Math.max(ss(f.sHi, f.sHi + f.fadeLen, s), 1 - ss(f.sLo - f.fadeLen, f.sLo, s));
    return 1 - Math.max(fa, fs);
  }

  /**
   * Screen-space index of the visible points for the current camera: one
   * projection pass (cached until the view changes), then every pick or
   * hover is a lookup in a 24 px bucket grid.
   */
  pickIndex() {
    const c = this.content;
    if (!c) return null;
    this.camera.updateMatrixWorld();
    const key = [...this.camera.matrixWorldInverse.elements, ...this.camera.projectionMatrix.elements, this.size.w, this.size.h].join(',');
    if (this.pickCache?.key === key) return this.pickCache;
    const m = new THREE.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse).elements;
    const ranges = c.runs.filter((pts) => pts.visible).map((pts) => [pts.userData.run.start, pts.userData.run.count]);
    const idx = buildScreenIndex(c.prepared.positions, ranges, m, this.size.w, this.size.h, { keep: (x, y) => this.fadeAt(x, y) >= 0.3 });
    this.pickCache = { key, ...idx };
    return this.pickCache;
  }

  /**
   * Snap a screen position to a visible scan point within `px` pixels (then
   * 2.5 × px), preferring the front-most surface under the cursor. Returns
   * {position (scene coords), label} or null.
   */
  pick(clientX, clientY, px = 10) {
    const idx = this.pickIndex();
    if (!idx) return null;
    const r = this.canvas.getBoundingClientRect();
    const x = clientX - r.left, y = clientY - r.top;
    for (const mult of [1, 2.5]) {
      const rad = px * mult;
      const i = nearestInIndex(idx, x, y, rad, (front) => rad * 4 * this.wpp(front));
      if (i < 0) continue;
      const pos = this.content.prepared.positions;
      return { position: new THREE.Vector3(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]), label: this.content.prepared.labels[i] };
    }
    return null;
  }

  // ── labels, markers and lines for other modules ──────────────────────────

  addLabel(el, position, layer) {
    const l = { el, position: position.clone(), layer, layerHidden: layer in this.layerVisible ? !this.layerVisible[layer] : false, shown: null };
    el.style.visibility = 'hidden';
    this.labelLayer.append(el);
    this.labels.add(l);
    this.requestRender();
    return l;
  }

  removeLabel(l) {
    if (!l) return;
    l.el.remove();
    this.labels.delete(l);
    this.requestRender();
  }

  extraLine(opts, role) {
    const m = new LineMaterial({ transparent: true, ...opts });
    m.resolution.copy(this.lineRes);
    m.userData.role = role;
    this.extraLineMaterials.add(m);
    return m;
  }

  /** A fat line through `points` (Vector3s) in the accent colour, drawn on top. */
  addLine(points, { width = 2.5, opacity = 1 } = {}) {
    const line = new Line2(new LineGeometry().setPositions(points.flatMap((p) => p.toArray())),
      this.extraLine({ color: this.palette.accent, linewidth: width, opacity, depthTest: false }, 'accent'));
    line.renderOrder = 9;
    this.extras.add(line);
    this.requestRender();
    return line;
  }

  updateLine(line, points) {
    line.geometry.setPositions(points.flatMap((p) => p.toArray()));
    this.requestRender();
  }

  /** Screen-constant dot (radius `px`) with a light rim, always on top. */
  addMarker(position, px = 5, { ring = false, opacity = 1 } = {}) {
    const group = new THREE.Group();
    const rim = new THREE.Mesh(this.sphereGeo, new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true, opacity }));
    rim.renderOrder = 10;
    rim.userData.scale = (px + 1.5) / px;
    const dot = new THREE.Mesh(this.sphereGeo, new THREE.MeshBasicMaterial({ color: this.palette.accent, depthTest: false, transparent: true, opacity: ring ? 0 : opacity }));
    dot.renderOrder = 11;
    dot.userData.role = 'accent';
    dot.userData.scale = ring ? 0.55 : 1;
    if (ring) { rim.material.color.set(this.palette.accent); rim.userData.role = 'accent'; dot.material.opacity = 0; }
    group.add(rim, dot);
    group.position.copy(position);
    group.userData.px = px;
    this.extras.add(group);
    this.markers.add(group);
    this.requestRender();
    return group;
  }

  disposeExtra(obj) {
    if (!obj) return;
    this.extras.remove(obj);
    this.markers.delete(obj);
    obj.traverse((o) => {
      if (o.geometry && o.geometry !== this.sphereGeo) o.geometry.dispose();
      if (o.material) { this.extraLineMaterials.delete(o.material); o.material.dispose(); }
    });
    this.requestRender();
  }

  /** Keep markers a constant pixel size and HTML tags glued to their 3D anchor. */
  updateScreenSized() {
    for (const g of this.markers) {
      const s = g.userData.px * this.wpp(this.camera.position.distanceTo(g.position));
      for (const child of g.children) child.scale.setScalar(s * (child.userData.scale || 1));
    }
    if (!this.labels.size) return;
    this.camera.updateMatrixWorld();
    const v = new THREE.Vector3();
    const { w, h } = this.size;
    for (const l of this.labels) {
      v.copy(l.position).project(this.camera);
      const on = !l.layerHidden && !l.selHidden && v.z > -1 && v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
      if (on !== l.shown) { l.el.style.visibility = on ? '' : 'hidden'; l.shown = on; }
      const fade = !!l.revealHidden;
      if (fade !== l.faded) { l.el.toggleAttribute('data-faded', fade); l.faded = fade; }
      if (!on) continue;
      const x = (v.x * 0.5 + 0.5) * w, y = (-v.y * 0.5 + 0.5) * h;
      l.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) translate(-50%, calc(-100% - 6px))`;
    }
  }

  // ── geometry helpers for the app ─────────────────────────────────────────

  /** Client position of the centre of the unobstructed canvas area (keyboard aiming, tips). */
  visibleCentreClient() {
    const r = this.canvas.getBoundingClientRect();
    return { x: r.left + (r.width - this.occlusion.right) / 2, y: r.top + (r.height - this.occlusion.bottom) / 2 };
  }

  /** Client pixel position of a scene point. */
  toClient(p) {
    this.camera.updateMatrixWorld();
    const v = p.clone().project(this.camera);
    const r = this.canvas.getBoundingClientRect();
    return { x: r.left + (v.x * 0.5 + 0.5) * r.width, y: r.top + (-v.y * 0.5 + 0.5) * r.height, depth: v.z };
  }

  /** Scene coordinates of a LOCAL point (subtracts the render centre). */
  local(p) {
    const c = this.content?.centre || [0, 0, 0];
    return new THREE.Vector3(p[0] - c[0], p[1] - c[1], p[2] - c[2]);
  }

  // ── frames as images ─────────────────────────────────────────────────────

  /** The current frame (with its tags) drawn into a 2D canvas, `scale` × the drawing buffer. */
  captureFrame(scale = 0.5) {
    this.render();
    const src = this.renderer.domElement;
    const out = document.createElement('canvas');
    out.width = Math.max(1, Math.round(src.width * scale));
    out.height = Math.max(1, Math.round(src.height * scale));
    const g = out.getContext('2d');
    g.drawImage(src, 0, 0, out.width, out.height);
    const k = out.width / Math.max(1, this.size.w);
    const base = this.labelLayer.getBoundingClientRect();
    for (const l of this.labels) {
      if (!l.shown || l.faded) continue;
      const r = l.el.getBoundingClientRect();
      const cs = getComputedStyle(l.el);
      const x = (r.left - base.left) * k, y = (r.top - base.top) * k, w = r.width * k, hh = r.height * k;
      g.fillStyle = cs.backgroundColor;
      g.beginPath();
      g.roundRect?.(x, y, w, hh, hh / 2);
      g.fill();
      g.fillStyle = cs.color;
      g.font = `${cs.fontWeight} ${parseFloat(cs.fontSize) * k}px ${cs.fontFamily}`;
      g.textBaseline = 'middle';
      g.textAlign = 'right';
      g.fillText(l.el.textContent, x + w - parseFloat(cs.paddingRight) * k, y + hh / 2);
    }
    return out;
  }

  /**
   * Thumbnail of a scan rendered with the same shader into an offscreen
   * target (home view framed for the image), as a JPEG blob. Leaves the live
   * view untouched.
   */
  async renderSnapshot(prepared, model, { width = 960, height = 600, theme = this.themeName } = {}) {
    const appearance = theme === 'dark' ? 'dark' : 'light';
    const palette = prepared.rgb ? { ...PALETTES[appearance], bg: CAPTURE_BG } : PALETTES[appearance];
    const res = new THREE.Vector2(width, height);
    const scale = height / (2 * Math.tan((FOV * Math.PI) / 360));
    const content = new ScanContent(prepared, model, palette, { lineRes: res, pointScale: scale });
    content.shared.uSize.value = this.pointSize;
    content.shared.uMinPx.value = MIN_POINT_PX;
    content.shared.uMaxPx.value = 10;
    content.overlays.grid.visible = false;
    if (prepared.rgb) {
      content.shared.uCapture.value = true;
      content.shared.uMode.value = 2;
      content.shared.uSize.value = CAPTURE_POINT_SIZE;
      content.shared.uMinPx.value = CAPTURE_MIN_PX;
      content.shared.uMaxPx.value = CAPTURE_MAX_PX;
      content.overlays.pipes.visible = false;
      content.overlays.outline.visible = false;
    }
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(palette.bg);
    scene.add(content.group);
    const cam = new THREE.PerspectiveCamera(FOV, width / height, 0.01, 1000);
    cam.up.set(0, 0, 1);
    const axis = model ? [model.u[0], model.u[1]] : [1, 0];
    const t = Math.tan((FOV * Math.PI) / 360);
    const dir = homeDirection(axis, width / height, prepared.rgb ? { elevationDeg: CAPTURE_ELEVATION_DEG } : undefined);
    const pts = content.fitPoints();
    const target = fitTarget(pts, dir);
    // The thumbnail can use more of its frame because no chrome overlaps it.
    const dist = fitDistance(pts, dir, t * (width / height), t, target) * (prepared.rgb ? 1.08 : 1.04);
    const radius = Math.max(prepared.fit?.radius || 5, 0.25);
    cam.near = Math.max(radius / 2000, 0.002);
    cam.far = dist + radius * 6;
    cam.position.set(...target.map((v, i) => v + dir[i] * dist));
    cam.lookAt(new THREE.Vector3(...target));
    cam.updateProjectionMatrix();

    const rt = new THREE.WebGLRenderTarget(width, height, { samples: 4 });
    const pixels = new Uint8Array(width * height * 4);
    const prevTarget = this.renderer.getRenderTarget();
    const prevClear = this.renderer.getClearColor(new THREE.Color());
    try {
      this.renderer.setRenderTarget(rt);
      this.renderer.setClearColor(palette.bg);
      this.renderer.render(scene, cam);
      this.renderer.readRenderTargetPixels(rt, 0, 0, width, height, pixels);
    } finally {
      this.renderer.setRenderTarget(prevTarget);
      this.renderer.setClearColor(prevClear);
      rt.dispose();
      content.dispose();
    }
    const out = document.createElement('canvas');
    out.width = width;
    out.height = height;
    const g = out.getContext('2d');
    const img = g.createImageData(width, height);
    const row = width * 4;
    for (let y = 0; y < height; y++) img.data.set(pixels.subarray((height - 1 - y) * row, (height - y) * row), y * row);
    g.putImageData(img, 0, 0);
    this.requestRender();
    return new Promise((resolve, reject) => out.toBlob((b) => (b ? resolve(b) : reject(new Error('Snapshot failed'))), 'image/jpeg', 0.85));
  }

  /** Average ms per synchronous full render (CPU submit + GPU), for performance checks. */
  benchmark(frames = 60) {
    const gl = this.renderer.getContext();
    const px = new Uint8Array(4);
    this.updateScreenSized();
    this.renderer.render(this.scene, this.camera);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    const t0 = performance.now();
    for (let i = 0; i < frames; i++) this.renderer.render(this.scene, this.camera);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    return (performance.now() - t0) / frames;
  }
}
