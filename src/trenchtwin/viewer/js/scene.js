// three.js scene: point cloud (one object per label), trench and pipe
// overlays, section plane, measurement graphics, camera framing and picking.
// Renders on demand only: an idle viewer costs no GPU time.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Line2 } from 'three/addons/lines/Line2.js';
import { LineGeometry } from 'three/addons/lines/LineGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';

import { fromStationOffset, isNum, niceStep, profileAt, stationRange } from './core.js';

// Colours are sRGB hex values shown exactly as given (same as the CSS).
THREE.ColorManagement.enabled = false;

const THEMES = {
  dark: { bg: 0x1c1c1e, grid: 0xffffff, gridOpacity: 0.09, outline: 0x0a84ff, plane: 0x0a84ff, measure: 0xffd60a },
  light: { bg: 0xfafafc, grid: 0x000000, gridOpacity: 0.08, outline: 0x007aff, plane: 0x007aff, measure: 0xc98a00 },
};

/** Round, antialiased points instead of GL squares (fragment discard + soft edge). */
function roundPoints(material) {
  material.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <clipping_planes_fragment>',
      '#include <clipping_planes_fragment>\n  vec2 pc = gl_PointCoord - 0.5; if (dot(pc, pc) > 0.25) discard;',
    );
  };
  return material;
}

export class TrenchScene {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {HTMLElement} labelLayer absolutely positioned layer for HTML labels
   */
  constructor(canvas, labelLayer) {
    this.canvas = canvas;
    this.labelLayer = labelLayer;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
    this.camera.up.set(0, 0, 1); // data is z-up
    this.camera.position.set(8, -8, 6);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.maxPolarAngle = Math.PI * 0.72; // a little below the horizon, never upside down
    this.controls.listenToKeyEvents(canvas); // arrows pan, Shift/Ctrl + arrows orbit
    this.setReducedMotion(false);

    this.cloudGroup = new THREE.Group();
    this.overlayGroup = new THREE.Group();
    this.measureGroup = new THREE.Group();
    this.scene.add(this.cloudGroup, this.overlayGroup, this.measureGroup);
    this.layers = { outline: new THREE.Group(), pipes: new THREE.Group(), grid: new THREE.Group() };
    Object.values(this.layers).forEach((g) => this.overlayGroup.add(g));
    this.sectionPlane = null;

    this.lineMaterials = new Set();
    this.pointObjects = new Map(); // label -> THREE.Points
    this.pointMaterial = roundPoints(new THREE.PointsMaterial({ size: 0.025, vertexColors: true, sizeAttenuation: true }));
    this.colorSets = {};
    this.colorMode = 'class';

    this.centre = [0, 0, 0];
    this.fitPoints = [];
    this.radius = 5;
    this.axis = new THREE.Vector3(1, 0, 0);
    this.view = 'home';
    this.autoFrame = false;
    this.occlusion = { right: 0, bottom: 0 };
    this.size = { w: 1, h: 1 };
    this.themeName = 'dark';
    this.theme = THEMES.dark;

    this.htmlLabels = new Set(); // {el, position: Vector3, layer}
    this.markers = new Set(); // screen-constant spheres
    this.sphereGeo = new THREE.SphereGeometry(1, 16, 12);
    this.raycaster = new THREE.Raycaster();
    this.dirty = true;
    this.frames = 0;

    this.controls.addEventListener('change', () => this.requestRender());
    this.controls.addEventListener('start', () => { this.autoFrame = false; });
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
    this.setTheme('dark');
    this.renderer.setAnimationLoop(() => this.tick());
  }

  // ── lifecycle ──────────────────────────────────────────────────────────────

  setReducedMotion(reduced) {
    this.controls.enableDamping = !reduced;
    this.controls.dampingFactor = 0.12;
  }

  requestRender() { this.dirty = true; }

  tick() {
    const moved = this.controls.update();
    if (!this.dirty && !moved) return;
    this.dirty = false;
    this.updateScreenSized();
    this.renderer.render(this.scene, this.camera);
    this.frames++;
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.size.w = Math.max(1, Math.round(r.width));
    this.size.h = Math.max(1, Math.round(r.height));
    this.renderer.setSize(this.size.w, this.size.h, false);
    this.lineMaterials.forEach((m) => m.resolution.set(this.size.w, this.size.h));
    this.applyProjection();
    if (this.autoFrame) this.frame(this.view, { keepAuto: true });
    this.requestRender();
  }

  /**
   * Area of the canvas covered by UI (side panel / bottom sheet), in CSS px.
   * The projection centre moves into the visible part, so the trench is
   * framed where the user can actually see it.
   */
  setOcclusion(right, bottom) {
    const r = Math.max(0, Math.min(right, this.size.w * 0.6));
    const b = Math.max(0, Math.min(bottom, this.size.h * 0.7));
    if (r === this.occlusion.right && b === this.occlusion.bottom) return;
    this.occlusion = { right: r, bottom: b };
    this.applyProjection();
    if (this.autoFrame) this.frame(this.view, { keepAuto: true });
    this.requestRender();
  }

  applyProjection() {
    const { w, h } = this.size;
    const { right, bottom } = this.occlusion;
    const fullW = w + right, fullH = h + bottom;
    this.camera.aspect = fullW / fullH;
    this.camera.setViewOffset(fullW, fullH, right, bottom, w, h);
    this.camera.updateProjectionMatrix();
  }

  /** World units per CSS pixel at `dist` from the camera. */
  worldPerPixel(dist) {
    const fullH = this.size.h + this.occlusion.bottom;
    return (2 * Math.tan((this.camera.fov * Math.PI) / 360) * dist) / fullH;
  }

  setTheme(name) {
    this.themeName = name === 'light' ? 'light' : 'dark';
    this.theme = THEMES[this.themeName];
    this.scene.background = new THREE.Color(this.theme.bg);
    this.renderer.setClearColor(this.theme.bg);
    this.rebuildGrid();
    this.lineMaterials.forEach((m) => {
      if (m.userData.role === 'outline') m.color.setHex(this.theme.outline);
      if (m.userData.role === 'measure') m.color.setHex(this.theme.measure);
      if (m.userData.role === 'plane') m.color.setHex(this.theme.plane);
    });
    this.markers.forEach((m) => { if (m.userData.role === 'measure') m.material.color.setHex(this.theme.measure); });
    if (this.sectionPlane) this.sectionPlane.fill.material.color.setHex(this.theme.plane);
    this.requestRender();
  }

  makeLineMaterial(opts, role) {
    const m = new LineMaterial({ transparent: true, ...opts });
    m.resolution.set(this.size.w, this.size.h);
    m.userData.role = role;
    this.lineMaterials.add(m);
    return m;
  }

  disposeTree(root) {
    root.traverse((o) => {
      if (o.geometry && o.geometry !== this.sphereGeo) o.geometry.dispose();
      const mats = o.material ? (Array.isArray(o.material) ? o.material : [o.material]) : [];
      mats.forEach((m) => {
        if (m === this.pointMaterial) return;
        this.lineMaterials.delete(m);
        m.dispose();
      });
    });
    root.clear();
  }

  // ── point cloud ────────────────────────────────────────────────────────────

  /**
   * @param grouped output of core.groupByLabel (positions already centred)
   * @param colorSets {class: Uint8Array, height: Uint8Array, rgb?: Uint8Array}
   */
  setCloud(grouped, colorSets, centre) {
    this.disposeTree(this.cloudGroup);
    this.pointObjects.clear();
    this.centre = centre;
    this.colorSets = colorSets;
    const mode = colorSets[this.colorMode] ? this.colorMode : 'class';
    for (const run of grouped.runs) {
      const g = new THREE.BufferGeometry();
      const pos = grouped.positions.subarray(run.start * 3, (run.start + run.count) * 3);
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setAttribute('color', this.colorAttribute(colorSets[mode], run));
      g.computeBoundingSphere();
      const pts = new THREE.Points(g, this.pointMaterial);
      pts.userData = { label: run.label, run };
      this.pointObjects.set(run.label, pts);
      this.cloudGroup.add(pts);
    }
    this.colorMode = mode;
    this.requestRender();
  }

  colorAttribute(colors, run) {
    return new THREE.BufferAttribute(colors.subarray(run.start * 3, (run.start + run.count) * 3), 3, true);
  }

  setColorMode(mode) {
    if (!this.colorSets[mode]) return false;
    this.colorMode = mode;
    for (const pts of this.pointObjects.values()) {
      pts.geometry.setAttribute('color', this.colorAttribute(this.colorSets[mode], pts.userData.run));
    }
    this.requestRender();
    return true;
  }

  setLabelVisible(label, visible) {
    const pts = this.pointObjects.get(label);
    if (pts) pts.visible = visible;
    this.requestRender();
  }

  setPointSize(size) {
    this.pointMaterial.size = size;
    this.requestRender();
  }

  // ── overlays ───────────────────────────────────────────────────────────────

  local(p) { return new THREE.Vector3(p[0] - this.centre[0], p[1] - this.centre[1], p[2] - this.centre[2]); }

  vec(x, y, z) { return new THREE.Vector3(x, y, z); }

  /** Trench outline, floor edges, end walls and pipe cylinders from the trench model. */
  setOverlays(model) {
    this.disposeTree(this.layers.outline);
    this.disposeTree(this.layers.pipes);
    this.htmlLabels.forEach((l) => { if (l.layer === 'pipes') { l.el.remove(); this.htmlLabels.delete(l); } });
    this.model = model;
    if (!model) { this.rebuildGrid(); this.requestRender(); return; }

    // Top edge: the fitted outline polygon exactly as exported (DXF/GeoJSON).
    if (model.outline.length >= 2) {
      const pos = model.outline.flatMap((p) => this.local(p).toArray());
      const top = new Line2(new LineGeometry().setPositions(pos),
        this.makeLineMaterial({ color: this.theme.outline, linewidth: 2.5, depthTest: false }, 'outline'));
      top.renderOrder = 5;
      this.layers.outline.add(top);
    }
    // Floor edges at ±bottom width from the invert line; broken where the profile has no data.
    const segs = [];
    const corner = (i, side) => {
      const s = model.stations[i];
      const c = model.centerline[i];
      const wb = model.widthBottom[i];
      if (!c || !isNum(s) || !isNum(wb) || !isNum(model.floorZ[i])) return null;
      const p = fromStationOffset(model, s, side * wb / 2, model.floorZ[i]);
      return this.local(p);
    };
    for (const side of [-1, 1]) {
      for (let i = 0; i + 1 < model.centerline.length; i++) {
        const a = corner(i, side), b = corner(i + 1, side);
        if (a && b) segs.push(...a.toArray(), ...b.toArray());
      }
    }
    // Wall edges at both ends: floor corner up to the top corner at ground level.
    const [sLo, sHi] = stationRange(model);
    for (const s of [sLo, sHi]) {
      const p = profileAt(model, s);
      if (![p.floorZ, p.groundZ, p.widthBottom, p.widthTop].every(isNum)) continue;
      for (const side of [-1, 1]) {
        const a = this.local(fromStationOffset(model, s, side * p.widthBottom / 2, p.floorZ));
        const b = this.local(fromStationOffset(model, s, side * p.widthTop / 2, p.groundZ));
        segs.push(...a.toArray(), ...b.toArray());
      }
    }
    if (segs.length) {
      const floor = new LineSegments2(new LineSegmentsGeometry().setPositions(segs),
        this.makeLineMaterial({ color: this.theme.outline, linewidth: 1.5, opacity: 0.75, depthTest: false }, 'outline'));
      floor.renderOrder = 4;
      this.layers.outline.add(floor);
    }

    // Pipes: translucent cylinders over the fitted extent, with ring edges.
    const up = new THREE.Vector3(0, 1, 0);
    model.pipes.forEach((pipe, i) => {
      if (!(pipe.length > 1e-3)) return;
      const a = this.local(pipe.start), b = this.local(pipe.end);
      const dir = b.clone().sub(a).normalize();
      const color = new THREE.Color(pipe.color);
      const geo = new THREE.CylinderGeometry(pipe.radius, pipe.radius, pipe.length, 40, 1, true);
      const mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: 0.32, depthWrite: false, side: THREE.DoubleSide,
      }));
      mesh.position.copy(a).add(b).multiplyScalar(0.5);
      mesh.quaternion.setFromUnitVectors(up, dir);
      mesh.renderOrder = 3;
      const closed = new THREE.CylinderGeometry(pipe.radius, pipe.radius, pipe.length, 40, 1, false);
      const edges = new THREE.LineSegments(new THREE.EdgesGeometry(closed, 40),
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 }));
      closed.dispose();
      mesh.add(edges);
      mesh.userData.pipe = pipe;
      this.layers.pipes.add(mesh);
      // Labels spread along the pipes so parallel pipes do not stack their tags.
      const f = model.pipes.length > 1 ? 0.2 + 0.6 * (i / (model.pipes.length - 1)) : 0.5;
      const at = a.clone().lerp(b, f).add(new THREE.Vector3(0, 0, pipe.radius * 1.4));
      const el = document.createElement('div');
      el.className = 'tag tag-pipe';
      el.style.setProperty('--tag', pipe.color);
      el.textContent = `${pipe.id} · DN ${Math.round(pipe.diameterMm)}`;
      this.labelLayer.append(el);
      this.htmlLabels.add({ el, position: at, layer: 'pipes', anchor: 'above' });
    });
    this.rebuildGrid();
    this.requestRender();
  }

  /** Metric grid on world-aligned multiples of the step (lines at real coordinates). */
  rebuildGrid() {
    this.disposeTree(this.layers.grid);
    const span = Math.max(this.radius * 2.2, 2);
    const step = niceStep(span / 16);
    const half = Math.ceil(span / 2 / step) * step;
    const z = this.model && isNum(this.model.depthMean)
      ? Math.min(...this.model.floorZ.filter(isNum), this.model.origin[2] - this.model.depthMean) - this.centre[2] - 0.01
      : this.gridZ ?? -1;
    if (!isNum(z)) return;
    // World coordinate of the scene origin, snapped to the grid step.
    const cx = Math.round(this.centre[0] / step) * step - this.centre[0];
    const cy = Math.round(this.centre[1] / step) * step - this.centre[1];
    const pos = [];
    for (let k = -half; k <= half + 1e-9; k += step) {
      pos.push(cx + k, cy - half, z, cx + k, cy + half, z);
      pos.push(cx - half, cy + k, z, cx + half, cy + k, z);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({
      color: this.theme.grid, transparent: true, opacity: this.theme.gridOpacity, depthWrite: false,
    }));
    lines.renderOrder = -1;
    this.layers.grid.add(lines);
    this.gridStep = step;
    this.requestRender();
  }

  setLayerVisible(name, visible) {
    if (!this.layers[name]) return;
    this.layers[name].visible = visible;
    this.htmlLabels.forEach((l) => { if (l.layer === name) l.hidden = !visible; });
    this.requestRender();
  }

  /** Translucent cutting plane across the trench at `station` (null hides it). */
  setSectionStation(station) {
    if (this.sectionPlane) {
      this.disposeTree(this.sectionPlane.group);
      this.scene.remove(this.sectionPlane.group);
      this.sectionPlane = null;
    }
    const m = this.model;
    if (!m || !isNum(station)) { this.requestRender(); return; }
    const p = profileAt(m, station);
    const halfW = (isNum(p.widthTop) ? p.widthTop : 1) / 2 + 0.5;
    const top = (isNum(p.groundZ) ? p.groundZ : m.origin[2]) + 0.35;
    const bottom = (isNum(p.floorZ) ? p.floorZ : m.origin[2] - 2) - 0.25;
    const centre = this.local(fromStationOffset(m, station, 0, (top + bottom) / 2));
    const group = new THREE.Group();
    const basis = new THREE.Matrix4().makeBasis(
      new THREE.Vector3(...m.v), new THREE.Vector3(0, 0, 1), new THREE.Vector3(...m.u));
    group.quaternion.setFromRotationMatrix(basis);
    group.position.copy(centre);
    const fill = new THREE.Mesh(new THREE.PlaneGeometry(2 * halfW, top - bottom),
      new THREE.MeshBasicMaterial({ color: this.theme.plane, transparent: true, opacity: 0.12, depthWrite: false, side: THREE.DoubleSide }));
    fill.renderOrder = 2;
    const hw = halfW, hh = (top - bottom) / 2;
    const frame = new Line2(new LineGeometry().setPositions([-hw, -hh, 0, hw, -hh, 0, hw, hh, 0, -hw, hh, 0, -hw, -hh, 0]),
      this.makeLineMaterial({ color: this.theme.plane, linewidth: 1.5, opacity: 0.9 }, 'plane'));
    group.add(fill, frame);
    this.scene.add(group);
    this.sectionPlane = { group, fill, station };
    this.requestRender();
  }

  // ── camera ─────────────────────────────────────────────────────────────────

  /** Points used to fit the view: a sample of the cloud within robust bounds plus overlays. */
  setFitPoints(points, radius, axis) {
    this.fitPoints = points;
    this.radius = Math.max(radius, 0.25);
    if (axis) this.axis.set(axis[0], axis[1], 0).normalize();
    this.gridZ = points.length ? Math.min(...points.map((p) => p.z)) : -1;
  }

  /**
   * Fit the scene into the visible part of the canvas.
   * `home`: oblique 3/4 view across the trench; `top`: plan view with the
   * trench axis horizontal on screen.
   */
  frame(kind = 'home', { keepAuto = false } = {}) {
    this.view = kind;
    if (!keepAuto) this.autoFrame = true;
    const axis = this.axis, across = new THREE.Vector3(-axis.y, axis.x, 0);
    const dir = kind === 'top'
      ? new THREE.Vector3(0, 0, 1).addScaledVector(across, -0.002)
      : new THREE.Vector3().addScaledVector(across, -1).addScaledVector(axis, -0.42).add(new THREE.Vector3(0, 0, 0.78));
    dir.normalize();
    const f = dir.clone().negate();
    const right = new THREE.Vector3().crossVectors(f, new THREE.Vector3(0, 0, 1)).normalize();
    const upv = new THREE.Vector3().crossVectors(right, f).normalize();
    const fullH = this.size.h + this.occlusion.bottom;
    const tan = Math.tan((this.camera.fov * Math.PI) / 360);
    const tanV = (tan * (this.size.h - this.occlusion.bottom)) / fullH;
    const tanH = (tan * (this.size.w - this.occlusion.right)) / fullH;
    let dist = this.radius * 0.5;
    for (const c of this.fitPoints) {
      const depth = c.dot(f);
      dist = Math.max(dist, Math.abs(c.dot(right)) / tanH - depth, Math.abs(c.dot(upv)) / tanV - depth);
    }
    dist *= 1.08;
    this.controls.minDistance = this.radius * 0.01;
    this.controls.maxDistance = Math.max(dist * 5, this.radius * 12);
    this.camera.near = Math.max(this.radius / 2000, 0.002);
    this.camera.far = this.controls.maxDistance + this.radius * 4;
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    this.camera.position.copy(dir.multiplyScalar(dist));
    this.controls.update();
    this.requestRender();
  }

  /** Smoothly bring `target` (scene coords) to the view centre without changing the angle. */
  focus(target) {
    const delta = target.clone().sub(this.controls.target);
    this.controls.target.add(delta);
    this.camera.position.add(delta);
    this.autoFrame = false;
    this.controls.update();
    this.requestRender();
  }

  // ── picking & measuring ────────────────────────────────────────────────────

  clientToNdc(clientX, clientY) {
    const r = this.canvas.getBoundingClientRect();
    return new THREE.Vector2(((clientX - r.left) / r.width) * 2 - 1, -((clientY - r.top) / r.height) * 2 + 1);
  }

  /** Client position of the centre of the unobstructed canvas area (keyboard aiming). */
  visibleCentreClient() {
    const r = this.canvas.getBoundingClientRect();
    return { x: r.left + (r.width - this.occlusion.right) / 2, y: r.top + (r.height - this.occlusion.bottom) / 2 };
  }

  /**
   * Snap a screen position to the nearest visible cloud point within `px`
   * pixels, preferring the front-most surface. Returns scene coordinates.
   */
  pick(clientX, clientY, px = 10) {
    const objects = [...this.pointObjects.values()].filter((o) => o.visible);
    if (!objects.length) return null;
    this.raycaster.setFromCamera(this.clientToNdc(clientX, clientY), this.camera);
    const base = this.worldPerPixel(this.camera.position.distanceTo(this.controls.target));
    for (const mult of [1, 2.5]) {
      const thr = px * mult * base;
      this.raycaster.params.Points.threshold = thr;
      const hits = this.raycaster.intersectObjects(objects, false);
      if (!hits.length) continue;
      const front = hits[0].distance;
      let best = null;
      for (const h of hits) {
        if (h.distance - front > thr * 4) break;
        if (!best || h.distanceToRay < best.distanceToRay) best = h;
      }
      const attr = best.object.geometry.attributes.position;
      return { position: new THREE.Vector3().fromBufferAttribute(attr, best.index), label: best.object.userData.label };
    }
    return null;
  }

  addMarker(position, px, role, opacity = 1) {
    const color = role === 'measure' ? this.theme.measure : 0xffffff;
    const m = new THREE.Mesh(this.sphereGeo, new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true, opacity }));
    m.position.copy(position);
    m.renderOrder = 10;
    m.userData = { px, role };
    this.measureGroup.add(m);
    this.markers.add(m);
    this.requestRender();
    return m;
  }

  removeMarker(m) {
    if (!m) return;
    this.measureGroup.remove(m);
    this.markers.delete(m);
    m.material.dispose();
    this.requestRender();
  }

  /** Line + end markers + distance tag for a finished measurement. */
  addMeasurement(a, b, text) {
    const line = new Line2(new LineGeometry().setPositions([a.x, a.y, a.z, b.x, b.y, b.z]),
      this.makeLineMaterial({ color: this.theme.measure, linewidth: 2.5, depthTest: false }, 'measure'));
    line.renderOrder = 9;
    this.measureGroup.add(line);
    const markers = [this.addMarker(a, 5, 'measure'), this.addMarker(b, 5, 'measure')];
    const el = document.createElement('div');
    el.className = 'tag tag-measure';
    el.textContent = text;
    this.labelLayer.append(el);
    const label = { el, position: a.clone().add(b).multiplyScalar(0.5), layer: 'measure', anchor: 'above' };
    this.htmlLabels.add(label);
    this.requestRender();
    return { line, markers, label };
  }

  removeMeasurement(item) {
    item.markers.forEach((m) => this.removeMarker(m));
    this.measureGroup.remove(item.line);
    this.lineMaterials.delete(item.line.material);
    item.line.geometry.dispose();
    item.line.material.dispose();
    item.label.el.remove();
    this.htmlLabels.delete(item.label);
    this.requestRender();
  }

  /** Keep markers a constant pixel size and HTML tags glued to their 3D anchor. */
  updateScreenSized() {
    for (const m of this.markers) m.scale.setScalar(m.userData.px * this.worldPerPixel(this.camera.position.distanceTo(m.position)));
    const v = new THREE.Vector3();
    for (const l of this.htmlLabels) {
      v.copy(l.position).project(this.camera);
      const visible = !l.hidden && v.z > -1 && v.z < 1 && Math.abs(v.x) < 1.1 && Math.abs(v.y) < 1.1;
      l.el.hidden = !visible;
      if (!visible) continue;
      const x = (v.x * 0.5 + 0.5) * this.size.w, y = (-v.y * 0.5 + 0.5) * this.size.h;
      l.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -130%)`;
    }
  }

  /** Client pixel position of a scene point (tests and keyboard helpers). */
  toClient(p) {
    const v = p.clone().project(this.camera);
    const r = this.canvas.getBoundingClientRect();
    return { x: r.left + (v.x * 0.5 + 0.5) * r.width, y: r.top + (-v.y * 0.5 + 0.5) * r.height, depth: v.z };
  }

  /** Average ms per synchronous full render (CPU submit + GPU), for perf checks. */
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

  clearScan() {
    this.disposeTree(this.cloudGroup);
    this.pointObjects.clear();
    this.setOverlays(null);
    this.setSectionStation(null);
  }
}
