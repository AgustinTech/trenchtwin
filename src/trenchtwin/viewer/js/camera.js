// Camera rig: OrbitControls for the gestures (1:1 while the finger is down),
// iOS-style inertia after release, and a critically damped spring for every
// programmatic move (frame, framePipe, restoreView, zoom keys). A gesture
// always wins: it stops the spring or the inertia where they are.
// Also owns the canvas pointer state that tells taps from drags.
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { criticalStep, fromOrbit, shortestAngle, springOmega, toOrbit } from './scenemath.js';

const KEYS = ['tx', 'ty', 'tz', 'logD', 'az', 'pol'];
const CAMERA_SPRING_S = 0.6; // motion token `camera`
// Velocity e-folding time after release, per orbit coordinate (s): panning and
// zooming coast like a scroll view; rotation settles sooner and its speed is
// capped, so a quick flick turns the trench, it does not spin it.
const INERTIA_TAU = { tx: 0.3, ty: 0.3, tz: 0.3, logD: 0.25, az: 0.18, pol: 0.18 };
const MAX_SPIN = 4; // rad/s at release
const SAMPLE_WINDOW_MS = 100;
const TAP_MS = 600;

export class CameraRig {
  /**
   * @param {THREE.PerspectiveCamera} camera  z-up camera
   * @param {HTMLCanvasElement} canvas
   * @param hooks {onChange(), onUserMove(), onTap(event), onPointerDown(event), pixelWorld(dist) → world units per px}
   */
  constructor(camera, canvas, hooks) {
    this.camera = camera;
    this.canvas = canvas;
    this.hooks = hooks;
    this.reduced = false;
    this.spring = null; // {goal, vel, resolve, omega}
    this.inertia = null; // {vel}
    this.interacting = false;
    this.samples = [];
    this.tapDown = null;
    this.pointers = new Set();

    // Arrow keys move the camera too: mark them as user input before the controls see them.
    canvas.addEventListener('keydown', (e) => {
      if (e.key.startsWith('Arrow')) { this.stop(); this.interacting = true; }
    }, true);

    const c = new OrbitControls(camera, canvas);
    c.enableDamping = false; // inertia is ours (frame-rate independent, iOS deceleration)
    c.screenSpacePanning = true;
    c.zoomToCursor = true;
    c.minPolarAngle = 0.001;
    c.maxPolarAngle = Math.PI * 0.55; // a little below the horizon, never from underneath
    c.listenToKeyEvents(canvas); // arrows pan, Shift + arrows orbit
    c.addEventListener('start', () => {
      this.stop();
      this.interacting = true;
      this.samples = [];
    });
    c.addEventListener('change', () => {
      if (this.interacting) {
        this.record();
        hooks.onUserMove?.();
      }
      hooks.onChange?.();
    });
    c.addEventListener('end', () => {
      this.interacting = false;
      this.startInertia();
    });
    this.controls = c;

    canvas.addEventListener('pointerdown', (e) => this.onDown(e));
    canvas.addEventListener('pointermove', (e) => this.onMove(e));
    canvas.addEventListener('pointerup', (e) => this.onUp(e, false));
    canvas.addEventListener('pointercancel', (e) => this.onUp(e, true));
  }

  setReducedMotion(reduced) {
    this.reduced = reduced;
    if (reduced) this.inertia = null;
  }

  // ── orbit state ─────────────────────────────────────────────────────────

  /** Current view as orbit coordinates: {target:[x,y,z], dist, az, pol}. */
  current() {
    const t = this.controls.target;
    const o = toOrbit([t.x, t.y, t.z], this.camera.position.toArray());
    return { target: [t.x, t.y, t.z], dist: o.dist, az: o.az, pol: o.pol };
  }

  vector(view) {
    return { tx: view.target[0], ty: view.target[1], tz: view.target[2], logD: Math.log(view.dist), az: view.az, pol: view.pol };
  }

  apply(s) {
    const target = [s.tx, s.ty, s.tz];
    const pol = Math.min(this.controls.maxPolarAngle, Math.max(this.controls.minPolarAngle, s.pol));
    const dist = Math.min(this.controls.maxDistance, Math.max(this.controls.minDistance, Math.exp(s.logD)));
    this.controls.target.set(...target);
    this.camera.position.set(...fromOrbit(target, dist, s.az, pol));
    this.camera.lookAt(this.controls.target);
    this.hooks.onChange?.();
  }

  /** Jump to a view (no motion). */
  set(view) {
    this.stop();
    this.apply(this.vector(view));
  }

  /**
   * Spring to a view with the `camera` token (critically damped, 0.6 s). A
   * new target mid-flight keeps the current velocity; a gesture stops it.
   * Resolves true when it settles, false when interrupted.
   */
  animateTo(view, { animate = true } = {}) {
    if (!animate || this.reduced) {
      this.set(view);
      return Promise.resolve(true);
    }
    const from = this.vector(this.current());
    const goal = this.vector(view);
    goal.az = from.az + shortestAngle(from.az, goal.az);
    const prev = this.spring;
    const vel = prev ? prev.vel : Object.fromEntries(KEYS.map((k) => [k, 0]));
    if (prev) prev.resolve(false);
    this.inertia = null;
    return new Promise((resolve) => {
      this.spring = { state: from, goal, vel, resolve, omega: springOmega(CAMERA_SPRING_S) };
      this.hooks.onChange?.();
    });
  }

  /** Stop any programmatic move or inertia where it is. */
  stop() {
    if (this.spring) { this.spring.resolve(false); this.spring = null; }
    this.inertia = null;
  }

  get animating() { return !!(this.spring || this.inertia); }

  /** Advance spring / inertia by dt seconds. Returns true while still moving. */
  tick(dt) {
    if (this.spring) return this.stepSpring(dt);
    if (this.inertia) return this.stepInertia(dt);
    return false;
  }

  stepSpring(dt) {
    const sp = this.spring;
    const s = sp.state;
    for (const k of KEYS) [s[k], sp.vel[k]] = criticalStep(s[k], sp.vel[k], sp.goal[k], sp.omega, dt);
    // Settled when what is left is under a pixel on screen.
    const wpp = this.hooks.pixelWorld(Math.exp(s.logD));
    const dist = Math.exp(s.logD);
    const err = Math.max(
      Math.hypot(s.tx - sp.goal.tx, s.ty - sp.goal.ty, s.tz - sp.goal.tz) / wpp,
      (Math.abs(s.logD - sp.goal.logD) * dist) / wpp,
      (Math.abs(s.az - sp.goal.az) * dist) / wpp,
      (Math.abs(s.pol - sp.goal.pol) * dist) / wpp,
    );
    if (err < 0.75) {
      this.apply(sp.goal);
      this.spring = null;
      sp.resolve(true);
      return false;
    }
    this.apply(s);
    return true;
  }

  // ── inertia ─────────────────────────────────────────────────────────────

  record() {
    const v = this.vector(this.current());
    const last = this.samples[this.samples.length - 1];
    if (last) v.az = last.az + shortestAngle(last.az, v.az); // unwrap
    v.t = performance.now();
    this.samples.push(v);
    while (this.samples.length > 2 && v.t - this.samples[0].t > SAMPLE_WINDOW_MS) this.samples.shift();
  }

  startInertia() {
    const s = this.samples;
    this.samples = [];
    if (this.reduced || s.length < 2) return;
    const a = s[0], b = s[s.length - 1];
    const now = performance.now();
    const span = (b.t - a.t) / 1000;
    if (now - b.t > 60 || span < 0.008) return; // the finger had stopped
    const vel = {};
    for (const k of KEYS) vel[k] = (b[k] - a[k]) / span;
    vel.az = Math.max(-MAX_SPIN, Math.min(MAX_SPIN, vel.az));
    vel.pol = Math.max(-MAX_SPIN, Math.min(MAX_SPIN, vel.pol));
    this.inertia = { state: this.vector(this.current()), vel };
    if (!this.inertiaAlive()) { this.inertia = null; return; }
    this.hooks.onChange?.();
  }

  /** Still moving faster than ~12 px/s on screen? */
  inertiaAlive() {
    const { state, vel } = this.inertia;
    const dist = Math.exp(state.logD);
    const wpp = this.hooks.pixelWorld(dist);
    const pxs = Math.max(
      Math.hypot(vel.tx, vel.ty, vel.tz) / wpp,
      (Math.abs(vel.logD) * dist) / wpp,
      (Math.abs(vel.az) * dist) / wpp,
      (Math.abs(vel.pol) * dist) / wpp,
    );
    return pxs > 12;
  }

  stepInertia(dt) {
    const { state, vel } = this.inertia;
    for (const k of KEYS) {
      const tau = INERTIA_TAU[k];
      const decay = Math.exp(-dt / tau);
      state[k] += vel[k] * tau * (1 - decay); // exact integral of v·e^(−t/τ) over dt
      vel[k] *= decay;
    }
    this.apply(state);
    this.hooks.onUserMove?.();
    if (!this.inertiaAlive()) { this.inertia = null; return false; }
    return true;
  }

  // ── taps vs drags ───────────────────────────────────────────────────────

  onDown(e) {
    this.pointers.add(e.pointerId);
    this.hooks.onPointerDown?.(e);
    if (this.pointers.size > 1) { if (this.tapDown) this.tapDown.moved = true; return; }
    this.tapDown = { id: e.pointerId, x: e.clientX, y: e.clientY, t: performance.now(), button: e.button, type: e.pointerType, moved: false };
  }

  onMove(e) {
    const d = this.tapDown;
    if (!d || d.id !== e.pointerId) return;
    if (Math.hypot(e.clientX - d.x, e.clientY - d.y) > (e.pointerType === 'touch' ? 10 : 4)) d.moved = true;
  }

  onUp(e, cancelled) {
    this.pointers.delete(e.pointerId);
    const d = this.tapDown;
    if (!this.pointers.size) this.tapDown = null;
    if (!d || d.id !== e.pointerId || cancelled || d.moved || d.button !== 0) return;
    if (performance.now() - d.t > TAP_MS) return;
    this.hooks.onTap?.(e);
  }

  dispose() {
    this.stop();
    this.controls.dispose();
  }
}
