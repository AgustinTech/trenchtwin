// Motion runtime: the springs of the design brief, in two engines.
//  1. WAAPI (element.animate) with a velocity-matched CSS linear() easing for
//     transform / opacity / clip-path, so Safari can run interface motion on the
//     compositor at 120 Hz.
//  2. A JS spring ticker (one shared rAF that stops when idle) for values CSS
//     cannot animate: the camera, shader uniforms, the section station, count-up.
// The spring maths is pure and unit tested in core.js.
import { cssLinear, easeOutCubic, springCurve, springParams, springStep } from './core.js';

export const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

export const TOKENS = Object.freeze({
  snappy: Object.freeze({ duration: 0.35, bounce: 0.1 }),
  smooth: Object.freeze({ duration: 0.5, bounce: 0 }),
  camera: Object.freeze({ duration: 0.6, bounce: 0 }),
  press: Object.freeze({ duration: 0.2, bounce: 0, scale: 0.97 }),
  countUp: 0.6,
  stagger: 0.04,
  staggerMax: 5,
  fade: 0.15,
  reveal: 1.2,
});

/** Interface springs end when within 0.4 % of the target: invisible, and it keeps every settle ≤ 0.6 s. */
const EPS = 0.004;
const supportsLinear = typeof CSS !== 'undefined' && CSS.supports?.('transition-timing-function', 'linear(0, 1)');
const FALLBACK = 'cubic-bezier(.32,.72,0,1)';
const FADE_EASE = 'cubic-bezier(.2,0,0,1)';

const curves = new Map();
function curveFor(token, v0 = 0) {
  const v = Math.max(-40, Math.min(40, Math.round(v0 * 4) / 4));
  const key = `${token.duration}|${token.bounce}|${v}`;
  let c = curves.get(key);
  if (!c) {
    const sc = springCurve(token, v, { eps: EPS });
    c = {
      easing: supportsLinear ? cssLinear(sc.points) : FALLBACK,
      ms: supportsLinear ? sc.ms : Math.round(token.duration * 1000),
      points: supportsLinear ? sc.points : null,
    };
    if (curves.size > 200) curves.clear();
    curves.set(key, c);
  }
  return c;
}

const tokenOf = (t) => (typeof t === 'string' ? TOKENS[t] : t) || TOKENS.smooth;

/**
 * The WAAPI easing of a spring token with an initial velocity (progress units
 * per second): {easing, ms, points}. `points` (null without CSS linear()) lets
 * JS follow exactly what the compositor plays (core.sampleCurve).
 */
export function springEasing(token, velocity = 0) {
  return curveFor(tokenOf(token), velocity);
}

/** Write the spring easings into :root as CSS custom properties (--ease-snappy, --snappy-ms, …). */
export function installCssEasings() {
  const root = document.documentElement.style;
  for (const name of ['snappy', 'smooth', 'press']) {
    const c = curveFor(TOKENS[name]);
    root.setProperty(`--ease-${name}`, c.easing);
    root.setProperty(`--${name}-ms`, `${c.ms}ms`);
  }
}

let running = 0;
/** Running WAAPI animations and springs (window.__tt.ready waits for 0). */
export function active() { return running; }

/** Count a promise as a running animation until it settles (window.__tt.ready waits for it). */
export function track(promise) {
  running++;
  return Promise.resolve(promise).finally(() => { running--; });
}

const DONE = { finished: Promise.resolve(true), cancel() {}, active: false };

/**
 * Animate `el` through `keyframes` (two or more) with a spring token. The
 * initial `velocity` is in progress units per second (px/s ÷ distance), so a
 * released drag continues seamlessly. Under reduced motion only opacity
 * animates (150 ms); everything else jumps to the end.
 * cancel() keeps the element where it is (the current computed value).
 * @returns {{finished: Promise<boolean>, cancel(): void, active: boolean}}
 */
export function springTo(el, keyframes, { token = 'smooth', velocity = 0, delay = 0 } = {}) {
  if (!el || !keyframes?.length) return DONE;
  const props = new Set(keyframes.flatMap((k) => Object.keys(k)).filter((k) => k !== 'offset' && k !== 'easing'));
  let anim;
  if (reducedMotion.matches) {
    const last = keyframes[keyframes.length - 1];
    for (const p of props) if (p !== 'opacity') el.style[p] = last[p];
    if (!props.has('opacity')) return DONE;
    anim = el.animate(keyframes.map((k) => ({ opacity: k.opacity ?? last.opacity })), { duration: TOKENS.fade * 1000, easing: FADE_EASE, fill: 'forwards' });
  } else {
    const c = curveFor(tokenOf(token), velocity);
    el.style.willChange = [...props].map((p) => (p === 'clipPath' ? 'clip-path' : p)).join(', ');
    anim = el.animate(keyframes, { duration: c.ms, easing: c.easing, fill: 'both', delay });
  }
  running++;
  let settled = false;
  const end = (completed) => {
    if (settled) return;
    settled = true;
    running--;
    try { anim.commitStyles(); } catch { /* element not rendered: the end value is inline below */ }
    if (completed) {
      const last = keyframes[keyframes.length - 1];
      for (const p of props) if (p in last && !reducedMotion.matches) el.style[p] = last[p];
    }
    anim.cancel();
    el.style.willChange = '';
  };
  const finished = anim.finished.then(() => { end(true); return true; }, () => { end(false); return false; });
  return {
    finished,
    cancel() {
      if (settled) return;
      try { anim.commitStyles(); } catch { /* not rendered */ }
      end(false);
    },
    get active() { return !settled; },
  };
}

/** Opacity-only fade with the `fade` token (150 ms); the one motion kept under reduced motion. */
export function fade(el, from, to, { ms = TOKENS.fade * 1000, delay = 0 } = {}) {
  if (!el) return Promise.resolve();
  running++;
  const anim = el.animate([{ opacity: from }, { opacity: to }], { duration: ms, delay, easing: FADE_EASE, fill: 'forwards' });
  return anim.finished.then(() => {}, () => {}).finally(() => {
    running--;
    el.style.opacity = String(to);
    anim.cancel();
  });
}

// ── JS spring ticker ─────────────────────────────────────────────────────────

const tickers = new Set();
let rafId = 0;
let last = 0;
function loop(now) {
  const dt = Math.min(0.064, Math.max(0, (now - last) / 1000));
  last = now;
  for (const fn of [...tickers]) {
    if (fn(now, dt) === false) tickers.delete(fn);
  }
  rafId = tickers.size ? requestAnimationFrame(loop) : 0;
}

/** Run fn(now, dt) every frame until it returns false (or the returned stop() is called). */
export function onFrame(fn) {
  tickers.add(fn);
  if (!rafId) { last = performance.now(); rafId = requestAnimationFrame(loop); }
  return () => tickers.delete(fn);
}

const asArray = (v) => (Array.isArray(v) ? v.slice() : [v]);

/** A spring on a number or an array of numbers, driven by the shared ticker; interruptible. */
export class Spring {
  constructor(value, token = 'smooth') {
    this.scalar = !Array.isArray(value);
    this.x = asArray(value);
    this.v = this.x.map(() => 0);
    this.params = springParams(tokenOf(token));
    this.listeners = new Set();
    this.stopFn = null;
    this.resolve = null;
  }
  get value() { return this.scalar ? this.x[0] : this.x.slice(); }
  get velocity() { return this.scalar ? this.v[0] : this.v.slice(); }
  onChange(fn) { this.listeners.add(fn); return () => this.listeners.delete(fn); }
  emit() { const v = this.value; for (const fn of this.listeners) fn(v); }
  /** Jump to a value (no motion). */
  set(value) {
    this.stop();
    this.x = asArray(value);
    this.v = this.x.map(() => 0);
    this.emit();
  }
  stop() {
    if (this.stopFn) { this.stopFn(); this.stopFn = null; running--; }
    const r = this.resolve; this.resolve = null; r?.();
  }
  /** Spring toward `target`, keeping the current velocity unless one is given. */
  to(target, { velocity } = {}) {
    const goal = asArray(target);
    if (velocity !== undefined) this.v = asArray(velocity);
    if (reducedMotion.matches) { this.set(target); return Promise.resolve(); }
    const prev = this.resolve; this.resolve = null; prev?.();
    if (!this.stopFn) {
      running++;
      this.stopFn = onFrame((now, dt) => {
        const goal = this.goal;
        let rest = true;
        for (let i = 0; i < this.x.length; i++) {
          const s = springStep({ x: this.x[i], v: this.v[i] }, goal[i], this.params, dt);
          this.x[i] = s.x; this.v[i] = s.v;
          const scale = Math.max(1e-3, Math.abs(goal[i]) * 1e-4);
          if (Math.abs(s.x - goal[i]) > scale || Math.abs(s.v) > scale * 10) rest = false;
        }
        if (rest) { this.x = goal.slice(); this.v = goal.map(() => 0); }
        this.emit();
        if (rest) {
          this.stopFn = null; running--;
          const r = this.resolve; this.resolve = null; r?.();
          return false;
        }
        return true;
      });
    }
    this.goal = goal;
    return new Promise((res) => { this.resolve = res; });
  }
}

/** Count a figure up from 0 (count-up token, ease-out); the final text is exactly format(to). */
export function countUp(el, to, format, { delay = 0 } = {}) {
  if (!el) return;
  if (reducedMotion.matches || !Number.isFinite(to)) { el.textContent = format(to); return; }
  const ms = TOKENS.countUp * 1000;
  let t0 = null;
  running++;
  el.textContent = format(0);
  onFrame((now) => {
    if (t0 === null) t0 = now + delay;
    const t = (now - t0) / ms;
    if (t < 0) return true;
    if (t >= 1 || !el.isConnected) { el.textContent = format(to); running--; return false; }
    el.textContent = format(to * easeOutCubic(t));
    return true;
  });
}

/** Elements enter one after another (40 ms apart, at most five steps; the rest enter with the fifth). */
export function stagger(elements, keyframes, token = 'smooth') {
  const list = Array.from(elements || []);
  if (!list.length) return Promise.resolve();
  const step = TOKENS.stagger * 1000;
  return Promise.all(list.map((el, i) => springTo(el, keyframes, { token, delay: Math.min(i, TOKENS.staggerMax - 1) * step }).finished)).then(() => {});
}
