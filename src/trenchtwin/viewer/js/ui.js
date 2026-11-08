// Small DOM helpers shared by every viewer module: an element builder, the
// icon set (monoline, SF-Symbols-like, drawn here), pointer-type queries, the
// screen-reader live region and the banner. No three.js here.

/**
 * Element builder. Text always goes through textContent (scan names and server
 * messages are user data); `html` is only for the static ICONS markup.
 */
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'text') el.textContent = v;
    else if (k === 'html') el.innerHTML = v;
    else if (k === 'style' && typeof v === 'object') {
      for (const [property, value] of Object.entries(v)) {
        if (property.startsWith('--')) el.style.setProperty(property, value);
        else el.style[property] = value;
      }
    }
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c);
  return el;
}

/** 24 × 24 path data, 2 px rounded strokes (the `trench` drawing is 96 × 60). */
export const ICONS = Object.freeze({
  chevronLeft: '<path d="M15 4.5 7.5 12l7.5 7.5"/>',
  chevronRight: '<path d="m9 4.5 7.5 7.5L9 19.5"/>',
  share: '<path d="M12 3.5v11"/><path d="m8 7.5 4-4 4 4"/><path d="M8 10.5H6.5a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-6a2 2 0 0 0-2-2H16"/>',
  ruler: '<path d="M3.9 15.7 15.7 3.9a1.5 1.5 0 0 1 2.1 0l2.3 2.3a1.5 1.5 0 0 1 0 2.1L8.3 20.1a1.5 1.5 0 0 1-2.1 0l-2.3-2.3a1.5 1.5 0 0 1 0-2.1z"/><path d="m7.6 12 1.8 1.8M10.5 9.1l1.8 1.8M13.4 6.2l1.8 1.8"/>',
  section: '<path d="M3 8h5v9h8V8h5"/><path d="M12 4v4m0 3v2m0 7v1"/>',
  layers: '<path d="M12 3.5 3.5 8 12 12.5 20.5 8z"/><path d="m3.5 12 8.5 4.5 8.5-4.5"/><path d="m3.5 16 8.5 4.5 8.5-4.5"/>',
  reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 3.8v4.6h4.6"/>',
  close: '<path d="m6.5 6.5 11 11m0-11-11 11"/>',
  prev: '<path d="M14 6.5 8.5 12l5.5 5.5"/>',
  next: '<path d="m10 6.5 5.5 5.5-5.5 5.5"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  warn: '<path d="M10.3 4.4 2.9 17.5A2 2 0 0 0 4.6 20.5h14.8a2 2 0 0 0 1.7-3L13.7 4.4a2 2 0 0 0-3.4 0z"/><path d="M12 9.5v4"/><path d="M12 17h.01"/>',
  fail: '<circle cx="12" cy="12" r="8.5"/><path d="m9.2 9.2 5.6 5.6m0-5.6-5.6 5.6"/>',
  import: '<path d="M12 3.5v10"/><path d="m8 9.5 4 4 4-4"/><path d="M3.5 13.5v4a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-4"/>',
  trench: '<path d="M4 18h20v30h48V18h20"/><path d="M24 18v-4M72 18v-4" opacity=".5"/><circle cx="40" cy="41" r="5"/><circle cx="56" cy="40" r="6.5"/>',
});

const SVG_NS = 'http://www.w3.org/2000/svg';

/** An icon as an inline SVG element (decorative: aria-hidden). */
export function icon(name, size = 20, { stroke = 2 } = {}) {
  const wide = name === 'trench';
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', wide ? '0 0 96 60' : '0 0 24 24');
  svg.setAttribute('width', String(wide ? size : size));
  svg.setAttribute('height', String(wide ? Math.round((size * 60) / 96) : size));
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', String(stroke));
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('focusable', 'false');
  svg.classList.add('icon', `icon-${name}`);
  svg.innerHTML = ICONS[name] || '';
  return svg;
}

const coarseMq = window.matchMedia('(pointer: coarse)');
const fineMq = window.matchMedia('(hover: hover) and (pointer: fine)');

/** Touch device: touch copy, never keyboard hints. */
export const coarse = () => coarseMq.matches;
/** Mouse device: shortcuts and the help dialog are allowed. */
export const fine = () => fineMq.matches && !coarseMq.matches;

/** Polite screen-reader announcement (re-set on the next frame so repeats are read). */
export function announce(text) {
  const el = document.getElementById('sr-status');
  if (!el) return;
  el.textContent = '';
  requestAnimationFrame(() => { el.textContent = String(text || ''); });
}

/**
 * One banner capsule at the top centre: one visible, a queue of three,
 * info auto-dismisses after 4 s, errors stay (role=alert) until closed.
 */
export function createBanner(el, { springIn, springOut } = {}) {
  const queue = [];
  let current = null;
  let timer = 0;
  const showNext = () => {
    if (current || !queue.length) return;
    current = queue.shift();
    const { text, kind } = current;
    const message = h('span', { class: 'banner-text', text });
    if (kind === 'error') {
      const close = h('button', { type: 'button', class: 'icon-btn banner-close', 'aria-label': 'Close', onclick: () => dismiss() }, icon('close', 17));
      el.replaceChildren(icon('fail', 17), message, close);
    } else {
      el.replaceChildren(message);
    }
    el.dataset.kind = kind;
    el.setAttribute('role', kind === 'error' ? 'alert' : 'status');
    el.hidden = false;
    springIn?.(el);
    if (kind !== 'error') timer = setTimeout(dismiss, 4000);
  };
  const dismiss = async () => {
    clearTimeout(timer);
    if (!current) return;
    await springOut?.(el);
    el.hidden = true;
    current = null;
    showNext();
  };
  return {
    show(text, { kind = 'info' } = {}) {
      if (current && current.text === text) return;
      if (queue.some((q) => q.text === text)) return;
      queue.push({ text: String(text), kind });
      while (queue.length > 3) queue.shift();
      showNext();
    },
    dismiss,
    get text() { return current?.text || ''; },
  };
}

const BADGE_GLYPH = { pass: 'check', warn: 'warn', fail: 'fail', failed: 'fail' };

/** QA badge: colour for the status, always a word ({status, text} from core.qaBadge). */
export function badge(b) {
  const glyph = BADGE_GLYPH[b?.status];
  return h('span', { class: `badge badge-${b?.status || 'busy'}` }, glyph ? icon(glyph, 12, { stroke: 2.5 }) : null, h('span', { text: b?.text || '' }));
}

/**
 * JSON API call with readable errors (the server's own message when it sent
 * one). AbortError passes through untouched.
 */
export async function api(path, { signal, method = 'GET', body, messageFor } = {}) {
  let resp;
  try {
    resp = await fetch(path, {
      method, signal,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw new Error(messageFor ? messageFor(0, null) : 'The server could not be reached. Check that TrenchTwin is running.');
  }
  if (!resp.ok) {
    const text = await resp.text().catch(() => '');
    const e = new Error(messageFor ? messageFor(resp.status, text) : `Request failed (HTTP ${resp.status}).`);
    e.status = resp.status;
    throw e;
  }
  try { return await resp.json(); } catch { throw new Error('The server sent data the viewer could not read.'); }
}

/** localStorage / sessionStorage access that never throws (private mode, blocked storage). */
export const store = {
  get(area, key) { try { return window[area].getItem(key); } catch { return null; } },
  set(area, key, value) { try { window[area].setItem(key, value); return true; } catch { return false; } },
};
