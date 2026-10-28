#!/usr/bin/env node
/**
 * Capture the documentation screenshots of the web viewer (viewer/index.html).
 *
 * It serves the repository on 127.0.0.1 (random port, read-only static server), starts a headless
 * Chromium-based browser (Chrome, Brave, Edge or Chromium; nothing is installed or downloaded),
 * drives it over the Chrome DevTools Protocol with real mouse events and writes PNG files that are
 * browser screenshots of the actual UI (not canvas read-backs). While doing so it records the
 * console: any console error or warning, uncaught exception or failed request makes the script
 * exit with status 1, so it doubles as a "console must be clean" check.
 *
 * Usage (repository root, Node >= 22 for the built-in WebSocket client):
 *   node scripts/capture_screenshots.mjs [--browser PATH] [--demo-dir out/demo] [--out docs/img]
 *                                        [--only name[,name...]]
 * The demo scene must exist (`trenchtwin demo --out out/demo`). The browser can also be set with the
 * BROWSER environment variable. Shots: viewer-desktop, viewer-qa-measure, viewer-phone,
 * viewer-phone-qa, dxf-plan (the last one needs docs/img/_dxf_plan.svg, see scripts/render_exports.py).
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

// --------------------------------------------------------------------------- arguments
function parseArgs(argv) {
  const args = { browser: process.env.BROWSER || '', demoDir: 'out/demo', out: 'docs/img', only: null };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`missing value for ${a}`);
      return argv[++i];
    };
    if (a === '--browser') args.browser = next();
    else if (a === '--demo-dir') args.demoDir = next();
    else if (a === '--out') args.out = next();
    else if (a === '--only') args.only = new Set(next().split(','));
    else if (a === '-h' || a === '--help') {
      console.log(fs.readFileSync(fileURLToPath(import.meta.url), 'utf8').split('*/')[0]);
      process.exit(0);
    } else throw new Error(`unknown argument ${a}`);
  }
  return args;
}

const BROWSER_CANDIDATES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
  '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
  '/Applications/Chromium.app/Contents/MacOS/Chromium',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
  '/usr/bin/microsoft-edge',
];

function findBrowser(explicit) {
  if (explicit) return explicit;
  const found = BROWSER_CANDIDATES.find((p) => fs.existsSync(p));
  if (!found) throw new Error('no Chromium-based browser found; pass --browser PATH or set BROWSER');
  return found;
}

// --------------------------------------------------------------------------- static server
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.json': 'application/json',
  '.js': 'text/javascript',
  '.mjs': 'text/javascript',
  '.css': 'text/css',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

function startServer() {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://localhost');
    const file = path.normalize(path.join(ROOT, decodeURIComponent(url.pathname)));
    if (file !== ROOT && !file.startsWith(ROOT + path.sep)) {
      res.writeHead(403).end('forbidden');
      return;
    }
    fs.stat(file, (err, st) => {
      if (err || !st.isFile()) {
        res.writeHead(404).end('not found');
        return;
      }
      res.writeHead(200, {
        'Content-Type': MIME[path.extname(file)] || 'application/octet-stream',
        'Access-Control-Allow-Origin': '*',
      });
      fs.createReadStream(file).pipe(res);
    });
  });
  return new Promise((resolve) => {
    server.listen(0, '127.0.0.1', () => resolve({ server, port: server.address().port }));
  });
}

// --------------------------------------------------------------------------- DevTools protocol
class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = [];
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id !== undefined) {
        const p = this.pending.get(msg.id);
        if (!p) return;
        this.pending.delete(msg.id);
        if (msg.error) p.reject(new Error(`${p.method}: ${msg.error.message}`));
        else p.resolve(msg.result);
      } else {
        for (const l of this.listeners) l(msg);
      }
    });
  }

  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', () => reject(new Error(`cannot connect to ${url}`)), { once: true });
    });
    return new Cdp(ws);
  }

  send(method, params = {}, sessionId = undefined) {
    const id = this.nextId++;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, method });
      this.ws.send(JSON.stringify(payload));
    });
  }

  onEvent(fn) {
    this.listeners.push(fn);
  }
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function launchBrowser(browserPath) {
  const userDir = fs.mkdtempSync(path.join(os.tmpdir(), 'trenchtwin-shots-'));
  const flags = [
    '--headless=new',
    '--remote-debugging-port=0',
    `--user-data-dir=${userDir}`,
    '--no-first-run',
    '--no-default-browser-check',
    '--disable-extensions',
    '--disable-sync',
    '--hide-scrollbars',
    '--mute-audio',
    'about:blank',
  ];
  const proc = spawn(browserPath, flags, { stdio: ['ignore', 'ignore', 'pipe'] });
  let stderr = '';
  proc.stderr.on('data', (d) => {
    stderr += d;
  });
  const portFile = path.join(userDir, 'DevToolsActivePort');
  for (let i = 0; i < 100 && !fs.existsSync(portFile); i++) await sleep(100);
  if (!fs.existsSync(portFile)) {
    proc.kill();
    throw new Error(`browser did not start (no DevToolsActivePort). stderr:\n${stderr.slice(-800)}`);
  }
  const port = Number(fs.readFileSync(portFile, 'utf8').split('\n')[0]);
  const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  const cdp = await Cdp.connect(version.webSocketDebuggerUrl);
  return {
    cdp,
    product: version.Browser,
    async close() {
      try {
        await cdp.send('Browser.close');
      } catch {
        /* the browser closes the socket while answering */
      }
      proc.kill();
      await new Promise((resolve) => {
        if (proc.exitCode !== null) resolve();
        else proc.once('exit', resolve);
        setTimeout(resolve, 3000);
      });
      fs.rmSync(userDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
    },
  };
}

class Page {
  constructor(cdp, sessionId, viewport) {
    this.cdp = cdp;
    this.sessionId = sessionId;
    this.viewport = viewport;
    this.problems = [];
    cdp.onEvent((m) => this.#onEvent(m));
  }

  static async open(cdp, viewport) {
    const { targetId } = await cdp.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await cdp.send('Target.attachToTarget', { targetId, flatten: true });
    const page = new Page(cdp, sessionId, viewport);
    for (const domain of ['Page', 'Runtime', 'Log', 'Network']) await page.send(`${domain}.enable`);
    await page.send('Emulation.setDeviceMetricsOverride', {
      width: viewport.width,
      height: viewport.height,
      deviceScaleFactor: viewport.dpr,
      mobile: Boolean(viewport.mobile),
    });
    if (viewport.mobile) {
      await page.send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 5 });
    }
    return page;
  }

  #onEvent(m) {
    if (m.sessionId !== this.sessionId) return;
    const p = m.params;
    if (m.method === 'Runtime.consoleAPICalled' && ['error', 'warning', 'assert'].includes(p.type)) {
      const text = p.args.map((a) => a.value ?? a.description ?? '').join(' ');
      this.problems.push(`console.${p.type}: ${text}`);
    } else if (m.method === 'Runtime.exceptionThrown') {
      this.problems.push(`exception: ${p.exceptionDetails.exception?.description ?? p.exceptionDetails.text}`);
    } else if (m.method === 'Log.entryAdded' && ['error', 'warning'].includes(p.entry.level)) {
      this.problems.push(`log.${p.entry.level}: ${p.entry.text} ${p.entry.url ?? ''}`);
    } else if (m.method === 'Network.loadingFailed' && !p.canceled) {
      this.problems.push(`request failed: ${p.errorText} (${p.requestId})`);
    } else if (m.method === 'Network.responseReceived' && p.response.status >= 400) {
      this.problems.push(`HTTP ${p.response.status}: ${p.response.url}`);
    }
  }

  send(method, params) {
    return this.cdp.send(method, params, this.sessionId);
  }

  async eval(expression) {
    const r = await this.send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      throw new Error(`eval failed: ${r.exceptionDetails.exception?.description ?? r.exceptionDetails.text}`);
    }
    return r.result.value;
  }

  async goto(url) {
    const loaded = new Promise((resolve) => {
      const fn = (m) => {
        if (m.sessionId === this.sessionId && m.method === 'Page.loadEventFired') resolve();
      };
      this.cdp.onEvent(fn);
    });
    await this.send('Page.navigate', { url });
    await loaded;
  }

  async waitFor(expression, what, timeoutMs = 60000) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeoutMs) {
      if (await this.eval(`Boolean(${expression})`)) return;
      await sleep(150);
    }
    throw new Error(`timeout waiting for ${what}`);
  }

  async mouse(type, x, y, extra = {}) {
    await this.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: 0, ...extra });
  }

  async click(x, y) {
    await this.mouse('mouseMoved', x, y);
    await sleep(120);
    await this.mouse('mousePressed', x, y, { buttons: 1, clickCount: 1 });
    await this.mouse('mouseReleased', x, y, { clickCount: 1 });
    await sleep(150);
  }

  /** Mouse wheel at (x, y); negative `dy` zooms in (OrbitControls dollies towards its target). */
  async wheel(x, y, dy, steps = 1) {
    for (let i = 0; i < steps; i++) {
      await this.send('Input.dispatchMouseEvent', { type: 'mouseWheel', x, y, deltaX: 0, deltaY: dy });
      await sleep(60);
    }
    await sleep(500); // damping
  }

  /** Left-button drag from (x0, y0) to (x1, y1) in small steps (orbits the camera). */
  async drag(x0, y0, x1, y1, steps = 12) {
    await this.mouse('mouseMoved', x0, y0);
    await this.mouse('mousePressed', x0, y0, { buttons: 1, clickCount: 1 });
    for (let i = 1; i <= steps; i++) {
      await this.mouse('mouseMoved', x0 + ((x1 - x0) * i) / steps, y0 + ((y1 - y0) * i) / steps, { buttons: 1 });
      await sleep(16);
    }
    await this.mouse('mouseReleased', x1, y1, { clickCount: 1 });
    await sleep(600); // damping
  }

  async clickSelector(selector) {
    const pos = await this.eval(`(() => {
      const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    })()`);
    await this.click(pos.x, pos.y);
  }

  async screenshot(file) {
    await sleep(600); // let the render loop settle (the viewer renders on demand)
    const { data } = await this.send('Page.captureScreenshot', { format: 'png', fromSurface: true });
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, Buffer.from(data, 'base64'));
    return fs.statSync(file).size;
  }
}

// --------------------------------------------------------------------------- shots
const READY = 'window.__trenchtwin && window.__trenchtwin.state.data && document.getElementById("overlay").hidden';

/** Open the viewer on `dataUrl` and wait until the scene is displayed. */
async function openViewer(cdp, base, dataUrl, viewport) {
  const page = await Page.open(cdp, viewport);
  await page.goto(`${base}/viewer/index.html?data=${encodeURIComponent(dataUrl)}`);
  await page.waitFor(READY, 'the scene to load');
  await sleep(800);
  return page;
}

const EXPLORE = async (ctx, fn, data = 'demo') => {
  const url = data === 'demo' ? `${ctx.base}/${ctx.demoDir}/viewer_data.json` : `${ctx.base}/viewer/sample/viewer_data.json`;
  const page = await openViewer(ctx.cdp, ctx.base, url, { width: 1440, height: 900, dpr: 1 });
  await fn(page);
  return { page };
};

const SHOTS = {
  async 'explore-a'(ctx) { return EXPLORE(ctx, async (p) => { await p.wheel(550, 450, -240, 3); }); },
  async 'explore-b'(ctx) { return EXPLORE(ctx, async (p) => { await p.clickSelector('#btn-top'); await p.wheel(550, 450, -240, 3); }); },
  async 'explore-c'(ctx) { return EXPLORE(ctx, async (p) => { await p.wheel(550, 450, -240, 3); await p.drag(550, 600, 550, 700); }); },
  async 'explore-d'(ctx) { return EXPLORE(ctx, async (p) => { await p.wheel(550, 450, -240, 2); }, 'sample'); },

  // Overview: demo scene, default oblique view, side panel open.
  async 'viewer-desktop'(ctx) {
    const page = await openViewer(ctx.cdp, ctx.base, `${ctx.base}/${ctx.demoDir}/viewer_data.json`, {
      width: 1440, height: 900, dpr: 1,
    });
    await page.wheel(550, 450, -240, 6);
    return { page };
  },
};

// --------------------------------------------------------------------------- main
async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (typeof WebSocket === 'undefined') throw new Error('Node >= 22 is required (global WebSocket)');
  const demoJson = path.join(ROOT, args.demoDir, 'viewer_data.json');
  if (!fs.existsSync(demoJson)) {
    throw new Error(`${demoJson} not found; run: .venv/bin/trenchtwin demo --out ${args.demoDir}`);
  }
  const outDir = path.resolve(ROOT, args.out);
  const { server, port } = await startServer();
  const base = `http://127.0.0.1:${port}`;
  const browser = await launchBrowser(findBrowser(args.browser));
  console.log(`browser: ${browser.product}   server: ${base}`);
  let failed = 0;
  try {
    for (const [name, shot] of Object.entries(SHOTS)) {
      if (args.only && !args.only.has(name)) continue;
      const { page } = await shot({ cdp: browser.cdp, base, demoDir: args.demoDir });
      const file = path.join(outDir, `${name}.png`);
      const bytes = await page.screenshot(file);
      console.log(`${path.relative(ROOT, file)}  ${(bytes / 1024).toFixed(0)} kB  console problems: ${page.problems.length}`);
      for (const p of page.problems) console.log(`   ! ${p}`);
      failed += page.problems.length;
      await page.cdp.send('Target.closeTarget', { targetId: undefined }).catch(() => {});
    }
  } finally {
    await browser.close();
    server.close();
  }
  if (failed) {
    console.error(`${failed} console problem(s) recorded`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err.message);
  process.exit(1);
});
