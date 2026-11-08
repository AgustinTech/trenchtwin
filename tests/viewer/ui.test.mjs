import assert from 'node:assert/strict';
import { test } from 'node:test';

test('an informational banner only renders its message', async (t) => {
  globalThis.window = { matchMedia: () => ({ matches: false }) };
  globalThis.document = { createElement: () => ({}) };
  t.after(() => { delete globalThis.window; delete globalThis.document; });
  t.mock.method(globalThis, 'setTimeout', () => 1);
  const { createBanner } = await import('../../src/trenchtwin/viewer/js/ui.js');
  const banner = {
    dataset: {},
    setAttribute() {},
    replaceChildren(...nodes) { this.children = nodes; },
  };
  createBanner(banner).show('Scan opened');
  assert.deepEqual(banner.children.map((node) => node?.textContent), ['Scan opened']);
});
