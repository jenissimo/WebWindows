// Drags d3d9bench's window as tests/web/gui.mjs does, N times per case, and
// tells whether the page moved the canvas meanwhile.
import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
const { chromium } = createRequire(import.meta.url)('playwright');
const [root, tag, n] = [process.argv[2], process.argv[3], Number(process.argv[4])];
const port = 19000 + Math.floor(Math.random() * 1000);
const server = spawn('node', [`${root}/runtime/web/serve.mjs`, String(port), root], { stdio: 'ignore' });
await new Promise((r) => setTimeout(r, 500));
const until = async (fn, ms) => {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    if (await fn()) return true;
    await new Promise((r) => setTimeout(r, 250));
  }
  return false;
};
const browser = await chromium.launch({ args: ['--enable-unsafe-webgpu'] });
const page = await browser.newPage({ viewport: { width: 1000, height: 1100 } });
await page.addInitScript(() => {
  window.marks = {};
  setInterval(() => {
    const c = document.getElementById('screen');
    const p = document.getElementById('perf');
    if (c && !c.hidden) window.marks.canvas ??= performance.now();
    if (p && !p.hidden) window.marks.perf ??= performance.now();
    if (window.d3dWindow) window.marks.window ??= performance.now();
  }, 5);
});
const one = async (extra) => {
  await page.goto(`http://localhost:${port}/runtime/web/?exe=/tests/programs/gui/d3d9bench.exe&wine=1&args=60+500+60&d3dpresent=offscreen${extra}`);
  await page.waitForFunction(() => window.screenShown || window.lastExit, null, { timeout: 240000 });
  await until(() => page.evaluate(() => !!window.d3dWindow), 180000);
  await page.evaluate(async () => {
    await window.d3dSnapshot();
  });
  const before = await page.evaluate(() => window.d3dWindow);
  const box = await page.locator('#screen').boundingBox();
  const sx = (x) => box.x + (x * box.width) / 800;
  const sy = (y) => box.y + (y * box.height) / 600;
  await page.mouse.move(sx(200), sy(20));
  await page.mouse.down();
  for (let i = 1; i <= 10; i++) {
    await page.mouse.move(sx(200 + i * 10), sy(20 + i * 6));
    await new Promise((r) => setTimeout(r, 100));
  }
  await page.mouse.up();
  await until(() => page.evaluate((x) => window.d3dWindow.x !== x, before.x), 20000);
  const after = await page.evaluate(() => window.d3dWindow);
  await new Promise((r) => setTimeout(r, 1500));
  const later = await page.evaluate(() => window.d3dWindow);
  const box2 = await page.locator('#screen').boundingBox();
  const m = await page.evaluate(() => window.marks);
  const ok = after.x - before.x === 100 && after.y - before.y === 60;
  console.log(
    `ROW ${ok ? 'ok  ' : 'FAIL'} ${tag} ${extra || 'stats'} moved ${after.x - before.x},${after.y - before.y} later ${later.x - before.x},${later.y - before.y}` +
      ` canvas shifted ${box2.y - box.y}px; window ${Math.round(m.window - m.canvas)} ms after the canvas, stats line ${m.perf ? `${Math.round(m.perf - m.canvas)} ms` : 'never'}`,
  );
};
// The first run fills the translation cache.
await one('&stats=0').catch((e) => console.log('warm-up', e.message));
for (let i = 0; i < n; i++) {
  for (const extra of ['', '&stats=0']) await one(extra).catch((e) => console.log('ROW error', tag, extra, e.message));
}
await browser.close();
server.kill();
