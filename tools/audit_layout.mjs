#!/usr/bin/env node
/**
 * Text-layout audit for the film's DOM overlays.
 *
 * Loads the built film, renders deterministic frames, measures the real glyph
 * bounds (not the full-width block boxes used by KaTeX display equations), and
 * reports overlapping text or text outside the viewport.
 *
 * Usage:
 *   FILM_URL=http://127.0.0.1:4173 npm run audit:layout
 *   FILM_URL=http://127.0.0.1:4173 npm run audit:layout -- --times 7.6,42.6
 *   npm run audit:layout -- --json /tmp/opencode/layout.json
 */
import { chromium } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

const args = process.argv.slice(2);
const option = (name, fallback) => {
  const index = args.indexOf(`--${name}`);
  return index >= 0 && args[index + 1] ? args[index + 1] : fallback;
};
const url = process.env.FILM_URL || option('url', 'http://127.0.0.1:4173');
const jsonPath = option('json', '');
const explicitTimes = option('times', '');
const sceneFilter = option('scene', '').toUpperCase();
const fractions = option('fractions', '0.18,0.42,0.68,0.88').split(',').map(Number);
const ratioLimit = Number(option('ratio', '0.05'));
const areaLimit = Number(option('area', '40'));
const viewportWidth = Number(option('width', '1920'));
const viewportHeight = Number(option('height', '1080'));

const gpuArgs = process.env.SOFTWARE_GL || process.platform !== 'linux'
  ? []
  : ['--use-gl=angle', '--use-angle=vulkan', '--ignore-gpu-blocklist', '--enable-features=Vulkan'];

const browser = await chromium.launch({
  headless: true,
  args: ['--autoplay-policy=no-user-gesture-required', '--disable-dev-shm-usage', ...gpuArgs],
});
const page = await browser.newPage({ viewport: { width: viewportWidth, height: viewportHeight }, deviceScaleFactor: 1 });
const errors = [];
page.on('pageerror', error => errors.push(String(error)));
page.on('console', message => {
  if (message.type() === 'error' && !message.text().includes('GPU stall due to ReadPixels')) errors.push(message.text());
});

await page.goto(`${url}/?render=1&t=0`, { waitUntil: 'domcontentloaded', timeout: 120000 });
await page.waitForFunction(() => window.__filmReady === true, undefined, { timeout: 120000 });

let times = explicitTimes
  ? explicitTimes.split(',').map(Number).filter(Number.isFinite)
  : [];
if (!times.length) {
  const cues = await page.evaluate(() => window.__FILM__.getCues());
  for (const section of cues.sections) {
    if (sceneFilter && section.id.toUpperCase() !== sceneFilter) continue;
    for (const fraction of fractions) {
      times.push(Number((section.start + (section.end - section.start) * fraction).toFixed(3)));
    }
  }
}

const report = [];
for (const t of times) {
  await page.evaluate(time => window.__renderFrame(time), t);
  await page.waitForTimeout(45);
  const result = await page.evaluate(({ ratioLimit, areaLimit }) => {
    const visible = (element) => {
      let node = element;
      while (node && node !== document.documentElement) {
        const style = getComputedStyle(node);
        if (style.display === 'none' || style.visibility === 'hidden') return false;
        if (Number(style.opacity) < 0.02) return false;
        node = node.parentElement;
      }
      return true;
    };
    const textBounds = (element) => {
      const walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
      let left = Infinity, top = Infinity, right = -Infinity, bottom = -Infinity;
      let node;
      while ((node = walker.nextNode())) {
        if (!node.nodeValue || !node.nodeValue.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        const rect = range.getBoundingClientRect();
        if (rect.width < 1 || rect.height < 1) continue;
        left = Math.min(left, rect.left);
        top = Math.min(top, rect.top);
        right = Math.max(right, rect.right);
        bottom = Math.max(bottom, rect.bottom);
      }
      return Number.isFinite(left) ? { x: left, y: top, w: right - left, h: bottom - top, right, bottom } : null;
    };

    const selectors = [
      '.scene-overlay .equation',
      '.scene-overlay .data-label',
      '.scene-overlay .terminal',
      '.scene-overlay .chapter-card',
      '.scene-overlay .lyric-layer',
      '.scene-overlay [class*="formula"]',
    ].join(',');
    const seen = new Set();
    const items = [];
    for (const element of document.querySelectorAll(selectors)) {
      if (seen.has(element) || !visible(element)) continue;
      seen.add(element);
      const rect = textBounds(element);
      if (!rect || rect.w < 2 || rect.h < 2) continue;
      const text = (element.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 120);
      if (!text) continue;
      items.push({
        text,
        cls: String(element.className).slice(0, 80),
        x: +rect.x.toFixed(1), y: +rect.y.toFixed(1),
        w: +rect.w.toFixed(1), h: +rect.h.toFixed(1),
        right: +rect.right.toFixed(1), bottom: +rect.bottom.toFixed(1),
      });
    }

    const overlaps = [];
    for (let i = 0; i < items.length; i++) {
      for (let j = i + 1; j < items.length; j++) {
        const a = items[i], b = items[j];
        const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.x, b.x));
        const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.y, b.y));
        const area = ix * iy;
        if (area < areaLimit) continue;
        const ratio = area / Math.max(1, Math.min(a.w * a.h, b.w * b.h));
        if (ratio < ratioLimit) continue;
        overlaps.push({
          area: +area.toFixed(1), ratio: +ratio.toFixed(3),
          a: { text: a.text, x: a.x, y: a.y, w: a.w, h: a.h },
          b: { text: b.text, x: b.x, y: b.y, w: b.w, h: b.h },
        });
      }
    }
    overlaps.sort((a, b) => b.ratio - a.ratio);
    const overflow = items
      .filter(item => item.x < -1 || item.y < -1 || item.right > innerWidth + 1 || item.bottom > innerHeight + 1)
      .map(item => ({ text: item.text, x: item.x, y: item.y, right: item.right, bottom: item.bottom }));
    return { items, overlaps: overlaps.slice(0, 20), overflow };
  }, { ratioLimit, areaLimit });
  report.push({ t, ...result });
  const top = result.overlaps[0];
  console.log(`${t.toFixed(3)}s  items=${result.items.length}  overlaps=${result.overlaps.length}  overflow=${result.overflow.length}${top ? `  top=${top.ratio} "${top.a.text.slice(0, 32)}" <> "${top.b.text.slice(0, 32)}"` : ''}`);
}

const failures = report.filter(row => row.overlaps.length || row.overflow.length);
const output = {
  generatedAt: new Date().toISOString(),
  url,
  viewport: { width: viewportWidth, height: viewportHeight },
  thresholds: { ratio: ratioLimit, area: areaLimit },
  errors,
  failures: failures.length,
  report,
};
if (jsonPath) {
  await mkdir(path.dirname(path.resolve(jsonPath)), { recursive: true });
  await writeFile(path.resolve(jsonPath), JSON.stringify(output, null, 2));
}
await browser.close();

if (errors.length) {
  console.error('Page errors:');
  errors.slice(0, 10).forEach(error => console.error(`  ${error}`));
}
console.log(`\nLayout audit: ${failures.length} frame(s) with overlapping or offscreen text, ${errors.length} page error(s).`);
if (jsonPath) console.log(`Report: ${path.resolve(jsonPath)}`);
if (failures.length || errors.length) process.exitCode = 1;
