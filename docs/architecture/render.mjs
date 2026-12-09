// Render architecture.drawio to architecture.png and architecture.svg with the draw.io viewer.
// Needs Playwright (npm i playwright && npx playwright install chromium) and Internet access
// to viewer.diagrams.net. Usage: node docs/architecture/render.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(join(process.cwd(), 'package.json'));
const { chromium } = require('playwright');
const here = dirname(fileURLToPath(import.meta.url));
const xml = readFileSync(join(here, 'architecture.drawio'), 'utf8');
const config = JSON.stringify({ xml, nav: false, toolbar: '', lightbox: false, resize: false, border: 20 });
const attr = config.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/'/g, '&#39;');
const html = `<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0;background:#fff">
<div id="d" class="mxgraph" data-mxgraph='${attr}'></div>
<script src="https://viewer.diagrams.net/js/viewer-static.min.js"></script></body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ deviceScaleFactor: 2, viewport: { width: 2000, height: 1300 } });
await page.setContent(html, { waitUntil: 'networkidle' });
await page.waitForSelector('#d svg');
await page.waitForTimeout(1500);
await page.locator('#d svg').screenshot({ path: join(here, 'architecture.png') });
writeFileSync(join(here, 'architecture.svg'), await page.locator('#d svg').evaluate((svg) => svg.outerHTML));
await browser.close();
console.log('wrote architecture.png and architecture.svg');
