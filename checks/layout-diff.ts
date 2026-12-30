// @ts-nocheck
import { spawn } from "node:child_process"; import { chromium, devices } from "@playwright/test"; import { PNG } from "pngjs"; import pixelmatch from "pixelmatch";
const servers = [["4181", "../before/bhuv-webpage/public"], ["4182", "../bhuv-webpage/public"]].map(([p, d]) => spawn("node", ["serve.ts", p, d]));
await new Promise((r) => setTimeout(r, 1000)); const browser = await chromium.launch();
for (const [device, path] of [["Pixel 7","/about/"],["Pixel 7","/"],["Pixel 7","/posts/we-are-all-word-rotators/"],["Pixel 7","/publications/pub04/"],["Pixel 7","/explainers/r-squared/"],["Pixel 7","/posts/cache_functions/"],["Desktop Chrome","/posts/are_inhouse_llms_cheaper_than_api/"],["Desktop Chrome","/explainers/"]]) {
  const shots = [], menus = [];
  for (const port of ["4181", "4182"]) { const c = await browser.newContext({ ...devices[device], baseURL: `http://localhost:${port}` }); const p = await c.newPage(); await p.route(/googletagmanager/, (r) => r.abort()); await p.goto(path, { waitUntil: "networkidle" }); await p.waitForTimeout(400); shots.push(PNG.sync.read(await p.screenshot({ fullPage: true, scale: "css" })));
    menus.push(await p.evaluate(() => JSON.stringify([...document.querySelectorAll("header a, main > *, main h1, main h2, article > *, footer *")].slice(0,40).map((e) => { const r = e.getBoundingClientRect(); return [e.tagName, r.x, r.y, r.width, r.height].join(" "); })))); await c.close(); }
  const [a, b] = shots; const w = Math.min(a.width, b.width), h = Math.min(a.height, b.height); const crop = (s) => { const o = new PNG({ width: w, height: h }); PNG.bitblt(s, o, 0, 0, w, h, 0, 0); return o; };
  const A = crop(a), B = crop(b), D = new PNG({ width: w, height: h }); const n = pixelmatch(A.data, B.data, D.data, w, h, { threshold: 0.2, diffMask: true });
  const rows = []; for (let y = 0; y < h; y++) { let x0 = 1e9, x1 = -1; for (let x = 0; x < w; x++) if (D.data[(y * w + x) * 4 + 3]) { x0 = Math.min(x0, x); x1 = x; } if (x1 >= 0) { const l = rows.at(-1); if (l && y - l.y1 < 6) { l.y1 = y; l.x0 = Math.min(l.x0, x0); l.x1 = Math.max(l.x1, x1); } else rows.push({ y0: y, y1: y, x0, x1 }); } }
  console.log(`### ${device} ${path} ${a.width}x${a.height} -> ${b.width}x${b.height}: ${n} px in ${rows.length} bands`); rows.slice(0, 12).forEach((r) => console.log(`   y ${r.y0}-${r.y1} x ${r.x0}-${r.x1}`));
  const [m, k] = menus.map((x) => JSON.parse(x)); m.forEach((v, i) => v !== k[i] && console.log(`   box ${v} -> ${k[i]}`));
}
await browser.close(); servers.forEach((s) => s.kill());
