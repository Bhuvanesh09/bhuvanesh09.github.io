import { spawn } from "node:child_process";
import { chromium, devices } from "@playwright/test";
const servers = [["4181", "../before/bhuv-webpage/public"], ["4182", "../bhuv-webpage/public"]].map(([p, d]) => spawn("node", ["serve.ts", p!, d!]));
await new Promise((r) => setTimeout(r, 1000));
const browser = await chromium.launch();
const pages = ["/", "/about/", "/posts/", "/posts/we-are-all-word-rotators/", "/posts/a_small_realisation_about_matrix_multiplications/", "/posts/cache_functions/", "/posts/are_inhouse_llms_cheaper_than_api/", "/explainers/", "/explainers/r-squared/", "/publications/", "/publications/pub04/"];
const props = ["display", "fontSize", "fontWeight", "fontFamily", "lineHeight", "letterSpacing", "textTransform", "color", "backgroundColor", "backgroundImage", "backgroundPosition", "opacity", "margin", "padding", "borderRadius", "borderWidth", "transform", "filter", "position", "textDecorationLine"];
for (const [device, options] of [["desktop", devices["Desktop Chrome"]], ["phone", devices["Pixel 7"]]] as const) {
  for (const path of pages) {
    const seen = [];
    for (const port of ["4181", "4182"]) {
      const context = await browser.newContext({ ...options, baseURL: `http://localhost:${port}` });
      const page = await context.newPage();
      await page.route(/googletagmanager/, (r) => r.abort());
      await page.goto(path, { waitUntil: "networkidle" });
      await page.waitForTimeout(300);
      seen.push(await page.evaluate((names) => [...document.querySelectorAll("body, body *")].filter((e) => !e.closest("script,style,svg svg,.plotly *,.katex")).map((e) => {
        const r = e.getBoundingClientRect(), s = getComputedStyle(e) as unknown as Record<string, string>;
        const own = [...e.childNodes].filter((n) => n.nodeType === 3).map((n) => n.nodeValue!.trim()).join(" ").slice(0, 24);
        return { key: `${e.tagName.toLowerCase()}|${own}`, box: [r.x, r.y + scrollY, r.width, r.height].map((v) => Math.round(v * 10) / 10).join(","), style: Object.fromEntries(names.map((n) => [n, s[n]!])) };
      }), props));
      await context.close();
    }
    const [a, b] = seen as [any[], any[]];
    console.log(`\n### ${device} ${path} elements ${a.length} -> ${b.length}`);
    let j = 0, shown = 0;
    for (const x of a) {
      let k = j; while (k < b.length && k < j + 6 && b[k].key !== x.key) k++;
      if (k >= b.length || b[k].key !== x.key) { if (shown++ < 14) console.log(`  gone ${x.key} ${x.box}`); continue; }
      const y = b[k]; j = k + 1;
      const d = Object.keys(x.style).filter((n) => x.style[n] !== y.style[n]).map((n) => `${n}: ${x.style[n]} -> ${y.style[n]}`);
      if ((x.box !== y.box || d.length) && shown++ < 14) console.log(`  ${x.key} [${x.box}] -> [${y.box}] ${d.join("; ")}`.slice(0, 420));
    }
  }
}
await browser.close(); servers.forEach((s) => s.kill());
