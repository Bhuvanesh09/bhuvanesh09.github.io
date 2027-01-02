import assert from "node:assert/strict";
import { test } from "node:test";
import { tooHeavy } from "./weight.ts";

test("page weight", () => {
  const plotly = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@1.58.5/plotly.min.js";
  const weigh = (...sizes: [string, number][]) => tooHeavy(new Map([["/", 5_000], ...sizes]));
  assert.deepEqual(weigh(["/a.webp", 300_000], ["/b.mp4", 1_000_000], [plotly, 800_000]), []);
  assert.match(weigh(["/fonts/JunicodeVF-Roman.woff2", 1_097_148]).join(), /is 1102 KB, the limit is 500 KB.*1097 KB \/fonts\/Junicode/); // what every page loaded until January 2027
  assert.match(weigh(["/a.webp", 250_000], ["/b.webp", 250_000]).join(), /without video/);
  assert.match(weigh(["/a.mp4", 1_900_000], ["/b.mp4", 1_900_000]).join(), /^The whole page is 3805 KB/);
});
