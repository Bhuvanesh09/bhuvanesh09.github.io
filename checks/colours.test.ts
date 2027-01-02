// Text has to be readable on the page in light and in dark: 4.5 to 1, the WCAG AA line for normal text.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { hugoDir } from "./report.ts";

const css = readFileSync(`${hugoDir}assets/css/colours.css`, "utf8");
const [lightBlock = "", darkBlock = ""] = css.split("\n.dark {");
const read = (block: string) =>
  new Map(Array.from(block.matchAll(/--([\w-]+): (#[0-9a-f]{3,6});/g), (match) => [match[1] ?? "", match[2] ?? ""]));
const light = read(lightBlock);
const dark = new Map([...light, ...read(darkBlock)]);

/** How bright a colour looks, from 0 (black) to 1 (white). https://www.w3.org/TR/WCAG22/#dfn-relative-luminance */
function luminance(hex: string): number {
  const digits = hex.length === 4 ? hex.replace(/[0-9a-f]/g, "$&$&") : hex;
  const [r = 0, g = 0, b = 0] = [1, 3, 5].map((at) => {
    const part = Number.parseInt(digits.slice(at, at + 2), 16) / 255;
    return part <= 0.04045 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [low = 0, high = 0] = [luminance(a), luminance(b)].toSorted((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
}

test("contrast matches known answers", () => {
  assert.equal(contrast("#000", "#fff"), 21);
  assert.equal(contrast("#767676", "#ffffff").toFixed(2), "4.54"); // the well-known lightest grey that passes on white
});

for (const [mode, colours] of [
  ["light", light],
  ["dark", dark],
] as const) {
  test(`text is readable on the page in ${mode} mode`, () => {
    const paper = colours.get("paper") ?? "";
    const text = [...colours.keys()].filter((name) => name.endsWith("-t") || ["text", "ink", "soft", "prose-body"].includes(name));
    assert.equal(text.length, 9);
    for (const name of text) {
      const ratio = contrast(colours.get(name) ?? "", paper);
      assert.ok(ratio >= 4.5, `--${name} on --paper is ${ratio.toFixed(2)} to 1, it needs 4.5. Change it in assets/css/colours.css`);
    }
  });
  test(`notice titles are readable on their bars in ${mode} mode`, () => {
    for (const kind of ["note", "info", "tip", "warning"]) {
      const ratio = contrast(colours.get("notice-title-text") ?? "", colours.get(`notice-${kind}`) ?? "");
      assert.ok(ratio >= 4.5, `--notice-title-text on --notice-${kind} is ${ratio.toFixed(2)} to 1, it needs 4.5`);
    }
  });
}
