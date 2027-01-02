// The heading font is a trimmed copy. A heading with a character that was left out would show it in another font.
import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { watch } from "./exercise.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
  .split("\n")
  .filter(Boolean);

test.skip(({ isMobile }) => isMobile, "phones get the same fonts");

for (const address of addresses) {
  test(`${address} has its headings in Junicode`, async ({ page }) => {
    await watch(page);
    await page.goto(address, { waitUntil: "networkidle" });
    await page.evaluate(() => document.fonts.ready);

    const chrome = await page.context().newCDPSession(page);
    await chrome.send("DOM.enable");
    await chrome.send("CSS.enable");
    const { root } = await chrome.send("DOM.getDocument");
    const { nodeIds } = await chrome.send("DOM.querySelectorAll", {
      nodeId: root.nodeId,
      selector: ":is(h1, h2, h3, h4, h5, h6, .site-title)",
    });
    expect(nodeIds.length).toBeGreaterThan(0);

    const others: string[] = [];
    for (const nodeId of nodeIds) {
      const { fonts } = await chrome.send("CSS.getPlatformFontsForNode", { nodeId });
      const used = fonts.filter(({ familyName }) => !/^Junicode|Emoji/.test(familyName)).map(({ familyName }) => familyName);
      if (used.length === 0) continue;
      const { outerHTML } = await chrome.send("DOM.getOuterHTML", { nodeId });
      others.push(`${used.join(", ")} in ${outerHTML.slice(0, 200)}`);
    }
    expect(others, "headings with characters the font lacks. Add them in fonts/trim_junicode.py and run it").toEqual([]);
  });
}
