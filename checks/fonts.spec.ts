// The heading font is a trimmed copy. A heading with a character that was left out would show it in another font.
import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { watch } from "./exercise.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
  .split("\n")
  .filter(Boolean);

const headings = ":is(h1, h2, h3, h4, h5, h6, .site-title)";

test.skip(({ isMobile }) => isMobile, "phones get the same fonts");

/** Headings that the browser draws in another font, at least in part. Emoji are always from the reader's own device. */
async function inOtherFonts(page: Page): Promise<string[]> {
  const chrome = await page.context().newCDPSession(page);
  await chrome.send("DOM.enable");
  await chrome.send("CSS.enable");
  const { root } = await chrome.send("DOM.getDocument");
  const { nodeIds } = await chrome.send("DOM.querySelectorAll", { nodeId: root.nodeId, selector: headings });
  const texts = await page.locator(headings).allTextContents();
  expect(nodeIds.length).toBeGreaterThan(0);

  const found: string[] = [];
  for (const [index, nodeId] of nodeIds.entries()) {
    const { fonts } = await chrome.send("CSS.getPlatformFontsForNode", { nodeId });
    const others = fonts.map(({ familyName }) => familyName).filter((name) => !/^Junicode|Emoji/.test(name));
    if (others.length > 0) found.push(`${others.join(", ")} in "${texts[index]}"`);
  }
  return found;
}

for (const address of addresses) {
  test(`${address} has its headings in Junicode`, async ({ page }) => {
    await watch(page);
    await page.goto(address, { waitUntil: "networkidle" });
    await page.evaluate(() => document.fonts.ready);
    expect(await inOtherFonts(page), "the font lacks some characters. Add them in fonts/trim_junicode.py and run it").toEqual([]);
  });
}

test("a character the font lacks is caught", async ({ page }) => {
  await watch(page);
  await page.goto("/404.html", { waitUntil: "networkidle" });
  await page.locator("h1").evaluate((heading) => (heading.textContent = "Привет"));
  expect((await inOtherFonts(page)).join()).toContain('in "Привет"');
});
