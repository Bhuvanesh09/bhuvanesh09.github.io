import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { watch } from "./exercise.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
  .split("\n")
  .filter(Boolean);

for (const dark of [false, true]) {
  for (const address of addresses) {
    test(`${address}${dark ? " (dark)" : ""}`, async ({ page }) => {
      await watch(page); // keeps the analytics tag out
      await page.addInitScript((isDark) => {
        localStorage.setItem("dark", String(isDark));
        // The same random numbers and the same few animation frames every time, so moving parts stand still.
        let seed = 1;
        Math.random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
        const frames = new Map<FrameRequestCallback, number>();
        performance.now = () => 0;
        window.requestAnimationFrame = (callback) => {
          const frame = (frames.get(callback) ?? 0) + 1;
          frames.set(callback, frame);
          return frame > 10 ? 0 : window.setTimeout(() => callback(frame * 16), 0);
        };
      }, dark);
      await page.goto(address, { waitUntil: "networkidle" });
      await page.evaluate(() => document.fonts.ready);
      // The closed phone menu waits just below the screen, where a full-page picture would show it over the text.
      // ".nav-wrapper" is its name in the old templates, and this line can go once they are no longer live.
      await page.addStyleTag({ content: "@media (max-width: 1023px) { .nav-wrapper { visibility: hidden !important } }" });
      await page.waitForTimeout(500);
      await expect(page).toHaveScreenshot(`${address.replaceAll("/", "-")}${dark ? "dark" : "light"}.png`, {
        fullPage: true,
        maxDiffPixels: 50,
        mask: [page.locator('img[src$=".gif"], video')],
        // The first picture has to wait until a slow page stands still. A comparison that differs would wait the whole time.
        timeout: process.env.SITE ? 15_000 : 4_000,
      });
    });
  }
}
