import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { watch } from "./exercise.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8").split("\n").filter(Boolean);

for (const dark of [false, true]) {
  for (const address of addresses) {
    test(`${address}${dark ? " (dark)" : ""}`, async ({ page }) => {
      await watch(page); // keeps the analytics tag out
      // The same clock and the same random numbers every time, so moving parts stand still.
      await page.clock.install({ time: new Date("2026-01-01T00:00:00Z") });
      await page.addInitScript((isDark) => {
        let seed = 1;
        Math.random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
        localStorage.setItem("dark", String(isDark));
      }, dark);
      await page.goto(address, { waitUntil: "networkidle" });
      await page.evaluate(() => document.fonts.ready);
      await page.clock.runFor(2000);
      await expect(page).toHaveScreenshot(`${address.replaceAll("/", "-")}${dark ? "dark" : "light"}.png`, {
        fullPage: true,
        maxDiffPixels: 50,
        mask: [page.locator('img[src$=".gif"]')],
        timeout: 20_000,
      });
    });
  }
}
