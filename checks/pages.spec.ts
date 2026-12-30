import { readFileSync } from "node:fs";
import { expect, test } from "@playwright/test";
import { brokenText, readerText, useEveryControl, watch } from "./exercise.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
  .split("\n")
  .filter(Boolean);
const isExplainer = (address: string): boolean => /^\/explainers\/./.test(address);

for (const address of addresses) {
  test(`${address} opens without errors`, async ({ page }) => {
    const problems = await watch(page);
    await page.goto(address);
    await page.waitForLoadState("load");
    await expect(page.locator("main")).not.toBeEmpty();

    for (const chart of await page.locator(".plotly").all())
      await expect(chart.locator(".main-svg").first(), "chart is drawn").toBeVisible();

    for (const video of await page.locator("video").all())
      await expect.poll(() => video.evaluate((v: HTMLVideoElement) => v.videoWidth), "the browser can read the video").toBeGreaterThan(0);

    if (isExplainer(address)) {
      expect(await useEveryControl(page, ".xp"), "controls found").toBeGreaterThan(0);
      expect(brokenText(await readerText(page, ".xp"))).toEqual([]);
      const extra = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
      expect(extra, "the page is wider than the screen by this many pixels").toBeLessThanOrEqual(1);
    }
    expect(problems).toEqual([]);
  });
}

test("a script error behind a button is caught", async ({ page }) => {
  const problems = await watch(page);
  await page.setContent(
    `<main class="xp"><button>Go</button><script>document.querySelector("button").onclick = () => missing()</script></main>`,
  );
  await useEveryControl(page, ".xp");
  expect(problems.join()).toContain("missing is not defined");
});
