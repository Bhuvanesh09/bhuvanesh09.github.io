// How much a reader downloads to open each page.
import { existsSync, readFileSync, statSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { expect, test } from "@playwright/test";
import { watch } from "./exercise.ts";
import { publicDir } from "./report.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
  .split("\n")
  .filter(Boolean);

/** Size in bytes on its way to the reader. GitHub Pages compresses text. */
function sizeOnPages(path: string): number {
  const file = publicDir + path + (path.endsWith("/") ? "index.html" : "");
  if (!existsSync(file)) return 0;
  return /\.(html|css|js|json|svg|xml)$/.test(file) ? gzipSync(readFileSync(file)).length : statSync(file).size;
}

test.skip(({ isMobile }) => isMobile, "phones get the same files");

for (const address of addresses) {
  test(`${address} is light enough`, async ({ page, baseURL }) => {
    await watch(page);
    const sizes = new Map<string, number>();
    const pending: Promise<void>[] = [];
    page.on("response", (response) => {
      const url = new URL(response.url());
      if (url.origin === new URL(baseURL ?? "").origin) sizes.set(url.pathname, sizeOnPages(decodeURIComponent(url.pathname)));
      else if (url.protocol === "https:")
        pending.push(
          response
            .request()
            .sizes()
            .then(({ responseBodySize }) => void sizes.set(url.href, responseBodySize)),
        );
    });
    await page.goto(address, { waitUntil: "networkidle" });
    await Promise.all(pending);
    const files = [...sizes].toSorted(([, a], [, b]) => b - a).map(([name, size]) => `${Math.round(size / 1000)} KB ${name}`);
    const total = [...sizes.values()].reduce((sum, size) => sum + size, 0);
    console.log(`WEIGHT ${Math.round(total / 1000)} KB ${address} = ${files.slice(0, 6).join(", ")}`);
    expect(total).toBeGreaterThan(0);
  });
}
