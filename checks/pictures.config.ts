// Compares pictures of every page with the same pages built from another version.
// Take the "before" pictures with --update-snapshots, then run it again on the new build.
import { defineConfig, devices } from "@playwright/test";

const port = 4174;
const folder = process.env.SITE ?? "../bhuv-webpage/public";

export default defineConfig({
  testMatch: "pictures.compare.ts",
  fullyParallel: true,
  outputDir: "pictures/results",
  snapshotPathTemplate: "pictures/before/{projectName}/{arg}{ext}",
  reporter: [["list"], ["html", { open: "never", outputFolder: "pictures-report" }], ["json", { outputFile: "pictures/results.json" }]],
  use: { baseURL: `http://localhost:${port}` },
  projects: [
    { name: "desktop", use: devices["Desktop Chrome"] },
    { name: "phone", use: devices["Pixel 7"] },
  ],
  webServer: { command: `node serve.ts ${port} ${folder}`, port, reuseExistingServer: false },
});
