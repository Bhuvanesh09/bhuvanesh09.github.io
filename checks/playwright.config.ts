import { defineConfig, devices } from "@playwright/test";

const port = 4173;

export default defineConfig({
  testMatch: "*.spec.ts",
  fullyParallel: true,
  forbidOnly: true,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["github"]] : "list",
  use: { baseURL: `http://localhost:${port}`, trace: "retain-on-failure" },
  projects: [
    { name: "desktop", use: devices["Desktop Chrome"] },
    { name: "phone", use: devices["Pixel 7"] },
  ],
  webServer: { command: `node serve.ts ${port}`, port, reuseExistingServer: false },
});
