import type { Page } from "@playwright/test";

/** Collects everything that goes wrong on a page. Call it before opening the page. */
export async function watch(page: Page): Promise<string[]> {
  const problems: string[] = [];
  page.on("pageerror", (error) => problems.push(`script error: ${error.message}`));
  page.on("console", (message) => {
    // A failed request is reported below with its address.
    if (message.type() === "error" && !message.text().startsWith("Failed to load resource"))
      problems.push(`console error: ${message.text()}`);
  });
  page.on("response", (response) => {
    if (response.status() >= 400) problems.push(`${response.status()} for ${response.url()}`);
  });
  page.on("requestfailed", (request) => {
    const reason = request.failure()?.errorText ?? "failed";
    if (!isAnalytics(request.url()) && reason !== "net::ERR_ABORTED") problems.push(`${reason} for ${request.url()}`);
  });
  // Test runs must not count as visits.
  await page.route(
    (url) => isAnalytics(url.href),
    (route) => route.abort(),
  );
  return problems;
}

const isAnalytics = (url: string): boolean => /^https:\/\/[^/]*(googletagmanager|google-analytics)\.com\//.test(url);

/** Uses every button, slider, box and list inside `scope` once, then moves sliders to both ends. */
export async function useEveryControl(page: Page, scope: string): Promise<number> {
  const count = await page.evaluate((selector) => {
    const change = (element: Element) => {
      element.dispatchEvent(new Event("input", { bubbles: true }));
      element.dispatchEvent(new Event("change", { bubbles: true }));
    };
    const controls = document.querySelectorAll(`${selector} :is(button, input, select, summary)`);
    for (const control of controls) {
      if (control instanceof HTMLInputElement && control.type === "range") {
        for (const value of [control.min, control.max]) {
          control.value = value;
          change(control);
        }
      } else if (control instanceof HTMLInputElement && control.type === "number") {
        for (const value of ["", control.min || "0", "3"]) {
          control.value = value;
          change(control);
        }
      } else if (control instanceof HTMLSelectElement) {
        for (const option of control.options) {
          control.value = option.value;
          change(control);
        }
      } else if (control instanceof HTMLElement) {
        control.click();
      }
    }
    return controls.length;
  }, scope);
  await page.waitForTimeout(500); // let animations and timers run
  return count;
}

/** The text a reader sees in `scope`, drawings included. */
export const readerText = (page: Page, scope: string): Promise<string> =>
  page.locator(scope).evaluate((element) => {
    const parts = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
    let text = "";
    while (parts.nextNode()) if (!parts.currentNode.parentElement?.closest("script, style")) text += parts.currentNode.nodeValue ?? "";
    return text;
  });

/** Text that shows a calculation went wrong. */
export const brokenText = (text: string): string[] => text.match(/\b(NaN|undefined|Infinity|\[object \w+\])\b/g) ?? [];
