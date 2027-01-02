// Every page has to work with a screen reader and without a mouse, in light and in dark.
import { readFileSync } from "node:fs";
import { AxeBuilder } from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { watch } from "./exercise.ts";

const addresses = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
  .split("\n")
  .filter(Boolean);

test.setTimeout(60_000); // axe needs a while for a post with much code

/** How long to wait until colours have stopped fading, in milliseconds. */
const fade = 300;

/** Opens a page and waits until scripts have drawn it. */
async function open(page: Page, address: string): Promise<void> {
  await watch(page); // keeps the analytics tag out
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(address, { waitUntil: "networkidle" });
  // In lists of posts an invisible link lies over each item, and axe can't judge the colours underneath it.
  await page.addStyleTag({ content: ":is(.cover-link, .xp-item > a) { inset: auto !important }" });
  await page.waitForTimeout(fade);
}

/** What axe finds wrong, one line for each element: the rule, where, and what to do. https://dequeuniversity.com/rules/axe */
async function problems(page: Page): Promise<string[]> {
  const { violations } = await new AxeBuilder({ page }).analyze();
  const left = known.get(new URL(page.url()).pathname);
  const found = violations.flatMap(({ id, nodes }) =>
    nodes.map((node) => `${id} at ${node.target.join(" ")}: ${(node.failureSummary ?? "").split("\n").slice(1).join(" ").trim()}`),
  );
  return found.filter((problem) => left === undefined || !problem.startsWith(left));
}

// Found in explainers that are about to be rewritten in TypeScript. Take a line out when its explainer is done.
const known = new Map([["/explainers/reasoning-gym/", "heading-order at h4"]]);

for (const address of addresses) {
  test(`${address} can be read by everyone`, async ({ page }) => {
    await open(page, address);
    const light = await problems(page);
    await page.getByRole("button", { name: "Dark mode" }).click();
    await page.waitForTimeout(fade);
    const dark = await problems(page);
    expect({ light, dark }).toEqual({ light: [], dark: [] });
  });
}

/** Runs in the page before its own scripts, and remembers which elements react to a mouse or a finger. */
function recordListeners(): void {
  const pointer = new Set(["click", "mousedown", "mouseup", "pointerdown", "touchstart", "dragstart"]);
  // oxlint-disable-next-line typescript/unbound-method -- Reflect.apply passes "this" on
  EventTarget.prototype.addEventListener = new Proxy(EventTarget.prototype.addEventListener, {
    apply(add, target: EventTarget, [type, ...rest]: Parameters<EventTarget["addEventListener"]>) {
      if (pointer.has(type) && target instanceof Element) target.setAttribute("data-pointer", type);
      Reflect.apply(add, target, [type, ...rest]);
    },
  });
}

const canFocus = ":is(a[href], button, input, select, textarea, summary, iframe, video[controls], [tabindex]:not([tabindex='-1']))";

/** Parts that only repeat what a slider on the same page does. */
const shortcuts = "#rows"; // two-stroke-four-stroke: pressing the timeline moves the crank angle slider

/** Parts of the page that react to a mouse but can't be reached with Tab. */
const mouseOnly = (page: Page): Promise<string[]> =>
  page.evaluate(
    ([focusable, ignored]) => {
      const reacts = [...document.querySelectorAll("*")].filter(
        (element) => element.hasAttribute("data-pointer") || (element instanceof HTMLElement && (element.onclick ?? element.onpointerdown)),
      );
      return reacts
        .filter((element) => !element.closest(`${focusable}, label`) && !element.querySelector(focusable) && !element.closest(ignored))
        .map((element) => `${element.tagName.toLowerCase()}#${element.id}`);
    },
    [canFocus, `.plotly, ${shortcuts}`] as const,
  );

/** Presses Tab from the top of the page to the end, and says which visible controls it missed or showed no sign of focus on. */
async function tabThrough(page: Page): Promise<string[]> {
  const expected = await page.evaluate((focusable) => {
    const visible = [...document.querySelectorAll<HTMLElement>(focusable)].filter(
      (element) =>
        element.checkVisibility({ visibilityProperty: true }) && !element.matches(":disabled, [inert] *") && !element.closest(".plotly"),
    );
    for (const [index, element] of visible.entries()) element.dataset.stop = String(index);
    return visible.map(
      (element) => `${element.tagName.toLowerCase()} "${(element.ariaLabel ?? element.textContent ?? "").trim() || element.id}"`,
    );
  }, canFocus);

  const reached = new Set<number>();
  const unmarked: string[] = [];
  let strays = 0;
  for (let press = 0; press < expected.length * 3 + 60 && reached.size < expected.length; press += 1) {
    await page.keyboard.press("Tab");
    const stop = await page.evaluate(() => {
      const element = document.activeElement;
      if (!(element instanceof HTMLElement) || element.dataset.stop === undefined) return undefined;
      const style = getComputedStyle(element);
      const isMarked = (style.outlineStyle !== "none" && Number.parseFloat(style.outlineWidth) > 0) || style.boxShadow !== "none";
      return { index: Number(element.dataset.stop), isMarked };
    });
    if (stop === undefined) strays += 1;
    else {
      if (!stop.isMarked && !reached.has(stop.index)) unmarked.push(`${expected[stop.index]} doesn't show that it has focus`);
      reached.add(stop.index);
    }
    if (strays > 60) break;
  }
  return [...expected.filter((_, index) => !reached.has(index)).map((name) => `Tab never reaches ${name}`), ...unmarked];
}

for (const address of addresses) {
  test(`${address} works without a mouse`, async ({ page }) => {
    await page.addInitScript(recordListeners);
    await open(page, address);
    expect(await mouseOnly(page), "parts that only a mouse or finger can use").toEqual([]);
    expect(await tabThrough(page)).toEqual([]);

    for (const slider of await page.locator(".xp input[type=range]:enabled").all()) {
      if (!(await slider.isVisible())) continue;
      const before = await slider.inputValue();
      await slider.press("ArrowRight");
      if ((await slider.inputValue()) === before) await slider.press("ArrowLeft"); // it was at the end
      expect(await slider.inputValue(), "an arrow key moves the slider").not.toBe(before);
    }
  });
}

test("the phone menu works without a mouse", async ({ page }) => {
  await page.setViewportSize({ width: 412, height: 840 });
  await open(page, "/");
  const menu = page.getByRole("button", { name: "Menu" });
  const about = page.getByRole("link", { name: "About", exact: true });
  await expect(about).toBeHidden();

  await menu.press("Enter");
  await expect(menu).toHaveAttribute("aria-expanded", "true");
  await page.waitForTimeout(fade); // until it has slid over the page
  expect(await problems(page)).toEqual([]);
  await page.keyboard.press("Tab");
  await expect(about).toBeFocused();
  await expect(page.locator("main"), "the page behind the menu is out of reach").toHaveAttribute("inert");

  await page.keyboard.press("Escape");
  await expect(menu).toBeFocused();
  await expect(about).toBeHidden();
  await expect(page.locator("main")).not.toHaveAttribute("inert");
});

test("pages that leave people out are caught", async ({ page }) => {
  await page.addInitScript(recordListeners);
  await watch(page);
  await page.goto("/404.html"); // any page will do, its content is replaced
  await page.evaluate(() => {
    const style = document.createElement("style");
    style.textContent = "#plain:focus { outline: none }";
    const pale = Object.assign(document.createElement("p"), { textContent: "Pale text" });
    pale.style.color = "#ccc";
    const nameless = document.createElement("button");
    const plain = Object.assign(document.createElement("button"), { id: "plain", textContent: "Plain" });
    const mouse = Object.assign(document.createElement("div"), { id: "mouse", textContent: "Press me" });
    mouse.addEventListener("click", () => undefined);
    const main = document.querySelector("main");
    main?.replaceChildren(style, pale, nameless, plain, mouse);
  });
  const found = (await problems(page)).join();
  expect(found).toContain("color-contrast at p");
  expect(found).toContain("button-name");
  expect(await mouseOnly(page)).toEqual(["div#mouse"]);
  expect(await tabThrough(page)).toEqual(['button "Plain" doesn\'t show that it has focus']);
});
