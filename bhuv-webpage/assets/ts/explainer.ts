// What every explainer shares: finding elements, reading colours, sizing canvases and running animations.

/** Finds an element by id and checks its kind, so a renamed id fails loudly instead of doing nothing. */
export function byId<T extends Element>(id: string, kind: new () => T): T {
  const element = document.getElementById(id);
  if (!(element instanceof kind))
    throw new Error(`No ${kind.name} with id "${id}" on this page`);
  return element;
}

/** The colour names in assets/css/colours.css. Drawings use these, so they follow the dark mode switch. */
export type Colour =
  | "paper"
  | "ink"
  | "soft"
  | "line"
  | "wash"
  | "raise"
  | "blue"
  | "orange"
  | "purple"
  | "green"
  | "red"
  | "blue-t"
  | "orange-t"
  | "purple-t"
  | "green-t"
  | "red-t"
  | "burnt"
  | "oil"
  | "cast"
  | "metal"
  | "web"
  | "dark";

/** For SVG and HTML. */
export const cssColour = (name: Colour): string => `var(--${name})`;

/** Runs `redraw` whenever the element changes size, and once at the start. */
export function onResize(element: Element, redraw: () => void): void {
  new ResizeObserver(redraw).observe(element);
}

/** Marks one button in a group as the chosen one, and calls `choose` with it when a reader presses it. */
export function buttonGroup(
  group: HTMLElement,
  choose: (button: HTMLButtonElement) => void,
): void {
  const buttons = [...group.querySelectorAll("button")];
  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const other of buttons)
        other.setAttribute("aria-pressed", String(other === button));
      choose(button);
    });
  }
}

type Attributes = Record<string, string | number>;

function build<T extends Element>(
  element: T,
  attributes: Attributes,
  children: (Node | string)[],
): T {
  for (const [name, value] of Object.entries(attributes))
    element.setAttribute(name, String(value));
  element.append(...children);
  return element;
}

/** Makes an HTML element: html("b", { class: "num" }, "4.0"). Text is never read as HTML. */
export const html = <K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attributes: Attributes = {},
  ...children: (Node | string)[]
): HTMLElementTagNameMap[K] =>
  build(document.createElement(tag), attributes, children);

/** Makes an SVG element: svg("circle", { cx: 10, cy: 10, r: 4 }). */
export const svg = <K extends keyof SVGElementTagNameMap>(
  tag: K,
  attributes: Attributes = {},
  ...children: (Node | string)[]
): SVGElementTagNameMap[K] =>
  build(
    document.createElementNS("http://www.w3.org/2000/svg", tag),
    attributes,
    children,
  );
