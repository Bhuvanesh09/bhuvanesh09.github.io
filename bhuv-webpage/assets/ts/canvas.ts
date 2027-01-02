// What the explainers that draw on a canvas share. A canvas can't read var(--blue), so colours are looked up here.
import type { Colour } from "./explainer.ts";

/** True when the reader asked their device for less motion. Show a still picture then, until they press play. */
export const prefersStill = matchMedia(
  "(prefers-reduced-motion: reduce)",
).matches;

/** Runs `redraw` when the reader switches between light and dark. */
export function onThemeChange(redraw: () => void): void {
  new MutationObserver(redraw).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["class"],
  });
}

const known = new Map<Colour, string>();
onThemeChange(() => known.clear()); // set up first, so a drawing's own redraw finds the new colours

/** The present value of a colour, for `fillStyle` and `strokeStyle`. Ask again in every drawing instead of keeping it. */
export function paint(name: Colour): string {
  const value =
    known.get(name) ??
    getComputedStyle(document.documentElement)
      .getPropertyValue(`--${name}`)
      .trim();
  known.set(name, value);
  return value;
}

export interface Surface {
  pen: CanvasRenderingContext2D;
  /** In CSS pixels, like everything drawn with `pen`. Zero while the canvas is hidden. */
  width: number;
  height: number;
}

/** Makes the canvas as sharp as the screen and returns what is needed to draw on it. */
export function fitCanvas(canvas: HTMLCanvasElement): Surface {
  const { width, height } = canvas.getBoundingClientRect();
  const sharpness = window.devicePixelRatio || 1;
  const across = Math.round(width * sharpness);
  const down = Math.round(height * sharpness);
  if (canvas.width !== across || canvas.height !== down) {
    canvas.width = across;
    canvas.height = down;
  }
  const pen = canvas.getContext("2d");
  if (!pen) throw new Error("This browser can't draw on a canvas");
  pen.setTransform(sharpness, 0, 0, sharpness, 0, 0);
  return { pen, width, height };
}

/** The font for words in a drawing. */
export const drawingFont = (size: number, weight = 500): string =>
  `${weight} ${size}px "Junicode Math", JunicodeVF, Georgia, serif`;

/** Runs `frame` with the seconds since the last one, for as long as `element` is on screen. */
export function animate(
  element: Element,
  frame: (seconds: number) => void,
): void {
  let waiting = 0; // the frame asked for, or 0 while off screen
  let last = 0;
  const tick = (now: number): void => {
    waiting = requestAnimationFrame(tick);
    frame(Math.max(0, Math.min(0.05, (now - last) / 1000))); // no jump after the tab was in the background
    last = now;
  };
  new IntersectionObserver(
    (entries) => {
      const isVisible = entries.at(-1)?.isIntersecting ?? false;
      if (!isVisible) {
        cancelAnimationFrame(waiting);
        waiting = 0;
      } else if (waiting === 0) {
        last = performance.now();
        waiting = requestAnimationFrame(tick);
      }
    },
    { rootMargin: "120px" },
  ).observe(element);
}
