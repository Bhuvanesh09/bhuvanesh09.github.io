// The little pictures: sun, moon, signs, ticks, and the example strips.
import { cssColour, svg, type Colour } from "../../ts/explainer.ts";
import type { Lesson } from "./content.ts";
import { readCells, readSigns, type Sign, type SunOrMoon } from "./model.ts";

const colours = {
  sun: { fill: "orange", edge: "orange-t" },
  moon: { fill: "blue", edge: "blue-t" },
} as const satisfies Record<SunOrMoon, Record<"fill" | "edge", Colour>>;

const sunRays =
  "M20 7V2.5M20 33V37.5M7 20H2.5M33 20H37.5M10.8 10.8L7.6 7.6M29.2 10.8L32.4 7.6M10.8 29.2L7.6 32.4M29.2 29.2L32.4 32.4";

/** Drawn in a square of 40 by 40. */
export function drawSymbol(symbol: SunOrMoon): SVGGElement {
  const { fill, edge } = colours[symbol];
  const shapes =
    symbol === "sun"
      ? [
          svg("circle", { cx: 20, cy: 20, r: 8.5 }),
          svg("path", { d: sunRays, "stroke-width": 3 }),
        ]
      : [
          svg("path", {
            d: "M22 5A15.5 15.5 0 1 0 35 25A12.5 12.5 0 0 1 22 5Z",
          }),
        ];
  return svg(
    "g",
    {
      fill: cssColour(fill),
      stroke: cssColour(edge),
      "stroke-width": 1.5,
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    },
    ...shapes,
  );
}

const drawLines = (d: string, colour: Colour, width: number): SVGPathElement =>
  svg("path", {
    d,
    stroke: cssColour(colour),
    "stroke-width": width,
    "stroke-linecap": "round",
    fill: "none",
  });

/** Drawn in a square of 22 by 22. */
export const drawSign = (sign: Sign): SVGPathElement =>
  drawLines(
    sign === "=" ? "M6 8.5H16M6 13.5H16" : "M7 7L15 15M15 7L7 15",
    "ink",
    2.2,
  );

/** A square picture that screen readers skip, because the words around it say the same. */
export const picture = (size: number, ...shapes: SVGElement[]): SVGSVGElement =>
  svg(
    "svg",
    { viewBox: `0 0 ${size} ${size}`, "aria-hidden": "true" },
    ...shapes,
  );

/** The tick or cross in the corner of a checked cell. */
export function drawMark(isRight: boolean): SVGSVGElement {
  const mark = picture(
    16,
    isRight
      ? drawLines("M2.5 8.5L6.5 12.5L13.5 4", "green-t", 2.6)
      : drawLines("M3.5 3.5L12.5 12.5M12.5 3.5L3.5 12.5", "red-t", 2.6),
  );
  mark.setAttribute("class", "tick");
  return mark;
}

const signNames = { "=": "equals", x: "cross" } as const;

/** An example line, with a ring around the cells that the others force. */
export function drawStrip({ strip, stripSigns }: Lesson): SVGSVGElement {
  const step = 36; // from one cell to the next
  const signs = readSigns(stripSigns);
  const cells = readCells(strip).map((symbol, i) => ({
    symbol,
    isForced: /[sm]/.test(strip.charAt(i)),
    sign: signs[i],
  }));

  const label = cells.map(({ symbol, isForced, sign }) => {
    const name = `${symbol ?? "blank"}${isForced ? " (forced)" : ""}`;
    return sign ? `${name}, ${signNames[sign]}` : name;
  });
  const squares = cells.flatMap(({ symbol, isForced }, i) => [
    svg("rect", {
      x: i * step + 2,
      y: 2,
      width: 32,
      height: 32,
      rx: 5,
      fill: symbol && !isForced ? cssColour("line") : "none",
      stroke: cssColour(isForced ? "purple" : "line"),
      "stroke-width": isForced ? 2.5 : 1.5,
    }),
    ...(symbol
      ? [
          svg(
            "g",
            { transform: `translate(${i * step + 7} 7) scale(.55)` },
            drawSymbol(symbol),
          ),
        ]
      : []),
  ]);
  const signsBetween = cells.flatMap(({ sign }, i) =>
    sign
      ? [
          svg(
            "g",
            { transform: `translate(${(i + 1) * step - 9} 9) scale(.82)` },
            svg("circle", { cx: 11, cy: 11, r: 10, fill: cssColour("paper") }),
            drawSign(sign),
          ),
        ]
      : [],
  );

  return svg(
    "svg",
    { viewBox: "0 0 216 36", role: "img", "aria-label": label.join(", ") },
    ...squares,
    ...signsBetween, // last, so they cover the edges of the squares
  );
}
