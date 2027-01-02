// The chart of long-run value against how booked you are.
import { cssColour, svg, type Colour } from "../../ts/explainer.ts";
import { bestSetting, longRun, longRunValue, settings } from "./model.ts";

const left = 34;
const right = 16;
const top = 34;
const below = 66;

type Anchor = "start" | "middle" | "end";

const label = (
  x: number,
  y: number,
  text: string,
  anchor: Anchor,
  style = "",
) => svg("text", { x, y, "text-anchor": anchor, "font-size": 15, style }, text);

const area = (path: string, colour: Colour, opacity: number) =>
  svg("path", { d: path, fill: cssColour(colour), "fill-opacity": opacity });

/** Draws the chart with the reader's setting `you` marked on it. */
export function drawValueChart(
  picture: SVGSVGElement,
  you: number,
  worth: number,
): void {
  const { clientWidth: width, clientHeight: height } = picture;
  if (width === 0) return;

  const best = bestSetting(worth);
  const highest = best.value * 1.12;
  const axis = height - below;
  const x = (booked: number) =>
    left + ((booked - 50) / 48) * (width - left - right);
  const y = (value: number) => axis - (value / highest) * (axis - top);

  const points = (value: (booked: number) => number) =>
    settings.map(
      (booked) => `${x(booked).toFixed(1)} ${y(value(booked)).toFixed(1)}`,
    );
  const routine = points((booked) => longRun(booked).routine);
  const total = points((booked) => longRunValue(booked, worth));

  const scale = [];
  const gap = highest > 1.6 ? 0.5 : 0.25;
  for (let value = 0; value < highest; value += gap)
    scale.push(
      svg("line", {
        x1: left - 5,
        x2: left,
        y1: y(value),
        y2: y(value),
        stroke: cssColour("soft"),
      }),
      label(
        left - 8,
        y(value) + 5,
        String(Number(value.toFixed(2))),
        "end",
        `fill: ${cssColour("soft")}; font-size: 14px`,
      ),
    );
  const percentages = [50, 60, 70, 80, 90, 98].map((booked) =>
    label(
      x(booked),
      axis + 28,
      `${booked}%`,
      booked === 98 ? "end" : "middle",
      `fill: ${cssColour("soft")}`,
    ),
  );

  const betweenLines =
    (y(longRun(54).routine) + y(longRunValue(54, worth))) / 2;
  const rangeMiddle = Math.min(
    Math.max((x(best.from) + x(best.to)) / 2, left + 62),
    width - right - 62,
  );

  picture.replaceChildren(
    label(left, 16, "Value per task length", "start"),
    area(
      `M${routine.join("L")}L${x(98)} ${y(0)}L${x(50)} ${y(0)}Z`,
      "blue",
      0.45,
    ),
    area(
      `M${total.join("L")}L${routine.toReversed().join("L")}Z`,
      "orange",
      0.5,
    ),
    svg("path", {
      d: `M${total.join("L")}`,
      fill: "none",
      stroke: cssColour("ink"),
      "stroke-width": 3,
    }),
    ...scale,
    label(x(52), y(0.2), "Routine tasks", "start", "font-size: 16px"),
    label(x(52), betweenLines + 5, "Opportunities", "start", "font-size: 16px"),
    // The range that is within 1% of the best, under the axis.
    svg("path", {
      d: `M${x(best.from)} ${axis + 7}H${x(best.to)}`,
      stroke: cssColour("ink"),
      "stroke-width": 5,
    }),
    label(
      rangeMiddle,
      axis + 48,
      "within 1% of the best",
      "middle",
      "font-weight: 700",
    ),
    ...percentages,
    ...yourMark(x(you), y(longRunValue(you, worth)), y(0), width),
  );
}

/** A line up from the axis to the reader's point on the curve. */
function yourMark(x: number, y: number, axis: number, width: number) {
  const isAtEdge = x > width - 90;
  return [
    svg("line", {
      x1: x,
      x2: x,
      y1: axis,
      y2: y,
      stroke: cssColour("purple"),
      "stroke-width": 2.5,
    }),
    svg("circle", {
      cx: x,
      cy: y,
      r: 8,
      fill: cssColour("purple"),
      stroke: cssColour("wash"),
      "stroke-width": 2,
    }),
    label(
      x + (isAtEdge ? 8 : 0),
      y - 15,
      "You",
      isAtEdge ? "end" : "middle",
      `font-weight: 700; font-size: 17px; fill: ${cssColour("purple-t")}`,
    ),
  ];
}
