import {
  buttonGroup,
  byId,
  cssColour,
  html,
  onResize,
  svg,
  type Colour,
} from "../../ts/explainer.ts";
import { quartet } from "./anscombe.ts";
import {
  drawSample,
  fitLine,
  largestX,
  missReduction,
  noiseFor,
  pointsAt,
  randomNumbers,
  splitInPercent,
  trueSlope,
  type Point,
} from "./model.ts";

const sampleSize = 60;
const target = 0.24;
const usualMaximum = 12;

const random = randomNumbers(12);
let sample = drawSample(random, sampleSize);
let noise = 3;
let distances: "line" | "mean" | "none" = "line";

const noiseSlider = byId("r2Noise", HTMLInputElement);

const say = (id: string, text: string): void => {
  byId(id, HTMLElement).textContent = text;
};
const withMinusSign = (text: string): string => text.replace("-", "−");

/* ---------- The scatter plot ---------- */

const line = (
  from: Point,
  to: Point,
  colour: Colour,
  width: number,
  more: Record<string, string> = {},
): SVGLineElement =>
  svg("line", {
    x1: from.x.toFixed(1),
    y1: from.y.toFixed(1),
    x2: to.x.toFixed(1),
    y2: to.y.toFixed(1),
    stroke: cssColour(colour),
    "stroke-width": width,
    ...more,
  });

const label = (
  atX: number,
  atY: number,
  text: string,
  anchor: "start" | "middle" | "end",
): SVGTextElement =>
  svg(
    "text",
    {
      x: atX.toFixed(1),
      y: atY.toFixed(1),
      "text-anchor": anchor,
      "font-size": 15,
      style: `fill: ${cssColour("soft")}`,
    },
    text,
  );

/** Multiples of a round step between the two values, at most eight of them. */
function roundValues(lowest: number, highest: number): number[] {
  const range = highest - lowest;
  const step = [10, 20, 50, 100].find((size) => range / size <= 7) ?? 200;
  const values: number[] = [];
  for (
    let value = Math.ceil(lowest / step) * step;
    value <= highest;
    value += step
  )
    values.push(value);
  return values;
}

function drawPlot(): void {
  const picture = byId("r2Plot", SVGSVGElement);
  const { clientWidth: width, clientHeight: height } = picture;
  if (width === 0) return;

  const points = pointsAt(sample, noise);
  const fit = fitLine(points);
  // The axis holds everything this sample can show on the slider, so it stays put while you drag.
  const furthest = pointsAt(sample, Number(noiseSlider.max)).map(({ y }) => y);
  const lowest = Math.min(0, ...furthest);
  const highest = Math.max(trueSlope * largestX, ...furthest);

  const left = 36;
  const right = width - 8;
  const top = 26;
  const bottom = height - 30;
  const x = (value: number) => left + (value / largestX) * (right - left);
  const y = (value: number) =>
    bottom - ((value - lowest) / (highest - lowest)) * (bottom - top);
  const place = (point: Point): Point => ({ x: x(point.x), y: y(point.y) });
  const onLine = (atX: number): Point => ({
    x: atX,
    y: fit.intercept + fit.slope * atX,
  });

  const level = (value: number, colour: Colour, thickness: number, more = {}) =>
    line(
      { x: left, y: y(value) },
      { x: right, y: y(value) },
      colour,
      thickness,
      more,
    );
  const distance = (point: Point) =>
    distances === "mean"
      ? line(place(point), place({ x: point.x, y: fit.meanY }), "purple", 2)
      : line(place(point), place(onLine(point.x)), "orange", 2);

  picture.replaceChildren(
    ...roundValues(lowest, highest).flatMap((value) => [
      level(value, "line", 1),
      label(left - 7, y(value) + 5, withMinusSign(String(value)), "end"),
    ]),
    ...[0, 2, 4, 6, 8, 10].map((value) =>
      label(
        x(value),
        bottom + 20,
        String(value),
        value === largestX ? "end" : "middle",
      ),
    ),
    label(left, 15, "y", "start"),
    label(x(5), bottom + 20, "x", "middle"),
    ...(distances === "none" ? [] : points.map(distance)),
    level(fit.meanY, "purple", 2.5, { "stroke-dasharray": "7 5" }),
    line(place(onLine(0)), place(onLine(largestX)), "blue", 4, {
      "stroke-linecap": "round",
    }),
    ...points.map((point) =>
      svg("circle", {
        cx: x(point.x).toFixed(1),
        cy: y(point.y).toFixed(1),
        r: 4,
        fill: cssColour("ink"),
      }),
    ),
  );
}

/* ---------- Numbers ---------- */

function update(message = "At zero noise every point sits on the line."): void {
  const { rSquared, correlation } = fitLine(pointsAt(sample, noise));
  const { explained, left } = splitInPercent(rSquared);
  say("r2Val", (Math.round(rSquared * 100) / 100).toFixed(2));
  byId("r2Bar", HTMLElement).style.width = `${(rSquared * 100).toFixed(1)}%`;
  say("r2NoiseLab", noise.toFixed(1));
  say("r2Exp", explained);
  say("r2Res", left);
  say("r2R", withMinusSign(correlation.toFixed(2)));
  say("r2Rmse", `${Math.round(missReduction(rSquared) * 100)}% smaller`);
  say("r2Say", message);
  drawPlot();
}

/** Moves the slider to the present noise, and makes it longer when the noise is past its usual end. */
function setSlider(): void {
  noiseSlider.max = String(Math.max(usualMaximum, Math.ceil(noise)));
  noiseSlider.value = String(noise);
}

/* ---------- Anscombe's quartet ---------- */

function quartetFigure(name: string, points: Point[]): HTMLElement {
  const fit = fitLine(points);
  const rSquared = fit.rSquared.toFixed(2);
  const width = 200;
  const height = 160;
  // Both axes start at 2. The x axis is 18 long, the y axis 12.
  const x = (value: number) => ((value - 2) / 18) * width;
  const y = (value: number) => height - ((value - 2) / 12) * height;
  const lineStart = 2.4;
  const lineEnd = 20;
  return html(
    "figure",
    {},
    svg(
      "svg",
      {
        viewBox: `0 0 ${width} ${height}`,
        role: "img",
        "aria-label": `${name}, R squared ${rSquared}`,
      },
      svg("path", {
        d: "M1 0V159H200",
        fill: "none",
        stroke: cssColour("soft"),
        "stroke-width": 1.5,
      }),
      svg("line", {
        x1: x(lineStart),
        y1: y(fit.intercept + fit.slope * lineStart),
        x2: x(lineEnd),
        y2: y(fit.intercept + fit.slope * lineEnd),
        stroke: cssColour("blue"),
        "stroke-width": 3.5,
      }),
      ...points.map((point) =>
        svg("circle", {
          cx: x(point.x),
          cy: y(point.y),
          r: 5,
          fill: cssColour("ink"),
        }),
      ),
    ),
    html("figcaption", {}, name, html("span", {}, `R² = ${rSquared}`)),
  );
}

/* ---------- Controls ---------- */

noiseSlider.addEventListener("input", () => {
  noise = noiseSlider.valueAsNumber;
  update();
});

byId("r2New", HTMLButtonElement).addEventListener("click", () => {
  sample = drawSample(random, sampleSize);
  setSlider();
  update();
});

byId("r2Set", HTMLButtonElement).addEventListener("click", () => {
  const needed = noiseFor(sample, target);
  if (needed === null) {
    update(
      "No noise setting takes this sample down to 0.24, because its noise happens to rise too closely with x. Draw another.",
    );
    return;
  }
  noise = needed;
  setSlider();
  update(
    needed > usualMaximum
      ? `This sample needs noise of ${needed.toFixed(1)}, so the slider and the y axis now reach further.`
      : `This sample reaches 0.24 at noise ${needed.toFixed(1)}.`,
  );
});

buttonGroup(byId("r2Seg", HTMLElement), (button) => {
  const chosen = button.dataset.distances;
  distances = chosen === "line" || chosen === "mean" ? chosen : "none";
  drawPlot();
});

byId("r2Four", HTMLElement).replaceChildren(
  ...quartet.map(({ name, points }) => quartetFigure(name, points)),
);
update();
onResize(byId("r2Box", HTMLElement), drawPlot);
