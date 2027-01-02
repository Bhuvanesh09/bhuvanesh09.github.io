// The triangle of rule, case and result, and the table under it.
import {
  buttonGroup,
  byId,
  cssColour,
  html,
  onResize,
  svg,
} from "../../ts/explainer.ts";
import type { Point } from "./model.ts";
import {
  beans,
  comparison,
  examples,
  kindNames,
  kinds,
  partNames,
  type Kind,
  type Part,
} from "./kinds.ts";

let kind: Kind = "deduction";
let example = beans;

/** A thick arrow between two corners, stopping short of both circles. */
function arrow(from: Point, to: Point, radius: number, colour: string) {
  const across = to.x - from.x;
  const down = to.y - from.y;
  const length = Math.hypot(across, down);
  const along = (start: Point, distance: number) =>
    `${(start.x + (across / length) * distance).toFixed(1)} ${(start.y + (down / length) * distance).toFixed(1)}`;
  return svg("path", {
    d: `M${along(from, radius + 4)}L${along(to, -radius - 7)}`,
    fill: "none",
    stroke: colour,
    "stroke-width": 5,
    "marker-end": "url(#triHead)",
  });
}

const arrowHead = (colour: string) =>
  svg(
    "defs",
    {},
    svg(
      "marker",
      {
        id: "triHead",
        viewBox: "0 0 10 10",
        refX: 8,
        refY: 5,
        markerWidth: 4.5,
        markerHeight: 4.5,
        orient: "auto",
      },
      svg("path", { d: "M0 0L10 5L0 10z", fill: colour }),
    ),
  );

/** One corner: a circle with the part's name, tinted when it is the inferred one. */
function corner(
  name: string,
  { x, y }: Point,
  radius: number,
  tint?: string,
): SVGElement[] {
  const circle = { cx: x, cy: y, r: radius };
  const text = { x, "text-anchor": "middle" };
  return [
    svg("circle", {
      ...circle,
      fill: cssColour("paper"),
      stroke: cssColour("ink"),
      "stroke-width": 1.5,
    }),
    ...(tint
      ? [
          svg("circle", {
            ...circle,
            fill: tint,
            "fill-opacity": 0.25,
            stroke: tint,
            "stroke-width": 5,
          }),
        ]
      : []),
    svg("text", { ...text, y, "font-size": 19, "font-weight": 700 }, name),
    svg(
      "text",
      { ...text, y: y + 18, "font-size": 15 },
      tint ? "inferred" : "given",
    ),
  ];
}

function drawTriangle(): void {
  const picture = byId("tri", SVGSVGElement);
  const { clientWidth: width, clientHeight: height } = picture;
  if (width === 0) return;

  const { name, colour, given, inferred } = kinds[kind];
  const tint = cssColour(colour);
  const radius = width < 420 ? 39 : 50;
  const left = Math.max(radius + 6, width / 2 - 230);
  const top = radius + 6;
  const corners: Record<Part, Point> = {
    rule: { x: width / 2, y: top },
    case: { x: left, y: height - top },
    result: { x: width - left, y: height - top },
  };
  const parts = ["rule", "case", "result"] as const;
  const outline = parts
    .map((part) => `${corners[part].x},${corners[part].y}`)
    .join("L");

  picture.replaceChildren(
    arrowHead(tint),
    svg("path", {
      d: `M${outline}Z`,
      fill: "none",
      stroke: cssColour("soft"),
      "stroke-width": 1.5,
      "stroke-dasharray": "3 6",
    }),
    ...given.map((part) =>
      arrow(corners[part], corners[inferred], radius, tint),
    ),
    ...parts.flatMap((part) =>
      corner(
        partNames[part],
        corners[part],
        radius,
        part === inferred ? tint : undefined,
      ),
    ),
  );
  const [first, second] = given;
  picture.setAttribute(
    "aria-label",
    `${name}: ${first} and ${second} are given, ${inferred} is inferred.`,
  );
}

const asConclusion = (sentence: string): string =>
  `So ${sentence.charAt(0).toLowerCase()}${sentence.slice(1)}`;

function update(): void {
  const { className, given, inferred, summary, trust } = kinds[kind];
  const row = (part: Part, sentence: string, rowClass: string) =>
    html(
      "div",
      { class: rowClass },
      html("dt", {}, partNames[part]),
      html("dd", {}, sentence),
    );
  byId("parts", HTMLElement).replaceChildren(
    ...given.map((part) => row(part, example.parts[part], "")),
    row(inferred, asConclusion(example.parts[inferred]), `out ${className}`),
  );
  byId("take", HTMLElement).replaceChildren(
    html("p", {}, html("b", {}, summary), ` ${trust} ${example.notes[kind]}`),
  );
  drawTriangle();
}

export function startTriangle(): void {
  buttonGroup(byId("modes", HTMLElement), (button) => {
    kind = kindNames.find((name) => name === button.dataset.kind) ?? kind;
    update();
  });
  buttonGroup(byId("examples", HTMLElement), (button) => {
    example =
      examples.find(({ id }) => id === button.dataset.example) ?? example;
    update();
  });
  update();
  onResize(byId("triBox", HTMLElement), drawTriangle);
}

export function showComparison(): void {
  const heading = (name: Kind) =>
    html(
      "th",
      { scope: "col", class: kinds[name].className },
      kinds[name].name,
    );
  // On a phone each row becomes a block, and the name in <i> says which kind a line is about.
  const cell = (name: Kind, text: string) =>
    html(
      "td",
      {},
      html("i", { class: kinds[name].className }, `${kinds[name].name}: `),
      text,
    );
  byId("cmp", HTMLTableElement).replaceChildren(
    html("thead", {}, html("tr", {}, html("td"), ...kindNames.map(heading))),
    html(
      "tbody",
      {},
      ...comparison.map((row) =>
        html(
          "tr",
          {},
          html("th", { scope: "row" }, row.heading),
          ...kindNames.map((name) => cell(name, row[name])),
        ),
      ),
    ),
  );
}
