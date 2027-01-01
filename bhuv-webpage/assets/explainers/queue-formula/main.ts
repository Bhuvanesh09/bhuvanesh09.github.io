import {
  buttonGroup,
  byId,
  cssColour,
  html,
  onResize,
  svg,
} from "../../ts/explainer.ts";
import {
  averageWait,
  chanceOfAtLeast,
  chanceOfCount,
  simulateWait,
  tasksInSystem,
  tasksWaiting,
  type Lengths,
} from "./model.ts";

const runs = 5;
const tasksPerRun = 300_000;

let busy = 0.8;
let lengths: Lengths = "random";
let taskHours = 2;
let seed = 12345;

const percent = (share: number): string => `${Math.round(share * 100)}%`;
const hours = (value: number): string =>
  value >= 48 ? `${(value / 24).toFixed(1)} days` : `${value.toFixed(1)} h`;

/** Fewer decimals as numbers grow: 4.00, 19.0, 120. */
function short(value: number): string {
  if (value >= 100) return value.toFixed(0);
  return value.toFixed(value >= 10 ? 1 : 2);
}

const say = (id: string, text: string): void => {
  byId(id, HTMLElement).textContent = text;
};

/* ---------- The curve ---------- */

function drawCurve(): void {
  const picture = byId("curve", SVGSVGElement);
  const { clientWidth: width, clientHeight: height } = picture;
  if (width === 0) return;

  const top = 30;
  const bottom = height - 44;
  const left = 34;
  const right = width - 14;
  const highest = 50;
  const x = (share: number) => left + share * (right - left);
  const y = (wait: number) =>
    bottom - (Math.min(wait, highest) / highest) * (bottom - top);

  const label = (
    atX: number,
    atY: number,
    text: string,
    anchor: "start" | "middle" | "end",
    colour: "ink" | "soft" = "ink",
  ) =>
    svg(
      "text",
      {
        x: atX,
        y: atY,
        "text-anchor": anchor,
        "font-size": 15,
        style: `fill: ${cssColour(colour)}`,
      },
      text,
    );

  const curve = (kind: Lengths) => {
    let path = "";
    for (let step = 0; step <= 400; step += 1) {
      const share = (step / 400) * 0.995;
      const wait = averageWait(share, kind);
      path += `${step === 0 ? "M" : "L"}${x(share).toFixed(1)} ${y(wait).toFixed(1)}`;
      if (wait > highest) break;
    }
    return path;
  };

  const lines = [0, 10, 20, 30, 40, 50].flatMap((wait) => [
    svg("line", {
      x1: left,
      x2: right,
      y1: y(wait),
      y2: y(wait),
      stroke: cssColour("line"),
    }),
    label(left - 7, y(wait) + 5, String(wait), "end", "soft"),
  ]);
  const shares = [0, 0.25, 0.5, 0.75, 1].map((share) =>
    label(
      x(share),
      bottom + 20,
      percent(share),
      share === 1 ? "end" : "middle",
      "soft",
    ),
  );

  const wait = averageWait(busy, lengths);
  const isRight = x(busy) > width * 0.45;
  picture.replaceChildren(
    ...lines,
    ...shares,
    label((left + right) / 2, height - 4, "Busy share ρ", "middle"),
    label(left, 16, "Wait, in task lengths", "start"),
    // The random curve stays behind the fixed one, for comparison.
    ...(lengths === "fixed"
      ? [
          svg("path", {
            d: curve("random"),
            fill: "none",
            stroke: cssColour("soft"),
            "stroke-width": 1.5,
            "stroke-dasharray": "5 5",
          }),
        ]
      : []),
    svg("path", {
      d: curve(lengths),
      fill: "none",
      stroke: cssColour(lengths === "fixed" ? "orange" : "purple"),
      "stroke-width": 4,
      "stroke-linecap": "round",
    }),
    svg("line", {
      x1: x(busy),
      x2: x(busy),
      y1: y(0),
      y2: y(wait),
      stroke: cssColour("ink"),
      "stroke-dasharray": "2 4",
    }),
    svg("circle", { cx: x(busy), cy: y(wait), r: 8, fill: cssColour("ink") }),
    svg(
      "text",
      {
        class: "you",
        x: x(busy) + (isRight ? -15 : 15),
        y: Math.max(y(wait) - 6, top + 16),
        "text-anchor": isRight ? "end" : "start",
      },
      `${short(wait)}× at ${percent(busy)}`,
    ),
  );
}

/* ---------- The chain of states ---------- */

function drawChain(): void {
  const picture = byId("chain", SVGSVGElement);
  const { clientWidth: width, clientHeight: height } = picture;
  if (width === 0) return;

  const last = width < 420 ? 3 : width < 640 ? 5 : 7;
  const radius = 17;
  const first = radius + 4;
  const gap = (width - 2 * first - 24) / last;
  const middle = height / 2;
  const symbol = (atX: number, atY: number, text: string) =>
    svg(
      "text",
      { x: atX, y: atY, "text-anchor": "middle", "font-size": 19 },
      text,
    );

  /** An arrow between neighbours, above the line (side -1) or below it (side 1). */
  const arrow = (from: number, to: number, side: 1 | -1) => {
    const edge = middle + side * (radius + 5);
    const bend = `${(from + to) / 2} ${middle + side * (radius + 34)}`;
    return svg("path", {
      class: "arrow",
      d: `M${from} ${edge}Q${bend} ${to} ${edge}`,
      "marker-end": "url(#ah)",
    });
  };

  const states = Array.from({ length: last + 1 }, (_, count) => {
    const here = first + count * gap;
    const next = here + gap;
    const between = (here + next) / 2;
    const moves =
      count === last
        ? []
        : [
            arrow(here + 6, next - 6, -1),
            arrow(next - 6, here + 6, 1),
            symbol(between, middle - radius - 26, "λ"),
            symbol(between, middle + radius + 38, "μ"),
          ];
    return [
      ...moves,
      svg("circle", {
        cx: here,
        cy: middle,
        r: radius,
        fill: cssColour("wash"),
        stroke: cssColour("ink"),
        "stroke-width": 2,
      }),
      svg("circle", {
        cx: here,
        cy: middle,
        r: radius - 3,
        fill: cssColour("blue"),
        "fill-opacity": (0.7 * busy ** count).toFixed(2),
      }),
      svg(
        "text",
        {
          x: here,
          y: middle + 6,
          "text-anchor": "middle",
          "font-size": 17,
          "font-weight": 700,
        },
        String(count),
      ),
    ];
  });

  picture.replaceChildren(
    svg(
      "defs",
      {},
      svg(
        "marker",
        {
          id: "ah",
          viewBox: "0 0 10 10",
          refX: 8,
          refY: 5,
          markerWidth: 6,
          markerHeight: 6,
          orient: "auto",
        },
        svg("path", { d: "M0 0L10 5L0 10z", fill: cssColour("ink") }),
      ),
    ),
    svg("line", {
      x1: first,
      x2: width - 26,
      y1: middle,
      y2: middle,
      stroke: cssColour("blue"),
      "stroke-width": 6,
    }),
    ...states.flat(),
    svg(
      "text",
      { x: width, y: middle + 5, "text-anchor": "end", "font-size": 20 },
      "…",
    ),
  );
}

function showChances(): void {
  const rows = Array.from({ length: 8 }, (_, count) => ({
    name: String(count),
    chance: chanceOfCount(busy, count),
  }));
  rows.push({ name: "8+", chance: chanceOfAtLeast(busy, 8) });
  const highest = Math.max(...rows.map((row) => row.chance));

  byId("bars", HTMLElement).replaceChildren(
    ...rows.map(({ name, chance }) =>
      html(
        "div",
        {},
        html("span", { class: "m" }, name),
        html(
          "span",
          {},
          html("i", {
            style: `width: ${((chance / highest) * 100).toFixed(1)}%`,
          }),
        ),
        html("b", {}, `${(chance * 100).toFixed(1)}%`),
      ),
    ),
  );
  say(
    "barsCap",
    `Chance of finding n tasks in the system at ρ = ${busy.toFixed(2)}, with random task lengths`,
  );
}

/* ---------- Numbers ---------- */

function showTable(): void {
  const cell = (wait: number) =>
    html(
      "td",
      {},
      `${short(wait)}× `,
      html("span", { class: "note" }, hours(wait * taskHours)),
    );
  byId("tbl", HTMLTableElement).replaceChildren(
    html(
      "thead",
      {},
      html(
        "tr",
        {},
        html("th", {}, "Busy"),
        html("th", {}, "Random lengths"),
        html("th", {}, "Fixed length"),
      ),
    ),
    html(
      "tbody",
      {},
      ...[0.5, 0.7, 0.8, 0.9, 0.95, 0.98].map((share) =>
        html(
          "tr",
          {},
          html("td", {}, percent(share)),
          cell(averageWait(share)),
          cell(averageWait(share, "fixed")),
        ),
      ),
    ),
  );
}

function update(): void {
  const wait = averageWait(busy, lengths);
  say("mult", `${short(wait)}×`);
  say("rhoLab", busy.toFixed(2));
  say("rHrs", hours(wait * taskHours));
  say("rW", `${short(wait + 1)}×`);
  say("rL", short(tasksInSystem(busy, lengths)));
  say("rLq", short(tasksWaiting(busy, lengths)));
  say("rPw", percent(busy));
  say("sTheory", short(wait));
  say("sMean", "–");
  say("sRange", "–");
  drawCurve();
  drawChain();
  showChances();
  showTable();
}

function simulate(): void {
  const waits = Array.from({ length: runs }, () => {
    seed = (seed * 48271) % 2147483647;
    return simulateWait(busy, lengths, tasksPerRun, seed);
  });
  say("sMean", short(waits.reduce((sum, wait) => sum + wait, 0) / runs));
  say("sRange", `${short(Math.min(...waits))} to ${short(Math.max(...waits))}`);
}

/* ---------- Controls ---------- */

const busySlider = byId("rho", HTMLInputElement);
busySlider.addEventListener("input", () => {
  busy = busySlider.valueAsNumber;
  update();
});
busySlider.addEventListener("change", simulate); // slow, so only once the slider is let go

const hoursBox = byId("hrs", HTMLInputElement);
hoursBox.addEventListener("input", () => {
  const value = hoursBox.valueAsNumber;
  if (!(value > 0)) return; // empty while typing
  taskHours = value;
  update();
  simulate();
});

buttonGroup(byId("seg", HTMLElement), (button) => {
  lengths = button.dataset.lengths === "fixed" ? "fixed" : "random";
  update();
  simulate();
});
byId("run", HTMLButtonElement).addEventListener("click", simulate);

update();
simulate();
onResize(byId("curveBox", HTMLElement), drawCurve);
onResize(byId("chainBox", HTMLElement), drawChain);
