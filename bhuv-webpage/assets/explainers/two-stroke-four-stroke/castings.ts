// The parts that don't move: cylinder, crankcase, pipes and cooling fins, cut open.
import { paint } from "../../ts/canvas.ts";
import { crankCentre, cylinder, type Engine, type Point } from "./model.ts";
import { exhaustPortHeight, passages, transferPortHeight } from "./passages.ts";
import { fillCircle, outlineWidth, sheet, strokeLine } from "./pen.ts";

type Pen = CanvasRenderingContext2D;

export const crankcaseRadius: Record<Engine, number> = {
  "four-stroke": 74,
  "two-stroke": 66,
};

const wall = 11;
const headTop: Record<Engine, number> = {
  "four-stroke": 98,
  "two-stroke": 126,
};

/** The hollow inside of the engine, grown by `grow` on all sides, in the present colour. */
function fillInside(
  pen: Pen,
  engine: Engine,
  grow: number,
  edge: number,
): void {
  const { left, right, head } = cylinder;
  const up = Math.min(grow, edge); // the spark plug is above, so the head's own shape makes the wall there
  pen.fillRect(left - grow, head - up, right - left + 2 * grow, 218 + up);
  fillCircle(pen, crankCentre, crankcaseRadius[engine] + grow);

  const pipe = (path: readonly Point[], width: number) =>
    strokeLine(pen, path, width + 2 * grow);
  if (engine === "two-stroke") {
    pipe(passages.exhaustPort, exhaustPortHeight);
    pipe(passages.transferPort, transferPortHeight);
    pipe(passages.reedPipe, 34);
  } else {
    pen.beginPath();
    pen.roundRect(98 - grow, 470, 124 + 2 * grow, 48 + grow, 8); // oil sump
    pen.fill();
    pipe(passages.intakePipe, 32);
    pipe(passages.exhaustPipe, 32);
  }

  if (grow >= wall) {
    const extra = grow - wall;
    const top = headTop[engine] - extra;
    pen.fillRect(83 - extra, top, 154 + 2 * extra, head + 3 - top);
  }
}

function useColour(pen: Pen, colour: string): void {
  pen.fillStyle = colour;
  pen.strokeStyle = colour;
}

/** Slanted lines over everything drawn so far: the cut faces. */
function hatch(pen: Pen, scale: number): void {
  pen.globalCompositeOperation = "source-atop";
  pen.strokeStyle = paint("soft");
  pen.globalAlpha = 0.55;
  pen.lineWidth = 0.9 / scale;
  pen.beginPath();
  for (let x = -560; x < 330; x += Math.max(7, 5 / scale)) {
    pen.moveTo(x, 560);
    pen.lineTo(x + 580, -20);
  }
  pen.stroke();
  pen.globalAlpha = 1;
}

function drawFins(pen: Pen, engine: Engine, edge: number): void {
  pen.fillStyle = paint("metal");
  pen.strokeStyle = paint("ink");
  pen.lineWidth = edge * 1.4;
  const fin = (x: number, y: number, width: number, height: number) => {
    pen.fillRect(x, y, width, height);
    pen.strokeRect(x, y, width, height);
  };
  for (let y = 182; y < 350; y += 14) fin(74, y, 172, 6);
  if (engine === "two-stroke")
    for (let y = 92; y < 124; y += 11) fin(86, y, 148, 5);
}

function drawCastings(
  engine: Engine,
  scale: number,
  canvas: HTMLCanvasElement,
): HTMLCanvasElement {
  const layer = document.createElement("canvas");
  layer.width = canvas.width;
  layer.height = canvas.height;
  const pen = layer.getContext("2d");
  if (!pen) throw new Error("This browser can't draw on a canvas");

  const sharpness = window.devicePixelRatio || 1;
  const width = canvas.width / sharpness;
  const zoom = scale * sharpness;
  const marginLeft = ((width - sheet.width * scale) / 2) * sharpness;
  pen.setTransform(zoom, 0, 0, zoom, marginLeft, sheet.above * zoom);
  pen.lineJoin = "round";
  const edge = outlineWidth(scale);

  useColour(pen, paint("cast"));
  fillInside(pen, engine, wall, edge);
  hatch(pen, scale);

  pen.globalCompositeOperation = "destination-over"; // from here each shape goes behind the ones before it
  useColour(pen, paint("ink"));
  fillInside(pen, engine, wall + edge, edge);
  drawFins(pen, engine, edge);

  pen.globalCompositeOperation = "source-over";
  useColour(pen, paint("ink"));
  fillInside(pen, engine, edge, edge);
  useColour(pen, paint("paper"));
  fillInside(pen, engine, 0, edge);

  if (engine === "four-stroke") {
    pen.fillStyle = paint("oil");
    pen.beginPath();
    pen.roundRect(98, 496, 124, 22, [0, 0, 8, 8]);
    pen.fill();
  }
  return layer;
}

const kept = new Map<Engine, { key: string; layer: HTMLCanvasElement }>();

/** The engine's castings on a canvas of their own, drawn again only when the size or the theme changes. */
export function castings(
  engine: Engine,
  scale: number,
  canvas: HTMLCanvasElement,
): HTMLCanvasElement {
  const key = [canvas.width, canvas.height, paint("ink")].join();
  const before = kept.get(engine);
  if (before?.key === key) return before.layer;
  const layer = drawCastings(engine, scale, canvas);
  kept.set(engine, { key, layer });
  return layer;
}
