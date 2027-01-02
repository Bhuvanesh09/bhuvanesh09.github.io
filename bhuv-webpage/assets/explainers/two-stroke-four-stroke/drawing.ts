// One engine, cut open, at a crank angle.
import { drawingFont, fitCanvas, paint } from "../../ts/canvas.ts";
import { castings, crankcaseRadius } from "./castings.ts";
import {
  crankcaseDots,
  crankcaseFill,
  crankcasePressure,
  cylinderDotAt,
  cylinderDots,
  fireAt,
  gasInExhaustPort,
  skirtDots,
  type Fire,
  type Flame,
  type Gas,
} from "./gas.ts";
import {
  clamp,
  crankCentre,
  crownAt,
  cycle,
  cylinder,
  exhaustPort,
  exhaustValve,
  fraction,
  intakeValve,
  openness,
  reedAngle,
  reedValve,
  transferPort,
  wrap,
  type Engine,
  type Opening,
  type Point,
} from "./model.ts";
import {
  drawCrank,
  drawPiston,
  drawPlug,
  drawReed,
  drawRod,
  drawSpark,
  drawValves,
} from "./parts.ts";
import {
  exhaustPortTop,
  passages,
  spotAlong,
  transferPortTop,
} from "./passages.ts";
import { fillCircle, fullTurn, outlineWidth, sheet } from "./pen.ts";

interface Drawing {
  pen: CanvasRenderingContext2D;
  /** True on a narrow screen, where words are shorter and dots bigger. */
  isSmall: boolean;
  fontSize: number;
}

const [middle, crankHeight] = crankCentre;

function drawDot(
  { pen, isSmall }: Drawing,
  place: Point,
  gas: Gas,
  opacity: number,
): void {
  if (opacity <= 0.02) return;
  pen.globalAlpha = opacity;
  pen.fillStyle = paint(gas === "fresh" ? "blue" : "burnt");
  fillCircle(pen, place, isSmall ? 4 : 3.2);
  pen.globalAlpha = 1;
}

/* ---------- Gas in the cylinder and the crankcase ---------- */

function drawFlame({ pen }: Drawing, fire: Fire): void {
  if (fire.radius === 0) return;
  pen.globalAlpha = 0.9 * fire.glow;
  pen.fillStyle = paint("red");
  fillCircle(pen, [middle, cylinder.head], fire.radius);
  pen.fillStyle = paint("orange");
  fillCircle(pen, [middle, cylinder.head], fire.radius * 0.66);
  pen.globalAlpha = 1;
}

function drawCylinderGas(
  drawing: Drawing,
  engine: Engine,
  angle: number,
  fire: Fire,
): void {
  const { pen } = drawing;
  const { left, right, head } = cylinder;
  const height = crownAt(angle) - head;
  const flameAt = (x: number, y: number): Flame => {
    if (!fire.isBurning) return "out";
    return Math.hypot(x - middle, y - head) < fire.radius ? "past" : "coming";
  };

  pen.save();
  pen.beginPath();
  pen.rect(left, head, right - left, height);
  pen.clip();
  drawFlame(drawing, fire);
  for (const dot of cylinderDots) {
    const x = left + 6 + dot.across * (right - left - 12);
    const y = head + 4 + dot.down * Math.max(0, height - 8);
    const { gas, opacity } = cylinderDotAt(engine, dot, angle, flameAt(x, y));
    drawDot(drawing, [x, y], gas, opacity);
  }
  pen.restore();
}

/** The two-stroke's next charge, waiting under the piston. */
function drawCrankcaseGas(drawing: Drawing, angle: number): void {
  const { pen } = drawing;
  const { left, right } = cylinder;
  const radius = crankcaseRadius["two-stroke"];
  const pistonBottom = crownAt(angle) + 92;
  const fill = crankcaseFill(angle);
  const opacityOf = (order: number) => clamp((fill - order) / 0.06);

  pen.save();
  pen.beginPath();
  pen.rect(left, pistonBottom, right - left, Math.max(0, 385 - pistonBottom));
  pen.moveTo(middle + radius, crankHeight);
  pen.arc(middle, crankHeight, radius, 0, fullTurn);
  pen.clip();

  pen.globalAlpha = 0.1 + 0.25 * crankcasePressure(angle);
  pen.fillStyle = paint("blue");
  pen.fillRect(80, pistonBottom, 160, 400);
  pen.globalAlpha = 1;

  for (const dot of crankcaseDots) {
    const x = middle + Math.cos(dot.turned) * dot.radius * (radius - 5);
    const y = crankHeight + Math.sin(dot.turned) * dot.radius * (radius - 5);
    drawDot(drawing, [x, y], "fresh", opacityOf(dot.order));
  }
  for (const dot of skirtDots) {
    const x = left + 8 + dot.across * 94;
    const y = pistonBottom + 4 + dot.down * Math.max(0, 372 - pistonBottom);
    drawDot(drawing, [x, y], "fresh", opacityOf(dot.order));
  }
  pen.restore();
}

/* ---------- Gas moving through a passage ---------- */

interface Flow {
  path: readonly Point[];
  opening: Opening;
  dots: number;
  /** How far the dots spread across the passage. */
  spread: number;
  gasOf: (index: number) => Gas;
}

/** Dots that move along a passage while it is open. */
function drawFlow(
  drawing: Drawing,
  angle: number,
  { path, opening, dots, spread, gasOf }: Flow,
): void {
  if (angle <= opening.opens || angle >= opening.shuts) return;
  const opacity = openness(opening, angle);
  for (let index = 0; index < dots; index += 1) {
    const share = fraction(index / dots + (angle - opening.opens) / 95);
    const aside = (fraction(index * 0.618 + 0.2) - 0.5) * spread;
    const { x, y, direction } = spotAlong(path, share);
    const place: Point = [
      x - Math.sin(direction) * aside,
      y + Math.cos(direction) * aside,
    ];
    drawDot(drawing, place, gasOf(index), opacity);
  }
}

/** An arrow at a share of a passage's length, which shows while the passage is open. */
function drawArrow(
  { pen }: Drawing,
  angle: number,
  path: readonly Point[],
  share: number,
  opening: Opening,
): void {
  const { x, y, direction } = spotAlong(path, share);
  pen.save();
  pen.translate(x, y);
  pen.rotate(direction);
  pen.globalAlpha = openness(opening, angle);
  pen.fillStyle = paint("ink");
  pen.beginPath();
  pen.lineTo(12, 0);
  pen.lineTo(-2, -11);
  pen.lineTo(-2, -4);
  pen.lineTo(-13, -4);
  pen.lineTo(-13, 4);
  pen.lineTo(-2, 4);
  pen.lineTo(-2, 11);
  pen.closePath();
  pen.fill();
  pen.restore();
}

function drawTwoStrokeFlows(drawing: Drawing, angle: number): void {
  const inTurn = wrap(angle, 360);
  drawFlow(drawing, inTurn, {
    path: passages.exhaustPort,
    opening: exhaustPort,
    dots: 12,
    spread: 24,
    gasOf: (index) => gasInExhaustPort(index, angle),
  });
  drawFlow(drawing, inTurn, {
    path: passages.transferPort,
    opening: transferPort,
    dots: 13,
    spread: 9,
    gasOf: () => "fresh",
  });
  drawFlow(drawing, reedAngle(angle), {
    path: passages.reedPipe,
    opening: reedValve,
    dots: 9,
    spread: 18,
    gasOf: () => "fresh",
  });
  drawReed(drawing.pen, angle);
  drawArrow(drawing, inTurn, passages.exhaustPort, 0.72, exhaustPort);
  drawArrow(drawing, reedAngle(angle), passages.reedPipe, 0.2, reedValve);
}

function drawFourStrokeFlows(drawing: Drawing, angle: number): void {
  const inCycle = wrap(angle, 720);
  // While both valves are open, around the top, gas is shown moving through only one of them.
  const intake: Opening = { opens: 0, shuts: intakeValve.shuts };
  const exhaust: Opening = { opens: exhaustValve.opens, shuts: 720 };
  drawFlow(drawing, inCycle, {
    path: passages.intakePipe,
    opening: intake,
    dots: 11,
    spread: 20,
    gasOf: () => "fresh",
  });
  drawFlow(drawing, inCycle, {
    path: passages.exhaustPipe,
    opening: exhaust,
    dots: 11,
    spread: 20,
    gasOf: () => "burnt",
  });
  drawArrow(drawing, inCycle, passages.intakePipe, 0.2, intake);
  drawArrow(drawing, inCycle, passages.exhaustPipe, 0.8, exhaust);
}

/* ---------- Words ---------- */

function drawLabels(drawing: Drawing, engine: Engine): void {
  const { pen, isSmall, fontSize } = drawing;
  pen.font = drawingFont(fontSize, 600);
  const label = (
    text: string,
    x: number,
    y: number,
    align: "left" | "center" | "right" = "left",
  ) => {
    pen.textAlign = align;
    pen.lineWidth = fontSize * 0.35;
    pen.strokeStyle = paint("wash");
    pen.strokeText(text, x, y); // a rim, so the words stand out from the drawing
    pen.fillStyle = paint("ink");
    pen.fillText(text, x, y);
  };

  if (engine === "four-stroke") {
    const cams = isSmall ? "Cams, half speed" : "Cams turn at half crank speed";
    label(cams, middle, isSmall ? 12 : 14, "center");
    label("Intake", 2, 84);
    label("Exhaust", 318, 84, "right");
    label(isSmall ? "Oil" : "Oil sump", 2, 520);
    return;
  }
  label("No valves, no cams", middle, isSmall ? 34 : 44, "center");
  label("Exhaust", 318, exhaustPortTop - 16, "right");
  label("Transfer", 2, transferPortTop - 26);
  label(isSmall ? "Reed" : "Reed valve", 318, 424 + fontSize, "right");
  const charge = isSmall ? "Fuel, air, oil" : "Fuel, air and oil in here";
  label(charge, middle, isSmall ? 536 : 530, "center");
  if (!isSmall) label("Spark plug", middle + 12, 74);
}

/* ---------- The whole engine ---------- */

export function drawEngine(
  engine: Engine,
  canvas: HTMLCanvasElement,
  totalAngle: number,
): void {
  const { pen, width, height } = fitCanvas(canvas);
  if (width === 0) return;
  const scale = Math.min(width / sheet.width, height / sheet.height);
  const isSmall = scale < 0.72;
  const edge = outlineWidth(scale);
  const drawing = { pen, isSmall, fontSize: (isSmall ? 14 : 16) / scale };

  const unmoving = castings(engine, scale, canvas);
  pen.clearRect(0, 0, width, height);
  pen.drawImage(unmoving, 0, 0, width, height);
  pen.translate((width - sheet.width * scale) / 2, sheet.above * scale);
  pen.scale(scale, scale);
  pen.lineJoin = "round";

  const angle = wrap(totalAngle, cycle[engine]);
  const fire = fireAt(engine, angle);
  drawCylinderGas(drawing, engine, angle, fire);
  if (engine === "two-stroke") {
    drawCrankcaseGas(drawing, angle);
    drawTwoStrokeFlows(drawing, angle);
  } else {
    drawFourStrokeFlows(drawing, angle);
  }

  drawPiston(pen, engine, angle, edge);
  drawCrank(pen, angle, edge);
  drawRod(pen, angle, edge);
  drawPlug(pen, engine, edge);
  if (engine === "four-stroke") drawValves(pen, angle, edge);
  if (fire.sinceSpark >= 0 && fire.sinceSpark < 13) drawSpark(pen, edge);
  drawLabels(drawing, engine);
}
