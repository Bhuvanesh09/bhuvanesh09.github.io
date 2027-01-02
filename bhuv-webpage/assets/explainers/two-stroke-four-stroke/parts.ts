// The parts that move: piston, crank, rod, valves and cams, and the spark plug.
import { paint } from "../../ts/canvas.ts";
import type { Colour } from "../../ts/explainer.ts";
import {
  between,
  camAngle,
  camRadius,
  crankCentre,
  crankpinAt,
  crankRadius,
  crownAt,
  cylinder,
  exhaustValve,
  intakeValve,
  openness,
  pinToCrown,
  radians,
  reedAngle,
  reedValve,
  valveLift,
  type Engine,
  type Opening,
  type Point,
} from "./model.ts";
import { fillCircle, fullTurn, strokeLine } from "./pen.ts";

type Pen = CanvasRenderingContext2D;

const middle = crankCentre[0];

/** Fills the present shape and draws its outline. */
function finish(pen: Pen, colour: Colour, edge: number): void {
  pen.fillStyle = paint(colour);
  pen.fill();
  pen.strokeStyle = paint("ink");
  pen.lineWidth = edge;
  pen.stroke();
}

export function drawPiston(
  pen: Pen,
  engine: Engine,
  angle: number,
  edge: number,
): void {
  const { left, right } = cylinder;
  const crown = crownAt(angle);
  const isTwoStroke = engine === "two-stroke";
  pen.beginPath();
  pen.roundRect(
    left + 1,
    crown,
    right - left - 2,
    isTwoStroke ? 92 : 62,
    [5, 5, 2, 2],
  );
  finish(pen, "metal", edge);
  pen.fillStyle = paint("ink");
  for (const ring of isTwoStroke ? [8, 15] : [8, 15, 22])
    pen.fillRect(left + 1, crown + ring, right - left - 2, 2.6);
}

export function drawCrank(pen: Pen, angle: number, edge: number): void {
  pen.save();
  pen.translate(...crankCentre);
  pen.rotate(radians(angle));
  pen.beginPath(); // the web: round the crankpin at one end, a counterweight at the other
  pen.arc(0, -crankRadius, 13, Math.PI, 0);
  pen.lineTo(26, 6);
  pen.lineTo(56, 10);
  pen.arc(0, 0, 57, 0.18, Math.PI - 0.18);
  pen.lineTo(-26, 6);
  pen.closePath();
  finish(pen, "web", edge);
  pen.beginPath();
  pen.arc(0, 0, 11, 0, fullTurn);
  finish(pen, "metal", edge);
  pen.restore();
}

export function drawRod(pen: Pen, angle: number, edge: number): void {
  const crankpin = crankpinAt(angle);
  const pistonPin: Point = [middle, crownAt(angle) + pinToCrown];
  pen.lineCap = "round";
  pen.strokeStyle = paint("ink");
  strokeLine(pen, [crankpin, pistonPin], 13 + 2 * edge);
  pen.strokeStyle = paint("cast");
  strokeLine(pen, [crankpin, pistonPin], 13);
  pen.lineCap = "butt";
  const bearing = (centre: Point, radius: number) => {
    pen.beginPath();
    pen.arc(...centre, radius, 0, fullTurn);
    finish(pen, "cast", edge);
    pen.fillStyle = paint("ink");
    fillCircle(pen, centre, radius * 0.45);
  };
  bearing(crankpin, 11);
  bearing(pistonPin, 9);
}

export function drawPlug(pen: Pen, engine: Engine, edge: number): void {
  const isTwoStroke = engine === "two-stroke";
  const top = isTwoStroke ? 100 : 112;
  pen.beginPath();
  pen.roundRect(middle - 4.5, top - (isTwoStroke ? 42 : 40), 9, 44, 3);
  finish(pen, "paper", edge);
  pen.beginPath();
  pen.rect(middle - 6.5, top, 13, cylinder.head - top);
  finish(pen, "metal", edge);
  pen.fillStyle = paint("ink");
  pen.fillRect(middle - 1.3, cylinder.head, 2.6, 4);
}

export function drawSpark(pen: Pen, edge: number): void {
  const points = 16;
  pen.beginPath();
  for (let point = 0; point < points; point += 1) {
    const radius = point % 2 === 1 ? 6 : 15;
    const turned = (point * fullTurn) / points;
    pen.lineTo(
      middle + radius * Math.cos(turned),
      cylinder.head + 5 + radius * Math.sin(turned),
    );
  }
  pen.closePath();
  finish(pen, "orange", edge);
}

function drawSpring(pen: Pen, x: number, lift: number, edge: number): void {
  const bends = 8;
  pen.strokeStyle = paint("ink");
  pen.lineWidth = Math.max(2, edge);
  pen.beginPath();
  for (let bend = 0; bend <= bends; bend += 1)
    pen.lineTo(
      x + (bend % 2 === 1 ? 9 : -9),
      between(66 + lift, 98, bend / bends),
    );
  pen.stroke();
}

function drawValve(pen: Pen, x: number, lift: number, edge: number): void {
  pen.beginPath(); // down the right of the stem, round the head, and up the left
  pen.moveTo(x - 3, 60 + lift);
  pen.lineTo(x + 3, 60 + lift);
  pen.lineTo(x + 3, 150 + lift);
  pen.quadraticCurveTo(x + 5, 161 + lift, x + 20, 164 + lift);
  pen.lineTo(x + 20, 167 + lift);
  pen.lineTo(x - 20, 167 + lift);
  pen.lineTo(x - 20, 164 + lift);
  pen.quadraticCurveTo(x - 5, 161 + lift, x - 3, 150 + lift);
  pen.closePath();
  finish(pen, "metal", edge);
  pen.beginPath();
  pen.rect(x - 11, 63 + lift, 22, 4); // the plate the spring pushes on
  finish(pen, "metal", edge);
}

/** The cam is drawn from the lift, so the lobe really does push the valve. */
function drawCam(
  pen: Pen,
  x: number,
  valve: Opening,
  angle: number,
  edge: number,
): void {
  const y = 49;
  pen.beginPath();
  for (let turned = 0; turned < 360; turned += 5) {
    const radius = camRadius(valve, turned);
    const fromBelow = radians(turned - camAngle(angle));
    pen.lineTo(
      x + radius * Math.sin(fromBelow),
      y + radius * Math.cos(fromBelow),
    );
  }
  pen.closePath();
  finish(pen, "web", edge);
  pen.fillStyle = paint("ink");
  fillCircle(pen, [x, y], 3.5);
}

export function drawValves(pen: Pen, angle: number, edge: number): void {
  const train = (x: number, valve: Opening) => {
    const lift = valveLift(valve, angle);
    drawSpring(pen, x, lift, edge);
    drawValve(pen, x, lift, edge);
    drawCam(pen, x, valve, angle, edge);
  };
  train(132, intakeValve);
  train(188, exhaustValve);
}

/** Two petals, hinged at the pipe's walls. Their tips meet when the valve is shut. */
export function drawReed(pen: Pen, angle: number): void {
  const gap = openness(reedValve, reedAngle(angle)) * 13;
  pen.lineCap = "round";
  pen.strokeStyle = paint("ink");
  for (const side of [-1, 1])
    strokeLine(
      pen,
      [
        [282, 398 + side * 17],
        [256, 398 + side * (1.5 + gap)],
      ],
      4,
    );
  pen.lineCap = "butt";
}
