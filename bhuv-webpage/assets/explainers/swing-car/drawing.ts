// The three pictures: the car from above, its front wheels close up, and the push over time.
import { drawingFont, fitCanvas, paint } from "../../ts/canvas.ts";
import { byId, type Colour } from "../../ts/explainer.ts";
import {
  car,
  frontWheels,
  placeOnCar,
  type Moment,
  type Point,
  type Ride,
  type Settings,
} from "./model.ts";
import { signed } from "./words.ts";

type Pen = CanvasRenderingContext2D;

/* ---------- Shared marks ---------- */

function line(pen: Pen, ...points: Point[]): void {
  pen.beginPath();
  for (const [i, { x, y }] of points.entries()) {
    if (i === 0) pen.moveTo(x, y);
    else pen.lineTo(x, y);
  }
  pen.stroke();
}

function dashedLine(pen: Pen, dashes: number[], from: Point, to: Point): void {
  pen.setLineDash(dashes);
  line(pen, from, to);
  pen.setLineDash([]);
}

/** An arrow from `start` that reaches `across` and `down` from there. Too short to see, and it is left out. */
function arrow(
  pen: Pen,
  start: Point,
  across: number,
  down: number,
  colour: Colour,
  width: number,
): void {
  const length = Math.hypot(across, down);
  if (length < 3) return;
  const unitX = across / length;
  const unitY = down / length;
  const head = Math.min(width * 3.4, length * 0.6);
  const tipX = start.x + across;
  const tipY = start.y + down;
  pen.fillStyle = paint(colour);
  pen.strokeStyle = paint(colour);
  pen.lineWidth = width;
  pen.lineCap = "butt";
  line(pen, start, {
    x: tipX - unitX * head * 0.8,
    y: tipY - unitY * head * 0.8,
  });
  pen.beginPath();
  pen.moveTo(tipX, tipY);
  pen.lineTo(
    tipX - unitX * head - unitY * head * 0.5,
    tipY - unitY * head + unitX * head * 0.5,
  );
  pen.lineTo(
    tipX - unitX * head + unitY * head * 0.5,
    tipY - unitY * head - unitX * head * 0.5,
  );
  pen.fill();
}

function tyre(
  pen: Pen,
  middle: Point,
  angle: number,
  length: number,
  width: number,
): void {
  pen.save();
  pen.translate(middle.x, middle.y);
  pen.rotate(angle);
  pen.fillStyle = paint("ink");
  pen.beginPath();
  pen.roundRect(-length / 2, -width / 2, length, width, width * 0.35);
  pen.fill();
  pen.restore();
}

function dot(pen: Pen, middle: Point, radius: number): void {
  pen.fillStyle = paint("ink");
  pen.beginPath();
  pen.arc(middle.x, middle.y, radius, 0, 7);
  pen.fill();
}

/* ---------- The car from above ---------- */

/** Half the outline of the shell: metres from the rear axle, and out from the middle. */
const halfShell = [
  [-0.12, 0.11],
  [-0.06, 0.17],
  [0.1, 0.18],
  [0.28, 0.12],
  [0.42, 0.12],
  [0.54, 0.18],
  [0.64, 0.16],
  [0.76, 0.07],
  [0.8, 0],
] as const;

/** The part of the floor in the picture, and how to draw on it. */
interface FloorView {
  pen: Pen;
  width: number;
  height: number;
  /** Pixels in a metre. */
  scale: number;
  middle: Point;
  toPicture: (spot: Point) => Point;
}

/** A line every half metre, numbered every metre along the track. */
function drawFloor(view: FloorView): void {
  const { pen, width, height, scale, middle, toPicture } = view;
  pen.font = drawingFont(14);
  pen.textAlign = "center";
  pen.fillStyle = paint("soft");
  const rightEdge = middle.x + width / 2 / scale;
  for (
    let half = Math.ceil((middle.x - width / 2 / scale) * 2);
    half / 2 < rightEdge;
    half += 1
  ) {
    const { x } = toPicture({ x: half / 2, y: 0 });
    const isNumbered = half % 2 === 0;
    pen.strokeStyle = paint(half === 0 ? "soft" : "line");
    pen.lineWidth = half === 0 ? 2 : 1;
    line(pen, { x, y: 0 }, { x, y: height - (isNumbered ? 20 : 0) });
    if (isNumbered)
      pen.fillText(
        half === 0 ? "start" : `${signed(half / 2, 0)} m`,
        x,
        height - 5,
      );
  }

  pen.strokeStyle = paint("line");
  pen.lineWidth = 1;
  const topEdge = middle.y + height / 2 / scale;
  for (
    let half = Math.ceil((middle.y - (height / 2 - 20) / scale) * 2);
    half / 2 < topEdge;
    half += 1
  ) {
    const { y } = toPicture({ x: 0, y: half / 2 });
    line(pen, { x: 0, y }, { x: width, y });
  }
}

const halfway = (a: Point, b: Point): Point => ({
  x: (a.x + b.x) / 2,
  y: (a.y + b.y) / 2,
});

/** A smooth closed curve through the points halfway between corners. */
function traceSmoothLoop(pen: Pen, corners: Point[]): void {
  const [first, second, ...others] = corners;
  if (!first || !second) return;
  const start = halfway(first, second);
  pen.beginPath();
  pen.moveTo(start.x, start.y);
  let corner = second;
  for (const next of [...others, first, second]) {
    const end = halfway(corner, next);
    pen.quadraticCurveTo(corner.x, corner.y, end.x, end.y);
    corner = next;
  }
}

function drawBody(view: FloorView, ride: Ride): void {
  const { pen, scale, toPicture } = view;
  const now = ride.car;
  const spot = (along: number, across: number) =>
    toPicture(placeOnCar(now, along, across));

  const left = halfShell.map(([along, across]) => spot(along, across));
  const right = halfShell
    .slice(0, -1)
    .map(([along, across]) => spot(along, -across))
    .toReversed();
  traceSmoothLoop(pen, [...left, ...right]);
  pen.globalAlpha = 0.8;
  pen.fillStyle = paint("raise");
  pen.fill();
  pen.globalAlpha = 1;
  pen.strokeStyle = paint("ink");
  pen.lineWidth = 2;
  pen.stroke();

  pen.lineWidth = 1.5;
  const seat = spot(0.1, 0);
  pen.beginPath();
  pen.ellipse(seat.x, seat.y, 0.13 * scale, 0.105 * scale, -now.heading, 0, 7);
  pen.stroke();
  for (const across of [0.2, -0.2])
    tyre(pen, spot(0, across), -now.heading, 0.13 * scale, 0.045 * scale);
}

/** The pivot, the handlebar, the arm to the front wheels, and the forces on those wheels. */
function drawSteering(view: FloorView, ride: Ride, settings: Settings): void {
  const { pen, scale, toPicture } = view;
  const now = ride.car;
  const contact = frontWheels(now, settings);
  const wheels = toPicture(contact);
  const pivot = toPicture(placeOnCar(now, car.pivot, 0));
  const angle = now.heading + now.steering;
  // One metre to the left of the wheels.
  const sideX = -Math.sin(angle);
  const sideY = Math.cos(angle);

  pen.strokeStyle = paint("ink");
  pen.lineCap = "round";
  pen.lineWidth = 3;
  line(pen, pivot, wheels);
  for (const across of [0.065, -0.065]) {
    const middle = toPicture({
      x: contact.x + sideX * across,
      y: contact.y + sideY * across,
    });
    tyre(pen, middle, -angle, 0.11 * scale, 0.036 * scale);
  }
  pen.lineWidth = 5;
  line(
    pen,
    {
      x: pivot.x + sideX * 0.17 * scale,
      y: pivot.y - sideY * 0.17 * scale,
    },
    {
      x: pivot.x - sideX * 0.17 * scale,
      y: pivot.y + sideY * 0.17 * scale,
    },
  );
  dot(pen, pivot, 5);

  const perNewton =
    (0.42 * scale) / Math.max(ride.strongestGrip, Math.abs(now.sideForce));
  arrow(
    pen,
    wheels,
    now.sideForce * sideX * perNewton,
    -now.sideForce * sideY * perNewton,
    "orange",
    4,
  );
  arrow(
    pen,
    wheels,
    now.push * Math.cos(now.track) * perNewton,
    -now.push * Math.sin(now.track) * perNewton,
    "green",
    5,
  );
}

function drawFromAbove(ride: Ride, settings: Settings): void {
  const { pen, width, height } = fitCanvas(byId("scSim", HTMLCanvasElement));
  if (width === 0) return;
  const scale = Math.min(width, height * 1.5) / 1.9;
  const middle = placeOnCar(ride.car, 0.42, 0);
  const toPicture = (spot: Point): Point => ({
    x: width / 2 + (spot.x - middle.x) * scale,
    y: height / 2 - (spot.y - middle.y) * scale,
  });
  const view = { pen, width, height, scale, middle, toPicture };

  pen.clearRect(0, 0, width, height);
  drawFloor(view);
  pen.strokeStyle = paint("blue");
  pen.lineWidth = 3;
  pen.lineJoin = "round";
  if (ride.trail.length > 1) line(pen, ...ride.trail.map(toPicture));
  drawBody(view, ride);
  drawSteering(view, ride, settings);
}

/* ---------- The front wheels close up ---------- */

/** The spot `length` behind another one, for something pointing at `angle` to the track. */
const behind = (spot: Point, angle: number, length: number): Point => ({
  x: spot.x - length * Math.cos(angle),
  y: spot.y + length * Math.sin(angle),
});

function drawCloseUp(ride: Ride, settings: Settings): void {
  const { pen, width, height } = fitCanvas(byId("scZoom", HTMLCanvasElement));
  if (width === 0) return;
  const now = ride.car;
  const scale = Math.min(width / 0.55, height / 0.38);
  const pivot = { x: width * 0.6, y: height / 2 };
  const offset = (settings.offset / 100) * scale;
  const bodyAngle = now.heading - now.track;
  const wheelAngle = bodyAngle + now.steering;

  pen.clearRect(0, 0, width, height);
  pen.lineCap = "round";
  pen.textAlign = "left";
  pen.strokeStyle = paint("soft");
  pen.lineWidth = 2;
  line(pen, behind(pivot, bodyAngle, width * 1.2), pivot);

  // The arc the wheels swing through.
  if (offset !== 0) {
    pen.strokeStyle = paint("line");
    pen.lineWidth = 8;
    const widest = (settings.angle * Math.PI) / 180;
    const arc = Array.from({ length: 41 }, (_, i) =>
      behind(pivot, bodyAngle - widest + (widest * i) / 20, offset),
    );
    line(pen, ...arc);
  }

  const wheel = behind(pivot, wheelAngle, offset);
  pen.strokeStyle = paint("soft");
  pen.lineWidth = 1.5;
  dashedLine(pen, [4, 6], behind(wheel, wheelAngle, 0.17 * scale), wheel);
  pen.strokeStyle = paint("ink");
  pen.lineWidth = 4;
  line(pen, pivot, wheel);
  tyre(pen, wheel, -wheelAngle, 0.12 * scale, 0.042 * scale);
  dot(pen, pivot, 7);

  const perNewton =
    (0.16 * scale) / Math.max(ride.strongestGrip, Math.abs(now.sideForce));
  const across = -now.sideForce * Math.sin(wheelAngle) * perNewton;
  const down = -now.sideForce * Math.cos(wheelAngle) * perNewton;
  pen.strokeStyle = paint("soft");
  pen.lineWidth = 1.5;
  dashedLine(
    pen,
    [2, 5],
    { x: wheel.x + across, y: wheel.y + down },
    { x: wheel.x + across, y: wheel.y },
  );
  arrow(pen, wheel, across, down, "orange", 5);
  arrow(pen, wheel, across, 0, "green", 6);

  pen.font = drawingFont(16);
  pen.fillStyle = paint("ink");
  namePivot(pen, pivot, settings.offset, scale);
  const degrees = (now.steering * 180) / Math.PI;
  pen.fillText(`wheels turned ${signed(degrees, 0)}°`, 2, 16);
  pen.textAlign = "right";
  pen.fillText("forward", width - 24, height - 6);
  arrow(pen, { x: width - 20, y: height - 11 }, 19, 0, "ink", 2);
}

/** Beside the pivot, or above it when the wheels are there or in front. */
function namePivot(
  pen: Pen,
  pivot: Point,
  offset: number,
  scale: number,
): void {
  if (offset > 3) {
    pen.fillText("pivot", pivot.x + 14, pivot.y + 5);
    return;
  }
  pen.textAlign = "center";
  pen.fillText("pivot", pivot.x, pivot.y - (offset < -3 ? 22 : 0.09 * scale));
  pen.textAlign = "left";
}

/* ---------- The push over the last two swings ---------- */

/** True at the end of a swing, where the wheels turn back. */
const isTurningBack = (before: Moment, here: Moment, after: Moment): boolean =>
  Math.abs(here.steering) > 0.01 &&
  (here.steering - before.steering) * (after.steering - here.steering) <= 0 &&
  here.steering !== before.steering;

function drawTrace(ride: Ride, settings: Settings): void {
  const { pen, width, height } = fitCanvas(byId("scTrace", HTMLCanvasElement));
  if (width === 0) return;
  const { trace, averages } = ride;
  const strongest = Math.max(5, ...trace.map(({ push }) => Math.abs(push)));
  const start = ride.car.time - 2 / settings.swings;
  const middle = height / 2;
  const x = (time: number) => (((time - start) * settings.swings) / 2) * width;
  const y = (push: number) => middle - (push / strongest) * (height / 2 - 30);

  pen.clearRect(0, 0, width, height);
  pen.lineCap = "butt";
  pen.strokeStyle = paint("line");
  pen.lineWidth = 1.5;
  for (const [i, here] of trace.entries()) {
    const before = trace[i - 1];
    const after = trace[i + 1];
    if (before && after && isTurningBack(before, here, after))
      line(
        pen,
        { x: x(here.time), y: 24 },
        { x: x(here.time), y: height - 24 },
      );
  }

  drawPush(
    pen,
    trace.map(({ time, push }) => ({ x: x(time), y: y(push) })),
    middle,
  );

  pen.strokeStyle = paint("ink");
  pen.lineWidth = 1.5;
  line(pen, { x: 0, y: middle }, { x: width, y: middle });
  pen.font = drawingFont(16);
  pen.fillStyle = paint("ink");
  pen.textAlign = "left";
  pen.fillText("forward push", 2, 16);
  pen.fillText("backward", 2, height - 6);
  if (averages) {
    const level = y(averages.push);
    dashedLine(pen, [6, 5], { x: 0, y: level }, { x: width, y: level });
    pen.textAlign = "right";
    pen.fillText(`average ${signed(averages.push, 1)} N`, width - 2, 16);
  }
  pen.fillStyle = paint("soft");
  pen.textAlign = "right";
  pen.fillText("lines: ends of swings", width - 2, height - 6);
}

/** The green curve, filled down or up to the zero line at `middle`. */
function drawPush(pen: Pen, curve: Point[], middle: number): void {
  const [first] = curve;
  const last = curve.at(-1);
  if (!first || !last || curve.length < 2) return;
  pen.beginPath();
  pen.moveTo(first.x, middle);
  for (const { x, y } of curve) pen.lineTo(x, y);
  pen.lineTo(last.x, middle);
  pen.globalAlpha = 0.35;
  pen.fillStyle = paint("green");
  pen.fill();
  pen.globalAlpha = 1;
  pen.strokeStyle = paint("green");
  pen.lineWidth = 3;
  line(pen, ...curve);
}

export function draw(ride: Ride, settings: Settings): void {
  drawFromAbove(ride, settings);
  drawCloseUp(ride, settings);
  drawTrace(ride, settings);
}
