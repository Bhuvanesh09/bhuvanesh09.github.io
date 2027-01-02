// The moving picture of the two desks.
import { drawingFont, paint, type Surface } from "../../ts/canvas.ts";
import type { Colour } from "../../ts/explainer.ts";
import { timeLeft, type Desk, type Task } from "./model.ts";

const noteSeconds = 1.3; // how long "caught" or "stale" stays up
const rows = 3; // tasks that don't fit in these are not drawn

interface Place {
  x: number;
  y: number;
}

/** A desk and what its drawing has to remember from one frame to the next. */
export interface DeskView {
  desk: Desk;
  /** Where each task is drawn now, on its way to where it belongs. */
  places: WeakMap<Task, Place>;
  notes: { kind: "caught" | "stale"; from: Place; age: number }[];
}

export const viewOf = (desk: Desk): DeskView => ({
  desk,
  places: new WeakMap(),
  notes: [],
});

/** Puts the queue straight where it belongs in the next drawing, without sliding. */
export function forgetPlaces({ desk, places }: DeskView): void {
  for (const task of desk.queue) places.delete(task);
}

/** Drops what just happened without showing it. */
export function forgetNews(view: DeskView): void {
  view.desk.news = [];
  view.notes = [];
}

/** The sizes and positions shared by the parts of one desk. */
interface Layout {
  pen: CanvasRenderingContext2D;
  radius: number;
  /** Between neighbours in the queue. */
  step: number;
  /** Everything at the desk is placed from here. */
  deskX: number;
  floor: number;
  /** The front of the queue. */
  front: number;
}

interface Moment {
  /** Since the last drawing. 0 redraws a still picture. */
  seconds: number;
  speed: number;
}

function dot(
  pen: CanvasRenderingContext2D,
  { x, y }: Place,
  radius: number,
  colour: Colour,
): void {
  pen.beginPath();
  pen.arc(x, y, radius, 0, 7);
  pen.fillStyle = paint(colour);
  pen.fill();
}

interface LabelStyle {
  colour: Colour;
  size: number;
  weight: number;
  align: CanvasTextAlign;
}

function label(
  pen: CanvasRenderingContext2D,
  text: string,
  { x, y }: Place,
  { colour, size, weight, align }: LabelStyle,
): void {
  pen.font = drawingFont(size, weight);
  pen.fillStyle = paint(colour);
  pen.textAlign = align;
  pen.fillText(text, x, y);
}

/** The floor, the desk and the person, who leans in when there is a task in hand. */
function drawPerson(
  { pen, deskX, floor }: Layout,
  colour: Colour,
  isWorking: boolean,
): void {
  pen.strokeStyle = paint("line");
  pen.lineWidth = 2;
  pen.beginPath();
  pen.moveTo(0, floor);
  pen.lineTo(deskX - 54, floor);
  pen.stroke();

  pen.fillStyle = paint(colour);
  pen.strokeStyle = paint(colour);
  pen.lineCap = "round";
  dot(pen, { x: deskX + 4, y: floor - 49 }, 10, colour);
  pen.beginPath();
  pen.moveTo(deskX - 10, floor);
  pen.quadraticCurveTo(deskX - 12, floor - 35, deskX + 4, floor - 35);
  pen.quadraticCurveTo(deskX + 20, floor - 35, deskX + 18, floor);
  pen.fill();

  pen.lineWidth = 5;
  pen.beginPath();
  pen.moveTo(deskX - 2, floor - 26);
  if (isWorking) pen.lineTo(deskX - 17, floor - 12);
  else pen.lineTo(deskX - 12, floor - 6);
  pen.stroke();

  pen.fillStyle = paint("ink");
  pen.fillRect(deskX - 48, floor, 76, 4);
}

/** Moves a task part of the way to `target`, and returns where it is now. */
function slide(
  { places }: DeskView,
  task: Task,
  target: Place,
  radius: number,
  { seconds, speed }: Moment,
): Place {
  const isMoving = seconds > 0;
  const from = places.get(task) ?? {
    x: isMoving ? -radius : target.x, // a new task comes in from the left
    y: target.y,
  };
  const share = isMoving ? 1 - Math.exp(-seconds * 14 * Math.min(speed, 3)) : 1;
  const place = {
    x: from.x + (target.x - from.x) * share,
    y: from.y + (target.y - from.y) * share,
  };
  places.set(task, place);
  return place;
}

/** The ring around a waiting opportunity, which runs out with its time. */
function drawRing(
  pen: CanvasRenderingContext2D,
  { x, y }: Place,
  radius: number,
  left: number,
): void {
  const top = -Math.PI / 2;
  pen.beginPath();
  pen.arc(x, y, radius, top, top + left * Math.PI * 2);
  pen.strokeStyle = paint(left < 0.35 ? "red" : "orange");
  pen.lineWidth = 2.5;
  pen.stroke();
}

const taskColour = (task: Task): Colour =>
  task.isOpportunity ? "orange" : "blue";

/** The queue, folding back and forth into more rows when it is long. */
function drawQueue(view: DeskView, layout: Layout, moment: Moment): void {
  const { pen, radius, step, floor, front } = layout;
  const perRow = Math.max(3, Math.floor(front / step));
  for (const [index, task] of view.desk.queue.entries()) {
    const row = Math.floor(index / perRow);
    if (row >= rows) {
      view.places.delete(task);
      continue;
    }
    const along = index % perRow;
    const column = row % 2 === 1 ? perRow - 1 - along : along;
    const target = {
      x: front - column * step,
      y: floor - radius - 4 - row * (radius * 2 + 6),
    };
    const place = slide(view, task, target, radius, moment);
    dot(pen, place, radius, taskColour(task));
    if (task.isOpportunity)
      drawRing(pen, place, radius + 4, timeLeft(view.desk, task));
  }
}

/** The task in hand with a bar for how far along it is, or the word "free". */
function drawHand(view: DeskView, layout: Layout, moment: Moment): void {
  const { pen, radius, deskX, floor } = layout;
  const { inHand, clock } = view.desk;
  if (!inHand) {
    label(
      pen,
      "free",
      { x: deskX - 10, y: floor + 20 },
      { colour: "soft", size: 16, weight: 500, align: "center" },
    );
    return;
  }
  const { task, started, finishes } = inHand;
  const target = { x: deskX - 30, y: floor - radius - 3 };
  const place = slide(view, task, target, radius, moment);
  dot(pen, place, radius + 1, taskColour(task));

  const done = Math.min(1, (clock - started) / (finishes - started));
  pen.fillStyle = paint("line");
  pen.fillRect(deskX - 48, floor + 12, 76, 5);
  pen.fillStyle = paint("ink");
  pen.fillRect(deskX - 48, floor + 12, 76 * done, 5);
}

/** Turns what just happened into notes. An opportunity lost before it was ever drawn gets none. */
function collectNotes({ desk, places, notes }: DeskView): void {
  for (const { kind, task } of desk.news) {
    const from = kind === "stale" ? places.get(task) : { x: 0, y: 0 };
    if (from) notes.push({ kind, from, age: 0 });
  }
  desk.news = [];
}

/** "caught" by the person's head, and "stale" where the task was, with its dot falling away. */
function drawNotes(view: DeskView, layout: Layout, seconds: number): void {
  const { pen, radius, deskX, floor } = layout;
  for (const note of view.notes) note.age += seconds;
  view.notes = view.notes.filter((note) => note.age < noteSeconds);

  for (const { kind, from, age } of view.notes) {
    const gone = age / noteSeconds;
    const rise = gone * 16;
    pen.globalAlpha = 1 - gone * gone;
    if (kind === "stale") {
      const fallen = { x: from.x, y: from.y + gone * 22 };
      dot(pen, fallen, radius * (1 - gone * 0.6), "red");
      label(
        pen,
        kind,
        { x: Math.max(22, from.x), y: from.y - 20 - rise },
        { colour: "red-t", size: 17, weight: 700, align: "center" },
      );
    } else
      label(
        pen,
        kind,
        { x: deskX - 16, y: floor - 34 - rise },
        { colour: "green-t", size: 17, weight: 700, align: "right" },
      );
    pen.globalAlpha = 1;
  }
}

function drawDesk(
  view: DeskView,
  { pen, width }: Surface,
  bottom: number,
  colour: Colour,
  moment: Moment,
): void {
  collectNotes(view);
  const isSmall = width < 560;
  const deskX = width - (isSmall ? 30 : 90);
  const layout: Layout = {
    pen,
    radius: isSmall ? 6.5 : 8,
    step: isSmall ? 17 : 21,
    deskX,
    floor: bottom - 30,
    front: deskX - 66,
  };
  drawPerson(layout, colour, view.desk.inHand !== null);
  drawQueue(view, layout, moment);
  drawHand(view, layout, moment);
  drawNotes(view, layout, moment.seconds);
}

/** Draws the desk booked to 80% above the reader's own. */
export function drawDesks(
  surface: Surface,
  steady: DeskView,
  yours: DeskView,
  moment: Moment,
): void {
  const { pen, width, height } = surface;
  if (width === 0) return;
  pen.clearRect(0, 0, width, height);
  drawDesk(steady, surface, height / 2 - 4, "ink", moment);
  pen.fillStyle = paint("line");
  pen.fillRect(0, height / 2, width, 1);
  drawDesk(yours, surface, height, "purple", moment);
}
