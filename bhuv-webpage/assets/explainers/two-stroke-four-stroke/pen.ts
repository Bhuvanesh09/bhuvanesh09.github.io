// What the drawings of the two engines share.
import type { Point } from "./model.ts";

/** The drawing's own size, in the units of model.ts, and the room left above it. */
export const sheet = { width: 320, height: 570, above: 20 } as const;

export const fullTurn = Math.PI * 2;

/** Lines around shapes: 1.5 units, but never thinner than a pixel. */
export const outlineWidth = (scale: number): number => Math.max(1.5, 1 / scale);

/** Draws a line through the points in the present stroke colour. */
export function strokeLine(
  pen: CanvasRenderingContext2D,
  points: readonly Point[],
  width: number,
): void {
  pen.lineWidth = width;
  pen.beginPath();
  for (const [x, y] of points) pen.lineTo(x, y); // the first one only moves the pen there
  pen.stroke();
}

export function fillCircle(
  pen: CanvasRenderingContext2D,
  [x, y]: Point,
  radius: number,
): void {
  pen.beginPath();
  pen.arc(x, y, radius, 0, fullTurn);
  pen.fill();
}
