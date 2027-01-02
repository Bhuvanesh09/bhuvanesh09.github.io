// The pipes and ports that gas moves through, as the lines down their middles.
import {
  between,
  clamp,
  crownAt,
  crownAtBottom,
  exhaustPort,
  transferPort,
  type Point,
} from "./model.ts";

/** A port's top edge is where the piston's crown is when the port opens, so its height follows from the timing. */
export const exhaustPortTop = crownAt(exhaustPort.opens);
export const transferPortTop = crownAt(transferPort.opens);
/** Both ports reach down to where the crown is at the bottom of the stroke. */
export const exhaustPortHeight = crownAtBottom - exhaustPortTop;
export const transferPortHeight = crownAtBottom - transferPortTop;

const exhaustPortMiddle = (exhaustPortTop + crownAtBottom) / 2;
const transferPortMiddle = (transferPortTop + crownAtBottom) / 2;

/** A Bézier curve cut into straight pieces. The two middle points pull it to their side. */
function curve(
  start: Point,
  pull: Point,
  secondPull: Point,
  end: Point,
  pieces = 18,
): Point[] {
  return Array.from({ length: pieces + 1 }, (_, piece) => {
    const share = piece / pieces;
    const rest = 1 - share;
    const mix = (a: number, b: number, c: number, d: number) =>
      rest ** 3 * a +
      3 * rest * rest * share * b +
      3 * rest * share * share * c +
      share ** 3 * d;
    return [
      mix(start[0], pull[0], secondPull[0], end[0]),
      mix(start[1], pull[1], secondPull[1], end[1]),
    ];
  });
}

/** Each in the direction the gas moves. */
export const passages = {
  intakePipe: curve([-6, 118], [90, 118], [132, 120], [132, 170]),
  exhaustPipe: curve([188, 170], [188, 120], [230, 118], [326, 118]),
  exhaustPort: curve(
    [213, exhaustPortMiddle],
    [250, exhaustPortMiddle],
    [285, exhaustPortMiddle + 10],
    [328, exhaustPortMiddle + 12],
  ),
  transferPort: [
    ...curve([112, 410], [84, 398], [74, 378], [74, 345], 10),
    ...curve(
      [74, 315],
      [74, 282],
      [72, transferPortMiddle],
      [108, transferPortMiddle],
      12,
    ),
  ],
  reedPipe: [
    [328, 398],
    [222, 398],
  ],
} satisfies Record<string, Point[]>;

export interface Spot {
  x: number;
  y: number;
  /** Which way the path runs here, in radians. */
  direction: number;
}

/** The spot at a share of a path's length. */
export function spotAlong(path: readonly Point[], share: number): Spot {
  const pieces = path.slice(1).map((end, index) => {
    const start = path[index] ?? end;
    return {
      start,
      end,
      length: Math.hypot(end[0] - start[0], end[1] - start[1]),
    };
  });
  let left =
    clamp(share) * pieces.reduce((sum, piece) => sum + piece.length, 0);
  for (const piece of pieces) {
    const { start, end, length } = piece;
    if (left <= length || piece === pieces.at(-1)) {
      return {
        x: between(start[0], end[0], left / length),
        y: between(start[1], end[1], left / length),
        direction: Math.atan2(end[1] - start[1], end[0] - start[0]),
      };
    }
    left -= length;
  }
  throw new Error("A path needs at least two points");
}
