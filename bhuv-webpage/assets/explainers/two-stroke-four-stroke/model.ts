// How the two engines move and when they open, shut and fire, with no drawing in it.
// checks/explainers/two-stroke-four-stroke.test.ts checks these against known answers.
// Angles are crank degrees: 0 is the top of the stroke, 180 the bottom. Lengths are in drawing units, with y growing downwards.

export type Engine = "four-stroke" | "two-stroke";
export type Point = readonly [x: number, y: number];

/* ---------- Arithmetic ---------- */

export const radians = (degrees: number): number => (degrees * Math.PI) / 180;

/** The remainder after whole turns of `length`, never negative. */
export const wrap = (value: number, length: number): number =>
  ((value % length) + length) % length;

export const clamp = (value: number, low = 0, high = 1): number =>
  Math.min(high, Math.max(low, value));

/** The value a share of the way from `from` to `to`. */
export const between = (from: number, to: number, share: number): number =>
  from + (to - from) * share;

/** The part after the decimal point. */
export const fraction = (value: number): number => value - Math.floor(value);

/* ---------- Crank, rod and piston ---------- */

export const crankRadius = 44;
export const rodLength = 165;
/** From the pin that holds the rod to the top of the piston, its crown. */
export const pinToCrown = 40;
export const crankCentre: Point = [160, 430];
/** The cylinder: its two walls, and the head that closes it at the top. */
export const cylinder = { left: 105, right: 215, head: 167 } as const;

/** Centre of the crankpin, where the rod meets the crank. */
export const crankpinAt = (angle: number): Point => [
  crankCentre[0] + crankRadius * Math.sin(radians(angle)),
  crankCentre[1] - crankRadius * Math.cos(radians(angle)),
];

/** How far down the top of the piston is. */
export function crownAt(angle: number): number {
  const sideways = crankRadius * Math.sin(radians(angle));
  const pinAboveCrank =
    crankRadius * Math.cos(radians(angle)) +
    Math.sqrt(rodLength ** 2 - sideways ** 2);
  return crankCentre[1] - pinAboveCrank - pinToCrown;
}

export const crownAtTop = crownAt(0);
export const crownAtBottom = crownAt(180);

/* ---------- Timing ---------- */

/** Crank degrees until an engine repeats itself. */
export const cycle: Record<Engine, number> = {
  "four-stroke": 720,
  "two-stroke": 360,
};

export interface Opening {
  opens: number;
  shuts: number;
}

/** The four-stroke's valves, in an engine that fires at the top at 360. */
export const intakeValve: Opening = { opens: -10, shuts: -10 + 235 };
export const exhaustValve: Opening = { opens: 540 - 60, shuts: 540 - 60 + 270 };

/** The two-stroke's holes in the cylinder wall, and the reed valve of its crankcase. */
export const exhaustPort: Opening = { opens: 90, shuts: 270 };
export const transferPort: Opening = { opens: 117, shuts: 243 };
export const reedValve: Opening = { opens: 243, shuts: 380 };

export const sparkAngle = 360 - 20;

/** How much of an opening has passed: 0 until it opens, 1 once it has shut. */
export const shareOf = ({ opens, shuts }: Opening, angle: number): number =>
  clamp((angle - opens) / (shuts - opens));

/** 1 while open and 0 while shut, with ten degrees of change at each end. */
export const openness = ({ opens, shuts }: Opening, angle: number): number =>
  clamp(Math.min(angle - opens, shuts - angle) / 10);

/** The two-stroke's angle, counted so that the reed valve's opening is one stretch: it shuts after the top. */
export function reedAngle(angle: number): number {
  const inTurn = wrap(angle, 360);
  return inTurn < reedValve.shuts - 360 ? inTurn + 360 : inTurn;
}

/** How far a four-stroke valve is pushed open. */
export function valveLift(valve: Opening, angle: number): number {
  const highest = 12;
  const sinceOpening = wrap(angle - valve.opens, cycle["four-stroke"]);
  const duration = valve.shuts - valve.opens;
  return sinceOpening < duration
    ? highest * Math.sin((Math.PI * sinceOpening) / duration) ** 2
    : 0;
}

/** How far the cams have turned: half as far as the crank. */
export const camAngle = (angle: number): number =>
  wrap(angle, cycle["four-stroke"]) / 2;

/** Outline of a cam: its radius `turned` degrees round from the point that meets the valve when the crank is at 0. */
export const camRadius = (valve: Opening, turned: number): number =>
  11 + valveLift(valve, 2 * turned);

/** Sparks since the start, when the cranks have turned `total` degrees. */
export const sparksSoFar = (engine: Engine, total: number): number =>
  Math.floor((total + cycle[engine] - sparkAngle) / cycle[engine]);
