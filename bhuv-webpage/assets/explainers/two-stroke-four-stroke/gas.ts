// Where the dots and the flame are at each crank angle. This is a picture of the gas, not a flow calculation.
import {
  between,
  clamp,
  crankRadius,
  crownAt,
  crownAtTop,
  cycle,
  exhaustPort,
  exhaustValve,
  fraction,
  intakeValve,
  reedAngle,
  reedValve,
  shareOf,
  sparkAngle,
  transferPort,
  wrap,
  type Engine,
  type Opening,
} from "./model.ts";

export type Gas = "fresh" | "burnt";
export interface Dot {
  gas: Gas;
  /** 0 is invisible, 1 solid. */
  opacity: number;
}

/* ---------- Fire ---------- */

export interface Fire {
  /** Degrees since the spark. Negative before the four-stroke's only one. */
  sinceSpark: number;
  isBurning: boolean;
  /** How far the flame has spread from the plug. */
  radius: number;
  glow: number;
}

/** The flame spreads from the plug, and is out by the time the exhaust opens. */
export function fireAt(engine: Engine, angle: number): Fire {
  const inCycle = wrap(angle, cycle[engine]);
  const sinceSpark =
    engine === "two-stroke"
      ? wrap(inCycle - sparkAngle, 360)
      : inCycle - sparkAngle;
  const lasts =
    engine === "two-stroke"
      ? 360 + exhaustPort.opens - sparkAngle
      : exhaustValve.opens - sparkAngle;
  const isBurning = sinceSpark >= 0 && sinceSpark < lasts;
  return {
    sinceSpark,
    isBurning,
    radius: isBurning ? clamp(sinceSpark / 38) * 130 : 0,
    glow: isBurning ? clamp((lasts - sinceSpark) / (lasts - 45)) : 0,
  };
}

/** What the flame is to one dot: not lit, still on its way, or already past. */
export type Flame = "out" | "coming" | "past";

/* ---------- In the cylinder ---------- */

export interface CylinderDot {
  /** Place in the cylinder, from 0 to 1. */
  across: number;
  down: number;
  /** From 0 to 1: dots with a low number appear first and leave first. */
  order: number;
}

/** The dots keep their places and are evenly spread, without being in rows. */
export const cylinderDots: readonly CylinderDot[] = Array.from(
  { length: 46 },
  (_, index) => ({
    across: fraction(index * 0.6180339 + 0.3),
    down: (index + 0.5) / 46,
    order: fraction(index * 0.7548777 + 0.1),
  }),
);

/** In the two-stroke, fresh mixture sweeps in from the left. The dots furthest right are burnt gas that never leaves. */
const sweepEnds = 0.94;
/** Fresh mixture to the right of this leaves again through the exhaust port. */
const escapesFrom = 0.82;
/** The share of the four-stroke's dots that are burnt gas that never leaves. */
const fourStrokeResidue = 0.12;

function twoStrokeDot(dot: CylinderDot, inTurn: number, flame: Flame): Dot {
  const isResidue = dot.across >= sweepEnds;
  const escapes = dot.across > escapesFrom && !isResidue;
  const isBurnt = isResidue || flame === "past";

  if (inTurn >= transferPort.shuts) {
    const rest: Opening = {
      opens: transferPort.shuts,
      shuts: exhaustPort.shuts,
    };
    return {
      gas: isBurnt ? "burnt" : "fresh",
      opacity: escapes ? 1 - shareOf(rest, inTurn) : 1,
    };
  }

  const isBeforeSweep = inTurn < transferPort.opens;
  const sweptTo = shareOf(transferPort, inTurn) * sweepEnds;
  if (dot.across < sweptTo) return { gas: "fresh", opacity: 1 };

  const gas = flame === "out" || isBurnt ? "burnt" : "fresh";
  if (isResidue) return { gas, opacity: 1 };
  if (escapes && isBeforeSweep) return { gas, opacity: 0 };
  const blownOut = clamp((inTurn - exhaustPort.opens) / 30) * 0.45;
  return { gas, opacity: clamp((dot.order - blownOut) / 0.06 + 0.5) };
}

/** How much gas the four-stroke's cylinder holds: 1 is a full charge. Above 1, every dot is solid. */
export function fourStrokeFill(inCycle: number): number {
  const swept = (crownAt(inCycle) - crownAtTop) / (2 * crankRadius);
  if (inCycle < 180) return 0.93 * swept;
  if (inCycle < sparkAngle) {
    // The intake valve is still open after the bottom, and gas keeps coming in.
    const late: Opening = { opens: 180, shuts: intakeValve.shuts };
    return between(0.93, 1, shareOf(late, inCycle));
  }
  if (inCycle < 540) {
    const blowdown: Opening = { opens: exhaustValve.opens, shuts: 540 };
    return between(1.1, 0.5, shareOf(blowdown, inCycle));
  }
  return 0.5 * swept;
}

function fourStrokeDot(dot: CylinderDot, inCycle: number, flame: Flame): Dot {
  const isResidue = dot.order < fourStrokeResidue;
  const isBurnt =
    isResidue || flame === "past" || inCycle >= exhaustValve.opens;
  const order = (dot.order - fourStrokeResidue) / (1 - fourStrokeResidue);
  return {
    gas: isBurnt ? "burnt" : "fresh",
    opacity: isResidue ? 1 : clamp((fourStrokeFill(inCycle) - order) / 0.05),
  };
}

/** What one dot in the cylinder looks like at a crank angle. */
export const cylinderDotAt = (
  engine: Engine,
  dot: CylinderDot,
  angle: number,
  flame: Flame,
): Dot =>
  engine === "two-stroke"
    ? twoStrokeDot(dot, wrap(angle, 360), flame)
    : fourStrokeDot(dot, wrap(angle, 720), flame);

/* ---------- Under the two-stroke's piston ---------- */

/** Dots in the round part of the crankcase, in a spiral like the seeds of a sunflower. */
export const crankcaseDots = Array.from({ length: 44 }, (_, index) => ({
  radius: Math.sqrt((index + 0.5) / 44),
  turned: index * 2.39996,
  order: fraction(index * 0.7548777 + 0.05),
}));

/** Dots between the piston and the crankcase. */
export const skirtDots = Array.from({ length: 14 }, (_, index) => ({
  across: fraction(index * 0.618),
  down: (index + 0.5) / 14,
  order: fraction(index * 0.7548),
}));

/** How full the crankcase is. It fills through the reed valve and empties through the transfer port. */
export function crankcaseFill(angle: number): number {
  const turned = reedAngle(angle);
  return turned >= reedValve.opens
    ? between(0.3, 1, shareOf(reedValve, turned))
    : between(1, 0.3, shareOf(transferPort, turned));
}

/** How hard the piston squeezes the crankcase, from 0 to 1. */
export function crankcasePressure(angle: number): number {
  const inTurn = wrap(angle, 360);
  return inTurn < transferPort.opens
    ? inTurn / transferPort.opens
    : 1 - shareOf(transferPort, inTurn);
}

/* ---------- In the exhaust ---------- */

/** Which gas a dot in the two-stroke's exhaust is. The share of fresh ones is illustrative. */
export function gasInExhaustPort(index: number, angle: number): Gas {
  const inTurn = wrap(angle, 360);
  if (inTurn < transferPort.opens) return "burnt";
  if (inTurn < transferPort.shuts) return index % 4 === 1 ? "fresh" : "burnt";
  return index % 3 === 0 ? "burnt" : "fresh";
}
