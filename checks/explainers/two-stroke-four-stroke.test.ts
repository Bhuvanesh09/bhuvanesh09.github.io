import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  crankcaseFill,
  crankcasePressure,
  cylinderDotAt,
  cylinderDots,
  fireAt,
  fourStrokeFill,
  gasInExhaustPort,
  type Gas,
} from "../../bhuv-webpage/assets/explainers/two-stroke-four-stroke/gas.ts";
import {
  camAngle,
  camRadius,
  crankCentre,
  crankpinAt,
  crankRadius,
  crownAt,
  crownAtBottom,
  crownAtTop,
  cylinder,
  exhaustPort,
  exhaustValve,
  intakeValve,
  openness,
  pinToCrown,
  reedAngle,
  reedValve,
  rodLength,
  shareOf,
  sparksSoFar,
  transferPort,
  valveLift,
  type Engine,
} from "../../bhuv-webpage/assets/explainers/two-stroke-four-stroke/model.ts";
import {
  exhaustPortHeight,
  exhaustPortTop,
  passages,
  spotAlong,
  transferPortHeight,
  transferPortTop,
} from "../../bhuv-webpage/assets/explainers/two-stroke-four-stroke/passages.ts";
import { captionAt, captions, nextStop, stops, timeline } from "../../bhuv-webpage/assets/explainers/two-stroke-four-stroke/words.ts";
import { hugoDir } from "../report.ts";
import { near } from "./near.ts";

const markup = readFileSync(`${hugoDir}assets/explainers/two-stroke-four-stroke/piece.html`, "utf8");
const words = markup.replaceAll(/<[^>]+>/g, "");

/** The middles of tenths of a degree, so that no angle falls exactly on an opening or a shutting. */
const tenths = (degrees: number): number[] => Array.from({ length: degrees * 10 }, (_, index) => (index + 0.5) / 10);
/** For how many of `degrees` something is true, by counting. */
const degreesWhile = (degrees: number, isTrue: (angle: number) => boolean): number => tenths(degrees).filter(isTrue).length / 10;

const isIntakeOpen = (angle: number) => valveLift(intakeValve, angle) > 0;
const isExhaustOpen = (angle: number) => valveLift(exhaustValve, angle) > 0;
/** A port is open when the piston's crown is below its top edge. */
const isExhaustPortOpen = (angle: number) => crownAt(angle) > exhaustPortTop;
const isTransferPortOpen = (angle: number) => crownAt(angle) > transferPortTop;
const isReedOpen = (angle: number) => openness(reedValve, reedAngle(angle)) > 0;

/* ---------- Crank, rod and piston ---------- */

test("the stroke is twice the crank radius, from the top at 0 to the bottom at 180", () => {
  near(crownAtBottom - crownAtTop, 2 * 44);
  for (const angle of tenths(360)) assert.ok(crownAt(angle) >= crownAtTop && crownAt(angle) <= crownAtBottom);
});

test("the rod keeps its length, by Pythagoras, whatever the crank does", () => {
  for (const angle of tenths(720)) {
    const [x, y] = crankpinAt(angle);
    near(Math.hypot(x - crankCentre[0], y - crankCentre[1]), 44);
    near(Math.hypot(x - crankCentre[0], y - (crownAt(angle) + pinToCrown)), 165);
  }
});

test("the crankpin is above the crank at 0, to the right at 90 and below at 180", () => {
  const places = [0, 90, 180].map((angle) => crankpinAt(angle).map((value, axis) => Math.round(value - (crankCentre[axis] ?? 0))));
  assert.deepEqual(places, [
    [0, -44],
    [44, 0],
    [0, 44],
  ]);
});

test("the piston is past half its travel at 90, because the rod leans", () => {
  const travelled = crownAt(90) - crownAtTop;
  near(travelled, crankRadius + rodLength - Math.sqrt(165 * 165 - 44 * 44)); // the rod's upright side in a right triangle
  assert.ok(travelled > 44 && travelled < 88);
});

test("the piston rises as it fell", () => {
  for (const angle of tenths(180)) near(crownAt(360 - angle), crownAt(angle));
});

test("the crown stays below the cylinder head, and above the crank's reach", () => {
  assert.ok(crownAtTop > cylinder.head);
  assert.ok(crownAtBottom + pinToCrown < crankCentre[1] - crankRadius);
});

/* ---------- Valves ---------- */

test("timings in the text: intake opens 10° before the top for 235°, exhaust opens 60° before the bottom for 270°", () => {
  assert.match(words, /intake opens 10° before the top and stays open 235°, exhaust opens 60° before the bottom and stays open 270°/);
  assert.ok(!isIntakeOpen(720 - 10.1) && isIntakeOpen(720 - 9.9));
  assert.ok(!isExhaustOpen(540 - 60.1) && isExhaustOpen(540 - 59.9));
  near(degreesWhile(720, isIntakeOpen), 235);
  near(degreesWhile(720, isExhaustOpen), 270);
});

test("both valves are open together for the 40° in the text", () => {
  assert.match(words, /both valves are open together for only 40°/);
  near(
    degreesWhile(720, (angle) => isIntakeOpen(angle) && isExhaustOpen(angle)),
    40,
  );
});

test("a valve is open furthest halfway, and shuts the way it opened", () => {
  for (const [valve, halfway, duration] of [
    [intakeValve, 107.5, 235],
    [exhaustValve, 615, 270],
  ] as const) {
    const highest = Math.max(...tenths(720).map((angle) => valveLift(valve, angle)));
    near(valveLift(valve, halfway), highest, 1e-4);
    near(valveLift(valve, halfway - duration / 4), highest / 2, 1e-4); // half open a quarter of the way through
    for (let away = 0; away < 360; away += 1) near(valveLift(valve, halfway + away), valveLift(valve, halfway - away));
  }
});

test("the cams turn at half crank speed, and their lobes push the valves as far as they open", () => {
  near(camAngle(100) - camAngle(0), 50);
  near(camAngle(719), 359.5); // one turn for two of the crank
  near(camAngle(721), 0.5);
  const roundPart = camRadius(intakeValve, 200); // away from the lobe
  for (const angle of tenths(720)) near(camRadius(intakeValve, camAngle(angle)) - roundPart, valveLift(intakeValve, angle));
});

/* ---------- Ports ---------- */

test("timings in the text: the piston uncovers the exhaust port for 180° and the transfer port for 126°", () => {
  assert.match(words, /is 180° for the exhaust and 126° for the transfers/);
  near(degreesWhile(360, isExhaustPortOpen), 180);
  near(degreesWhile(360, isTransferPortOpen), 126);
});

test("the exhaust port sits higher, so it opens the 27° in the text before the transfer port", () => {
  assert.match(words, /Here the gap is 27° of crank turn/);
  assert.ok(exhaustPortTop < transferPortTop);
  near(
    degreesWhile(180, (angle) => isExhaustPortOpen(angle) && !isTransferPortOpen(angle)),
    27,
  );
});

test("the port heights obey the law of cosines for crank, rod and the line between them", () => {
  for (const [angle, top, height] of [
    [90, exhaustPortTop, exhaustPortHeight],
    [117, transferPortTop, transferPortHeight],
  ] as const) {
    const apart = crankCentre[1] - top - pinToCrown;
    near(44 ** 2 + apart ** 2 - 2 * 44 * apart * Math.cos((angle * Math.PI) / 180), 165 ** 2, 1e-6);
    near(top + height, crownAtBottom);
  }
});

test("the ports open and shut at the angles used for the timeline and the gas", () => {
  for (const angle of tenths(360)) {
    assert.equal(isExhaustPortOpen(angle), openness(exhaustPort, angle) > 0);
    assert.equal(isTransferPortOpen(angle), openness(transferPort, angle) > 0);
  }
});

test("the reed valve is open only while the piston is rising, or just past the top", () => {
  for (const angle of tenths(360)) if (isReedOpen(angle)) assert.ok(angle > 180 || angle < 20);
  near(
    degreesWhile(360, (angle) => isReedOpen(angle) && isTransferPortOpen(angle)),
    0,
  ); // or the charge would leave the way it came
});

test("a path's ends and middle are where they should be", () => {
  const corner = [
    [0, 0],
    [30, 0],
    [30, 10],
  ] as const;
  assert.deepEqual(spotAlong(corner, 0), { x: 0, y: 0, direction: 0 });
  assert.deepEqual(spotAlong(corner, 0.5), { x: 20, y: 0, direction: 0 }); // 20 of its 40
  assert.deepEqual(spotAlong(corner, 1), { x: 30, y: 10, direction: Math.PI / 2 });
  const pipe = spotAlong(passages.intakePipe, 1);
  near(pipe.x, 132);
  near(pipe.y, 170);
});

/* ---------- Sparks ---------- */

test("the spark comes 20° before the top in both engines", () => {
  assert.match(words, /fixed at 20° before the top for both/);
  for (const [engine, top] of [
    ["four-stroke", 360],
    ["two-stroke", 360],
    ["two-stroke", 720],
  ] as const) {
    near(fireAt(engine, top - 20).sinceSpark, 0);
    assert.ok(fireAt(engine, top - 20).isBurning && !fireAt(engine, top - 20.1).isBurning);
  }
  assert.ok(!fireAt("four-stroke", 700).isBurning);
});

test("one power stroke every two turns against one every turn", () => {
  assert.equal(sparksSoFar("four-stroke", 0), 0);
  assert.equal(sparksSoFar("two-stroke", 0), 0);
  assert.equal(sparksSoFar("four-stroke", 10 * 360), 5);
  assert.equal(sparksSoFar("two-stroke", 10 * 360), 10);
});

test("the spark count goes up exactly when the flame starts", () => {
  for (const engine of ["four-stroke", "two-stroke"] as const) {
    let counted = 0;
    let wasBurning = fireAt(engine, 0).isBurning; // the two-stroke starts with the flame of a spark before 0
    for (const angle of tenths(1800)) {
      const { isBurning } = fireAt(engine, angle);
      if (isBurning && !wasBurning) counted += 1;
      wasBurning = isBurning;
      assert.equal(sparksSoFar(engine, angle), counted);
    }
  }
});

test("the flame is out before burnt gas can leave", () => {
  for (const angle of tenths(720)) {
    if (fireAt("four-stroke", angle).isBurning) assert.ok(!isIntakeOpen(angle) && !isExhaustOpen(angle));
    if (fireAt("two-stroke", angle).isBurning) assert.ok(!isExhaustPortOpen(angle));
  }
  near(fireAt("four-stroke", 479.999).glow, 0, 1e-4);
  near(fireAt("two-stroke", 89.999).glow, 0, 1e-4);
});

/* ---------- Gas ---------- */

/** How much of one gas the dots show, when the flame is out. */
const amount = (engine: Engine, gas: Gas, angle: number): number =>
  cylinderDots.map((dot) => cylinderDotAt(engine, dot, angle, "out")).reduce((sum, dot) => sum + (dot.gas === gas ? dot.opacity : 0), 0);

test("the four-stroke's cylinder fills on the way down, fills a little more until the intake shuts, and empties from 480", () => {
  near(fourStrokeFill(0), 0);
  near(fourStrokeFill(225), 1);
  near(fourStrokeFill(300), 1); // both valves shut
  assert.ok(fourStrokeFill(180) < 1 && fourStrokeFill(180) > fourStrokeFill(90));
  for (let angle = 481; angle < 720; angle += 1) assert.ok(fourStrokeFill(angle) < fourStrokeFill(angle - 1));
  near(fourStrokeFill(720 - 1e-6), 0, 1e-6);
  for (const join of [180, 540]) near(fourStrokeFill(join - 1e-6), fourStrokeFill(join), 1e-6);
});

test("only burnt gas leaves the four-stroke, and only fresh gas enters it", () => {
  for (let angle = 481; angle < 720; angle += 1) near(amount("four-stroke", "fresh", angle), 0);
  for (let angle = 1; angle < 225; angle += 1)
    assert.ok(amount("four-stroke", "fresh", angle) >= amount("four-stroke", "fresh", angle - 1) - 1e-9);
});

test("in the two-stroke burnt gas starts to leave before fresh gas comes in, then is swept out", () => {
  const burnt = [89, 110, 180, 242].map((angle) => amount("two-stroke", "burnt", angle));
  assert.deepEqual(
    burnt.toSorted((a, b) => b - a),
    burnt,
  );
  assert.equal(new Set(burnt).size, 4);
  near(amount("two-stroke", "fresh", 116), 0);
  assert.ok(amount("two-stroke", "fresh", 180) > 0);
});

test("fresh gas is lost while only the exhaust port is open, and not after", () => {
  assert.ok(amount("two-stroke", "fresh", 269) < amount("two-stroke", "fresh", 244));
  near(amount("two-stroke", "fresh", 271), amount("two-stroke", "fresh", 339));
  assert.equal(gasInExhaustPort(1, 100), "burnt"); // nothing fresh to lose yet
  assert.equal(gasInExhaustPort(1, 180), "fresh");
});

test("the crankcase fills only while the reed is open and empties only while the transfer port is", () => {
  for (const angle of tenths(359)) {
    const change = crankcaseFill(angle + 0.1) - crankcaseFill(angle);
    if (isReedOpen(angle) && isReedOpen(angle + 0.1)) assert.ok(change > 0);
    else if (isTransferPortOpen(angle) && isTransferPortOpen(angle + 0.1)) assert.ok(change < 0);
    else near(change, 0, 1e-3);
  }
  near(crankcaseFill(60), 1);
});

test("the crankcase is squeezed most just as the transfer port opens, and not at all once it has shut", () => {
  const pressures = tenths(360).map(crankcasePressure);
  near((pressures.indexOf(Math.max(...pressures)) + 0.5) / 10, 117, 0.1);
  near(crankcasePressure(117), 1);
  near(crankcasePressure(300), 0);
});

/* ---------- Words that go with an angle ---------- */

test("the captions cover the cycle without gaps and change exactly when something opens, shuts, turns or fires", () => {
  // From the timings quoted in the text. 30 is where the exhaust valve shuts, 225 where the intake does.
  assert.deepEqual(
    captions["four-stroke"].map(({ until }) => until),
    [270 - 240, 180, 235 - 10, 360 - 20, 360, 540 - 60, 540, 720 - 10, 720],
  );
  assert.deepEqual(
    captions["two-stroke"].map(({ until }) => until),
    [180 - 180 / 2, 180 - 126 / 2, 180 + 126 / 2, 180 + 180 / 2, 360 - 20, 360],
  );
  for (const angle of tenths(1440)) {
    const four = captionAt("four-stroke", angle).name;
    assert.equal(/overlapping/.test(four), isIntakeOpen(angle) && isExhaustOpen(angle), `${angle}: ${four}`);
    const two = captionAt("two-stroke", angle).name;
    assert.equal(two === "Transfer sweep", isTransferPortOpen(angle), `${angle}: ${two}`);
    assert.equal(/Transfer|Exhaust port/.test(two), isExhaustPortOpen(angle), `${angle}: ${two}`);
  }
});

test("the timeline shows a valve or port as open exactly when it is", () => {
  const isOpen: Record<string, (angle: number) => boolean> = {
    "Intake valve": isIntakeOpen,
    "Exhaust valve": isExhaustOpen,
    "Exhaust port": isExhaustPortOpen,
    "Transfer port": isTransferPortOpen,
    "Reed valve": isReedOpen,
  };
  let compared = 0;
  for (const { name, segments } of timeline.flatMap(({ lines }) => lines)) {
    const open = isOpen[name];
    if (!open) continue;
    compared += 1;
    for (const angle of tenths(720)) {
      const shown = segments.filter(({ from, to }) => angle > from && angle < to).length;
      assert.equal(shown, open(angle) ? 1 : 0, `${name} at ${angle}`);
    }
  }
  assert.equal(compared, 5);
});

test("the timeline's strokes cover two turns without gaps, with one spark against two", () => {
  const [four, two] = timeline.map(({ lines }) => lines[0]);
  for (const line of [four, two]) {
    let end = 0;
    for (const { from, to } of line?.segments ?? []) {
      assert.equal(from, end);
      end = to;
    }
    assert.equal(end, 720);
  }
  assert.deepEqual(four?.sparks, [340]);
  assert.deepEqual(two?.sparks, [340, 700]);
});

test("the five moments on the page show what their text says", () => {
  const angles = Array.from(markup.matchAll(/data-a="(\d+)">Stop at (\d+)°/g), ([, goesTo, says]) => {
    assert.equal(goesTo, says);
    return Number(goesTo);
  });
  assert.deepEqual(angles, [60, 104, 180, 10, 702]);

  // The crankcase is a pump: power above, and a squeezed charge below.
  assert.ok(fireAt("two-stroke", 60).isBurning && crankcasePressure(60) > 0);
  // The exhaust port sits higher.
  assert.ok(isExhaustPortOpen(104) && !isTransferPortOpen(104));
  // Fresh fuel slips out, with both ports open.
  assert.ok(isExhaustPortOpen(180) && isTransferPortOpen(180));
  // Both valves are open just a crack: under a tenth of their highest lift.
  for (const [valve, halfway] of [
    [intakeValve, 107.5],
    [exhaustValve, 615],
  ] as const) {
    const share = valveLift(valve, 10) / valveLift(valve, halfway);
    assert.ok(share > 0 && share < 0.1);
  }
  // The second spark: the two-stroke has just fired, and the four-stroke is clearing its cylinder.
  near(fireAt("two-stroke", 702).sinceSpark, 2);
  assert.equal(captionAt("four-stroke", 702).name, "Exhaust stroke");
});

test("Step goes through the stops in order, turn after turn, and Back returns the same way", () => {
  for (const stop of stops) assert.ok(stop > 0 && stop < 720);
  const there: number[] = [];
  for (let angle = 0; there.length < 2 * stops.length;) there.push((angle = nextStop(angle, "on")));
  assert.deepEqual(there, [...stops, ...stops.map((stop) => stop + 720)]);
  const back: number[] = [];
  for (let angle = there.at(-1) ?? 0; angle > 0;) back.push((angle = nextStop(angle, "back")));
  assert.deepEqual(back, [...there.slice(0, -1).toReversed(), 0]);
});

/* ---------- The power figures, which are only in the text ---------- */

test("5.9 kW is the 7.9 hp on the page, and the shorter bar is that share of 11.2 hp", () => {
  assert.match(words, /Hero states 5\.9 kW/);
  const figures = Array.from(markup.matchAll(/<b>([\d.]+) hp<\/b><\/div><i style="width:([\d.]+)%">/g), ([, hp, width]) => [hp, width]);
  const horsepower = (5.9 * 1000) / 745.7; // watts in one mechanical horsepower
  assert.deepEqual(figures, [
    ["11.2", "100"],
    [horsepower.toFixed(1), ((horsepower / 11.2) * 100).toFixed(1)],
  ]);
});

test("a share of an opening is 0 before it, a half halfway and 1 after", () => {
  assert.deepEqual(
    [0, 90, 180, 270, 300].map((angle) => shareOf(exhaustPort, angle)),
    [0, 0, 0.5, 1, 1],
  );
});
