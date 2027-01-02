import assert from "node:assert/strict";
import { test } from "node:test";
import {
  bestSetting,
  longRun,
  longRunValue,
  openDesk,
  runUntil,
  settings,
  tasksAhead,
  timeCounted,
  timeLeft,
  verdict,
  type Desk,
} from "../../bhuv-webpage/assets/explainers/leave-20-percent-empty/model.ts";
import { near } from "./near.ts";

const isOpportunity = (task: { isOpportunity: boolean }): boolean => task.isOpportunity;

/** Opportunities the desk has taken in since the count started, if `before` were waiting then. */
const opportunitiesSeen = (desk: Desk, before: number): number =>
  desk.caught + desk.stale + desk.queue.filter(isOpportunity).length - before;

/**
 * The same desk as the text describes it, written a second way: no list of tasks, only the amount of work promised.
 * One opportunity per 20 task lengths, lost if more than 2 are ahead of it, and all tasks 1 long on average.
 */
function simulateWorkAhead(booked: number, arrivals: number) {
  let state = 12345;
  const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
  const randomTime = (average: number) => -Math.log(1 - random()) * average;
  const load = booked / 100;
  let work = 0;
  let totalWork = 0;
  let foundFree = 0;
  let opportunities = 0;
  let caught = 0;
  for (let arrival = 0; arrival < arrivals; arrival += 1) {
    work = Math.max(0, work - randomTime(1 / load));
    totalWork += work;
    if (work === 0) foundFree += 1;
    const isRare = random() < 1 / 20 / load;
    if (isRare) opportunities += 1;
    if (isRare && work > 2) continue;
    if (isRare) caught += 1;
    work += randomTime(1);
  }
  return { caught: caught / opportunities, free: foundFree / arrivals, work: totalWork / arrivals };
}

/* ---------- Numbers quoted in the text ---------- */

test("1, 4, 9 and 49 tasks ahead at 50%, 80%, 90% and 98%, and 98% is about twelve times 80%", () => {
  near(tasksAhead(50), 1);
  near(tasksAhead(80), 4);
  near(tasksAhead(90), 9);
  near(tasksAhead(98), 49);
  near(tasksAhead(98) / tasksAhead(80), 12, 0.5);
});

test("the long-run table: 52% and 18% caught, 0.75 and 0.93 routine, 22% and 6% free, worth 1.09 and 1.05", () => {
  near(longRun(80).caught, 0.52, 0.005);
  near(longRun(98).caught, 0.18, 0.005);
  near(longRun(80).routine, 0.75, 0.005);
  near(longRun(98).routine, 0.93, 0.005);
  near(longRun(80).free, 0.22, 0.005);
  near(longRun(98).free, 0.06, 0.005);
  near(longRunValue(80, 13), 1.09, 0.005);
  near(longRunValue(98, 13), 1.05, 0.005);
});

test("80% catches about three times as many as 98%", () => {
  near(longRun(80).caught / longRun(98).caught, 3, 0.25);
});

test("the sentence under the chart, as the page first shows it", () => {
  assert.equal(
    verdict(98, 13),
    "At 98% booked you give up 3.8% of the best total. The best setting is 81%, and anywhere from 72% to 89% comes within 1% of it.",
  );
});

test("the fine print: worth 20 the best is about 65%, worth 10 the 98% desk beats the 80% one, worth 8 or less pack it", () => {
  near(bestSetting(20).booked, 65, 1);
  assert.ok(longRunValue(98, 10) > longRunValue(80, 10));
  for (const worth of [5, 6, 7, 8]) assert.equal(bestSetting(worth).booked, 98);
});

/* ---------- The long run against theory and simulation ---------- */

test("time in use = tasks done, as they are 1 long on average: nothing is lost or counted twice", () => {
  for (const booked of settings) {
    const { caught, routine, free } = longRun(booked);
    near(1 - free, routine + caught / 20);
  }
});

test("caught lies between two textbook queues: one where stale tasks stay in line, and one with no opportunities in line", () => {
  // In a plain first-come queue the chance of waiting no longer than 2 is 1 − ρe^(−2(1−ρ)).
  const startedInTime = (load: number) => 1 - load * Math.exp(-2 * (1 - load));
  for (const booked of settings) {
    const { caught } = longRun(booked);
    assert.ok(caught > startedInTime(booked / 100), `${booked}% is too low`);
    assert.ok(caught < startedInTime(booked / 100 - 1 / 20), `${booked}% is too high`);
  }
});

test("the long run agrees with a separate simulation that doesn't use the formula", () => {
  for (const booked of [50, 65, 80, 90, 98]) {
    const simulated = simulateWorkAhead(booked, 2_500_000);
    near(longRun(booked).caught, simulated.caught, 0.006);
    near(longRun(booked).free, simulated.free, 0.003);
  }
});

test("more than 13 task lengths of work are ahead of a new task at 98%, both in that simulation and at the live desk", () => {
  const isJustOver13 = (average: number) => assert.ok(average > 13 && average < 14, `${average} is not 13 and a bit`);
  isJustOver13(simulateWorkAhead(98, 6_000_000).work);

  const desk = openDesk(98);
  const moments = 1_000_000;
  let ahead = 0;
  for (let moment = 0; moment < moments; moment += 1) {
    runUntil(desk, desk.clock + 1);
    ahead += desk.queue.length + (desk.inHand ? 1 : 0); // each has 1 left on average, however long it has run
  }
  isJustOver13(ahead / moments);
});

/* ---------- The live desks ---------- */

test("left to run, the live desks match the long run", () => {
  const length = 1_000_000;
  for (const booked of [50, 80, 98]) {
    const desk = openDesk(booked);
    let free = 0;
    for (let moment = 0; moment < length; moment += 1) {
      runUntil(desk, desk.clock + 1);
      if (!desk.inHand) free += 1;
    }
    const expected = longRun(booked);
    near(timeCounted(desk), length);
    near(desk.caught / (desk.caught + desk.stale), expected.caught, 0.012);
    near(desk.routineDone / length, expected.routine, 0.005);
    near(free / length, expected.free, 0.006);
  }
});

test("both desks get the same opportunities, one every 20 task lengths, and each is caught, stale or still waiting", () => {
  const steady = openDesk(80);
  const packed = openDesk(98);
  const waitingAtSteady = steady.queue.filter(isOpportunity).length;
  const waitingAtPacked = packed.queue.filter(isOpportunity).length;
  for (let skip = 0; skip < 200; skip += 1) {
    runUntil(steady, steady.clock + 1000);
    runUntil(packed, packed.clock + 1000);
    assert.equal(opportunitiesSeen(steady, waitingAtSteady), opportunitiesSeen(packed, waitingAtPacked));
  }
  near(opportunitiesSeen(steady, waitingAtSteady) / 200_000, 1 / 20, 0.0015);
});

test("tasks are started in the order they came, and no opportunity after more than 2 task lengths", () => {
  const desk = openDesk(90);
  let previous = 0;
  let opportunities = 0;
  for (let moment = 0; moment < 200_000; moment += 1) {
    runUntil(desk, desk.clock + 0.1);
    for (const task of desk.queue.filter(isOpportunity)) assert.ok(desk.clock - task.arrived <= 2);
    if (!desk.inHand) continue;
    const { task, started } = desk.inHand;
    assert.ok(task.arrived >= previous);
    previous = task.arrived;
    if (!task.isOpportunity) continue;
    opportunities += 1;
    assert.ok(started - task.arrived <= 2);
  }
  assert.ok(opportunities > 100);
});

test("the ring is full when an opportunity arrives, half gone after 1 task length, and empty from 2", () => {
  const desk = openDesk(80);
  const task = { isOpportunity: true, arrived: desk.clock };
  near(timeLeft(desk, task), 1);
  desk.clock = task.arrived + 1;
  near(timeLeft(desk, task), 0.5);
  desk.clock = task.arrived + 5;
  near(timeLeft(desk, task), 0);
});

test("a desk starts with its counts at zero, and repeats itself exactly", () => {
  const desk = openDesk(98);
  assert.deepEqual([timeCounted(desk), desk.caught, desk.stale, desk.routineDone, desk.news.length], [0, 0, 0, 0, 0]);
  const again = openDesk(98);
  runUntil(desk, desk.clock + 500);
  for (let step = 0; step < 1000; step += 1) runUntil(again, again.clock + 0.5); // small steps change nothing
  assert.deepEqual([again.caught, again.stale, again.routineDone], [desk.caught, desk.stale, desk.routineDone]);
});

/* ---------- The best setting ---------- */

test("the best setting beats every other, and only its range comes within 1% of it", () => {
  for (const worth of [5, 9, 13, 20, 40]) {
    const best = bestSetting(worth);
    for (const booked of settings) {
      const value = longRunValue(booked, worth);
      assert.ok(value <= best.value);
      assert.equal(value >= 0.99 * best.value, booked >= best.from && booked <= best.to, `${booked}% at ${worth}`);
    }
  }
});

test("the sentence reads well at the ends of the scale and at the best setting", () => {
  assert.match(verdict(98, 5), /^98% booked is the best setting on this scale, and anything from \d+% up comes within 1% of it\.$/);
  assert.match(verdict(80, 5), /The best setting is 98%, the top of this scale, and anything from \d+% up comes/);
  assert.match(verdict(80, 40), /The best setting is 50%, the bottom of this scale, and anything up to \d+% comes/);
  assert.match(verdict(82, 13), /^At 82% booked you give up less than 0\.1% of the best total\./);
});
