// The two desks and their long-run results, with no drawing in it. checks/explainers/leave-20-percent-empty.test.ts checks these against known answers.
// Time is in task lengths: one task takes 1 on average. `booked` is the work offered, as a percentage of capacity.

export const opportunityRate = 0.05; // one every twenty task lengths, however booked you are
export const patience = 2; // an opportunity is lost if it isn't started within this

/* ---------- The live desks ---------- */

const openingSeed = 22401; // picked because the opening stretch shows the difference clearly
const warmUp = 2000; // the desks have already been working this long when the count starts

export interface Task {
  isOpportunity: boolean;
  arrived: number;
}

export interface Desk {
  clock: number;
  queue: Task[];
  inHand: { task: Task; started: number; finishes: number } | null;
  nextRoutine: number;
  nextOpportunity: number;
  routineDone: number;
  caught: number;
  stale: number;
  /** What became of each opportunity since the drawing last looked. The drawing empties it. */
  news: { kind: "caught" | "stale"; task: Task }[];
  /** Average time between routine tasks. */
  routineGap: number;
  /** One stream of random numbers each, so that every desk gets the same opportunities at the same moments. */
  random: Record<"routine" | "opportunities" | "lengths", () => number>;
}

/** Random numbers from 0 to 1 that repeat for the same seed (mulberry32). */
function seededRandom(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
  };
}

/** A random time with the given average (exponential). */
const randomTime = (random: () => number, average: number): number =>
  -Math.log(1 - random()) * average;

/** A desk that has been working for a while, with its counts at zero. */
export function openDesk(booked: number): Desk {
  const routineGap = 1 / (booked / 100 - opportunityRate);
  const random = {
    routine: seededRandom(openingSeed),
    opportunities: seededRandom(openingSeed + 1e6),
    lengths: seededRandom(openingSeed + 2e6),
  };
  const desk: Desk = {
    clock: 0,
    queue: [],
    inHand: null,
    nextRoutine: randomTime(random.routine, routineGap),
    nextOpportunity: randomTime(random.opportunities, 1 / opportunityRate),
    routineDone: 0,
    caught: 0,
    stale: 0,
    news: [],
    routineGap,
    random,
  };
  runUntil(desk, warmUp);
  desk.routineDone = 0;
  desk.caught = 0;
  desk.stale = 0;
  desk.news = [];
  return desk;
}

/** Task lengths since the count started. */
export const timeCounted = (desk: Desk): number => desk.clock - warmUp;

/** How much of its time an opportunity has left, from 1 down to 0. */
export const timeLeft = (desk: Desk, task: Task): number =>
  Math.max(0, 1 - (desk.clock - task.arrived) / patience);

const isStale = (desk: Desk, task: Task): boolean =>
  task.isOpportunity && desk.clock - task.arrived > patience;

function lose(desk: Desk, task: Task): void {
  desk.stale += 1;
  desk.news.push({ kind: "stale", task });
}

/** Takes the first task in the queue that is still worth starting. */
function startNext(desk: Desk): void {
  desk.inHand = null;
  for (;;) {
    const task = desk.queue.shift();
    if (!task) return;
    if (isStale(desk, task)) {
      lose(desk, task);
      continue;
    }
    const length = randomTime(desk.random.lengths, 1);
    desk.inHand = { task, started: desk.clock, finishes: desk.clock + length };
    if (task.isOpportunity) {
      desk.caught += 1;
      desk.news.push({ kind: "caught", task });
    }
    return;
  }
}

function arrive(desk: Desk, isOpportunity: boolean): void {
  const { clock, random } = desk;
  desk.queue.push({ isOpportunity, arrived: clock });
  if (isOpportunity)
    desk.nextOpportunity =
      clock + randomTime(random.opportunities, 1 / opportunityRate);
  else desk.nextRoutine = clock + randomTime(random.routine, desk.routineGap);
  if (!desk.inHand) startNext(desk);
}

/** Plays everything that happens at the desk up to the time `end`. */
export function runUntil(desk: Desk, end: number): void {
  for (;;) {
    const finishes = desk.inHand?.finishes ?? Infinity;
    const next = Math.min(desk.nextRoutine, desk.nextOpportunity, finishes);
    if (next > end) break;
    desk.clock = next;
    if (next === finishes) {
      if (!desk.inHand?.task.isOpportunity) desk.routineDone += 1;
      startNext(desk);
    } else arrive(desk, next === desk.nextOpportunity);
  }
  desk.clock = end;
  desk.queue = desk.queue.filter((task) => {
    if (!isStale(desk, task)) return true;
    lose(desk, task);
    return false;
  });
}

/* ---------- The long run ---------- */

/** Tasks a new one finds ahead of it on average, including the one in hand, when every task waits its turn: ρ/(1−ρ). */
export const tasksAhead = (booked: number): number => booked / (100 - booked);

export interface LongRun {
  /** Share of opportunities started in time. */
  caught: number;
  /** Routine tasks done per task length. */
  routine: number;
  /** Share of time with nothing to do. */
  free: number;
}

/**
 * The long run, solved exactly. The work ahead of a new arrival has density proportional to
 * load·e^(−(1−load)w) up to the patience limit. Past it opportunities are lost, so it falls faster, by their rate.
 */
export function longRun(booked: number): LongRun {
  const load = booked / 100;
  const spare = 1 - load;
  const atLimit = Math.exp(-spare * patience);
  // Both are relative to the chance of finding the desk free, which is the 1.
  const inTime = 1 + (load * (1 - atLimit)) / spare;
  const tooLate = (load * atLimit) / (spare + opportunityRate);
  return {
    caught: inTime / (inTime + tooLate),
    routine: load - opportunityRate,
    free: 1 / (inTime + tooLate),
  };
}

/** Value per task length, in routine tasks, when one opportunity is worth `worth` of them. */
export function longRunValue(booked: number, worth: number): number {
  const { caught, routine } = longRun(booked);
  return routine + worth * opportunityRate * caught;
}

/** The settings on the slider, 50% to 98%. */
export const settings = Array.from({ length: 49 }, (_, step) => 50 + step);

/** The best setting, its value, and the range of settings that come within 1% of it. */
export function bestSetting(worth: number) {
  const values = settings.map((booked) => longRunValue(booked, worth));
  const value = Math.max(...values);
  const close = settings.filter(
    (booked) => longRunValue(booked, worth) >= 0.99 * value,
  );
  return {
    booked: settings[values.indexOf(value)] ?? 50,
    value,
    from: Math.min(...close),
    to: Math.max(...close),
  };
}

/** The sentence under the chart. */
export function verdict(booked: number, worth: number): string {
  const best = bestSetting(worth);

  let range = `and anywhere from ${best.from}% to ${best.to}% comes within 1% of it`;
  if (best.booked === 50)
    range = `and anything up to ${best.to}% comes within 1% of it`;
  else if (best.to === 98)
    range = `and anything from ${best.from}% up comes within 1% of it`;

  if (booked === best.booked)
    return `${booked}% booked is the best setting on this scale, ${range}.`;

  let where = `${best.booked}%`;
  if (best.booked === 98) where = "98%, the top of this scale";
  if (best.booked === 50) where = "50%, the bottom of this scale";
  const loss = (1 - longRunValue(booked, worth) / best.value) * 100;
  const lost = loss < 0.1 ? "less than 0.1" : loss.toFixed(1);
  return `At ${booked}% booked you give up ${lost}% of the best total. The best setting is ${where}, ${range}.`;
}
