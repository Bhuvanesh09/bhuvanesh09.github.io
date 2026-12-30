// The queue behind this page, with no drawing in it. checks/explainers/queue-formula.test.ts checks these against known answers.

/** How long tasks are: all the same, or random around the same average. */
export type Lengths = "random" | "fixed";

/** Average wait before starting, in task lengths, at busy share `busy` (Pollaczek–Khinchine). */
export function averageWait(busy: number, lengths: Lengths = "random"): number {
  const randomWait = busy / (1 - busy);
  return lengths === "fixed" ? randomWait / 2 : randomWait;
}

/** Average number of tasks in the system: those waiting, and the one in hand (Little's law). */
export const tasksInSystem = (busy: number, lengths: Lengths): number =>
  busy * (1 + averageWait(busy, lengths));

/** Average number of tasks waiting to be started. */
export const tasksWaiting = (busy: number, lengths: Lengths): number =>
  busy * averageWait(busy, lengths);

/** Chance of finding exactly `count` tasks in the system, with random lengths. */
export const chanceOfCount = (busy: number, count: number): number =>
  (1 - busy) * busy ** count;

/** Chance of finding `count` tasks or more. */
export const chanceOfAtLeast = (busy: number, count: number): number =>
  busy ** count;

/** Average wait over a run of simulated tasks (the Lindley recursion). The first tenth is left out while the queue settles. */
export function simulateWait(
  busy: number,
  lengths: Lengths,
  tasks: number,
  seed: number,
): number {
  let state = seed;
  const random = () => (state = (state * 16807) % 2147483647) / 2147483647;
  const settled = tasks / 10;
  let wait = 0;
  let total = 0;
  for (let task = 0; task < tasks; task += 1) {
    if (task >= settled) total += wait;
    const length = lengths === "fixed" ? 1 : -Math.log(1 - random());
    const gap = -Math.log(1 - random()) / busy;
    wait = Math.max(0, wait + length - gap);
  }
  return total / (tasks - settled);
}
