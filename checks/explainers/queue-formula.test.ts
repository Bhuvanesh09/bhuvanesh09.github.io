import assert from "node:assert/strict";
import { test } from "node:test";
import {
  averageWait,
  chanceOfAtLeast,
  chanceOfCount,
  simulateWait,
  tasksInSystem,
  tasksWaiting,
} from "../../bhuv-webpage/assets/explainers/queue-formula/model.ts";

const near = (actual: number, expected: number, margin = 1e-9) =>
  assert.ok(Math.abs(actual - expected) <= margin, `${actual} is not within ${margin} of ${expected}`);

test("waits quoted in the text: 4, 9 and 49 task lengths at 80%, 90% and 98%", () => {
  near(averageWait(0.8), 4);
  near(averageWait(0.9), 9);
  near(averageWait(0.98), 49);
});

test("an empty queue has no wait, and fixed lengths halve it", () => {
  near(averageWait(0), 0);
  near(averageWait(0.8, "fixed"), 2);
});

test("Little's law: in the system = waiting + the busy share", () => {
  for (const busy of [0.1, 0.5, 0.95]) near(tasksInSystem(busy, "fixed"), tasksWaiting(busy, "fixed") + busy);
  near(tasksInSystem(0.8, "random"), 4); // rho / (1 - rho)
});

test("the chances add up to 1, and their average is the number in the system", () => {
  const counts = Array.from({ length: 400 }, (_, count) => count);
  near(
    counts.reduce((sum, n) => sum + chanceOfCount(0.8, n), 0),
    1,
  );
  near(
    counts.reduce((sum, n) => sum + n * chanceOfCount(0.8, n), 0),
    tasksInSystem(0.8, "random"),
  );
  near(counts.slice(0, 8).reduce((sum, n) => sum + chanceOfCount(0.8, n), 0) + chanceOfAtLeast(0.8, 8), 1);
});

test("the simulation, which doesn't use the formula, agrees with it", () => {
  near(simulateWait(0.8, "random", 3_000_000, 12345), 4, 0.15);
  near(simulateWait(0.8, "fixed", 3_000_000, 12345), 2, 0.1);
});
