import assert from "node:assert/strict";

/** Fails unless the two numbers are within `margin` of each other. */
export const near = (actual: number, expected: number, margin = 1e-9): void =>
  assert.ok(Math.abs(actual - expected) <= margin, `${actual} is not within ${margin} of ${expected}`);
