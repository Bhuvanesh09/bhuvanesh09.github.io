import type { Point } from "./model.ts";

// Anscombe's quartet (1973): four datasets with nearly the same fitted line and R².

const pairUp = (xs: number[], ys: number[]): Point[] =>
  xs.flatMap((x, index) => {
    const y = ys[index];
    return y === undefined ? [] : [{ x, y }];
  });

// The first three share their x values.
const sharedX = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5];

export const quartet: readonly { name: string; points: Point[] }[] = [
  {
    name: "Roughly linear",
    points: pairUp(
      sharedX,
      [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
    ),
  },
  {
    name: "Curved",
    points: pairUp(
      sharedX,
      [9.14, 8.14, 8.74, 8.77, 9.26, 8.1, 6.13, 3.1, 9.13, 7.26, 4.74],
    ),
  },
  {
    name: "One outlier",
    points: pairUp(
      sharedX,
      [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
    ),
  },
  {
    name: "One extreme x",
    points: pairUp(
      [8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8],
      [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.5, 5.56, 7.91, 6.89],
    ),
  },
];
