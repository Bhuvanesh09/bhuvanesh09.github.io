// The sample and the line fitted to it, with no drawing. checks/explainers/r-squared.test.ts checks these against known answers.

export interface Point {
  x: number;
  y: number;
}

/** A least squares line, and how well it does against guessing the mean of y. */
export interface Fit {
  intercept: number;
  slope: number;
  meanY: number;
  rSquared: number;
  correlation: number;
}

/** One point of a sample before the noise slider is applied: `noise` has a standard deviation of 1. */
export interface Draw {
  x: number;
  noise: number;
}

/** The points are y = trueSlope · x + noise, with x from 0 to largestX. */
export const trueSlope = 1.5;
export const largestX = 10;

const mean = (values: number[]): number =>
  values.reduce((sum, value) => sum + value, 0) / values.length;

export function fitLine(points: readonly Point[]): Fit {
  const meanX = mean(points.map(({ x }) => x));
  const meanY = mean(points.map(({ y }) => y));
  let productsXY = 0;
  let squaresX = 0;
  let squaresTotal = 0;
  for (const { x, y } of points) {
    productsXY += (x - meanX) * (y - meanY);
    squaresX += (x - meanX) ** 2;
    squaresTotal += (y - meanY) ** 2;
  }
  const slope = productsXY / squaresX;
  const intercept = meanY - slope * meanX;
  let squaresLeft = 0;
  for (const { x, y } of points)
    squaresLeft += (y - intercept - slope * x) ** 2;
  return {
    intercept,
    slope,
    meanY,
    rSquared: 1 - squaresLeft / squaresTotal,
    correlation: productsXY / Math.sqrt(squaresX * squaresTotal),
  };
}

/** How much smaller the typical miss is than when guessing the mean, as a share. */
export const missReduction = (rSquared: number): number =>
  1 - Math.sqrt(1 - rSquared);

/** The explained share and the rest as whole percentages that add up to 100. Neither reads 0% or 100% unless it is. */
export function splitInPercent(rSquared: number): {
  explained: string;
  left: string;
} {
  const inWholePercent = (share: number, rounded: number) => {
    if (share > 0 && share < 0.005) return "<1%";
    if (share < 1 && share >= 0.995) return ">99%";
    return `${rounded}%`;
  };
  const explained = Math.round(rSquared * 100);
  return {
    explained: inWholePercent(rSquared, explained),
    left: inWholePercent(1 - rSquared, 100 - explained),
  };
}

/** Random numbers from 0 up to 1 (mulberry32). The same seed gives every reader the same pictures. */
export function randomNumbers(seed: number): () => number {
  let state = seed;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
  };
}

/** A random number with mean 0 and standard deviation 1 (Box–Muller). */
function gaussian(random: () => number): number {
  const radius = Math.sqrt(-2 * Math.log(1 - random()));
  return radius * Math.cos(2 * Math.PI * random());
}

export const drawSample = (random: () => number, size: number): Draw[] =>
  Array.from({ length: size }, () => ({
    x: random() * largestX,
    noise: gaussian(random),
  }));

/** The sample's points when the noise has this standard deviation. */
export const pointsAt = (sample: readonly Draw[], noise: number): Point[] =>
  sample.map((draw) => ({
    x: draw.x,
    y: trueSlope * draw.x + noise * draw.noise,
  }));

/** The noise that brings this very sample down to the target R², or null if none does. */
export function noiseFor(
  sample: readonly Draw[],
  target: number,
): number | null {
  const rSquaredAt = (noise: number) =>
    fitLine(pointsAt(sample, noise)).rSquared;
  // If the noise falls with x, R² reaches 0 and then climbs again, so the search stops at 0.
  const lean = fitLine(sample.map(({ x, noise }) => ({ x, y: noise }))).slope;
  let low = 0;
  let high = lean < 0 ? Math.min(99, -trueSlope / lean) : 99;
  if (rSquaredAt(high) > target) return null;
  for (let step = 0; step < 50; step += 1) {
    const middle = (low + high) / 2;
    if (rSquaredAt(middle) > target) low = middle;
    else high = middle;
  }
  return high;
}
