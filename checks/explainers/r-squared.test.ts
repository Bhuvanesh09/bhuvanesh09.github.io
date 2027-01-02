import assert from "node:assert/strict";
import { test } from "node:test";
import { quartet } from "../../bhuv-webpage/assets/explainers/r-squared/anscombe.ts";
import {
  drawSample,
  fitLine,
  largestX,
  missReduction,
  noiseFor,
  pointsAt,
  randomNumbers,
  splitInPercent,
  trueSlope,
  type Draw,
} from "../../bhuv-webpage/assets/explainers/r-squared/model.ts";
import { near } from "./near.ts";

const average = (values: number[]): number => values.reduce((sum, value) => sum + value, 0) / values.length;
const variance = (values: number[]): number => {
  const middle = average(values);
  return average(values.map((value) => (value - middle) ** 2));
};
const rSquaredAt = (sample: Draw[], noise: number): number => fitLine(pointsAt(sample, noise)).rSquared;

test("a fit worked out by hand: (1, 1), (2, 2), (3, 2)", () => {
  const points = [
    { x: 1, y: 1 },
    { x: 2, y: 2 },
    { x: 3, y: 2 },
  ];
  const fit = fitLine(points);
  near(fit.slope, 1 / 2);
  near(fit.intercept, 2 / 3);
  near(fit.meanY, 5 / 3);
  near(fit.rSquared, 3 / 4); // the misses add up to 1/6, out of 2/3
  near(fit.correlation, Math.sqrt(3) / 2);
});

test("Anscombe's published results: y = 3.00 + 0.500x, R² 0.67, mean of y 7.50, for all four", () => {
  assert.equal(quartet.length, 4);
  for (const { points } of quartet) {
    const fit = fitLine(points);
    assert.equal(points.length, 11);
    near(average(points.map(({ x }) => x)), 9);
    near((variance(points.map(({ x }) => x)) * 11) / 10, 11);
    near((variance(points.map(({ y }) => y)) * 11) / 10, 4.125, 0.005);
    near(fit.intercept, 3, 0.005);
    near(fit.slope, 0.5, 0.0005);
    near(fit.meanY, 7.5, 0.005);
    near(fit.correlation, 0.816, 0.001);
    near(fit.rSquared, 0.67, 0.005);
  }
});

test("with one predictor, R² is the square of the correlation and lies between 0 and 1", () => {
  const random = randomNumbers(1);
  for (const noise of [0.5, 3, 7.7, 40]) {
    const { rSquared, correlation } = fitLine(pointsAt(drawSample(random, 60), noise));
    near(rSquared, correlation ** 2);
    assert.ok(rSquared >= 0 && rSquared <= 1);
  }
});

test("without noise every point sits on the line y = 1.5x and R² is 1", () => {
  const fit = fitLine(pointsAt(drawSample(randomNumbers(2), 60), 0));
  near(fit.slope, 1.5);
  near(fit.intercept, 0);
  near(fit.rSquared, 1);
});

test("x is spread evenly from 0 to 10, and the noise is Gaussian with standard deviation 1", () => {
  const sample = drawSample(randomNumbers(3), 200_000);
  const xs = sample.map((draw) => draw.x);
  const noises = sample.map((draw) => draw.noise);
  assert.ok(xs.every((x) => x >= 0 && x < 10));
  near(average(xs), 5, 0.03);
  near(variance(xs), 100 / 12, 0.05);
  near(average(noises), 0, 0.01);
  near(variance(noises), 1, 0.015);
  const shareWithin = (limit: number) => noises.filter((noise) => Math.abs(noise) < limit).length / noises.length;
  near(shareWithin(1), 0.6827, 0.005); // the 68–95 rule
  near(shareWithin(2), 0.9545, 0.003);
});

test("long-run R² quoted in the text: 0.24 at noise 7.7, 0.82 at noise 2, 0.16 when x runs only from 4 to 6", () => {
  // In the long run R² is the share of y's variance that comes from x. Evenly spread x has variance range² / 12.
  const longRun = (range: number, noise: number) => {
    const fromX = (1.5 ** 2 * range ** 2) / 12;
    return fromX / (fromX + noise ** 2);
  };
  const sample = drawSample(randomNumbers(4), 200_000);
  const narrow = sample.map(({ x, noise }) => ({ x: 4 + x / 5, noise }));
  const cases = [
    { draws: sample, range: 10, noise: 7.7, quoted: 0.24 },
    { draws: sample, range: 10, noise: 2, quoted: 0.82 },
    { draws: narrow, range: 2, noise: 2, quoted: 0.16 },
  ];
  for (const { draws, range, noise, quoted } of cases) {
    near(longRun(range, noise), quoted, 0.005);
    near(rSquaredAt(draws, noise), longRun(range, noise), 0.005);
  }
});

test("the text's spread: 90% of samples of 60 points at noise 7.7 land between about 0.10 and 0.40", () => {
  const random = randomNumbers(5);
  const values = Array.from({ length: 10_000 }, () => rSquaredAt(drawSample(random, 60), 7.7));
  const shareBelow = (limit: number) => values.filter((value) => value < limit).length / values.length;
  near(shareBelow(0.1), 0.05, 0.015);
  near(1 - shareBelow(0.4), 0.05, 0.015);
});

test("the numbers in the text for R² = 0.24: 13% off the typical miss, 0.87 left, correlation ±0.49", () => {
  near(missReduction(0.24), 0.13, 0.005);
  near(1 - missReduction(0.24), 0.87, 0.005);
  const sample = drawSample(randomNumbers(6), 60);
  const noise = noiseFor(sample, 0.24);
  assert.ok(noise !== null);
  near(fitLine(pointsAt(sample, noise)).correlation, 0.49, 0.005);
});

test("the reduction in the typical miss matches the misses measured on the points", () => {
  const points = pointsAt(drawSample(randomNumbers(7), 60), 5);
  const fit = fitLine(points);
  const toLine = Math.sqrt(average(points.map(({ x, y }) => (y - fit.intercept - fit.slope * x) ** 2)));
  const toMean = Math.sqrt(variance(points.map(({ y }) => y)));
  near(missReduction(fit.rSquared), 1 - toLine / toMean);
});

test("the noise finder brings a sample to exactly 0.24, and no smaller noise does", () => {
  const random = randomNumbers(8);
  let falling = 0;
  for (let count = 0; count < 200; count += 1) {
    const sample = drawSample(random, 60);
    const noise = noiseFor(sample, 0.24);
    assert.ok(noise !== null);
    near(rSquaredAt(sample, noise), 0.24);
    for (let share = 0; share < 1; share += 0.05) assert.ok(rSquaredAt(sample, noise * share) > 0.24);
    if (fitLine(sample.map((draw) => ({ x: draw.x, y: draw.noise }))).slope < 0) falling += 1;
  }
  assert.ok(falling > 50 && falling < 150); // both kinds of sample were tried
});

test("the noise finder copes with noise that falls steeply with x, and gives up when it rises with x", () => {
  const evenly = Array.from({ length: 60 }, (_, index) => (index / 59) * largestX);
  const wobble = (index: number) => (index % 2 === 0 ? 0.3 : -0.3);
  const falling = evenly.map((x, index) => ({ x, noise: (5 - x) / 3 + wobble(index) }));
  const noise = noiseFor(falling, 0.24);
  assert.ok(noise !== null);
  near(rSquaredAt(falling, noise), 0.24);
  assert.ok(noise < 3 * trueSlope); // where the falling noise cancels the slope and R² is about 0

  const rising = evenly.map((x, index) => ({ x, noise: (x - 5) / 3 + wobble(index) }));
  assert.equal(noiseFor(rising, 0.24), null);
  for (let tried = 0; tried <= 99; tried += 1) assert.ok(rSquaredAt(rising, tried) > 0.24);
});

test("the two percentages add up to 100, and only a true 0 or 1 reads 0% or 100%", () => {
  assert.deepEqual(splitInPercent(0.24), { explained: "24%", left: "76%" });
  assert.deepEqual(splitInPercent(0.685), { explained: "69%", left: "31%" });
  assert.deepEqual(splitInPercent(1), { explained: "100%", left: "0%" });
  assert.deepEqual(splitInPercent(0), { explained: "0%", left: "100%" });
  assert.deepEqual(splitInPercent(0.999), { explained: ">99%", left: "<1%" });
  assert.deepEqual(splitInPercent(0.001), { explained: "<1%", left: ">99%" });
});
