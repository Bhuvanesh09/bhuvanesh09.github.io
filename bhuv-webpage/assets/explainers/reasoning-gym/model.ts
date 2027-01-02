// The rules behind the exercises, with nothing about the page. checks/explainers/reasoning-gym.test.ts checks them, and the answer key in content.ts.

/** A new list in random order, every order equally likely (Fisher–Yates). */
export function shuffle<T>(
  items: readonly T[],
  random: () => number = Math.random,
): T[] {
  const order = [...items];
  for (let last = order.length - 1; last > 0; last -= 1) {
    const pick = Math.floor(random() * (last + 1));
    // Swap the two places. Slices, because a single item might not exist as far as TypeScript knows.
    const picked = order.slice(pick, pick + 1);
    order.splice(pick, 1, ...order.slice(last, last + 1));
    order.splice(last, 1, ...picked);
  }
  return order;
}

/* ---------- Score ---------- */

export type Group = "mixed" | "deduction" | "induction" | "abduction";

export interface Tally {
  total: number;
  answered: number;
  right: number;
}

const emptyTally = (): Tally => ({ total: 0, answered: 0, right: 0 });

/** Counts each exercise once, on the first answer. */
export class ScoreCard {
  readonly tallies: Readonly<Record<Group, Tally>> = {
    mixed: emptyTally(),
    deduction: emptyTally(),
    induction: emptyTally(),
    abduction: emptyTally(),
  };
  streak = 0;
  bestStreak = 0;
  readonly #answered = new Set<object>();

  addExercises(group: Group, count: number): void {
    this.tallies[group].total += count;
  }

  /** Scores an answer and returns true, or returns false if this exercise was answered before. */
  record(group: Group, exercise: object, isRight: boolean): boolean {
    if (this.#answered.has(exercise)) return false;
    this.#answered.add(exercise);
    const tally = this.tallies[group];
    tally.answered += 1;
    if (isRight) tally.right += 1;
    this.streak = isRight ? this.streak + 1 : 0;
    this.bestStreak = Math.max(this.bestStreak, this.streak);
    return true;
  }

  overall(): Tally {
    const all = emptyTally();
    for (const tally of Object.values(this.tallies)) {
      all.total += tally.total;
      all.answered += tally.answered;
      all.right += tally.right;
    }
    return all;
  }
}

/* ---------- Knights and knaves ---------- */

export type Islander = "knight" | "knave";

export interface Pair {
  A: Islander;
  B: Islander;
}

export interface Statement {
  speaker: keyof Pair;
  words: string;
  isTrue: (pair: Pair) => boolean;
}

export const allPairs: readonly Pair[] = [
  { A: "knight", B: "knight" },
  { A: "knight", B: "knave" },
  { A: "knave", B: "knight" },
  { A: "knave", B: "knave" },
];

/** The pairs in which every knight's statement is true and every knave's is false. */
export const possiblePairs = (statements: readonly Statement[]): Pair[] =>
  allPairs.filter((pair) =>
    statements.every(
      ({ speaker, isTrue }) => isTrue(pair) === (pair[speaker] === "knight"),
    ),
  );

/* ---------- The 2-4-6 game ---------- */

export type Triple = readonly [number, number, number];

export interface Rule {
  name: string;
  fits: (...triple: Triple) => boolean;
}

/** A triple the reader knows about, and whether it fits the hidden rule. */
export interface Trial {
  triple: Triple;
  fits: boolean;
}

/** So that 0.1, 0.2, 0.3 counts as equal steps. */
const isSame = (x: number, y: number): boolean => Math.abs(x - y) < 1e-9;

export const rules: readonly Rule[] = [
  { name: "The numbers increase", fits: (a, b, c) => a < b && b < c },
  {
    name: "Each number is 2 more than the last",
    fits: (a, b, c) => isSame(b - a, 2) && isSame(c - b, 2),
  },
  {
    name: "All three are even",
    fits: (...triple) => triple.every((number) => number % 2 === 0),
  },
  {
    name: "The third is the sum of the first two",
    fits: (a, b, c) => isSame(a + b, c),
  },
  { name: "The steps are equal", fits: (a, b, c) => isSame(b - a, c - b) },
  { name: "The last is the largest", fits: (a, b, c) => c > a && c > b },
  {
    name: "All three are different",
    fits: (a, b, c) => a !== b && b !== c && a !== c,
  },
  { name: "They add up to less than 20", fits: (a, b, c) => a + b + c < 20 },
];

/** Deals every rule once before any comes back, and never the same one twice in a row. */
export class RuleDeck {
  #waiting: Rule[] = [];
  #last: Rule | undefined;

  next(): Rule {
    if (this.#waiting.length === 0) {
      const last = this.#last;
      this.#waiting = shuffle(rules).filter((rule) => rule !== last);
      if (last) this.#waiting.push(last);
    }
    const rule = this.#waiting.shift();
    if (!rule) throw new Error("There are no rules to deal");
    this.#last = rule;
    return rule;
  }
}

const agrees = (rule: Rule, trials: readonly Trial[]): boolean =>
  trials.every(({ triple, fits }) => rule.fits(...triple) === fits);

export type Verdict =
  | { kind: "proved" }
  /** Right, but these other rules agree with every trial too. */
  | { kind: "lucky"; rivals: Rule[] }
  /** Wrong, and this trial already showed it. */
  | { kind: "contradicted"; by: Trial }
  /** Wrong, though no trial shows it yet. */
  | { kind: "wrong" };

export function judgeGuess(
  guess: Rule,
  hidden: Rule,
  trials: readonly Trial[],
): Verdict {
  if (guess === hidden) {
    const rivals = rules.filter(
      (rule) => rule !== hidden && agrees(rule, trials),
    );
    return rivals.length === 0 ? { kind: "proved" } : { kind: "lucky", rivals };
  }
  const by = trials.find(({ triple, fits }) => guess.fits(...triple) !== fits);
  return by ? { kind: "contradicted", by } : { kind: "wrong" };
}

/* ---------- Points on a circle ---------- */

/** How many regions you get by joining 1, 2, 3, … points on a circle (Moser's circle problem). */
export const circleRegions = [1, 2, 4, 8, 16, 31] as const;

/** Unevenly spaced, so that no three lines meet at one point. */
const pointAngles = [8, 70, 125, 188, 240, 310];

export interface Point {
  x: number;
  y: number;
}

/** The first `count` points, on a circle of radius 44 in a box 100 wide. */
export const circlePoints = (count: number): Point[] =>
  pointAngles.slice(0, count).map((degrees) => {
    const angle = (degrees * Math.PI) / 180;
    return { x: 50 + 44 * Math.cos(angle), y: 50 - 44 * Math.sin(angle) };
  });
