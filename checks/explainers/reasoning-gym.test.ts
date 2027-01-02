import assert from "node:assert/strict";
import { test } from "node:test";
import {
  attempts,
  cardPuzzles,
  evidencePairs,
  islandPuzzles,
  mysteries,
  sequences,
  validityArguments,
} from "../../bhuv-webpage/assets/explainers/reasoning-gym/content.ts";
import {
  attemptExercises,
  evidenceExercises,
  islandExercises,
  mysterySteps,
  validityExercises,
} from "../../bhuv-webpage/assets/explainers/reasoning-gym/exercises.ts";
import { kinds } from "../../bhuv-webpage/assets/explainers/reasoning-gym/kinds.ts";
import {
  circlePoints,
  circleRegions,
  judgeGuess,
  RuleDeck,
  rules,
  ScoreCard,
  shuffle,
  type Point,
  type Rule,
  type Trial,
  type Triple,
} from "../../bhuv-webpage/assets/explainers/reasoning-gym/model.ts";
import { near } from "./near.ts";

const range = (from: number, to: number): number[] => Array.from({ length: to - from + 1 }, (_, index) => from + index);

function only<T>(items: readonly T[], isWanted: (item: T) => boolean): T {
  const [found, ...others] = items.filter(isWanted);
  assert.ok(found !== undefined && others.length === 0, "expected exactly one match");
  return found;
}

/* ---------- Valid or invalid? ---------- */

type Claim<Situation> = (situation: Situation) => boolean;

/** Valid means that no situation makes the premises true and the conclusion false. */
const follows = <Situation>(
  situations: readonly Situation[],
  premises: readonly Claim<Situation>[],
  conclusion: Claim<Situation>,
): boolean => situations.every((situation) => !premises.every((premise) => premise(situation)) || conclusion(situation));

type Letter = "p" | "q" | "r";
type Facts = Record<Letter, boolean>;
const truthTable: Facts[] = range(0, 7).map((row) => ({ p: row % 2 === 1, q: (row >> 1) % 2 === 1, r: row >> 2 === 1 }));
const is =
  (x: Letter): Claim<Facts> =>
  (facts) =>
    facts[x];
const not =
  (x: Letter): Claim<Facts> =>
  (facts) =>
    !facts[x];
const ifThen =
  (x: Letter, y: Letter): Claim<Facts> =>
  (facts) =>
    !facts[x] || facts[y];

// A world is a set of things. With three groups there are only eight sorts of thing, so these 255 worlds are all the cases there are.
type World = readonly Facts[];
const worlds: World[] = range(1, 255).map((chosen) => truthTable.filter((_, sort) => (chosen >> sort) % 2 === 1));
const all =
  (x: Letter, y: Letter): Claim<World> =>
  (world) =>
    world.every((thing) => !thing[x] || thing[y]);
const some =
  (x: Letter, y: Letter): Claim<World> =>
  (world) =>
    world.some((thing) => thing[x] && thing[y]);
const no =
  (x: Letter, y: Letter): Claim<World> =>
  (world) =>
    !some(x, y)(world);
const someAreNot =
  (x: Letter, y: Letter): Claim<World> =>
  (world) =>
    !all(x, y)(world);

test("each valid or invalid argument is decided by trying every truth table row or every small world", () => {
  const isValid = new Map([
    // p: it rains, q: the match is cancelled
    [
      "If it rains, the match is cancelled. It rains. So: The match is cancelled.",
      follows(truthTable, [ifThen("p", "q"), is("p")], is("q")),
    ],
    [
      "If it rains, the match is cancelled. The match is cancelled. So: It rained.",
      follows(truthTable, [ifThen("p", "q"), is("q")], is("p")),
    ],
    [
      "If it rains, the match is cancelled. It did not rain. So: The match is not cancelled.",
      follows(truthTable, [ifThen("p", "q"), not("p")], not("q")),
    ],
    [
      "If it rains, the match is cancelled. The match is not cancelled. So: It did not rain.",
      follows(truthTable, [ifThen("p", "q"), not("q")], not("p")),
    ],
    // p: in the drawer, q: in the car
    [
      "The key is in the drawer or in the car. It is not in the drawer. So: The key is in the car.",
      follows(truthTable, [(facts) => facts.p || facts.q, not("p")], is("q")),
    ],
    // p: the tests pass, q: the build is green
    [
      "If the tests pass, the build is green. The build is green. So: The tests passed.",
      follows(truthTable, [ifThen("p", "q"), is("q")], is("p")),
    ],
    ["If P then Q. If Q then R. So: If P then R.", follows(truthTable, [ifThen("p", "q"), ifThen("q", "r")], ifThen("p", "r"))],
    // p: cats, q: mammals, r: dogs
    ["All cats are mammals. All dogs are mammals. So: All cats are dogs.", follows(worlds, [all("p", "q"), all("r", "q")], all("p", "r"))],
    // p: birds, q: can fly, r: penguins
    ["All birds can fly. Penguins are birds. So: Penguins can fly.", follows(worlds, [all("p", "q"), all("r", "p")], all("r", "q"))],
    // p: engineers, q: runners, r: tall
    [
      "Some engineers are runners. Some runners are tall. So: Some engineers are tall.",
      follows(worlds, [some("p", "q"), some("q", "r")], some("p", "r")),
    ],
    // p: reptiles, q: warm-blooded, r: pets
    [
      "No reptiles are warm-blooded. Some pets are reptiles. So: Some pets are not warm-blooded.",
      follows(worlds, [no("p", "q"), some("r", "p")], someAreNot("r", "q")),
    ],
    ["All A are B. No B are C. So: No A are C.", follows(worlds, [all("p", "q"), no("q", "r")], no("p", "r"))],
  ]);
  assert.equal(validityArguments.length, isValid.size);
  for (const { premises, conclusion, verdict } of validityArguments) {
    const text = `${premises.join(" ")} So: ${conclusion}`;
    assert.equal(verdict, isValid.get(text) === true ? "Valid" : "Invalid", text);
    assert.ok(isValid.has(text), `no form for "${text}"`);
  }
});

/* ---------- Knights and knaves ---------- */

test("each knights and knaves puzzle has one solution, found here from the spoken words alone", () => {
  // What each sentence claims, for a speaker and the other one. True stands for a knight.
  const claims: Record<string, (speaker: boolean, other: boolean) => boolean> = {
    "We are both knaves.": (speaker, other) => !speaker && !other,
    "At least one of us is a knave.": (speaker, other) => !(speaker && other),
    "B is a knave.": (_, other) => !other,
    "A is a knave.": (_, other) => !other,
    "B is a knight.": (_, other) => other,
    "A and I are the same kind.": (speaker, other) => speaker === other,
    "A and I are different kinds.": (speaker, other) => speaker !== other,
    "I am a knave, or B is a knight.": (speaker, other) => !speaker || other,
    "Exactly one of us is a knight.": (speaker, other) => Number(speaker) + Number(other) === 1,
  };
  const name = (isKnight: boolean) => (isKnight ? "knight" : "knave");
  const solutions = islandPuzzles.map(({ statements }) =>
    [true, false]
      .flatMap((a) => [true, false].map((b) => ({ a, b })))
      .filter(({ a, b }) =>
        statements.every(({ speaker, words }) => {
          const claim = claims[words];
          assert.ok(claim, `no meaning for "${words}"`);
          return speaker === "A" ? claim(a, b) === a : claim(b, a) === b;
        }),
      )
      .map(({ a, b }) => `A ${name(a)}, B ${name(b)}`),
  );
  assert.deepEqual(
    islandExercises().map(({ answer }) => [answer]),
    solutions,
  );
  // The answers argued for in the explanations.
  assert.deepEqual(solutions.flat(), [
    "A knave, B knight",
    "A knight, B knave",
    "A knight, B knave",
    "A knight, B knight",
    "A knave, B knave",
    "A knight, B knave",
  ]);
});

/* ---------- The four-card problem ---------- */

test("a card must be turned exactly when something on its back could break the rule", () => {
  const [letters, people] = cardPuzzles;
  assert.ok(letters && people);
  const mustTurn = (face: string, fronts: string[], backs: string[], isBroken: (front: string, back: string) => boolean): boolean =>
    fronts.includes(face) ? backs.some((back) => isBroken(face, back)) : fronts.some((front) => isBroken(front, face));

  const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
  const digits = range(0, 9).map(String);
  for (const card of letters.cards)
    assert.equal(
      card.mustTurn,
      mustTurn(card.face, alphabet, digits, (letter, digit) => "AEIOU".includes(letter) && Number(digit) % 2 === 1),
      card.face,
    );
  const ages = range(10, 90).map((age) => `Age ${age}`);
  for (const card of people.cards)
    assert.equal(
      card.mustTurn,
      mustTurn(card.face, ["Beer", "Cola"], ages, (drink, age) => drink === "Beer" && Number(age.slice(4)) < 18),
      card.face,
    );

  const inBold = letters.why.flatMap((part) => (typeof part === "string" ? [] : [part.bold]));
  assert.deepEqual(
    inBold,
    letters.cards.filter((card) => card.mustTurn).map(({ face }) => face),
  );
});

/* ---------- The 2-4-6 game ---------- */

const ruleNamed = (name: string): Rule => only(rules, (rule) => rule.name === name);
const someTriples: Triple[] = range(0, 9).flatMap((a) => range(0, 9).flatMap((b) => range(0, 9).map((c): Triple => [a, b, c])));

test("2, 4, 6 fits every hidden rule, and each rule takes and refuses the triples its name says", () => {
  for (const { name, fits } of rules) assert.ok(fits(2, 4, 6), name);
  const byHand: [string, Triple, Triple][] = [
    ["The numbers increase", [1, 2, 9], [1, 1, 2]],
    ["Each number is 2 more than the last", [0.1, 2.1, 4.1], [1, 3, 6]],
    ["All three are even", [8, 0, -2], [2, 4, 5]],
    ["The third is the sum of the first two", [0.1, 0.2, 0.3], [1, 2, 4]],
    ["The steps are equal", [0.3, 0.2, 0.1], [1, 2, 4]],
    ["The last is the largest", [5, 1, 6], [1, 6, 6]],
    ["All three are different", [3, 2, 1], [1, 2, 1]],
    ["They add up to less than 20", [9, 9, 1], [9, 9, 2]],
  ];
  assert.equal(byHand.length, rules.length);
  for (const [name, fitting, other] of byHand) {
    assert.ok(ruleNamed(name).fits(...fitting), `${name}: ${fitting.join()}`);
    assert.ok(!ruleNamed(name).fits(...other), `${name}: ${other.join()}`);
  }
});

test("any two rules are told apart by some triple, so under eight tests can prove each one", () => {
  for (const hidden of rules) {
    const trials: Trial[] = [{ triple: [2, 4, 6], fits: true }];
    for (const rival of rules) {
      if (rival === hidden) continue;
      const triple = someTriples.find((t) => rival.fits(...t) !== hidden.fits(...t));
      assert.ok(triple, `"${hidden.name}" and "${rival.name}" always agree`);
      assert.equal(judgeGuess(hidden, hidden, trials.slice(0, 1)).kind, "lucky");
      trials.push({ triple, fits: hidden.fits(...triple) });
      assert.equal(judgeGuess(rival, hidden, trials).kind, "contradicted");
    }
    assert.ok(trials.length - 1 < 8);
    assert.equal(judgeGuess(hidden, hidden, trials).kind, "proved");
  }
});

test("a guess is judged by what the reader's own tests show", () => {
  const increase = ruleNamed("The numbers increase");
  const given: Trial = { triple: [2, 4, 6], fits: true };
  const oneTwoThree: Trial = { triple: [1, 2, 3], fits: true };
  const descending: Trial = { triple: [3, 2, 1], fits: false };

  // After 1, 2, 3 the rules "2 more" and "all even" are out, which leaves five others.
  const verdict = judgeGuess(increase, increase, [given, oneTwoThree]);
  assert.equal(verdict.kind === "lucky" && verdict.rivals.length, 5);
  assert.deepEqual(judgeGuess(ruleNamed("All three are different"), increase, [given, oneTwoThree, descending]), {
    kind: "contradicted",
    by: descending,
  });
  assert.deepEqual(judgeGuess(ruleNamed("The last is the largest"), increase, [given, oneTwoThree, descending]), { kind: "wrong" });
});

test("every hidden rule comes up once in each round of eight, and never twice in a row", () => {
  for (let game = 0; game < 50; game += 1) {
    const deck = new RuleDeck();
    const dealt = Array.from({ length: 32 }, () => deck.next());
    for (const start of [0, 8, 16, 24]) assert.equal(new Set(dealt.slice(start, start + 8)).size, rules.length);
    for (const [index, rule] of dealt.entries()) assert.notEqual(rule, dealt[index + 1]);
  }
});

/* ---------- What comes next? ---------- */

const isPrime = (number: number): boolean => number > 1 && range(2, number - 1).every((divisor) => number % divisor !== 0);
const choose = (from: number, count: number): number => range(1, count).reduce((ways, k) => (ways * (from - k + 1)) / k, 1);

test("each sequence follows its stated rule, and the next term is the accepted answer", () => {
  const fibonacci = [1, 1];
  for (let n = 2; n < 10; n += 1) fibonacci.push((fibonacci[n - 1] ?? 0) + (fibonacci[n - 2] ?? 0));
  const doubledLessOne = [3];
  for (let n = 1; n < 10; n += 1) doubledLessOne.push(2 * (doubledLessOne[n - 1] ?? 0) - 1);
  const followed = [
    range(1, 10).map((n) => n * n),
    range(1, 10).map((n) => n * (n + 1)),
    doubledLessOne,
    fibonacci,
    range(2, 40).filter(isPrime),
    range(0, 10).map((n) => 2 ** n),
  ];
  assert.equal(sequences.length, followed.length);
  for (const [index, { terms, accepted }] of sequences.entries())
    assert.deepEqual([...terms, accepted[0]], followed[index]?.slice(0, terms.length + 1));
});

test("the gaps in the hints are the gaps between the terms", () => {
  const withGaps = sequences.filter(({ hint }) => hint.startsWith("The gaps are"));
  assert.equal(withGaps.length, 3);
  for (const { terms, hint } of withGaps)
    assert.deepEqual(
      hint.match(/\d+/g)?.map(Number),
      terms.slice(1).map((term, index) => term - (terms[index] ?? 0)),
    );
});

/** Where the lines a–b and c–d cross. */
function crossing(a: Point, b: Point, c: Point, d: Point): Point {
  const turn = (b.x - a.x) * (d.y - c.y) - (b.y - a.y) * (d.x - c.x);
  const along = ((c.x - a.x) * (d.y - c.y) - (c.y - a.y) * (d.x - c.x)) / turn;
  return { x: a.x + along * (b.x - a.x), y: a.y + along * (b.y - a.y) };
}

test("joining points on a circle gives 1, 2, 4, 8, 16, 31 regions, by Moser's formula and counted in the drawing", () => {
  assert.deepEqual(
    circleRegions,
    range(1, 6).map((n) => choose(n, 4) + choose(n, 2) + 1),
  );
  for (const [index, regions] of circleRegions.entries()) {
    const points = circlePoints(index + 1);
    for (const { x, y } of points) near(Math.hypot(x - 50, y - 50), 44);
    // Any four points, taken in order round the circle, give one crossing: first–third with second–fourth.
    const crossings = points.flatMap((a, i) =>
      points
        .slice(i + 1)
        .flatMap((b, j) => points.slice(i + j + 2).flatMap((c, k) => points.slice(i + j + k + 3).map((d) => crossing(a, c, b, d)))),
    );
    for (const [i, p] of crossings.entries())
      for (const q of crossings.slice(i + 1)) assert.ok(Math.hypot(p.x - q.x, p.y - q.y) > 1, "three lines nearly meet at one point");
    // Each line adds a region, and one more for each line it crosses.
    const lines = (points.length * (points.length - 1)) / 2;
    assert.equal(1 + lines + crossings.length, regions);
  }
  assert.deepEqual(only(sequences, ({ isTrap }) => isTrap === true).accepted, [32, circleRegions[5]]);
});

/* ---------- Figures in the explanations ---------- */

/** Chance of `from` to `to` hits in `tries`, each with the same chance. */
function chanceOfHits(tries: number, chance: number, from: number, to: number): number {
  let logOfWays = 0;
  let total = 0;
  for (let hits = 0; hits <= to; hits += 1) {
    if (hits > 0) logOfWays += Math.log((tries - hits + 1) / hits);
    if (hits >= from) total += Math.exp(logOfWays + hits * Math.log(chance) + (tries - hits) * Math.log(1 - chance));
  }
  return total;
}

/** The chance at which `isTooHigh` turns true, by halving. */
function turningPoint(isTooHigh: (chance: number) => boolean): number {
  let low = 0;
  let high = 1;
  for (let step = 0; step < 50; step += 1) {
    const middle = (low + high) / 2;
    if (isTooHigh(middle)) high = middle;
    else low = middle;
  }
  return low;
}

test("3 defective bolts in 2,000 is 0.15%, with a 95% interval from about 0.03% to 0.44%", () => {
  const { argument, why } = only(attempts, (attempt) => attempt.argument.includes("bolts"));
  assert.match(argument, /sample of 2,000 bolts .* 3 were defective\. So about 0\.15%/);
  assert.match(why, /from about 0\.03% to 0\.44%/);
  near(3 / 2000, 0.0015);
  // Clopper–Pearson: the ends are where 3 or more, and 3 or fewer, have a chance of 2.5%.
  const lowest = turningPoint((chance) => 1 - chanceOfHits(2000, chance, 0, 2) > 0.025);
  const highest = turningPoint((chance) => chanceOfHits(2000, chance, 0, 3) < 0.025);
  near(lowest * 100, 0.03, 0.005);
  near(highest * 100, 0.44, 0.005);
});

test("a fair coin splits 7 to 3 or wider about one time in three, and 700 to 300 practically never", () => {
  const { why } = only(evidencePairs, ({ weaker }) => weaker.includes("7 times in 10 flips"));
  assert.match(why, /7 to 3 or wider about one time in three/);
  near(2 * chanceOfHits(10, 0.5, 7, 10), 352 / 1024); // 120 + 45 + 10 + 1 ways out of 1,024, on each side
  near(352 / 1024, 1 / 3, 0.02);
  assert.ok(2 * chanceOfHits(1000, 0.5, 700, 1000) < 1e-30);
});

test("the other sums in the texts are right", () => {
  const ninetyOne = only(attempts, ({ argument }) => argument.includes("91 is prime"));
  assert.match(ninetyOne.why, /91 = 7 × 13/);
  assert.equal(7 * 13, 91);
  assert.ok(!isPrime(91));

  const churn = only(mysteries, ({ title }) => title === "The suspicious accuracy");
  assert.match(churn.clue, /83% on validation and still 62% in production/);
  assert.match(churn.whyAfterClue, /a gap of 21 points/);
  assert.equal(83 - 62, 21);
});

/* ---------- Questions and score ---------- */

const multipleChoice = () => ({
  mixed: attemptExercises(),
  deduction: [...validityExercises(), ...islandExercises()],
  induction: evidenceExercises(),
  abduction: mysterySteps(),
});

test("every question has different choices, and its answer is one of them", () => {
  for (const { choices, answer } of Object.values(multipleChoice()).flat()) {
    assert.equal(new Set<string>(choices).size, choices.length);
    assert.ok([...choices].some((choice) => choice === answer));
  }
});

test("shuffled questions keep their own answers, and none is lost", () => {
  for (let visit = 0; visit < 50; visit += 1) {
    assert.deepEqual(new Set(attemptExercises().map(({ argument }) => argument)), new Set(attempts.map(({ argument }) => argument)));
    assert.deepEqual(
      new Set(evidenceExercises().map(({ first, second, answer }) => (answer === "A is stronger" ? first : second))),
      new Set(evidencePairs.map(({ stronger }) => stronger)),
    );
    for (const [index, { choices }] of mysterySteps().entries())
      assert.deepEqual(new Set(choices), new Set(mysteries[Math.floor(index / 2)]?.explanations));
  }
});

test("a new clue comes second in each case, changes the best explanation and keeps the choices in order", () => {
  const steps = mysterySteps();
  assert.equal(steps.length, 2 * mysteries.length);
  for (let index = 0; index < steps.length; index += 2) {
    const [before, after] = steps.slice(index, index + 2);
    assert.ok(before && after);
    assert.equal(before.clue, undefined);
    assert.ok(after.clue);
    assert.notEqual(before.answer, after.answer);
    assert.deepEqual(before.choices, after.choices);
  }
});

test("a shuffle can give every order, each as often as the others", () => {
  // Three items take two draws: one of three places, then one of two. Each pair of draws is equally likely.
  const orders = [0, 1 / 3, 2 / 3].flatMap((first) =>
    [0, 1 / 2].map((second) => {
      const draws = [first + 0.01, second + 0.01];
      return shuffle(["a", "b", "c"], () => draws.shift() ?? assert.fail("too many draws")).join("");
    }),
  );
  assert.deepEqual(orders.toSorted(), ["abc", "acb", "bac", "bca", "cab", "cba"]);
});

test("only the first answer to an exercise is scored, and the totals count every exercise", () => {
  const score = new ScoreCard();
  const questions = multipleChoice();
  const groups = ["mixed", "deduction", "induction", "abduction"] as const;
  for (const group of groups) score.addExercises(group, questions[group].length);
  for (const group of groups)
    for (const [index, exercise] of questions[group].entries()) {
      const isRight = index !== 1; // the second one in each group is wrong
      assert.ok(score.record(group, exercise, isRight));
      assert.ok(!score.record(group, exercise, !isRight), "a second answer doesn't count");
    }
  for (const group of groups) {
    const count = questions[group].length;
    assert.deepEqual(score.tallies[group], { total: count, answered: count, right: count - 1 });
  }
  const everything = Object.values(questions).flat().length;
  assert.deepEqual(score.overall(), { total: everything, answered: everything, right: everything - groups.length });
});

test("a streak grows with right answers, ends with a wrong one, and the best is kept", () => {
  const score = new ScoreCard();
  const streaks = [true, true, true, false, true, true].map((isRight) => {
    score.record("mixed", {}, isRight);
    return score.streak;
  });
  assert.deepEqual(streaks, [1, 2, 3, 0, 1, 2]);
  assert.equal(score.bestStreak, 3);
});

test("each kind of reasoning infers the one part it isn't given", () => {
  const all3 = ["case", "result", "rule"];
  for (const { given, inferred } of Object.values(kinds)) assert.deepEqual([...given, inferred].toSorted(), all3);
  assert.deepEqual(
    Object.values(kinds)
      .map(({ inferred }) => inferred)
      .toSorted(),
    all3,
  );
});
