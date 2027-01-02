// The words and the answer key of every exercise. exercises.ts turns these into questions, and the tests check the key.
import type { Statement } from "./model.ts";

/** Words with some of them in bold: ["Turn ", { bold: "E" }, " first."]. */
export type Phrase = readonly (string | { bold: string })[];

export interface Exercise {
  /** For the button that moves on, in place of "Next". */
  nextLabel?: string;
}

/* ---------- Which kind is it? ---------- */

export const attemptKinds = ["Deductive", "Inductive", "Abductive"] as const;

export interface Attempt {
  argument: string;
  kind: (typeof attemptKinds)[number];
  why: string;
}

export const attempts: readonly Attempt[] = [
  {
    argument:
      "All mammals have lungs. Whales are mammals. So whales have lungs.",
    kind: "Deductive",
    why: "A rule and a case give a result that must be true if they are.",
  },
  {
    argument:
      "Every swan I have seen in twenty years of birdwatching was white, so all swans are white.",
    kind: "Inductive",
    why: "A general rule from many observed cases. Black swans in Australia overturned it.",
  },
  {
    argument:
      "The grass is wet. Rain would make the grass wet. So it probably rained.",
    kind: "Abductive",
    why: "A guess at the cause. As a proof it would be invalid, because a sprinkler fits too.",
  },
  {
    argument:
      "Our model's accuracy dropped the day a new data source was added, so the new source probably has noisy labels.",
    kind: "Abductive",
    why: "A hypothesis put forward to explain a surprising result. It is worth testing and not yet established.",
  },
  {
    argument:
      "The last 50 Friday deploys had no rollbacks, so Friday deploys are safe.",
    kind: "Inductive",
    why: "It generalises from past cases to a rule that covers future ones.",
  },
  {
    argument:
      "If the cache is warm, latency is under 50 ms. Latency is 120 ms. So the cache is not warm.",
    kind: "Deductive",
    why: "If P then Q; not Q; so not P. This valid form is called modus tollens.",
  },
  {
    argument:
      "In a random sample of 2,000 bolts from a large batch, 3 were defective. So about 0.15% of the batch is defective.",
    kind: "Inductive",
    why: "It generalises from a sample to a population. Random sampling makes it fair, but three defects are few: a 95% interval runs from about 0.03% to 0.44%.",
  },
  {
    argument:
      "His boots are muddy, the garden gate is open and the tomatoes are gone. He was probably in the garden.",
    kind: "Abductive",
    why: "One hypothesis would explain all three clues at once.",
  },
  {
    argument: "x and y are both even, so x + y is even.",
    kind: "Deductive",
    why: "It has to follow: 2m + 2n = 2(m + n).",
  },
  {
    argument:
      "No prime greater than 2 is even. 91 is odd. Therefore 91 is prime.",
    kind: "Deductive",
    why: "It claims proof, so it is an attempt at deduction, and an invalid one. Being odd doesn't make a number prime: 91 = 7 × 13.",
  },
  {
    argument:
      "My car clicks but won't crank, the lights are dim and it was −8 °C last night. The battery is probably flat.",
    kind: "Abductive",
    why: "The best explanation of several symptoms together. A jump start would test it.",
  },
  {
    argument:
      "Each of the six times I watered the basil more than twice a week, its leaves yellowed. So overwatering turns basil yellow.",
    kind: "Inductive",
    why: "A causal rule from repeated cases. With six cases and nothing to compare against, it is a modest one.",
  },
  {
    argument:
      "All employees with admin access must use 2FA. Priya has admin access. So Priya must use 2FA.",
    kind: "Deductive",
    why: "It applies a rule to a case. The premises guarantee the conclusion.",
  },
  {
    argument:
      "The sun has risen every day in recorded history, so it will rise tomorrow.",
    kind: "Inductive",
    why: "It projects a past pattern onto the next case. David Hume's point was that no amount of past regularity makes that logically certain.",
  },
  {
    argument:
      "The footprints in the snow are 31 cm long and pressed deep. Whoever left them was probably tall and heavy.",
    kind: "Abductive",
    why: "It reasons back from traces to a likely cause. Someone shorter in big boots with a heavy load would fit as well.",
  },
];

/* ---------- Valid or invalid? ---------- */

export const validities = ["Valid", "Invalid"] as const;

export interface ValidityArgument {
  premises: readonly string[];
  conclusion: string;
  verdict: (typeof validities)[number];
  why: string;
}

export const validityArguments: readonly ValidityArgument[] = [
  {
    premises: ["If it rains, the match is cancelled.", "It rains."],
    conclusion: "The match is cancelled.",
    verdict: "Valid",
    why: "If P then Q; P; so Q. This is modus ponens.",
  },
  {
    premises: [
      "If it rains, the match is cancelled.",
      "The match is cancelled.",
    ],
    conclusion: "It rained.",
    verdict: "Invalid",
    why: "This is affirming the consequent. The match could be cancelled for another reason, such as a flooded car park.",
  },
  {
    premises: ["If it rains, the match is cancelled.", "It did not rain."],
    conclusion: "The match is not cancelled.",
    verdict: "Invalid",
    why: "This is denying the antecedent. A dry day can still have a cancelled match.",
  },
  {
    premises: [
      "If it rains, the match is cancelled.",
      "The match is not cancelled.",
    ],
    conclusion: "It did not rain.",
    verdict: "Valid",
    why: "If P then Q; not Q; so not P. This is modus tollens.",
  },
  {
    premises: ["All cats are mammals.", "All dogs are mammals."],
    conclusion: "All cats are dogs.",
    verdict: "Invalid",
    why: "Sharing a category doesn't make two groups the same. The premises are true and the conclusion is false, which settles it.",
  },
  {
    premises: ["All birds can fly.", "Penguins are birds."],
    conclusion: "Penguins can fly.",
    verdict: "Valid",
    why: "Valid but not sound. The form is fine and the first premise is false.",
  },
  {
    premises: ["Some engineers are runners.", "Some runners are tall."],
    conclusion: "Some engineers are tall.",
    verdict: "Invalid",
    why: "The engineers who run and the runners who are tall may be different people.",
  },
  {
    premises: [
      "The key is in the drawer or in the car.",
      "It is not in the drawer.",
    ],
    conclusion: "The key is in the car.",
    verdict: "Valid",
    why: "P or Q; not P; so Q. Whether the first premise is true is a separate question.",
  },
  {
    premises: ["No reptiles are warm-blooded.", "Some pets are reptiles."],
    conclusion: "Some pets are not warm-blooded.",
    verdict: "Valid",
    why: "Those reptile pets can't be warm-blooded, and there is at least one of them.",
  },
  {
    premises: ["If the tests pass, the build is green.", "The build is green."],
    conclusion: "The tests passed.",
    verdict: "Invalid",
    why: "Affirming the consequent, in work clothes. The build might also go green when the tests are skipped.",
  },
  {
    premises: ["If P then Q.", "If Q then R."],
    conclusion: "If P then R.",
    verdict: "Valid",
    why: "Conditionals chain. This is called a hypothetical syllogism.",
  },
  {
    premises: ["All A are B.", "No B are C."],
    conclusion: "No A are C.",
    verdict: "Valid",
    why: "Every A sits inside B, and B shares nothing with C.",
  },
];

/* ---------- Knights and knaves ---------- */

/** There is no answer here: it is worked out from what the two say. */
export interface IslandPuzzle {
  statements: readonly Statement[];
  why: string;
}

export const islandPuzzles: readonly IslandPuzzle[] = [
  {
    statements: [
      {
        speaker: "A",
        words: "We are both knaves.",
        isTrue: ({ A, B }) => A === "knave" && B === "knave",
      },
    ],
    why: 'A knight couldn\'t say it, so A is a knave. Then "both knaves" is a lie, and B must be a knight.',
  },
  {
    statements: [
      {
        speaker: "A",
        words: "At least one of us is a knave.",
        isTrue: ({ A, B }) => A === "knave" || B === "knave",
      },
    ],
    why: "If A were a knave the statement would be true, which a knave can't say. So A is a knight, the statement is true, and the knave is B.",
  },
  {
    statements: [
      {
        speaker: "A",
        words: "B is a knave.",
        isTrue: ({ B }) => B === "knave",
      },
      {
        speaker: "B",
        words: "A and I are the same kind.",
        isTrue: ({ A, B }) => A === B,
      },
    ],
    why: 'Suppose A is a knave. Then B is a knight, but "the same kind" would be false. So A is a knight and B is a knave, and B\'s claim is indeed a lie.',
  },
  {
    statements: [
      {
        speaker: "A",
        words: "I am a knave, or B is a knight.",
        isTrue: ({ A, B }) => A === "knave" || B === "knight",
      },
    ],
    why: 'If A were a knave the first half would be true, and so would the whole statement. So A is a knight. The first half is then false, so "B is a knight" has to be true.',
  },
  {
    statements: [
      {
        speaker: "A",
        words: "B is a knight.",
        isTrue: ({ B }) => B === "knight",
      },
      {
        speaker: "B",
        words: "A and I are different kinds.",
        isTrue: ({ A, B }) => A !== B,
      },
    ],
    why: 'If A is a knight then so is B, and "different kinds" is false, which a knight can\'t say. If A is a knave then so is B, and "different kinds" is the lie it should be.',
  },
  {
    statements: [
      {
        speaker: "A",
        words: "Exactly one of us is a knight.",
        isTrue: ({ A, B }) => A !== B,
      },
      {
        speaker: "B",
        words: "A is a knave.",
        isTrue: ({ A }) => A === "knave",
      },
    ],
    why: "If B were a knight, A would be a knave making a true statement. So B is a knave, B's claim is a lie, and A is a knight.",
  },
];

/* ---------- The four-card problem ---------- */

export interface PuzzleCard {
  face: string;
  mustTurn: boolean;
  note: string;
}

export interface CardPuzzle extends Exercise {
  rule: string;
  about: string;
  /** Single letters and numbers are set larger than words. */
  hasLetters: boolean;
  cards: readonly PuzzleCard[];
  why: Phrase;
}

export const cardPuzzles: readonly CardPuzzle[] = [
  {
    rule: "If a card has a vowel on one side, it has an even number on the other.",
    about: "Each card has a letter on one side and a number on the other.",
    hasLetters: true,
    cards: [
      { face: "E", mustTurn: true, note: "An odd number breaks the rule" },
      { face: "K", mustTurn: false, note: "Not a vowel" },
      { face: "4", mustTurn: false, note: "Nothing on the back breaks it" },
      { face: "7", mustTurn: true, note: "A vowel breaks the rule" },
    ],
    why: [
      "Turn ",
      { bold: "E" },
      " and ",
      { bold: "7" },
      ". The usual mistake is 4. The rule doesn't say that only vowels go with even numbers, so the 4 can support it but never break it.",
    ],
    nextLabel: "The same puzzle with people",
  },
  {
    rule: "If someone is drinking beer, they must be 18 or older.",
    about:
      "Each card is a person, with their drink on one side and their age on the other.",
    hasLetters: false,
    cards: [
      { face: "Beer", mustTurn: true, note: "Could be under 18" },
      { face: "Cola", mustTurn: false, note: "Any age is fine" },
      { face: "Age 25", mustTurn: false, note: "Any drink is fine" },
      { face: "Age 16", mustTurn: true, note: "Could be drinking beer" },
    ],
    why: [
      "Check the ",
      { bold: "beer" },
      " drinker and the ",
      { bold: "16-year-old" },
      '. In both versions you need the card where the "if" part holds and the card where the "then" part fails. Most people find this one much easier, which is known as the content effect.',
    ],
    nextLabel: "Back to letters and numbers",
  },
];

/* ---------- What comes next? ---------- */

export interface Sequence extends Exercise {
  terms: readonly number[];
  /** The most obvious next number comes first. */
  accepted: readonly [number, ...number[]];
  hint: string;
  why: string;
  /** Shows the circles after the answer, because more than one number is right. */
  isTrap?: true;
}

export const sequences: readonly Sequence[] = [
  {
    terms: [1, 4, 9, 16, 25],
    accepted: [36],
    hint: "The gaps are 3, 5, 7, 9.",
    why: "Squares: n².",
  },
  {
    terms: [2, 6, 12, 20, 30],
    accepted: [42],
    hint: "The gaps are 4, 6, 8, 10.",
    why: "n × (n + 1). The gaps grow by 2.",
  },
  {
    terms: [3, 5, 9, 17, 33],
    accepted: [65],
    hint: "The gaps are 2, 4, 8, 16.",
    why: "Double and subtract 1. The gaps double.",
  },
  {
    terms: [1, 1, 2, 3, 5, 8],
    accepted: [13],
    hint: "Try adding neighbours.",
    why: "The Fibonacci numbers: each is the sum of the two before it.",
  },
  {
    terms: [2, 3, 5, 7, 11, 13],
    accepted: [17],
    hint: "The gaps won't help. Try dividing these numbers by smaller ones.",
    why: "The primes.",
  },
  {
    terms: [1, 2, 4, 8, 16],
    accepted: [32, 31],
    hint: "The obvious pattern is the one to try.",
    why: "Put points on a circle, join every pair, and count the regions: 1, 2, 4, 8, 16, then 31, as long as no three lines meet at one point. Any five numbers fit endlessly many rules. We pick the simplest, which is a sensible habit and not a guarantee.",
    isTrap: true,
  },
];

/* ---------- Which is stronger? ---------- */

export interface EvidencePair {
  weaker: string;
  stronger: string;
  why: string;
}

export const evidencePairs: readonly EvidencePair[] = [
  {
    weaker:
      "I asked 10 friends at my gym and 9 exercise every week. So about 90% of adults do.",
    stronger:
      "In a random sample of 2,000 adults, 31% exercised every week. So about 31% of adults do.",
    why: "The bigger sample helps, but how it was chosen matters more. People at a gym are a biased sample for a question about exercise.",
  },
  {
    weaker:
      "Sales were higher in the week after the new checkout launched than in the week before. So the new checkout raises sales.",
    stronger:
      "The new checkout sold more in a randomised A/B test with 50,000 users in each arm. So the new checkout raises sales.",
    why: "Randomising balances out, on average, everything else that changed that week, such as the season, a campaign or payday. Before and after doesn't.",
  },
  {
    weaker: "This coin landed heads 7 times in 10 flips, so it is biased.",
    stronger:
      "This coin landed heads 700 times in 1,000 flips, so it is biased.",
    why: "A fair coin gives a split of 7 to 3 or wider about one time in three. A split of 700 to 300 practically never happens by chance.",
  },
  {
    weaker:
      "Model X beat model Y on the benchmark it was tuned on. So X is the better model.",
    stronger:
      "Model X beat model Y on 12 of 12 benchmarks it had never seen. So X is the better model.",
    why: "A score on the tuning set partly measures fit to that set. Results on data the model never saw say more about new data.",
  },
  {
    weaker:
      "I wore my lucky socks to 4 games and we won all 4. So the socks help us win.",
    stronger:
      "Over 1,200 away games, teams that rested key players the week before won more often than teams that didn't. So resting players helps.",
    why: "It has far more cases, a group to compare with and a plausible mechanism. It is still only a correlation: strong squads may be the ones that can afford to rest people.",
  },
];

/* ---------- Abduction cases ---------- */

/** A place in the list of four explanations. */
type Place = 0 | 1 | 2 | 3;

/** Two exercises each: before the new clue, and after it. */
export interface Mystery {
  title: string;
  facts: readonly string[];
  explanations: readonly [string, string, string, string];
  best: Place;
  why: string;
  clue: string;
  askAfterClue?: string;
  bestAfterClue: Place;
  whyAfterClue: string;
}

export const mysteries: readonly Mystery[] = [
  {
    title: "The soaked lawn",
    facts: [
      "At 7 am your lawn is soaked.",
      "The patio chairs are wet too.",
      "Last night's forecast gave a 60% chance of rain.",
    ],
    explanations: [
      "It rained overnight",
      "The sprinkler ran",
      "There was a heavy dew",
      "A pipe burst under the lawn",
    ],
    best: 0,
    why: "Rain explains the lawn and the chairs, and the forecast made it likely beforehand. Dew would wet both but seldom soaks, and a burst pipe wouldn't reach the chairs.",
    clue: "The street, the pavement and your neighbour's lawn are bone dry. The sprinkler timer shows a run at 5 am.",
    bestAfterClue: 1,
    whyAfterClue:
      "Rain can't explain the dry ground next door. The sprinkler explains everything, including the chairs if they stand in its spray.",
  },
  {
    title: "The latency spike",
    facts: [
      "The recommendations API's p99 latency tripled at 14:05.",
      "A new version was deployed at 14:00.",
      "CPU and memory on the API hosts look normal.",
    ],
    explanations: [
      "The deploy made requests wait longer, for example on an extra query",
      "Traffic surged",
      "Something the API depends on got slower",
      "The monitoring dashboard is broken",
    ],
    best: 0,
    why: "The timing points at the deploy, and normal CPU fits waiting better than overload. A slow dependency fits the facts too, but nothing yet suggests one. The deploy is also cheap to test: roll it back.",
    clue: "Rolling back at 14:30 changes nothing. The feature store's own dashboard shows its reads slowing from 14:03, and two other services that use it are slow as well.",
    bestAfterClue: 2,
    whyAfterClue:
      "The rollback was the experiment, and the deploy hypothesis failed it. A slow feature store explains all three slow services and the normal CPU. Timing was a clue, not a cause.",
  },
  {
    title: "The missing cookies",
    facts: [
      "Half the cookies are gone from the jar.",
      "The jar's lid is on the floor.",
      "Your six-year-old has chocolate smeared round their mouth.",
    ],
    explanations: [
      "The child ate them",
      "The dog ate them",
      "Your partner ate them",
      "You miscounted",
    ],
    best: 0,
    why: "The child is the only suspect with physical evidence on them, and a dropped lid fits small hands.",
    clue: "The cookies were plain butter, with no chocolate. There's an empty chocolate bar wrapper in the child's room. There are paw prints on the kitchen stool and crumbs in the dog's bed.",
    bestAfterClue: 1,
    whyAfterClue:
      "The bar now explains the chocolate, so it no longer points at the cookies. Paw prints and crumbs in the dog's bed account for the lid and the cookies together.",
  },
  {
    title: "The car that clicks",
    facts: [
      "The car clicks rapidly when you turn the key, but the engine doesn't crank.",
      "It was −8 °C last night.",
      "The battery is five years old.",
    ],
    explanations: [
      "The battery is weak or flat",
      "It is out of fuel",
      "The starter motor or its solenoid has failed",
      "The key is faulty",
    ],
    best: 0,
    why: "Rapid clicking usually means there is too little current to turn the starter, and a cold night with an old battery made that likely in advance.",
    clue: "A jump start from a healthy car doesn't help. Now there is one loud click per turn of the key, and the headlights stay bright. The battery terminals are clean and tight.",
    bestAfterClue: 2,
    whyAfterClue:
      "With good power and good connections there is still no crank, so the starter is the best explanation left on the list. An empty tank would let the engine crank without starting.",
  },
  {
    title: "The suspicious accuracy",
    facts: [
      "A churn model scores 99% on validation and 62% in production.",
      "Validation jumped from 83% to 99% the day a feature called days_since_cancellation_ticket was added.",
      "Nobody has checked whether production users differ from training users.",
    ],
    explanations: [
      "The new feature leaks the label",
      "Production data has drifted away from the training data",
      "The model is too small",
      "The validation split was noisy",
    ],
    best: 0,
    why: "A cancellation ticket tends to exist only once someone is already leaving. A jump to near-perfect the day it was added is what label leakage looks like.",
    clue: "Retrained without that feature, the model scores 83% on validation and still 62% in production. Since the training data was collected, mobile users have gone from 20% to 55% of production.",
    askAfterClue: "Which explanation best accounts for the gap that is left?",
    bestAfterClue: 1,
    whyAfterClue:
      "Leakage explained the inflated validation score, but a gap of 21 points is left without it. A large change in who the users are is now the best explanation. Two problems can be true at once.",
  },
];
