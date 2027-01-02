// Turns the words in content.ts into questions with their choices, in random order where the page wants that.
import {
  attemptKinds,
  attempts,
  evidencePairs,
  islandPuzzles,
  mysteries,
  validities,
  validityArguments,
  type Exercise,
} from "./content.ts";
import { allPairs, possiblePairs, shuffle, type Pair } from "./model.ts";

export interface MultipleChoice extends Exercise {
  choices: readonly string[];
  /** One of the choices. */
  answer: string;
  why: string;
}

export const attemptExercises = () =>
  shuffle(attempts).map((attempt) => ({
    ...attempt,
    choices: attemptKinds,
    answer: attempt.kind,
  }));

export const validityExercises = () =>
  shuffle(validityArguments).map((argument) => ({
    ...argument,
    choices: validities,
    answer: argument.verdict,
  }));

const describe = ({ A, B }: Pair): string => `A ${A}, B ${B}`;

export const islandExercises = () =>
  islandPuzzles.map((puzzle) => {
    const [pair, ...others] = possiblePairs(puzzle.statements);
    if (!pair || others.length > 0)
      throw new Error("A knights and knaves puzzle needs exactly one answer");
    return {
      ...puzzle,
      choices: allPairs.map(describe),
      answer: describe(pair),
    };
  });

export const evidenceExercises = () =>
  // The sides are drawn before the order, for every pair.
  shuffle(
    evidencePairs.map(({ weaker, stronger, why }) => {
      const isWeakerFirst = Math.random() < 0.5;
      return {
        first: isWeakerFirst ? weaker : stronger,
        second: isWeakerFirst ? stronger : weaker,
        choices: ["A is stronger", "B is stronger"],
        answer: isWeakerFirst ? "B is stronger" : "A is stronger",
        why,
      };
    }),
  );

export interface MysteryStep extends MultipleChoice {
  caseNumber: number;
  title: string;
  facts: readonly string[];
  /** Only in the second step of a case. */
  clue?: string;
  ask: string;
}

/** Two steps for each case, with the explanations in the same order in both. */
export const mysterySteps = (): MysteryStep[] =>
  mysteries.flatMap((mystery, index) => {
    const { title, facts, explanations } = mystery;
    const shared = {
      caseNumber: index + 1,
      title,
      facts,
      choices: shuffle(explanations),
    };
    const isLast = index === mysteries.length - 1;
    return [
      {
        ...shared,
        ask: "Which explanation is best?",
        answer: explanations[mystery.best],
        why: mystery.why,
        nextLabel: "Show a new clue",
      },
      {
        ...shared,
        clue: mystery.clue,
        ask: mystery.askAfterClue ?? "Which explanation is best now?",
        answer: explanations[mystery.bestAfterClue],
        why: mystery.whyAfterClue,
        nextLabel: isLast ? "Start again" : "Next case",
      },
    ];
  });
