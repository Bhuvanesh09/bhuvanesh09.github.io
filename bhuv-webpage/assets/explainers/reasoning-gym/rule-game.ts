// The 2-4-6 game: test triples against a hidden rule, then name it.
import { byId, html } from "../../ts/explainer.ts";
import {
  judgeGuess,
  RuleDeck,
  rules,
  type Rule,
  type Trial,
  type Triple,
  type Verdict,
} from "./model.ts";
import { score, scoreAnswer } from "./practice.ts";

const deck = new RuleDeck();
let hidden: Rule;
let trials: Trial[];
let isSolved: boolean;

const firstBox = byId("t1", HTMLInputElement);
const secondBox = byId("t2", HTMLInputElement);
const thirdBox = byId("t3", HTMLInputElement);
const testLine = byId("testSay", HTMLElement);
const ruleList = byId("guess", HTMLSelectElement);
const guessButton = byId("guessGo", HTMLButtonElement);
const newRuleButton = byId("newRule", HTMLButtonElement);
const guessLine = byId("guessSay", HTMLElement);
const guessTally = byId("guessTally", HTMLElement);

/** With spaces that don't break, so a triple stays on one line. */
const tripleText = (triple: Triple): string => triple.join(",\u00a0");

function showTrials(message: string): void {
  const list = (fits: boolean) => {
    const shown = trials
      .filter((trial) => trial.fits === fits)
      .map(({ triple }) => html("span", {}, tripleText(triple)));
    return shown.length > 0 ? shown : ["None yet"];
  };
  byId("fits", HTMLElement).replaceChildren(...list(true));
  byId("misses", HTMLElement).replaceChildren(...list(false));
  testLine.textContent = message;
}

function dealRule(): void {
  hidden = deck.next();
  isSolved = false;
  trials = [{ triple: [2, 4, 6], fits: true }];
  ruleList.value = "";
  guessButton.disabled = false;
  guessLine.replaceChildren();
  guessTally.textContent = "";
}

function testTriple(): void {
  const triple: Triple = [
    firstBox.valueAsNumber,
    secondBox.valueAsNumber,
    thirdBox.valueAsNumber,
  ];
  // An empty box has no number in it.
  if (!triple.every(Number.isFinite)) {
    testLine.textContent = "Fill in all three numbers first.";
    return;
  }
  const name = tripleText(triple);
  const known = trials.find((trial) => tripleText(trial.triple) === name);
  if (known) {
    testLine.textContent = `You already know that ${name} ${known.fits ? "fits" : "doesn't fit"}.`;
    return;
  }
  const fits = hidden.fits(...triple);
  trials.push({ triple, fits });
  const onlyFits = trials.length > 3 && trials.every((trial) => trial.fits);
  const nudge = onlyFits
    ? " Everything fits so far. Try a triple that your favourite rule says should fail."
    : "";
  showTrials(`${name} ${fits ? "fits" : "doesn't fit"}.${nudge}`);
}

/** What to say about a guess: the part in bold, and the rest. */
function explainVerdict(verdict: Verdict): [string, string] {
  switch (verdict.kind) {
    case "proved": {
      const count = trials.length - 1; // 2, 4, 6 was given
      return [
        "Correct",
        `, in ${count} test${count === 1 ? "" : "s"}, and they rule out every other rule on the list.`,
      ];
    }
    case "lucky": {
      const { rivals } = verdict;
      const howMany =
        rivals.length === 1
          ? "One other rule also fits"
          : `${rivals.length} other rules also fit`;
      const names = rivals.map(({ name }) => `"${name.toLowerCase()}"`);
      return [
        "Correct, with some luck.",
        ` ${howMany} everything you know so far: ${names.join(", ")}.`,
      ];
    }
    case "contradicted": {
      const { triple, fits } = verdict.by;
      return [
        "Not it, and your tests already showed that.",
        ` Under that rule ${tripleText(triple)} ${fits ? "shouldn't fit, but it does" : "should fit, but it doesn't"}.`,
      ];
    }
    case "wrong":
      break;
  }
  return [
    "Not it",
    ", though it agrees with every test so far. Find a triple where it and another rule disagree, and test that.",
  ];
}

function guessRule(): void {
  if (isSolved) return;
  const guess = rules.find(({ name }) => name === ruleList.value);
  if (!guess) {
    guessLine.textContent = "Choose a rule from the list first.";
    return;
  }
  const [inBold, rest] = explainVerdict(judgeGuess(guess, hidden, trials));
  const isRight = guess === hidden;
  guessLine.replaceChildren(html("b", {}, inBold), rest);
  guessTally.textContent = scoreAnswer("induction", hidden, isRight);
  if (!isRight) return;
  isSolved = true;
  newRuleButton.focus({ preventScroll: true }); // before the button that has the keyboard is switched off
  guessButton.disabled = true;
}

export function startRuleGame(): void {
  score.addExercises("induction", rules.length);
  ruleList.replaceChildren(
    html("option", { value: "" }, "Choose a rule"),
    ...rules.map(({ name }) => html("option", { value: name }, name)),
  );
  byId("testForm", HTMLFormElement).addEventListener("submit", (event) => {
    event.preventDefault();
    testTriple();
  });
  byId("guessForm", HTMLFormElement).addEventListener("submit", (event) => {
    event.preventDefault();
    guessRule();
  });
  newRuleButton.addEventListener("click", () => {
    dealRule();
    showTrials("New hidden rule. 2, 4, 6 fits it.");
  });
  dealRule();
  showTrials("");
}
