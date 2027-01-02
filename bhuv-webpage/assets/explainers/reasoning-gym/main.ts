import { cssColour, html, svg } from "../../ts/explainer.ts";
import {
  cardPuzzles,
  mysteries,
  sequences,
  type CardPuzzle,
  type Phrase,
  type Sequence,
} from "./content.ts";
import {
  attemptExercises,
  evidenceExercises,
  islandExercises,
  mysterySteps,
  validityExercises,
  type MysteryStep,
} from "./exercises.ts";
import { circlePoints, circleRegions } from "./model.ts";
import {
  exerciseSeries,
  multipleChoice,
  showScore,
  type Frame,
} from "./practice.ts";
import { startRuleGame } from "./rule-game.ts";
import { showComparison, startTriangle } from "./triangle.ts";

const paragraph = (...content: (Node | string)[]) => html("p", {}, ...content);
const bold = (text: string) => html("b", {}, text);
const phrase = (words: Phrase) =>
  words.map((part) => (typeof part === "string" ? part : bold(part.bold)));

/* ---------- The four-card problem ---------- */

function showCards(puzzle: CardPuzzle, frame: Frame): void {
  const picked = new Set<number>();
  let isDone = false;
  const cards = puzzle.cards.map((card) => ({
    ...card,
    button: html(
      "button",
      {
        type: "button",
        "aria-pressed": "false",
        class: puzzle.hasLetters ? "letter" : "",
      },
      card.face,
    ),
    remark: html("span"),
  }));
  const checkButton = html(
    "button",
    { type: "button", class: "main check" },
    "Check",
  );
  const checkRow = html("div", { class: "row" }, checkButton);

  for (const [index, { button }] of cards.entries()) {
    button.addEventListener("click", () => {
      if (isDone) return;
      if (!picked.delete(index)) picked.add(index);
      button.setAttribute("aria-pressed", String(picked.has(index)));
    });
  }

  checkButton.addEventListener("click", () => {
    if (isDone) return;
    if (picked.size === 0) {
      frame.say("Pick at least one card first.");
      return;
    }
    isDone = true;
    for (const { button, remark, mustTurn, note } of cards) {
      button.setAttribute("aria-disabled", "true");
      remark.replaceChildren(
        bold(mustTurn ? "Turn" : "Leave"),
        html("br"),
        note,
      );
    }
    checkRow.style.display = "none";
    const isRight = cards.every(
      ({ mustTurn }, index) => mustTurn === picked.has(index),
    );
    frame.say(isRight ? "Correct." : "Not quite.", ...phrase(puzzle.why));
    frame.finish(isRight);
    // The Check button has gone, so keep the keyboard next to the answer.
    frame.nextButton.focus({ preventScroll: true });
  });

  frame.question.replaceChildren(
    paragraph(bold(puzzle.rule)),
    paragraph(puzzle.about),
  );
  frame.answers.replaceChildren(
    html(
      "div",
      { class: "cards", role: "group", "aria-label": "Cards to turn over" },
      ...cards.map(({ button, remark }) => html("div", {}, button, remark)),
    ),
    checkRow,
  );
}

/* ---------- What comes next? ---------- */

/** A circle with `count` points, every pair joined, and the number of regions under it. */
function circlePicture(count: number, regions: number): HTMLElement {
  const points = circlePoints(count).map(({ x, y }) => ({
    x: x.toFixed(1),
    y: y.toFixed(1),
  }));
  const lines = points.flatMap((from, index) =>
    points.slice(index + 1).map((to) => `M${from.x},${from.y}L${to.x},${to.y}`),
  );
  return html(
    "div",
    {},
    svg(
      "svg",
      { viewBox: "0 0 100 100", "aria-hidden": "true" },
      svg("circle", {
        cx: 50,
        cy: 50,
        r: 44,
        fill: "none",
        stroke: cssColour("ink"),
        "stroke-width": 1.5,
      }),
      ...(lines.length > 0
        ? [
            svg("path", {
              d: lines.join(""),
              stroke: cssColour("red"),
              "stroke-width": 1.2,
            }),
          ]
        : []),
      ...points.map(({ x, y }) =>
        svg("circle", { cx: x, cy: y, r: 3.5, fill: cssColour("ink") }),
      ),
    ),
    String(regions),
  );
}

const circleRow = () =>
  html(
    "div",
    {
      class: "circles",
      role: "img",
      "aria-label":
        "Circles with one to six points joined by lines. They have 1, 2, 4, 8, 16 and 31 regions.",
    },
    ...circleRegions.map((regions, index) => circlePicture(index + 1, regions)),
  );

function trapVerdict(answer: number): string {
  if (answer === 32)
    return "32 is the obvious answer, and right for doubling. It isn't the only one.";
  if (answer === 31) return "31 works, and so does the more obvious 32.";
  return "I had 32 in mind, or 31.";
}

/** Two tries: a hint after the first wrong one, the answer after the second. Only the first is scored. */
function showSequence(sequence: Sequence, frame: Frame): void {
  const { terms, accepted, hint, why, isTrap = false } = sequence;
  let tries = 0;
  let isDone = false;
  const box = html("input", {
    type: "number",
    step: "any",
    "aria-label": "Next number",
  });
  const checkButton = html("button", { class: "main" }, "Check");
  const form = html(
    "form",
    { class: "triple", novalidate: "" },
    box,
    checkButton,
  );

  const explain = (answer: number, isRight: boolean): void => {
    if (!isDone)
      frame.say("Not quite.", `${hint} Have another go, for practice.`);
    else if (isTrap) frame.say(trapVerdict(answer), why);
    else
      frame.say(isRight ? "Correct." : `Not quite. It's ${accepted[0]}.`, why);
  };

  const close = (): void => {
    box.readOnly = true;
    const hadKeyboard = document.activeElement === checkButton;
    checkButton.hidden = true;
    if (hadKeyboard) frame.nextButton.focus({ preventScroll: true });
    if (isTrap) frame.answers.append(circleRow());
  };

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (isDone) return;
    const answer = box.valueAsNumber;
    if (Number.isNaN(answer)) {
      frame.say("Type a number first.");
      return;
    }
    tries += 1;
    const isRight = accepted.includes(answer);
    isDone = isRight || tries === 2;
    explain(answer, isRight);
    if (tries === 1) frame.finish(isRight);
    if (isDone) close();
  });

  frame.question.replaceChildren(
    html("p", { class: "terms" }, `${terms.join(", ")}, ?`),
  );
  frame.answers.replaceChildren(form);
}

/* ---------- Abduction cases ---------- */

const mysteryQuestion = ({ title, facts, clue, ask }: MysteryStep) => [
  html("h4", {}, title),
  html(
    "ul",
    {},
    ...facts.map((fact) => html("li", {}, fact)),
    ...(clue === undefined
      ? []
      : [
          html(
            "li",
            { class: "new", tabindex: -1 },
            html("b", { class: "ca" }, "New clue."),
            ` ${clue}`,
          ),
        ]),
  ),
  html("p", { class: "so" }, ask),
];

/* ---------- The page, from top to bottom ---------- */

startTriangle();
showComparison();
multipleChoice({
  id: "mix",
  group: "mixed",
  exercises: attemptExercises(),
  question: ({ argument }) => [argument],
});
multipleChoice({
  id: "val",
  group: "deduction",
  exercises: validityExercises(),
  question: ({ premises, conclusion }) => [
    ...premises.map((premise) => paragraph(premise)),
    html("p", { class: "so" }, `So: ${conclusion}`),
  ],
});
multipleChoice({
  id: "kk",
  group: "deduction",
  exercises: islandExercises(),
  question: ({ statements }) =>
    statements.map(({ speaker, words }) =>
      paragraph(`${speaker} says: "${words}"`),
    ),
});
exerciseSeries(
  { id: "wason", group: "deduction", exercises: cardPuzzles },
  showCards,
);
startRuleGame();
exerciseSeries(
  { id: "seq", group: "induction", exercises: sequences },
  showSequence,
);
multipleChoice({
  id: "str",
  group: "induction",
  exercises: evidenceExercises(),
  question: ({ first, second }) => [
    paragraph(bold("A."), ` ${first}`),
    paragraph(bold("B."), ` ${second}`),
  ],
});
multipleChoice({
  id: "cases",
  group: "abduction",
  exercises: mysterySteps(),
  question: mysteryQuestion,
  position: ({ caseNumber }) => `Case ${caseNumber} of ${mysteries.length}`,
  isTall: true,
  praise: "Good call.",
  regret: "Not the best fit.",
});
showScore();
