import { prefersStill } from "../../ts/canvas.ts";
import { byId, html } from "../../ts/explainer.ts";
import { Board, startAttempt } from "./board.ts";
import { fullGrid, lessons } from "./content.ts";
import { drawSign, drawStrip, drawSymbol, picture } from "./drawing.ts";
import { gridPuzzle, rowPuzzle } from "./model.ts";
import { easiestFirst } from "./patterns.ts";

/* ---------- The seven rows ---------- */

const rowCheck = byId("rowCheck", HTMLButtonElement);
const nextButton = byId("next", HTMLButtonElement);

const steps = lessons.map((lesson, i) => ({
  lesson,
  number: i + 1,
  attempt: startAttempt(rowPuzzle(lesson.row, lesson.signs)),
  button: html("button", { type: "button" }, String(i + 1)),
}));
type Step = (typeof steps)[number];

const [firstStep] = steps;
if (!firstStep) throw new Error("There are no lessons");
let current = firstStep;
const rowBoard = new Board(
  byId("rowBoard", HTMLElement),
  byId("rowMsg", HTMLElement),
  current.attempt,
);

const stepAfter = (step: Step): Step | undefined => steps[step.number];

function showProgress(): void {
  for (const { attempt, button, lesson, number } of steps) {
    button.className = attempt.isSolved ? "done" : "";
    if (number === current.number) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
    button.setAttribute(
      "aria-label",
      `${number}, ${lesson.name}${attempt.isSolved ? ", solved" : ""}`,
    );
  }
  // The button to press next is the filled one.
  const { isSolved } = current.attempt;
  nextButton.className = isSolved ? "main" : "";
  rowCheck.className = isSolved ? "" : "main";
  nextButton.textContent = stepAfter(current) ? "Next" : "To the full grid";
}

function showLesson(): void {
  const { attempt, lesson, number } = current;
  byId("stepName", HTMLElement).textContent = `${number}. ${lesson.name}`;
  byId("stepText", HTMLElement).textContent = lesson.explanation;
  if (attempt.isSolved)
    rowBoard.say({ heading: "Solved.", tone: "ok", lines: [lesson.solved] });
  showProgress();
}

function goTo(step: Step): void {
  current = step;
  rowBoard.show(step.attempt);
  showLesson();
}

for (const step of steps)
  step.button.addEventListener("click", () => goTo(step));
byId("steps", HTMLElement).replaceChildren(...steps.map((step) => step.button));

rowCheck.addEventListener("click", () => {
  if (!rowBoard.check()) return;
  showProgress();
  const count = steps.filter((step) => step.attempt.isSolved).length;
  const progress =
    count < steps.length
      ? `${count} of 7 solved.`
      : "All seven solved. The full grid uses them together.";
  rowBoard.say({
    heading: "Right.",
    tone: "ok",
    lines: [`${current.lesson.solved} ${progress}`],
  });
});
byId("rowHint", HTMLButtonElement).addEventListener("click", () => {
  const { name } = current.lesson;
  // The pattern being taught comes first, where it fits.
  rowBoard.hint(name === "Combining" ? easiestFirst : [name, ...easiestFirst]);
});
byId("rowClear", HTMLButtonElement).addEventListener("click", () =>
  rowBoard.clear(),
);

/* ---------- The full grid ---------- */

const gridPlace = byId("gridBoard", HTMLElement);
const gridBoard = new Board(
  gridPlace,
  byId("gridMsg", HTMLElement),
  startAttempt(
    gridPuzzle(fullGrid.rows, fullGrid.rowSigns, fullGrid.columnSigns),
  ),
);

byId("gridCheck", HTMLButtonElement).addEventListener("click", () => {
  if (gridBoard.check())
    gridBoard.say({
      heading: "Solved.",
      tone: "ok",
      lines: [
        "Every row and column has three of each, no three touch, and all eight signs hold.",
      ],
    });
});
byId("gridHint", HTMLButtonElement).addEventListener("click", () =>
  gridBoard.hint(easiestFirst),
);
byId("gridClear", HTMLButtonElement).addEventListener("click", () =>
  gridBoard.clear(),
);

nextButton.addEventListener("click", () => {
  const next = stepAfter(current);
  if (next) {
    goTo(next);
    return;
  }
  gridPlace.scrollIntoView({
    block: "center",
    behavior: prefersStill ? "auto" : "smooth",
  });
  gridBoard.focusFirstBlank();
});

/* ---------- The key and the seven examples ---------- */

byId("key", HTMLElement).replaceChildren(
  html("span", {}, picture(40, drawSymbol("sun")), "sun"),
  html("span", {}, picture(40, drawSymbol("moon")), "moon"),
  html("span", {}, picture(22, drawSign("=")), "same"),
  html("span", {}, picture(22, drawSign("x")), "opposite"),
);
byId("seven", HTMLOListElement).replaceChildren(
  ...lessons.map((lesson, i) =>
    html(
      "li",
      {},
      drawStrip(lesson),
      html(
        "p",
        {},
        html("b", {}, `${i + 1}. ${lesson.name}.`),
        ` ${lesson.summary}`,
      ),
    ),
  ),
);
showLesson();
