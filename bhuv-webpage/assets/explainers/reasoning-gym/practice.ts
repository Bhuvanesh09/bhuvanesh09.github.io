// What the exercises share: the score table, the frame that shows one exercise at a time, and multiple choice.
import { byId, html } from "../../ts/explainer.ts";
import type { Exercise } from "./content.ts";
import type { MultipleChoice } from "./exercises.ts";
import { ScoreCard, type Group } from "./model.ts";

type Content = (Node | string)[];

/* ---------- Score ---------- */

export const score = new ScoreCard();

const groupRows: readonly { group: Group; name: string; className: string }[] =
  [
    { group: "mixed", name: "Which kind is it?", className: "" },
    { group: "deduction", name: "Deduction", className: "cd" },
    { group: "induction", name: "Induction", className: "ci" },
    { group: "abduction", name: "Abduction", className: "ca" },
  ];

export function showScore(): void {
  const all = score.overall();
  const heading = (text: string) => html("th", { scope: "col" }, text);
  byId("board", HTMLTableElement).replaceChildren(
    html(
      "thead",
      {},
      html(
        "tr",
        {},
        heading("Exercises"),
        heading("Right first time"),
        heading("Answered"),
      ),
    ),
    html(
      "tbody",
      {},
      ...groupRows.map(({ group, name, className }) => {
        const { total, answered, right } = score.tallies[group];
        return html(
          "tr",
          {},
          html("td", { class: className }, name),
          html("td", {}, String(right)),
          html("td", {}, `${answered} of ${total}`),
        );
      }),
      html(
        "tr",
        {},
        html("th", { scope: "row" }, "All"),
        html("th", {}, String(all.right)),
        html("th", {}, `${all.answered} of ${all.total}`),
      ),
    ),
  );
  byId("boardNote", HTMLElement).textContent =
    all.answered > 0
      ? `Current streak ${score.streak}, best ${score.bestStreak}.`
      : "Nothing answered yet.";
}

/** Scores an answer if it is the first to this exercise, and returns the line to show beside it. */
export function scoreAnswer(
  group: Group,
  exercise: object,
  isRight: boolean,
): string {
  if (!score.record(group, exercise, isRight))
    return "Practice. Only your first answer to this one was scored.";
  showScore();
  const { right, answered } = score.overall();
  return `${right} of ${answered} right first time, streak ${score.streak}`;
}

/* ---------- One exercise at a time ---------- */

/** The places an exercise can fill, and what it can do once it has an answer. */
export interface Frame {
  question: HTMLElement;
  /** Empty this before filling it. */
  answers: HTMLElement;
  nextButton: HTMLButtonElement;
  say: (verdict: string, ...why: Content) => void;
  /** Scores the answer and offers the next exercise. */
  finish: (isRight: boolean) => void;
}

interface Series<T extends Exercise> {
  /** The element to fill. */
  id: string;
  group: Group;
  exercises: readonly T[];
  /** The line above the question, in place of "1 of 12". */
  position?: (exercise: T) => string;
}

export function exerciseSeries<T extends Exercise>(
  { id, group, exercises, position }: Series<T>,
  fill: (exercise: T, frame: Frame) => void,
): void {
  const place = html("p", { class: "note at" });
  const question = html("div", { class: "q", tabindex: -1 });
  const answers = html("div", { class: "body" });
  const feedback = html("div", { class: "fb", "aria-live": "polite" });
  const nextButton = html(
    "button",
    { type: "button", class: "main next" },
    "Next",
  );
  const tally = html("span", { class: "note tally" });
  const end = html("div", { class: "row end" }, nextButton, tally);
  let current = 0;

  function show(): void {
    const exercise = exercises[current];
    if (!exercise) return;
    place.textContent =
      position?.(exercise) ?? `${current + 1} of ${exercises.length}`;
    feedback.replaceChildren();
    end.classList.remove("on");
    fill(exercise, {
      question,
      answers,
      nextButton,
      say: (verdict, ...why) =>
        feedback.replaceChildren(html("b", {}, verdict), " ", ...why),
      finish: (isRight) => {
        const isLast = current === exercises.length - 1;
        tally.textContent = scoreAnswer(group, exercise, isRight);
        nextButton.textContent =
          exercise.nextLabel ?? (isLast ? "Start again" : "Next");
        end.classList.add("on");
      },
    });
  }

  nextButton.addEventListener("click", () => {
    current = (current + 1) % exercises.length;
    show();
    // A new clue is the only part of the question that changed, so start reading there.
    (question.querySelector<HTMLElement>(".new") ?? question).focus();
  });

  score.addExercises(group, exercises.length);
  byId(id, HTMLElement).replaceChildren(
    place,
    question,
    answers,
    feedback,
    end,
  );
  show();
}

/* ---------- Multiple choice ---------- */

interface ChoiceSeries<T extends MultipleChoice> extends Series<T> {
  question: (exercise: T) => Content;
  /** One choice under the other, for long ones. */
  isTall?: boolean;
  praise?: string;
  regret?: string;
}

export function multipleChoice<T extends MultipleChoice>(
  series: ChoiceSeries<T>,
): void {
  const { praise = "Correct.", regret = "Not quite." } = series;

  exerciseSeries(series, (exercise, { question, answers, say, finish }) => {
    let isDone = false;
    const buttons = exercise.choices.map((choice) => ({
      choice,
      button: html("button", { type: "button" }, choice),
    }));

    const choose = (chosen: string): void => {
      if (isDone) return;
      isDone = true;
      const isRight = chosen === exercise.answer;
      for (const { choice, button } of buttons) {
        button.setAttribute("aria-disabled", "true");
        if (choice === exercise.answer) button.classList.add("right");
        if (choice === chosen) {
          button.classList.add("picked");
          const label = isRight ? "your answer, right" : "your answer";
          button.append(" ", html("small", {}, label));
        } else if (choice === exercise.answer) {
          button.append(" ", html("small", {}, "right answer"));
        }
      }
      say(isRight ? praise : regret, exercise.why);
      finish(isRight);
    };

    for (const { choice, button } of buttons)
      button.addEventListener("click", () => choose(choice));
    question.replaceChildren(...series.question(exercise));
    answers.replaceChildren(
      html(
        "div",
        {
          class: series.isTall ? "opts tall" : "opts",
          role: "group",
          "aria-label": "Answers",
        },
        ...buttons.map(({ button }) => button),
      ),
    );
  });
}
