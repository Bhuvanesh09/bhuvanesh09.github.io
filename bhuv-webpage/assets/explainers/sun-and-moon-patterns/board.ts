// A board of real buttons, updated in place so that focus stays put.
import { html } from "../../ts/explainer.ts";
import { drawMark, drawSign, drawSymbol, picture } from "./drawing.ts";
import {
  brokenRules,
  capitalise,
  linksOf,
  wrongCells,
  type Cell,
  type Puzzle,
} from "./model.ts";
import { nextMove, type PatternName } from "./patterns.ts";

/** A puzzle and how far the reader has come with it. */
export interface Attempt {
  puzzle: Puzzle;
  cells: Cell[];
  /** By cell: whether it was right at the last check. */
  marks: Map<number, boolean>;
  /** The cells ringed by a hint. */
  ringed: number[];
  hints: number;
  /** Stays true once the puzzle has been solved. */
  isSolved: boolean;
}

export const startAttempt = (puzzle: Puzzle): Attempt => ({
  puzzle,
  cells: [...puzzle.given],
  marks: new Map(),
  ringed: [],
  hints: 0,
  isSolved: false,
});

interface Message {
  heading: string;
  tone?: "ok" | "no";
  lines: string[];
}

const howToPlay = "Press a cell to go from blank to sun to moon.";
const columns = 6;

function afterPress(cell: Cell | undefined): Cell {
  if (cell === "sun") return "moon";
  return cell === "moon" ? null : "sun";
}

export class Board {
  private readonly place: HTMLElement;
  private readonly message: HTMLElement;
  private attempt: Attempt;
  private buttons: HTMLButtonElement[] = [];
  /** Beside each button, for its tick or cross. */
  private corners: HTMLSpanElement[] = [];

  constructor(place: HTMLElement, message: HTMLElement, attempt: Attempt) {
    this.place = place;
    this.message = message;
    this.attempt = attempt;
    place.addEventListener("click", (event) => {
      const i = this.cellAt(event.target);
      if (i !== undefined) this.press(i);
    });
    place.addEventListener("keydown", (event) => {
      const i = this.cellAt(event.target);
      if (i !== undefined) this.moveFocus(i, event);
    });
    this.show(attempt);
  }

  /** Puts another puzzle on the board. */
  show(attempt: Attempt): void {
    this.attempt = attempt;
    const { cells, puzzle } = attempt;
    this.buttons = cells.map(() =>
      html("button", { type: "button", class: "cell" }),
    );
    this.corners = cells.map(() => html("span"));
    this.place.replaceChildren(
      ...this.buttons.map((button, i) =>
        html(
          "div",
          { class: "sq" },
          button,
          this.corners[i] ?? "",
          ...drawLinks(puzzle, i),
        ),
      ),
    );
    this.draw();
    if (attempt.isSolved) this.clearMessage();
    else this.sayHowToPlay();
  }

  say({ heading, tone, lines }: Message): void {
    this.message.replaceChildren(
      html("b", { class: tone ?? "" }, heading),
      ...lines.flatMap((line, i) => (i === 0 ? [line] : [html("br"), line])),
    );
  }

  /** Marks the cells filled so far and says how it stands. Returns true when the puzzle is solved, and leaves the message to the caller. */
  check(): boolean {
    const { attempt } = this;
    const { cells, puzzle } = attempt;
    const wrong = wrongCells(puzzle, cells);
    const blanks = cells.filter((cell) => cell === null).length;
    this.forgetHints();
    attempt.marks = new Map(
      cells.flatMap((cell, i) =>
        cell && !puzzle.given[i] ? [[i, !wrong.includes(i)]] : [],
      ),
    );
    this.draw();

    if (attempt.marks.size === 0)
      this.say({
        heading: "Nothing to check yet.",
        lines: ["Fill a cell first."],
      });
    else if (wrong.length > 0) this.say(describeMistake(attempt, wrong.length));
    else if (blanks > 0)
      this.say({
        heading: "Right so far.",
        tone: "ok",
        lines: [`${blanks} ${blanks > 1 ? "cells" : "cell"} to go.`],
      });
    else {
      attempt.isSolved = true;
      return true;
    }
    return false;
  }

  /** The first press says where to look. The second gives the move and the reason. */
  hint(order: readonly PatternName[]): void {
    const { attempt } = this;
    const [wrong] = wrongCells(attempt.puzzle, attempt.cells);
    if (wrong !== undefined) {
      this.forgetHints();
      attempt.ringed = [wrong];
      this.draw();
      this.say({
        heading: "Something is off already.",
        lines: [`Look again at ${this.nameCell(wrong, " ").toLowerCase()}.`],
      });
      return;
    }
    const move = nextMove(attempt.puzzle, attempt.cells, order);
    if (!move) {
      this.say({ heading: "The board is full.", lines: ["Press Check."] });
      return;
    }
    attempt.ringed = move.places;
    attempt.hints += 1;
    this.draw();
    if (attempt.hints === 1)
      this.say({
        heading: `Try the ringed ${move.places.length > 1 ? "cells" : "cell"}.`,
        lines: [
          `The pattern is ${move.pattern.toLowerCase()}. Press Hint again for the reason.`,
        ],
      });
    else
      this.say({
        heading: `${move.pattern}.`,
        lines: [capitalise(move.reason)],
      });
  }

  /** Back to the given cells. */
  clear(): void {
    this.attempt.cells = [...this.attempt.puzzle.given];
    this.attempt.marks.clear();
    this.forgetHints();
    this.sayHowToPlay();
    this.draw();
  }

  /** Moves the keyboard to the first cell that the reader can fill. */
  focusFirstBlank(): void {
    const first = this.attempt.puzzle.given.indexOf(null);
    this.buttons[first]?.focus({ preventScroll: true });
  }

  private press(i: number): void {
    const { cells, marks, puzzle } = this.attempt;
    if (puzzle.given[i]) return;
    cells[i] = afterPress(cells[i]);
    marks.delete(i);
    this.forgetHints();
    this.clearMessage();
    this.draw();
  }

  private moveFocus(i: number, event: KeyboardEvent): void {
    const column = i % columns;
    let next: number | undefined;
    if (event.key === "ArrowLeft") next = column > 0 ? i - 1 : undefined;
    else if (event.key === "ArrowRight")
      next = column < columns - 1 ? i + 1 : undefined;
    else if (event.key === "ArrowUp") next = i - columns;
    else if (event.key === "ArrowDown") next = i + columns;
    else return;
    event.preventDefault(); // at the edge too, so the page doesn't scroll
    if (next !== undefined) this.buttons[next]?.focus();
  }

  /** The number of the cell whose button was used. */
  private cellAt(target: EventTarget | null): number | undefined {
    const i = this.buttons.findIndex(
      (button) => target instanceof Node && button.contains(target),
    );
    return i === -1 ? undefined : i;
  }

  private draw(): void {
    const { cells, marks, puzzle, ringed } = this.attempt;
    for (const [i, button] of this.buttons.entries()) {
      const symbol = cells[i];
      const mark = marks.get(i);
      const isGiven = Boolean(puzzle.given[i]);
      const classes = ["cell"];
      if (isGiven) classes.push("given");
      if (mark !== undefined) classes.push(mark ? "good" : "bad");
      if (ringed.includes(i)) classes.push("look");

      button.className = classes.join(" ");
      if (isGiven) button.setAttribute("aria-disabled", "true");
      button.setAttribute("aria-label", this.describeCell(i));
      button.replaceChildren(
        symbol ? picture(40, drawSymbol(symbol)) : picture(40),
      );
      this.corners[i]?.replaceChildren(
        ...(mark === undefined ? [] : [drawMark(mark)]),
      );
    }
  }

  /** "Row 2, cell 3, sun, given, same as row 2 cell 4" */
  private describeCell(i: number): string {
    const { cells, marks, puzzle } = this.attempt;
    const parts = [this.nameCell(i, ", "), cells[i] ?? "blank"];
    if (puzzle.given[i]) parts.push("given");
    const mark = marks.get(i);
    if (mark !== undefined) parts.push(mark ? "right" : "wrong");
    for (const { sign, neighbour } of linksOf(puzzle, i)) {
      const name = this.nameCell(neighbour, " ").toLowerCase();
      parts.push(`${sign === "=" ? "same as" : "opposite of"} ${name}`);
    }
    return parts.join(", ");
  }

  /** "Cell 3", or "Row 2, cell 3" on a grid. */
  private nameCell(i: number, separator: string): string {
    if (this.buttons.length <= columns) return `Cell ${i + 1}`;
    const row = Math.floor(i / columns) + 1;
    return `Row ${row}${separator}cell ${(i % columns) + 1}`;
  }

  private forgetHints(): void {
    this.attempt.ringed = [];
    this.attempt.hints = 0;
  }

  private clearMessage(): void {
    this.message.replaceChildren();
  }

  private sayHowToPlay(): void {
    this.message.replaceChildren(howToPlay);
  }
}

/** The signs to the right of a cell and below it. Its other signs belong to its neighbours. */
function drawLinks(puzzle: Puzzle, i: number): HTMLSpanElement[] {
  return linksOf(puzzle, i).flatMap(({ sign, side }) => {
    if (side !== "right" && side !== "below") return [];
    const direction = side === "right" ? "h" : "v";
    return [
      html("span", { class: `link ${direction}` }, picture(22, drawSign(sign))),
    ];
  });
}

function describeMistake(
  { cells, puzzle }: Attempt,
  wrongCount: number,
): Message {
  const broken = brokenRules(puzzle.lines, cells);
  if (broken.length === 0) {
    const marked = wrongCount > 1 ? "cells as they are" : "cell as it is";
    return {
      heading: "No rule is broken yet, but this can’t be finished.",
      tone: "no",
      lines: [
        `With the marked ${marked}, there is no legal way to fill the rest.`,
      ],
    };
  }
  const more = broken.length - 3;
  return {
    heading:
      broken.length > 1 ? "These break the rules:" : "This breaks a rule:",
    tone: "no",
    lines: [...broken.slice(0, 3), ...(more > 0 ? [`And ${more} more.`] : [])],
  };
}
