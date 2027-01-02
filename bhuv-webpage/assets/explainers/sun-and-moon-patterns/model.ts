// The rules of the puzzle and its two kinds of board, with nothing about the page.
// checks/explainers/sun-and-moon-patterns.test.ts checks these against a list of every filling.

export type SunOrMoon = "sun" | "moon";
export type Cell = SunOrMoon | null;
/** Between two neighbours: they match, or they differ. */
export type Sign = "=" | "x";

/** The cells of one row or column. */
export const positions: readonly number[] = [0, 1, 2, 3, 4, 5];
const lineLength = positions.length;
const ofEach = lineLength / 2;

/** In this order wherever both are tried. */
export const symbols = ["sun", "moon"] as const;

export const other = (symbol: SunOrMoon): SunOrMoon =>
  symbol === "sun" ? "moon" : "sun";

/* ---------- One line ---------- */

/** How many more of this symbol the line needs. Below zero when it holds too many. */
export const leftToPlace = (
  cells: readonly Cell[],
  symbol: SunOrMoon,
): number => ofEach - cells.filter((cell) => cell === symbol).length;

/** Where the first three alike side by side start, if there are any. */
export const findThreeAlike = (cells: readonly Cell[]): number | undefined =>
  positions
    .slice(0, -2)
    .find(
      (i) => cells[i] && cells[i] === cells[i + 1] && cells[i] === cells[i + 2],
    );

/** True while a blank on either side can still make it true. */
function signHolds(
  sign: Sign | null | undefined,
  before: Cell | undefined,
  after: Cell | undefined,
): boolean {
  if (!sign || !before || !after) return true;
  return (before === after) === (sign === "=");
}

/** Whether the filled cells of a line keep to every rule. */
function isLegal(
  cells: readonly Cell[],
  signs: readonly (Sign | null)[],
): boolean {
  return (
    symbols.every((symbol) => leftToPlace(cells, symbol) >= 0) &&
    findThreeAlike(cells) === undefined &&
    signs.every((sign, i) => signHolds(sign, cells[i], cells[i + 1]))
  );
}

/** The 14 full rows with three of each and no three alike together. */
export const legalRows: readonly SunOrMoon[][] = positions
  .reduce<SunOrMoon[][]>(
    (rows) => rows.flatMap((row) => symbols.map((symbol) => [...row, symbol])),
    [[]],
  )
  .filter((row) => isLegal(row, []));

/* ---------- Puzzles ---------- */

/** A row or column, as places in the puzzle's list of cells. */
export interface Line {
  kind: "row" | "column";
  /** What is said before anything about this line: "Row 2: ". Empty when it is the only one. */
  label: string;
  cells: number[];
  /** The sign after each cell, so one fewer than there are cells. */
  signs: (Sign | null)[];
}

export interface Puzzle {
  /** What the puzzle starts with, row by row. */
  given: Cell[];
  lines: Line[];
  answer: SunOrMoon[];
}

/** Reads "S" for a sun, "M" for a moon and "." for a blank. Small letters are read the same way. */
export const readCells = (text: string): Cell[] =>
  Array.from(text, (letter) => {
    switch (letter.toUpperCase()) {
      case "S":
        return "sun";
      case "M":
        return "moon";
      case ".":
        return null;
      default:
        throw new Error(`"${letter}" in "${text}" is not S, M or .`);
    }
  });

/** Reads "=" and "x", and "." where there is no sign. */
export const readSigns = (text: string): (Sign | null)[] =>
  Array.from(text, (letter) => {
    switch (letter) {
      case "=":
      case "x":
        return letter;
      case ".":
        return null;
      default:
        throw new Error(`"${letter}" in "${text}" is not =, x or .`);
    }
  });

/** What a line of the puzzle holds. Cells not reached yet count as blank. */
export const cellsOf = (line: Line, cells: readonly Cell[]): Cell[] =>
  line.cells.map((place) => cells[place] ?? null);

/** Every legal filling, built row by row, leaving out whatever already breaks a line. */
export function findAnswers(
  given: readonly Cell[],
  lines: readonly Line[],
): SunOrMoon[][] {
  let fillings: SunOrMoon[][] = [[]];
  for (let start = 0; start < given.length; start += lineLength) {
    const fitting = legalRows.filter((row) =>
      row.every((symbol, i) => (given[start + i] ?? symbol) === symbol),
    );
    fillings = fillings
      .flatMap((above) => fitting.map((row) => [...above, ...row]))
      .filter((cells) =>
        lines.every((line) => isLegal(cellsOf(line, cells), line.signs)),
      );
  }
  return fillings;
}

function makePuzzle(given: Cell[], lines: Line[]): Puzzle {
  const [answer] = findAnswers(given, lines);
  if (!answer) throw new Error("This puzzle has no answer");
  return { given, lines, answer };
}

/** A puzzle of one row. */
export const rowPuzzle = (row: string, signs: string): Puzzle =>
  makePuzzle(readCells(row), [
    { kind: "row", label: "", cells: [...positions], signs: readSigns(signs) },
  ]);

/** A puzzle of six rows. The signs in a column are read from the top. */
export const gridPuzzle = (
  rows: readonly string[],
  rowSigns: readonly string[],
  columnSigns: readonly string[],
): Puzzle =>
  makePuzzle(rows.flatMap(readCells), [
    ...rowSigns.map((signs, row): Line => ({
      kind: "row",
      label: `Row ${row + 1}: `,
      cells: positions.map((column) => row * lineLength + column),
      signs: readSigns(signs),
    })),
    ...columnSigns.map((signs, column): Line => ({
      kind: "column",
      label: `Column ${column + 1}: `,
      cells: positions.map((row) => row * lineLength + column),
      signs: readSigns(signs),
    })),
  ]);

/** A sign between a cell and one of its neighbours. */
export interface Link {
  sign: Sign;
  neighbour: number;
  side: "left" | "right" | "above" | "below";
}

/** The signs around one cell. */
export const linksOf = (puzzle: Puzzle, place: number): Link[] =>
  puzzle.lines.flatMap(({ kind, cells, signs }) => {
    const i = cells.indexOf(place);
    const links: Link[] = [];
    if (i === -1) return links;
    const [before, after] = [cells[i - 1], cells[i + 1]];
    const [signBefore, signAfter] = [signs[i - 1], signs[i]];
    if (signAfter && after !== undefined)
      links.push({
        sign: signAfter,
        neighbour: after,
        side: kind === "row" ? "right" : "below",
      });
    if (signBefore && before !== undefined)
      links.push({
        sign: signBefore,
        neighbour: before,
        side: kind === "row" ? "left" : "above",
      });
    return links;
  });

/* ---------- Checking what a reader filled in ---------- */

const numberWords = ["no", "one", "two", "three", "four", "five", "six"];

export const capitalise = (text: string): string =>
  text.charAt(0).toUpperCase() + text.slice(1);

/** "cell 2", or "cells 1, 2 and 3". Readers count from 1. */
export function nameCells(places: readonly number[]): string {
  const numbers = places.map((place) => place + 1);
  const last = numbers.pop();
  return numbers.length === 0
    ? `cell ${last}`
    : `cells ${numbers.join(", ")} and ${last}`;
}

/** The rules that the filled cells break, in words. */
export function brokenRules(
  lines: readonly Line[],
  allCells: readonly Cell[],
): string[] {
  return lines.flatMap((line) => {
    const cells = cellsOf(line, allCells);
    const found: string[] = [];
    const start = findThreeAlike(cells);
    if (start !== undefined)
      found.push(
        `${nameCells([start, start + 1, start + 2])} are three ${cells[start]}s together.`,
      );
    for (const symbol of symbols) {
      const left = leftToPlace(cells, symbol);
      if (left < 0)
        found.push(
          `${numberWords[ofEach - left]} ${symbol}s, and a ${line.kind} holds three.`,
        );
    }
    for (const [i, sign] of line.signs.entries())
      if (!signHolds(sign, cells[i], cells[i + 1]))
        found.push(
          `${nameCells([i, i + 1])} are joined by ${sign === "=" ? "= but differ" : "× but match"}.`,
        );
    return found.map((text) => capitalise(line.label + text));
  });
}

/** The filled cells that differ from the answer. */
export const wrongCells = (puzzle: Puzzle, cells: readonly Cell[]): number[] =>
  puzzle.answer.flatMap((symbol, place) =>
    cells[place] && cells[place] !== symbol ? [place] : [],
  );
