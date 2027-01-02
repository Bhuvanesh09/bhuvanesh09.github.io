import assert from "node:assert/strict";
import { test } from "node:test";
import { fullGrid, lessons } from "../../bhuv-webpage/assets/explainers/sun-and-moon-patterns/content.ts";
import {
  brokenRules,
  findAnswers,
  gridPuzzle,
  legalRows,
  linksOf,
  readCells,
  readSigns,
  rowPuzzle,
  wrongCells,
  type Cell,
  type Line,
  type Puzzle,
} from "../../bhuv-webpage/assets/explainers/sun-and-moon-patterns/model.ts";
import { easiestFirst, nextMove, patterns, type PatternName } from "../../bhuv-webpage/assets/explainers/sun-and-moon-patterns/patterns.ts";

/* ---------- The same rules written a second way, on plain text: S, M and . ---------- */

const words = (letters: string, length: number): string[] =>
  length === 0 ? [""] : words(letters, length - 1).flatMap((start) => Array.from(letters, (letter) => start + letter));
const everyRow = words("SM", 6);
const isLegalRow = (row: string): boolean => row.replaceAll("M", "").length === 3 && !/SSS|MMM/.test(row);
const everyLegalRow = everyRow.filter(isLegalRow);

/** True when a full line has the letters in `clues` (small ones are ignored) and obeys the signs. */
const fits = (line: string, clues: string, signs: string): boolean =>
  Array.from(clues).every((clue, i) => !/[SM]/.test(clue) || clue === line[i]) &&
  Array.from(signs).every((sign, i) => sign === "." || (line[i] === line[i + 1]) === (sign === "="));

/** All grids with six legal rows and six legal columns, as six rows of text each. */
function everyLegalGrid(): string[][] {
  const found: string[][] = [];
  const addRow = (above: string[]): void => {
    if (above.length === 6) {
      if (columnsOf(above).every(isLegalRow)) found.push(above);
      return;
    }
    for (const row of everyLegalRow) {
      const rows = [...above, row];
      if (columnsOf(rows).every((column) => !/SSS|MMM|S.*S.*S.*S|M.*M.*M.*M/.test(column))) addRow(rows);
    }
  };
  addRow([]);
  return found;
}
const columnsOf = (rows: readonly string[]): string[] => [0, 1, 2, 3, 4, 5].map((column) => rows.map((row) => row[column]).join(""));
const legalGrids = everyLegalGrid();

const asText = (cells: readonly Cell[]): string => cells.map((cell) => (cell === null ? "." : cell === "sun" ? "S" : "M")).join("");
const count = (texts: readonly string[], letters: RegExp): number => texts.join("").match(letters)?.length ?? 0;
const grid = gridPuzzle(fullGrid.rows, fullGrid.rowSigns, fullGrid.columnSigns);

/** Plays the hints until none is left. */
function followHints(puzzle: Puzzle, order: readonly PatternName[]): { used: PatternName[]; cells: Cell[] } {
  const cells = [...puzzle.given];
  const used: PatternName[] = [];
  for (let move = nextMove(puzzle, cells, order); move; move = nextMove(puzzle, cells, order)) {
    used.push(move.pattern);
    for (const place of move.places) {
      assert.equal(cells[place], null, "a hint only fills blanks");
      cells[place] = move.symbol;
    }
  }
  return { used, cells };
}
const orderFor = (name: PatternName | "Combining"): readonly PatternName[] =>
  name === "Combining" ? easiestFirst : [name, ...easiestFirst];

/* ---------- Counts and answers ---------- */

test("six cells can be filled in 64 ways and 14 of them are legal, as the text says", () => {
  assert.equal(everyRow.length, 64);
  assert.equal(everyLegalRow.length, 14);
  assert.deepEqual(legalRows.map(asText).toSorted(), everyLegalRow.toSorted());
});

test("there are 11,222 legal grids, as the text says, and the page's own search finds as many", () => {
  assert.equal(legalGrids.length, 11_222);
  const linesWithoutSigns = grid.lines.map((line) => ({ ...line, signs: [] }));
  assert.equal(findAnswers(Array<Cell>(36).fill(null), linesWithoutSigns).length, 11_222);
});

test("each practice row has exactly one answer, and the page has it", () => {
  for (const { name, row, signs } of lessons) {
    const answers = everyLegalRow.filter((line) => fits(line, row, signs));
    assert.deepEqual(answers, [asText(rowPuzzle(row, signs).answer)], name);
  }
});

test("the full grid has exactly one answer among all 11,222, and the page has it", () => {
  const answers = legalGrids.filter(
    (rows) =>
      rows.every((row, i) => fits(row, fullGrid.rows[i] ?? "", fullGrid.rowSigns[i] ?? "")) &&
      columnsOf(rows).every((column, i) => fits(column, "", fullGrid.columnSigns[i] ?? "")),
  );
  assert.deepEqual(
    answers.map((rows) => rows.join("")),
    [asText(grid.answer)],
  );
});

test("the clues are as many as the text says", () => {
  assert.equal(count(fullGrid.rows, /[SM]/g), 5, "five symbols in the grid");
  assert.equal(count([...fullGrid.rowSigns, ...fullGrid.columnSigns], /[=x]/g), 8, "eight signs in the grid");
  const signsPerRow = lessons.map(({ signs }) => count([signs], /[=x]/g));
  assert.deepEqual(signsPerRow, [0, 0, 0, 0, 1, 1, 2], "the first four need no signs, the last has two");
  assert.equal(count([lessons.at(-1)?.row ?? ""], /[SM]/g), 1, "one symbol in the last row");
});

test("two equals signs back to back leave a line with no legal filling, and other signs side by side can have one", () => {
  const hasAnswer = (signs: string) => everyLegalRow.some((line) => fits(line, "", signs));
  const everySigns = words(".=x", 5);
  for (const signs of everySigns.filter((text) => text.includes("=="))) assert.ok(!hasAnswer(signs), signs);
  for (const pair of ["xx", "=x", "x="]) assert.ok(everySigns.some((signs) => signs.includes(pair) && hasAnswer(signs)));
});

/* ---------- The patterns ---------- */

test("in each of the seven strips the ringed cells are forced by the rest", () => {
  for (const { name, strip, stripSigns } of lessons) {
    const fitting = everyLegalRow.filter((line) => fits(line, strip, stripSigns));
    assert.ok(fitting.length > 0 && /[sm]/.test(strip), name);
    for (const line of fitting) assert.ok(fits(line, strip.toUpperCase(), stripSigns), `${name}: ${line} fits too`);
  }
});

test("whatever a pattern names is blank and forced, on every line that can still be finished, with every set of signs", () => {
  const lines = words(".SM", 6).map((clues) => ({ clues, cells: readCells(clues) }));
  const seen = new Set<string>();
  for (const signText of words(".=x", 5)) {
    const signs = readSigns(signText);
    const legal = everyLegalRow.filter((line) => fits(line, "", signText));
    for (const { clues, cells } of lines) {
      const fitting = legal.filter((line) => fits(line, clues, ""));
      if (fitting.length === 0) continue;
      for (const [name, find] of Object.entries(patterns)) {
        const forced = find(cells, signs);
        if (!forced) continue;
        seen.add(name);
        const letter = forced.symbol === "sun" ? "S" : "M";
        const isForced = forced.cells.every((i) => clues[i] === "." && fitting.every((line) => line[i] === letter));
        assert.ok(isForced && forced.cells.length > 0, `${name} on ${clues} with ${signText}`);
      }
    }
  }
  assert.equal(seen.size, 6, "every pattern was found somewhere");
});

test("look ahead gives a true reason on every line where it is the only pattern left", () => {
  let found = 0;
  for (const clues of words(".SM", 6)) {
    if (!everyLegalRow.some((line) => fits(line, clues, ""))) continue;
    const cells = readCells(clues);
    const names = easiestFirst.filter((name) => patterns[name](cells, []));
    if (names[0] !== "Look ahead") continue;
    const reason = patterns["Look ahead"](cells, []);
    const [, last, first, all] = /^the last (sun|moon) there would make cells (\d), .* all (sun|moon)s$/.exec(reason?.why ?? "") ?? [];
    assert.ok(reason && last && first && all && last !== all);
    const [tried, rest] = last === "sun" ? ["S", "M"] : ["M", "S"];
    const filled = Array.from(clues, (clue, i) => (clue === "." ? (reason.cells.includes(i) ? tried : rest) : clue)).join("");
    assert.equal(filled.slice(Number(first) - 1, Number(first) + 2), rest.repeat(3), clues);
    found += 1;
  }
  assert.ok(found > 0);
});

test("the patterns alone finish the grid and every row, without guessing", () => {
  assert.deepEqual(followHints(grid, easiestFirst).cells, grid.answer);
  for (const { name, row, signs } of lessons) {
    const puzzle = rowPuzzle(row, signs);
    assert.deepEqual(followHints(puzzle, orderFor(name)).cells, puzzle.answer, name);
  }
});

test("a hint is ready from any half-filled grid that is right so far, so it never calls one full", () => {
  let state = 1;
  const isFilled = () => (state = (state * 48271) % 2147483647) % 3 === 0;
  for (let trial = 0; trial < 500; trial += 1) {
    const cells = grid.answer.map((symbol, i) => (isFilled() ? symbol : (grid.given[i] ?? null)));
    const move = nextMove(grid, cells, easiestFirst);
    assert.ok(move, asText(cells));
    for (const place of move.places) assert.equal(grid.answer[place], move.symbol, move.reason);
  }
});

test("each row opens with the patterns that the text under it, once solved, tells in order", () => {
  const told: Record<string, PatternName[]> = {
    Doubles: ["Doubles", "Doubles"], // "The first pair gave a moon, which made a pair of moons, which gave the last sun."
    Sandwich: ["Sandwich", "Sandwich"], // "Both blanks were trapped between twins."
    Count: ["Count"], // "every blank was a sun"
    "Look ahead": ["Look ahead", "Look ahead"], // "The last sun in cell 2 or cell 5 would have left three moons together."
    "Equals signs": ["Equals signs"], // "The joined pair had to be suns"
    Crosses: ["Crosses", "Doubles"], // "so cells 3 and 4 were moons. Two moons then made cell 5 the sun."
    Combining: ["Equals signs", "Doubles", "Crosses", "Count"], // "in that order, each opened the next"
  };
  for (const { name, row, signs } of lessons) {
    const { used } = followHints(rowPuzzle(row, signs), orderFor(name));
    const expected = told[name];
    assert.ok(expected);
    assert.deepEqual(used.slice(0, expected.length), expected, name);
  }
});

test("a hint says which cells, which symbol and why", () => {
  const hint = (row: string, signs: string, pattern: PatternName) => {
    const puzzle = rowPuzzle(row, signs);
    return nextMove(puzzle, puzzle.given, [pattern])?.reason;
  };
  assert.equal(hint(".SS.M.", ".....", "Doubles"), "cells 1 and 4 must be moons, because cells 2 and 3 are both suns.");
  assert.equal(
    hint("S..M.S", ".....", "Look ahead"),
    "cell 2 must be a moon, because the last sun there would make cells 3, 4 and 5 all moons.",
  );
  assert.equal(
    hint(".S...M", "...=.", "Equals signs"),
    "cells 4 and 5 must be suns, because they match, and cell 6 beside them is a moon.",
  );
});

/* ---------- Checking a reader's answer ---------- */

test("a line, full or not, is said to break a rule exactly when its filled cells do", () => {
  const [line] = grid.lines;
  assert.ok(line);
  const clashes: Record<string, string[]> = { "=": ["SM", "MS"], x: ["SS", "MM"], ".": [] };
  const partLines = words(".SM", 6).map((text) => ({
    text,
    cells: readCells(text),
    isBroken: /SSS|MMM|S.*S.*S.*S|M.*M.*M.*M/.test(text),
  }));
  for (const signText of words(".=x", 5)) {
    const lines: Line[] = [{ ...line, signs: readSigns(signText) }];
    for (const { text, cells, isBroken } of partLines) {
      const clash = Array.from(signText).some((sign, i) => clashes[sign]?.includes(text.slice(i, i + 2)));
      assert.equal(brokenRules(lines, cells).length > 0, isBroken || clash, `${text} with ${signText}`);
    }
  }
});

test("each broken rule is named, with the line it is in", () => {
  const row = rowPuzzle(".S...M", "...=.");
  assert.deepEqual(brokenRules(row.lines, readCells("SSSSM.")), [
    "Cells 1, 2 and 3 are three suns together.",
    "Four suns, and a row holds three.",
    "Cells 4 and 5 are joined by = but differ.",
  ]);
  const cells = [...grid.given];
  cells[12] = cells[18] = cells[24] = "moon"; // the first column, which starts with a moon, in rows 3 to 5
  assert.deepEqual(brokenRules(grid.lines, cells), [
    "Column 1: cells 3, 4 and 5 are three moons together.",
    "Column 1: four moons, and a column holds three.",
  ]);
});

test("only filled cells that differ from the answer count as wrong", () => {
  const puzzle = rowPuzzle("M..M.M", "....."); // the answer is MSSMSM: three moons are given
  assert.deepEqual(wrongCells(puzzle, readCells("MSMM.M")), [2]);
  assert.deepEqual(wrongCells(puzzle, readCells("MSSMSM")), []);
});

test("every sign of the grid is told from both of its cells", () => {
  const links = grid.given.map((_, place) => linksOf(grid, place));
  assert.equal(links.flat().length, 16); // eight signs, two cells each
  for (const [place, around] of links.entries())
    for (const { sign, neighbour } of around) assert.ok(links[neighbour]?.some((back) => back.neighbour === place && back.sign === sign));
  // Row 2 is "=...=", so its first cell matches the second. Column 1 has its = between rows 4 and 5.
  assert.deepEqual(linksOf(grid, 6), [{ sign: "=", neighbour: 7, side: "right" }]);
  assert.deepEqual(linksOf(grid, 24), [{ sign: "=", neighbour: 18, side: "above" }]);
});
