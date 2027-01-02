// The forcing moves. Each pattern looks along one line for cells that the others decide.
import {
  cellsOf,
  findThreeAlike,
  leftToPlace,
  nameCells,
  other,
  positions,
  symbols,
  type Cell,
  type Puzzle,
  type Sign,
  type SunOrMoon,
} from "./model.ts";

/** These cells must hold this symbol, and why. */
interface Forced {
  cells: number[];
  symbol: SunOrMoon;
  why: string;
}

type Find = (
  cells: readonly Cell[],
  signs: readonly (Sign | null)[],
) => Forced | undefined;

const blanksIn = (cells: readonly Cell[]): number[] =>
  positions.filter((i) => cells[i] === null);

const doubles: Find = (cells) => {
  for (const i of positions) {
    const symbol = cells[i];
    if (!symbol || cells[i + 1] !== symbol) continue;
    const ends = [i - 1, i + 2].filter((end) => cells[end] === null);
    if (ends.length > 0)
      return {
        cells: ends,
        symbol: other(symbol),
        why: `${nameCells([i, i + 1])} are both ${symbol}s`,
      };
  }
  return undefined;
};

const sandwich: Find = (cells) => {
  for (const i of blanksIn(cells)) {
    const symbol = cells[i - 1];
    if (symbol && cells[i + 1] === symbol)
      return {
        cells: [i],
        symbol: other(symbol),
        why: `it sits between two ${symbol}s`,
      };
  }
  return undefined;
};

const count: Find = (cells) => {
  const blanks = blanksIn(cells);
  const placed = symbols.find((symbol) => leftToPlace(cells, symbol) === 0);
  if (!placed || blanks.length === 0) return undefined;
  return {
    cells: blanks,
    symbol: other(placed),
    why: `all three ${placed}s are placed`,
  };
};

const lookAhead: Find = (cells) => {
  for (const symbol of symbols) {
    if (leftToPlace(cells, symbol) !== 1) continue;
    for (const tried of blanksIn(cells)) {
      const filled = cells.map(
        (cell, i) => cell ?? (i === tried ? symbol : other(symbol)),
      );
      const start = findThreeAlike(filled);
      if (start !== undefined)
        return {
          cells: [tried],
          symbol: other(symbol),
          why: `the last ${symbol} there would make ${nameCells([start, start + 1, start + 2])} all ${other(symbol)}s`,
        };
    }
  }
  return undefined;
};

const equals: Find = (cells, signs) => {
  for (const i of positions) {
    if (signs[i] !== "=") continue;
    const known = cells[i] ?? cells[i + 1];
    const blanks = [i, i + 1].filter((end) => cells[end] === null);
    if (known && blanks.length === 1)
      return {
        cells: blanks,
        symbol: known,
        why: `it has an equals sign to a ${known}`,
      };
    if (known) continue;
    for (const beside of [i - 1, i + 2]) {
      const symbol = cells[beside];
      if (symbol)
        return {
          cells: blanks,
          symbol: other(symbol),
          why: `they match, and ${nameCells([beside])} beside them is a ${symbol}`,
        };
    }
  }
  return undefined;
};

const crosses: Find = (cells, signs) => {
  for (const i of positions) {
    if (signs[i] !== "x") continue;
    const known = cells[i] ?? cells[i + 1];
    const pair = [i, i + 1];
    const blanks = pair.filter((end) => cells[end] === null);
    if (known && blanks.length === 1)
      return {
        cells: blanks,
        symbol: other(known),
        why: `it has a cross to a ${known}`,
      };
    if (known) continue;
    const others = blanksIn(cells).filter((place) => !pair.includes(place));
    const last = symbols.find((symbol) => leftToPlace(cells, symbol) === 1);
    if (last && others.length > 0)
      return {
        cells: others,
        symbol: other(last),
        why: `${nameCells(pair)} differ, so one of them is the last ${last}`,
      };
  }
  return undefined;
};

export const patterns = {
  Doubles: doubles,
  Sandwich: sandwich,
  Count: count,
  "Look ahead": lookAhead,
  "Equals signs": equals,
  Crosses: crosses,
} satisfies Record<string, Find>;

export type PatternName = keyof typeof patterns;

/** Easiest to see first, look ahead last. */
export const easiestFirst: readonly PatternName[] = [
  "Doubles",
  "Sandwich",
  "Equals signs",
  "Crosses",
  "Count",
  "Look ahead",
];

/** A forced move somewhere in a puzzle, with its reason as a full sentence. */
export interface Move {
  pattern: PatternName;
  places: number[];
  symbol: SunOrMoon;
  reason: string;
}

/** The next forced move, trying the patterns in the given order. */
export function nextMove(
  puzzle: Puzzle,
  allCells: readonly Cell[],
  order: readonly PatternName[],
): Move | undefined {
  for (const pattern of order)
    for (const line of puzzle.lines) {
      const forced = patterns[pattern](cellsOf(line, allCells), line.signs);
      if (!forced) continue;
      const { cells, symbol, why } = forced;
      const must =
        cells.length > 1 ? `must be ${symbol}s` : `must be a ${symbol}`;
      return {
        pattern,
        places: line.cells.filter((_, i) => cells.includes(i)),
        symbol,
        reason: `${line.label}${nameCells(cells)} ${must}, because ${why}.`,
      };
    }
  return undefined;
}
