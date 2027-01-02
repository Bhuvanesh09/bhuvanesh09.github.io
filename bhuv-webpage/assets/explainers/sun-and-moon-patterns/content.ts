// The seven lessons and the full grid. S is a sun, M a moon, and a dot a blank cell or no sign.
import type { PatternName } from "./patterns.ts";

export interface Lesson {
  name: PatternName | "Combining";
  /** The practice row, and the signs between its cells. */
  row: string;
  signs: string;
  /** The example further down the page. Small letters are forced by the capitals and the signs. */
  strip: string;
  stripSigns: string;
  /** Shown above the practice row, beside the example, and once the row is solved. */
  explanation: string;
  summary: string;
  solved: string;
}

export const lessons: readonly Lesson[] = [
  {
    name: "Doubles",
    row: ".SS.M.",
    signs: ".....",
    strip: ".mSSm.",
    stripSigns: ".....",
    explanation:
      "Two of the same side by side need the other symbol at both ends.",
    summary:
      "Two alike side by side: the cells at both ends are the other symbol.",
    solved:
      "The first pair gave a moon, which made a pair of moons, which gave the last sun.",
  },
  {
    name: "Sandwich",
    row: "S.SM.M",
    signs: ".....",
    strip: ".SmS..",
    stripSigns: ".....",
    explanation:
      "A blank between two of the same must be the other symbol, or it would complete three in a row.",
    summary:
      "Two alike with one blank between them: the blank is the other symbol.",
    solved: "Both blanks were trapped between twins.",
  },
  {
    name: "Count",
    row: "M..M.M",
    signs: ".....",
    strip: "SSmSmm",
    stripSigns: ".....",
    explanation:
      "A row has room for three of each. Once one symbol has all three, everything left is the other.",
    summary: "Three of one symbol placed: every blank is the other.",
    solved: "All three moons were already there, so every blank was a sun.",
  },
  {
    name: "Look ahead",
    row: "S..M.S",
    signs: ".....",
    strip: "M.S.sM",
    stripSigns: ".....",
    explanation:
      "When a symbol has one left to place, try it in a blank and fill the rest with the other. If that makes three in a row, the blank was wrong for it.",
    summary:
      "One left of a symbol: it can’t go where the blanks it leaves would make three in a row.",
    solved:
      "The last sun in cell 2 or cell 5 would have left three moons together. Cell 3 was the only place for it.",
  },
  {
    name: "Equals signs",
    row: ".S...M",
    signs: "...=.",
    strip: ".SmmS.",
    stripSigns: "..=..",
    explanation:
      "Cells joined by = match, so they act as a double before you know what they are. A pair beside a moon can’t be moons.",
    summary:
      "Joined cells match, so a blank pair is the opposite of any symbol next to it.",
    solved:
      "The joined pair had to be suns, and the pair then forced the rest.",
  },
  {
    name: "Crosses",
    row: "SS....",
    signs: "....x",
    strip: "Sm..mS",
    stripSigns: "..x..",
    explanation:
      "Cells joined by × differ, so a blank pair always holds one sun and one moon. Count them before you know which is which.",
    summary:
      "Crossed cells differ, so a blank pair holds one of each and the count can include them.",
    solved:
      "Cells 5 and 6 held the last sun between them, so cells 3 and 4 were moons. Two moons then made cell 5 the sun.",
  },
  {
    name: "Combining",
    row: "....M.",
    signs: "..x.=",
    strip: "msmSSm",
    stripSigns: ".x.=.",
    explanation:
      "One symbol and two signs settle a whole row. Start beside the symbol and see what each new cell allows.",
    summary:
      "Each cell you place can start another pattern. Go back to its neighbours and its count.",
    solved:
      "Equals, doubles, crosses and count, in that order, each opened the next.",
  },
];

/** The signs in a column are read from the top. */
export const fullGrid = {
  rows: ["M.....", "......", "..S.S.", "......", "...MS.", "......"],
  rowSigns: [".....", "=...=", ".....", "x....", "..x..", "....."],
  columnSigns: ["...=.", ".....", "=....", "....x", ".....", "....x"],
} as const;
