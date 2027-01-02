// The captions, the timeline and the places where Step stops, as data.
import {
  cycle,
  exhaustPort,
  exhaustValve,
  intakeValve,
  reedValve,
  sparkAngle,
  transferPort,
  wrap,
  type Engine,
  type Opening,
} from "./model.ts";

/* ---------- Captions ---------- */

export interface Caption {
  /** The crank angle where the next caption takes over. */
  until: number;
  name: string;
  text: string;
}

export const captions: Record<Engine, readonly Caption[]> = {
  "four-stroke": [
    {
      until: 30,
      name: "Intake, valves overlapping",
      text: "Both valves are open for a moment. The exhaust valve is still closing as the intake valve starts to open.",
    },
    {
      until: 180,
      name: "Intake stroke",
      text: "The piston falls and draws fresh fuel and air in past the open intake valve.",
    },
    {
      until: 225,
      name: "Compression, intake still open",
      text: "The piston has turned upward, but the intake valve is still open. Incoming gas keeps flowing in by its own inertia.",
    },
    {
      until: 340,
      name: "Compression stroke",
      text: "Both valves are shut. The rising piston squeezes the mixture into the top of the cylinder.",
    },
    {
      until: 360,
      name: "Spark",
      text: "The plug fires just before the top, so the flame has time to spread.",
    },
    {
      until: 480,
      name: "Power stroke",
      text: "Burning gas drives the piston down. This is the only one of the four strokes that makes power.",
    },
    {
      until: 540,
      name: "Power, exhaust valve opening",
      text: "The exhaust valve opens before the bottom, and the remaining pressure starts to push burnt gas out.",
    },
    {
      until: 710,
      name: "Exhaust stroke",
      text: "The rising piston pushes the burnt gas out. This stroke makes no power.",
    },
    {
      until: 720,
      name: "Exhaust, valves overlapping",
      text: "The intake valve starts to open before the exhaust valve has shut.",
    },
  ],
  "two-stroke": [
    {
      until: 90,
      name: "Power, with the crankcase squeezed",
      text: "Burning gas drives the piston down. At the same time its underside squeezes the fresh mixture waiting in the crankcase.",
    },
    {
      until: 117,
      name: "Exhaust port opens first",
      text: "The piston uncovers the higher port. Pressure drops before the fresh mixture is let in.",
    },
    {
      until: 243,
      name: "Transfer sweep",
      text: "Fresh mixture shoots up from the crankcase and sweeps burnt gas out. Both ports are open, so some fuel escapes unburnt.",
    },
    {
      until: 270,
      name: "Exhaust port still open",
      text: "The transfer port is covered, but the exhaust port is not. The rising piston can push some fresh mixture out.",
    },
    {
      until: 340,
      name: "Compression, with the crankcase refilling",
      text: "Both ports are covered. The piston squeezes the mixture above it while drawing more in below, through the reed valve.",
    },
    {
      until: 360,
      name: "Spark",
      text: "The plug fires just before the top, as it does on every turn.",
    },
  ],
};

export function captionAt(engine: Engine, angle: number): Caption {
  const inCycle = wrap(angle, cycle[engine]);
  const caption = captions[engine].find(({ until }) => inCycle < until);
  if (!caption) throw new Error(`No ${engine} caption at ${inCycle} degrees`);
  return caption;
}

/* ---------- Step and Back ---------- */

/** Where Step and Back stop in two turns. */
export const stops = [10, 60, 104, 180, 256, 345, 420, 464, 510, 620, 702];

/** The next stop after the total crank angle `from`, or the one before it. Nothing comes before 0. */
export function nextStop(from: number, direction: "on" | "back"): number {
  const start = Math.floor(from / 720) * 720;
  const nearby = [-720, 0, 720]
    .flatMap((turns) => stops.map((stop) => start + turns + stop))
    .filter((stop) => stop >= 0);
  const found =
    direction === "on"
      ? nearby.find((stop) => stop > from + 0.5)
      : nearby.findLast((stop) => stop < from - 0.5);
  return found ?? 0;
}

/* ---------- Timeline of two turns, from the same timing as the drawings ---------- */

export interface Segment {
  from: number;
  to: number;
  label: string;
  /** Takes the label's place on a narrow screen. */
  shortLabel?: string;
  look?: "comp" | "power" | "fresh" | "burnt";
}
export interface Line {
  name: string;
  segments: readonly Segment[];
  sparks?: readonly number[];
}

const inBothTurns = (
  segments: (turnStart: number) => readonly Segment[],
): Segment[] => [0, 360].flatMap(segments);

const openIn = (port: Opening, look: "fresh" | "burnt"): readonly Segment[] =>
  inBothTurns((start) => [
    { from: start + port.opens, to: start + port.shuts, label: "open", look },
  ]);

const fourStrokeLines: readonly Line[] = [
  {
    name: "Stroke",
    segments: [
      { from: 0, to: 180, label: "Intake" },
      { from: 180, to: 360, label: "Compression", look: "comp" },
      { from: 360, to: 540, label: "Power", look: "power" },
      { from: 540, to: 720, label: "Exhaust" },
    ],
    sparks: [sparkAngle],
  },
  {
    name: "Intake valve",
    segments: [
      { from: 0, to: intakeValve.shuts, label: "open", look: "fresh" },
      { from: 720 + intakeValve.opens, to: 720, label: "", look: "fresh" },
    ],
  },
  {
    name: "Exhaust valve",
    segments: [
      { from: 0, to: exhaustValve.shuts - 720, label: "", look: "burnt" },
      { from: exhaustValve.opens, to: 720, label: "open", look: "burnt" },
    ],
  },
];

const twoStrokeLines: readonly Line[] = [
  {
    name: "Above the piston",
    segments: inBothTurns((start) => [
      {
        from: start,
        to: start + exhaustPort.opens,
        label: "Power",
        look: "power",
      },
      {
        from: start + exhaustPort.opens,
        to: start + exhaustPort.shuts,
        label: "Gas exchange",
      },
      {
        from: start + exhaustPort.shuts,
        to: start + 360,
        label: "Compression",
        shortLabel: "Comp",
        look: "comp",
      },
    ]),
    sparks: [sparkAngle, sparkAngle + 360],
  },
  { name: "Exhaust port", segments: openIn(exhaustPort, "burnt") },
  { name: "Transfer port", segments: openIn(transferPort, "fresh") },
  {
    name: "Reed valve",
    segments: [
      { from: 0, to: reedValve.shuts - 360, label: "", look: "fresh" },
      {
        from: reedValve.opens,
        to: reedValve.shuts,
        label: "open",
        look: "fresh",
      },
      { from: reedValve.opens + 360, to: 720, label: "open", look: "fresh" },
    ],
  },
];

export const timeline = [
  { name: "Four-stroke", lines: fourStrokeLines },
  { name: "Two-stroke", lines: twoStrokeLines },
] as const;
