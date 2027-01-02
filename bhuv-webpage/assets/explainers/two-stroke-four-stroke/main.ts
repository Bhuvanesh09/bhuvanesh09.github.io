import { animate, onThemeChange, prefersStill } from "../../ts/canvas.ts";
import { buttonGroup, byId, html, onResize } from "../../ts/explainer.ts";
import { drawEngine } from "./drawing.ts";
import { between, clamp, sparksSoFar, wrap, type Engine } from "./model.ts";
import {
  captionAt,
  nextStop,
  timeline,
  type Line,
  type Segment,
} from "./words.ts";

const stage = byId("stage", HTMLElement);
const fourStrokeCanvas = byId("cut4", HTMLCanvasElement);
const twoStrokeCanvas = byId("cut2", HTMLCanvasElement);
const playButton = byId("play", HTMLButtonElement);
const angleSlider = byId("ang", HTMLInputElement);
const rows = byId("rows", HTMLElement);

/** A smooth move to another crank angle. */
interface Glide {
  from: number;
  to: number;
  seconds: number;
  /** How much of it is done, from 0 to 1. */
  done: number;
}

let total = 0; // degrees the cranks have turned since the start
let isPlaying = !prefersStill;
let speed = 70; // degrees a second
let glide: Glide | undefined;

/** Two turns later everything is the same, so this is where both engines are. */
const angleNow = (): number => wrap(total, 720);

const say = (id: string, text: string): void => {
  const element = byId(id, HTMLElement);
  if (element.textContent !== text) element.textContent = text;
};

/* ---------- The timeline ---------- */

const alongTimeline = (angle: number): string => `${(angle / 7.2).toFixed(3)}%`;

function segmentBlock({ from, to, label, shortLabel, look }: Segment): Node {
  const words =
    shortLabel === undefined
      ? [label]
      : [
          html("span", { class: "long" }, label),
          html("span", { class: "short" }, shortLabel),
        ];
  return html(
    "div",
    {
      class: look ? `seg ${look}` : "seg",
      style: `left: ${alongTimeline(from)}; width: ${alongTimeline(to - from)}`,
    },
    ...words,
  );
}

const timelineRow = ({ name, segments, sparks = [] }: Line): Node =>
  html(
    "div",
    { class: "line" },
    html("div", {}, name),
    html(
      "div",
      { class: "track" },
      ...segments.map(segmentBlock),
      ...sparks.map((angle) =>
        html("i", { class: "spark", style: `left: ${alongTimeline(angle)}` }),
      ),
    ),
  );

/** The purple line across all rows. */
const marker = html("i", { id: "head" });

rows.replaceChildren(
  ...timeline.flatMap(({ name, lines }) => [
    html("h3", {}, name),
    ...lines.map(timelineRow),
  ]),
  html("div", { class: "heads" }, marker),
);

/* ---------- Showing the present angle ---------- */

function sparkCount(engine: Engine): string {
  const sparks = sparksSoFar(engine, total);
  return `${sparks} spark${sparks === 1 ? "" : "s"} in ${(total / 360).toFixed(1)} turns`;
}

function render(): void {
  drawEngine("four-stroke", fourStrokeCanvas, total);
  drawEngine("two-stroke", twoStrokeCanvas, total);
  const angle = angleNow();
  const degrees = Math.round(angle);
  const four = captionAt("four-stroke", angle);
  const two = captionAt("two-stroke", angle);
  say("name4", four.name);
  say("text4", four.text);
  say("count4", sparkCount("four-stroke"));
  say("name2", two.name);
  say("text2", two.text);
  say("count2", sparkCount("two-stroke"));
  say("deg", `${degrees}°`);
  angleSlider.value = String(degrees);
  angleSlider.setAttribute(
    "aria-valuetext",
    `${degrees} degrees. Four-stroke: ${four.name}. Two-stroke: ${two.name}`,
  );
  marker.style.left = alongTimeline(angle);
}

/** Tells screen readers where the engines stopped. */
function announce(): void {
  const angle = angleNow();
  const four = captionAt("four-stroke", angle);
  const two = captionAt("two-stroke", angle);
  say(
    "say",
    `Stopped at ${Math.round(angle)} degrees. Four-stroke: ${four.name}. Two-stroke: ${two.name}.`,
  );
}

/* ---------- Moving ---------- */

function setPlaying(shouldPlay: boolean): void {
  isPlaying = shouldPlay;
  glide = undefined;
  playButton.textContent = shouldPlay ? "Pause" : "Play";
}

function glideTo(target: number): void {
  setPlaying(false);
  const to = Math.max(0, target);
  if (prefersStill) {
    total = to;
    render();
    announce();
    return;
  }
  const seconds = clamp(Math.abs(to - total) / 220, 0.25, 1.3);
  glide = { from: total, to, seconds, done: 0 };
}

/** Counts from where a running glide ends, so quick presses add up. */
const step = (direction: "on" | "back"): void =>
  glideTo(nextStop(glide?.to ?? total, direction));

const startOfTimeline = (): number => Math.floor(total / 720) * 720;

/** Jumps to a place on the timeline. */
function scrubTo(angle: number): void {
  setPlaying(false);
  total = startOfTimeline() + clamp(angle, 0, 719.99); // 720 would show the start again
  render();
}

function moveGlide(moving: Glide, seconds: number): void {
  moving.done = clamp(moving.done + seconds / moving.seconds);
  const eased = moving.done ** 2 * (3 - 2 * moving.done); // slow at both ends
  total = between(moving.from, moving.to, eased);
  if (moving.done < 1) return;
  glide = undefined;
  announce();
}

animate(stage, (seconds) => {
  if (glide) moveGlide(glide, seconds);
  else if (isPlaying) total += speed * seconds;
  else return;
  render();
});

/* ---------- Controls ---------- */

playButton.addEventListener("click", () => {
  setPlaying(!isPlaying);
  if (!isPlaying) announce();
});
byId("next", HTMLButtonElement).addEventListener("click", () => step("on"));
byId("prev", HTMLButtonElement).addEventListener("click", () => step("back"));
angleSlider.addEventListener("input", () => scrubTo(angleSlider.valueAsNumber));
buttonGroup(byId("speeds", HTMLElement), (button) => {
  speed = Number(button.dataset.v);
});

for (const button of byId("moments", HTMLElement).querySelectorAll("button")) {
  button.addEventListener("click", () => {
    stage.scrollIntoView({
      behavior: prefersStill ? "auto" : "smooth",
      block: "start",
    });
    glideTo(startOfTimeline() + Number(button.dataset.a));
  });
}

let isDragging = false;
function scrubToPointer(event: PointerEvent): void {
  const track = rows.querySelector(".track")?.getBoundingClientRect();
  if (!track || track.width === 0) return;
  scrubTo(((event.clientX - track.left) / track.width) * 720);
}
rows.addEventListener("pointerdown", (event) => {
  isDragging = true;
  if (event.pointerType === "mouse") rows.setPointerCapture(event.pointerId);
  scrubToPointer(event);
});
rows.addEventListener("pointermove", (event) => {
  if (isDragging) scrubToPointer(event);
});
for (const type of ["pointerup", "pointercancel"])
  rows.addEventListener(type, () => {
    isDragging = false;
  });

setPlaying(isPlaying);
render();
onResize(stage, render);
onThemeChange(render);
void document.fonts.ready.then(render); // the labels may have been drawn in another font
