import {
  animate,
  fitCanvas,
  onThemeChange,
  prefersStill,
  type Surface,
} from "../../ts/canvas.ts";
import { byId, html, onResize } from "../../ts/explainer.ts";
import {
  drawDesks,
  forgetNews,
  forgetPlaces,
  viewOf,
  type DeskView,
} from "./desks.ts";
import {
  longRun,
  longRunValue,
  openDesk,
  runUntil,
  tasksAhead,
  timeCounted,
  verdict,
} from "./model.ts";
import { drawValueChart } from "./value-chart.ts";

const steadyBooking = 80; // the desk that yours is compared with
const taskLengthsPerSecond = 2.4; // at speed 1×
const nextSpeed = { 1: 3, 3: 8, 8: 1 } as const;

let booked = 98;
let worth = 13;
let speed: keyof typeof nextSpeed = 1;
let isPlaying = !prefersStill;

let surface: Surface | undefined; // set when the page first reports the canvas's size
let steady = viewOf(openDesk(steadyBooking));
let yours = viewOf(openDesk(booked));

const percent = (share: number): string => `${Math.round(share * 100)}%`;
const say = (id: string, value: string | number): void => {
  byId(id, HTMLElement).textContent = String(value);
};

/* ---------- The live desks ---------- */

function draw(seconds: number): void {
  if (surface) drawDesks(surface, steady, yours, { seconds, speed });
}

function showScores(): void {
  const whole = (value: number) => value.toLocaleString("en-GB");
  say("clock", whole(Math.floor(timeCounted(steady.desk))));
  const show = (column: "A" | "B", { desk }: DeskView) => {
    say(`caught${column}`, desk.caught);
    say(`stale${column}`, desk.stale);
    say(`done${column}`, whole(desk.routineDone));
    say(`hit${column}`, desk.caught);
    say(`miss${column}`, desk.stale);
    say(`wait${column}`, desk.queue.length);
  };
  show("A", steady);
  show("B", yours);
}

function restart(): void {
  steady = viewOf(openDesk(steadyBooking));
  yours = viewOf(openDesk(booked));
  showScores();
  draw(0);
}

function skipAhead(): void {
  for (const view of [steady, yours]) {
    runUntil(view.desk, view.desk.clock + 1000);
    forgetNews(view);
    forgetPlaces(view);
  }
  showScores();
  draw(0);
}

function frame(seconds: number): void {
  if (isPlaying) {
    const time = steady.desk.clock + seconds * taskLengthsPerSecond * speed;
    runUntil(steady.desk, time);
    runUntil(yours.desk, time);
    showScores();
  }
  draw(seconds);
}

/* ---------- The long run ---------- */

/** One dot for each task ahead of a new one. */
function showTasksAhead(): void {
  byId("ahead", HTMLElement).replaceChildren(
    ...[50, 80, 90, 98].map((booking) => {
      const count = Math.round(tasksAhead(booking));
      const dots = Array.from({ length: count }, () => html("i"));
      return html(
        "div",
        {},
        html("span", {}, html("b", {}, String(count)), ` at ${booking}%`),
        html("span", { "aria-hidden": "true" }, ...dots),
      );
    }),
  );
}

const drawChart = (): void =>
  drawValueChart(byId("total", SVGSVGElement), booked, worth);

const bookedSliders = [
  byId("rho", HTMLInputElement),
  byId("rho2", HTMLInputElement),
];
const worthSlider = byId("worth", HTMLInputElement);

function update(): void {
  for (const id of ["rhoLab", "rhoLab2", "youHead", "youHead2", "youTag"])
    say(id, `${booked}%`);
  for (const slider of bookedSliders) slider.value = String(booked);
  say("worthLab", worth);

  const { caught, routine, free } = longRun(booked);
  say("lrCaught", percent(caught));
  say("lrRoutine", routine.toFixed(2));
  say("lrFree", percent(free));
  say("lrTotalA", longRunValue(steadyBooking, worth).toFixed(2));
  say("lrTotal", longRunValue(booked, worth).toFixed(2));
  say("verdict", verdict(booked, worth));
  drawChart();
}

/* ---------- Controls ---------- */

for (const slider of bookedSliders)
  slider.addEventListener("input", () => {
    booked = slider.valueAsNumber;
    update();
    restart();
  });
worthSlider.addEventListener("input", () => {
  worth = worthSlider.valueAsNumber;
  update();
});

const playButton = byId("play", HTMLButtonElement);
const showPlayLabel = (): void => {
  playButton.textContent = isPlaying ? "Pause" : "Play";
};
playButton.addEventListener("click", () => {
  isPlaying = !isPlaying;
  showPlayLabel();
});

const speedButton = byId("speed", HTMLButtonElement);
speedButton.addEventListener("click", () => {
  speed = nextSpeed[speed];
  speedButton.textContent = `Speed ${speed}×`;
  speedButton.setAttribute("aria-pressed", String(speed > 1));
});
byId("skip", HTMLButtonElement).addEventListener("click", skipAhead);
byId("again", HTMLButtonElement).addEventListener("click", restart);

showTasksAhead();
showPlayLabel();
update();
showScores();

const deskBox = byId("deskBox", HTMLElement);
const canvas = byId("desks", HTMLCanvasElement);
onResize(deskBox, () => {
  surface = fitCanvas(canvas);
  forgetPlaces(steady);
  forgetPlaces(yours);
  draw(0);
});
onResize(byId("totalBox", HTMLElement), drawChart);
onThemeChange(() => draw(0));
void document.fonts.ready.then(() => draw(0)); // again, once the font for the labels is in
animate(deskBox, frame);
