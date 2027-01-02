import { animate, onThemeChange, prefersStill } from "../../ts/canvas.ts";
import { byId, onResize } from "../../ts/explainer.ts";
import { draw } from "./drawing.ts";
import {
  advance,
  newRide,
  settingNames,
  setups,
  type Settings,
} from "./model.ts";
import {
  distanceFromStart,
  floorName,
  offsetName,
  signed,
  verdict,
} from "./words.ts";

/** With reduced motion the picture jumps ahead to a rolling car, this many seconds in. */
const stillAt = 8.2;
const slowMotion = 0.2;

let settings: Settings = { ...setups.usual };
let ride = newRide();
let isPlaying = !prefersStill;
let isSlow = false;

const say = (id: string, text: string): void => {
  byId(id, HTMLElement).textContent = text;
};

const redraw = (): void => draw(ride, settings);

/* ---------- Numbers and words ---------- */

const showDistance = (): void =>
  say("scX", distanceFromStart(ride.car.distance));

function showReadings(): void {
  const { averages } = ride;
  say("scV", `${signed(averages?.speed ?? 0, 2)} m/s`);
  showDistance();
  say("scPush", averages ? `${signed(averages.push, 1)} N` : "–");

  // Work per metre means nothing for a car that hardly moves.
  if (averages && Math.abs(averages.speed) >= 0.05) {
    const { workPerMetre } = averages;
    const decimals = workPerMetre < 20 ? 1 : 0;
    say("scWork", `${Math.abs(workPerMetre).toFixed(decimals)} J`);
  } else say("scWork", "–");
  say("scSkid", averages ? `${Math.round(averages.skidding * 100)}%` : "–");

  // Only when it changes, because screen readers read it out each time.
  const sentence = verdict(ride, settings);
  if (byId("scVerdict", HTMLElement).textContent !== sentence)
    say("scVerdict", sentence);
}

/* ---------- Controls ---------- */

const sliders = {
  angle: byId("scA", HTMLInputElement),
  swings: byId("scF", HTMLInputElement),
  offset: byId("scD", HTMLInputElement),
  grip: byId("scM", HTMLInputElement),
};
const setupNamed = new Map<string, Settings>(Object.entries(setups));
const setupButtons = [
  ...byId("scExp", HTMLElement).querySelectorAll("button"),
].flatMap((button) => {
  const setup = setupNamed.get(button.dataset.e ?? "");
  return setup ? [{ button, setup }] : [];
});

function showSettings(): void {
  for (const name of settingNames) sliders[name].value = String(settings[name]);
  say("scAv", `±${settings.angle}°`);
  say("scFv", settings.swings.toFixed(1));
  say("scDv", offsetName(settings.offset));
  say("scMv", `${settings.grip.toFixed(2)}, ${floorName(settings.grip)}`);
  for (const { button, setup } of setupButtons) {
    const isChosen = settingNames.every(
      (name) => setup[name] === settings[name],
    );
    button.setAttribute("aria-pressed", String(isChosen));
  }
}

function play(on: boolean): void {
  isPlaying = on;
  say("scPlay", on ? "Pause" : "Play");
}

function startFromRest(): void {
  ride = newRide();
  if (prefersStill && !isPlaying)
    advance(ride, settings, stillAt, showReadings);
  showReadings();
  redraw();
}

for (const name of settingNames) {
  sliders[name].addEventListener("input", () => {
    settings[name] = sliders[name].valueAsNumber;
    showSettings();
    // A different car or floor always starts a new run. A different wiggle carries on with this one.
    const isNewCar = name === "offset" || name === "grip";
    if (isNewCar || (prefersStill && !isPlaying)) startFromRest();
    else {
      showReadings();
      redraw();
    }
  });
}

for (const { button, setup } of setupButtons) {
  button.addEventListener("click", () => {
    settings = { ...setup };
    showSettings();
    if (!prefersStill) play(true);
    startFromRest();
  });
}

byId("scPlay", HTMLButtonElement).addEventListener("click", () =>
  play(!isPlaying),
);
const slowButton = byId("scSlow", HTMLButtonElement);
slowButton.addEventListener("click", () => {
  isSlow = !isSlow;
  slowButton.setAttribute("aria-pressed", String(isSlow));
});
byId("scAgain", HTMLButtonElement).addEventListener("click", startFromRest);

showSettings();
play(isPlaying);
startFromRest();
onThemeChange(redraw);
onResize(byId("scSimBox", HTMLElement), redraw);
onResize(byId("scZoomBox", HTMLElement), redraw);
animate(byId("scRide", HTMLElement), (seconds) => {
  if (!isPlaying) return;
  advance(ride, settings, seconds * (isSlow ? slowMotion : 1), showReadings);
  showDistance();
  redraw();
});
