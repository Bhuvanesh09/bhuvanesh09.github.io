import assert from "node:assert/strict";
import { test } from "node:test";
import {
  advance,
  atRest,
  car,
  frontWheels,
  newRide,
  setups,
  step,
  timeStep,
  weight,
  type Averages,
  type CarState,
  type Ride,
  type Settings,
} from "../../bhuv-webpage/assets/explainers/swing-car/model.ts";
import { floorName, offsetName, signed, distanceFromStart, verdict } from "../../bhuv-webpage/assets/explainers/swing-car/words.ts";
import { near } from "./near.ts";

const { usual } = setups;

function rideFor(settings: Settings, seconds: number): Ride {
  const ride = newRide();
  advance(ride, settings, seconds);
  return ride;
}

function averagesAfter(settings: Settings, seconds: number): Averages {
  const { averages } = rideFor(settings, seconds);
  assert.ok(averages, "no half swing finished yet");
  return averages;
}

const runSteps = (now: CarState, settings: Settings, seconds: number, stepLength = timeStep): void => {
  const steps = Math.round(seconds / stepLength);
  for (let i = 0; i < steps; i += 1) step(now, settings, stepLength);
};

/* ---------- The table in the text ---------- */

// Angle, swings a second, then the speed, work per metre and share skidding as printed.
const table = [
  [10, 1.6, "1.06", "3.4", 0],
  [20, 0.8, "1.05", "3.5", 0],
  [20, 1.0, "1.59", "5.5", 0],
  [20, 1.2, "2.18", "7.8", 25],
  [30, 1.4, "1.83", "19", 88],
  [50, 2.6, "0.52", "213", 99],
] as const;

const tableRows = table.map(([angle, swings, speed, work, skidding]) => ({
  settings: { ...usual, angle, swings },
  printed: { speed, work, skidding },
}));

test("every row of the table in the text: speed, work per metre and skidding after a minute", () => {
  for (const { settings, printed } of tableRows) {
    const { speed, workPerMetre, skidding } = averagesAfter(settings, 60);
    assert.equal(speed.toFixed(2), printed.speed);
    assert.equal(workPerMetre.toFixed(printed.work.includes(".") ? 1 : 0), printed.work);
    assert.equal(Math.round(skidding * 100), printed.skidding);
  }
});

test("halving the time step changes no speed in the table by more than 0.5%", () => {
  for (const { settings } of tableRows) {
    const [usualStep = 0, halfStep = 0] = [timeStep, timeStep / 2].map((stepLength) => {
      const now = atRest();
      runSteps(now, settings, 20, stepLength);
      return now.distance;
    });
    near(halfStep / usualStep, 1, 0.005);
  }
});

/* ---------- What the text says each setup does ---------- */

test("no wiggle or no offset: no push and no speed", () => {
  for (const settings of [{ ...usual, angle: 0 }, setups.zero]) {
    const { speed, push } = averagesAfter(settings, 20);
    near(speed, 0);
    near(push, 0);
  }
});

test("wheels in front drive the car backward, and ice leaves it almost no speed", () => {
  const dry = averagesAfter(usual, 60).speed;
  const reversed = averagesAfter(setups.lead, 60);
  assert.ok(reversed.speed < -0.1 * dry && reversed.push < 0);
  const onIce = averagesAfter(setups.ice, 60);
  assert.ok(onIce.speed > 0 && onIce.speed < 0.05 * dry);
});

test("starting the wiggle to the other side gives the mirror image of the ride", () => {
  for (const settings of [usual, setups.frantic]) {
    const left = atRest();
    const right = { ...atRest(), phase: Math.PI };
    runSteps(left, settings, 10.15);
    runSteps(right, settings, 10.15);
    near(right.x, left.x, 1e-6);
    near(right.y, -left.y, 1e-6);
    near(right.turnRate, -left.turnRate, 1e-6);
    near(right.distance, left.distance, 1e-6);
    assert.ok(Math.abs(left.turnRate) > 0.05); // or the mirror image would prove nothing
  }
});

test("the same ride on a track turned by 2 radians covers the same distance, turned by 2 radians", () => {
  const plain = atRest();
  const turned = { ...atRest(), heading: 2, track: 2 };
  runSteps(plain, usual, 10.15);
  runSteps(turned, usual, 10.15);
  near(turned.distance, plain.distance, 1e-6);
  near(turned.push, plain.push, 1e-6);
  const there = frontWheels(turned, usual);
  const here = frontWheels(plain, usual);
  near(there.x, here.x * Math.cos(2) - here.y * Math.sin(2), 1e-6);
  near(there.y, here.x * Math.sin(2) + here.y * Math.cos(2), 1e-6);
});

test("with the wheel held straight, rolling resistance slows the car as exp(-2 × 1.5 t / mass)", () => {
  const now = { ...atRest(), velocityX: 1 };
  runSteps(now, { ...usual, angle: 0 }, 10);
  near(now.velocityX, Math.exp((-2 * car.rolling * 10) / car.mass), 1e-4);
});

test("it takes about half a minute to reach full speed", () => {
  const full = averagesAfter(usual, 120).speed;
  assert.ok(averagesAfter(usual, 15).speed < 0.9 * full);
  assert.ok(averagesAfter(usual, 30).speed > 0.95 * full);
});

/** The share of one full swing in which the push points forward, and how far from the end of a swing it peaks, in degrees of the swing. */
function pushOverASwing(after: number): { forward: number; peakFromEnd: number } {
  const now = atRest();
  runSteps(now, usual, after);
  const steps = Math.round(1 / usual.swings / timeStep);
  let forward = 0;
  let strongest = 0;
  let peakPhase = 0;
  for (let i = 0; i < steps; i += 1) {
    step(now, usual);
    if (now.push > 0) forward += 1;
    if (now.push > strongest) {
      strongest = now.push;
      peakPhase = now.phase % Math.PI;
    }
  }
  return { forward: forward / steps, peakFromEnd: Math.abs(peakPhase - Math.PI / 2) * (180 / Math.PI) };
}

test("the push is forward for most of a swing at first, then backward for part of it, and its peak leaves the ends of the swings", () => {
  const atFirst = pushOverASwing(1);
  const rolling = pushOverASwing(60);
  assert.ok(atFirst.forward > 0.7, `forward for ${atFirst.forward} of the swing`);
  assert.ok(rolling.forward < atFirst.forward && rolling.forward < 0.95);
  assert.ok(rolling.peakFromEnd > atFirst.peakFromEnd + 10);
});

/* ---------- Energy ---------- */

const kineticEnergy = (now: CarState): number =>
  (car.mass * (now.velocityX ** 2 + now.velocityY ** 2)) / 2 + (car.mass * car.spread ** 2 * now.turnRate ** 2) / 2;

/** The grip law in the text: in proportion to the sideways slip, up to grip times load. */
const gripFor = (slip: number, most: number): number => Math.max(-most, Math.min(most, -car.stiffness * slip));

/** One wheel's part in the account: its grip, and how fast it moves along and across the direction it points in. */
function wheel(velocityX: number, velocityY: number, angle: number, load: number, grip: number) {
  const along = velocityX * Math.cos(angle) + velocityY * Math.sin(angle);
  const across = velocityY * Math.cos(angle) - velocityX * Math.sin(angle);
  return { along, across, sideForce: gripFor(across, grip * load) };
}

/**
 * Where the energy goes after the first 3 seconds, worked out on the floor's own axes from how the two wheels move.
 * It uses none of the forces or the power that the model reports, except in `reported`.
 */
function energyAccount(settings: Settings, seconds: number) {
  const now = atRest();
  runSteps(now, settings, 3); // the wiggle reaches its full width, and is a plain sine from there
  const startEnergy = kineticEnergy(now);
  const offset = settings.offset / 100;
  const phaseRate = 2 * Math.PI * settings.swings;
  const widest = (settings.angle * Math.PI) / 180;
  const frontLoad = (weight * car.centre) / (car.pivot - offset); // moments about the rear axle
  const total = { arms: 0, scrubbing: 0, rolling: 0, reported: 0 };

  for (let i = 0; i < Math.round(seconds / timeStep); i += 1) {
    const { velocityX, velocityY, turnRate, heading, phase } = now;
    const steeringPhase = phase + phaseRate * timeStep;
    const steeringRate = widest * phaseRate * Math.cos(steeringPhase);
    const wheelAngle = heading + widest * Math.sin(steeringPhase);

    // The rear axle is `centre` behind the centre of mass. The pivot is ahead of it, and the front wheels trail the pivot.
    const rearX = velocityX + turnRate * car.centre * Math.sin(heading);
    const rearY = velocityY - turnRate * car.centre * Math.cos(heading);
    const pivotX = rearX - turnRate * car.pivot * Math.sin(heading);
    const pivotY = rearY + turnRate * car.pivot * Math.cos(heading);
    const wheelTurnRate = turnRate + steeringRate;
    const rear = wheel(rearX, rearY, heading, weight - frontLoad, settings.grip);
    const front = wheel(
      pivotX + wheelTurnRate * offset * Math.sin(wheelAngle),
      pivotY - wheelTurnRate * offset * Math.cos(wheelAngle),
      wheelAngle,
      frontLoad,
      settings.grip,
    );

    total.arms += front.sideForce * offset * steeringRate * timeStep; // torque about the pivot, times the turn
    total.scrubbing -= (rear.sideForce * rear.across + front.sideForce * front.across) * timeStep;
    total.rolling += car.rolling * (rear.along ** 2 + front.along ** 2) * timeStep;
    step(now, settings);
    total.reported += now.armPower * timeStep;
  }
  return { ...total, gained: kineticEnergy(now) - startEnergy };
}

test("energy: work from the arms = energy of motion + scrubbing + rolling, and the model reports that work", () => {
  for (const settings of [usual, setups.lead, setups.ice, setups.frantic, setups.small]) {
    const { arms, gained, scrubbing, rolling, reported } = energyAccount(settings, 20);
    assert.ok(arms > 0 && scrubbing > 0 && rolling > 0);
    near((gained + scrubbing + rolling) / arms, 1, 0.01);
    near(reported / arms, 1, 0.01);
  }
});

test("past the limit of grip, more and more of the work goes into scrubbing the floor", () => {
  const shares = [20, 30, 40, 50].map((angle) => {
    const { arms, scrubbing } = energyAccount({ ...usual, angle, swings: 1.4 }, 20);
    return scrubbing / arms;
  });
  assert.deepEqual(
    shares,
    shares.toSorted((a, b) => a - b),
  );
  assert.ok((shares[0] ?? 1) < 0.5 && (shares.at(-1) ?? 0) > 0.9);
});

/* ---------- The formula in the text ---------- */

/** m · d · (k² + c² + c·d)/(L − d)² · average of the steering rate squared, which is (angle × 2π × swings)²/2 for a sine. */
function smallWigglePush({ angle, swings, offset }: Settings): number {
  const d = offset / 100;
  const { mass, spread, centre, pivot } = car;
  const steeringRateSquared = (((angle * Math.PI) / 180) * 2 * Math.PI * swings) ** 2 / 2;
  return ((mass * d * (spread ** 2 + centre ** 2 + centre * d)) / (pivot - d) ** 2) * steeringRateSquared;
}

/** The average force that speeds the car up, from its gain in momentum, plus what rolling took; and the average push shown to the reader. */
function measuredPush(settings: Settings): { whole: number; shown: number } {
  const now = atRest();
  runSteps(now, settings, 3); // the wiggle reaches its full width
  const steps = Math.round(4 / settings.swings / timeStep);
  const startSpeed = now.velocityX;
  let rolling = 0;
  let shown = 0;
  for (let i = 0; i < steps; i += 1) {
    step(now, settings);
    rolling += (2 * car.rolling * now.velocityX) / steps;
    shown += now.push / steps;
  }
  return { whole: (car.mass * (now.velocityX - startSpeed)) / (steps * timeStep) + rolling, shown };
}

const gentle: Settings = { angle: 1, swings: 1, offset: 12, grip: 0.9 };

test("the small-wiggle formula in the text gives the force on a car near rest to 0.3%, for offsets on both sides", () => {
  for (const offset of [-15, -6, 3, 12, 15]) {
    const settings = { ...gentle, offset };
    near(measuredPush(settings).whole / smallWigglePush(settings), 1, 0.003);
  }
});

test("near rest the push shown is the front wheels' share: m · d · L(k² + c²)/(L − d)³ · average of the steering rate squared", () => {
  // By hand, for a rear axle that can't slide: the nose turns at d/(L − d) of the steering rate, the front grip
  // is m(k² + c²)/(L − d) times the nose's turning acceleration, and it leans by L/(L − d) of the steering angle.
  for (const offset of [-15, 12]) {
    const settings = { ...gentle, offset };
    const d = offset / 100;
    const { spread, centre, pivot } = car;
    const inertiaTerm = spread ** 2 + centre ** 2;
    const frontShare = (pivot * inertiaTerm) / (pivot - d) / (inertiaTerm + centre * d);
    near(measuredPush(settings).shown / (smallWigglePush(settings) * frontShare), 1, 0.003);
  }
});

test("the push grows with the square of angle times rate while the tyres hold", () => {
  const once = measuredPush(gentle).whole;
  near(measuredPush({ ...gentle, angle: 2 }).whole / once, 4, 0.02);
  near(measuredPush({ ...gentle, swings: 2 }).whole / once, 4, 0.02);
});

test("the bracket stays positive, so the push has the sign of the offset all along the slider", () => {
  for (let offset = -15; offset <= 15; offset += 1) assert.equal(Math.sign(smallWigglePush({ ...gentle, offset })), Math.sign(offset));
});

/* ---------- The ride's records ---------- */

test("the trace holds the last two swings, and the trail follows the front wheels", () => {
  const settings = { ...usual, swings: 0.8 };
  const { car: now, trace, trail } = rideFor(settings, 20);
  near(now.time - (trace[0]?.time ?? 0), 2 / 0.8, 0.02);
  near(trace.at(-1)?.time ?? 0, now.time, 0.02);
  const last = trail.at(-1);
  const wheels = frontWheels(now, settings);
  assert.ok(last && Math.hypot(last.x - wheels.x, last.y - wheels.y) < 0.03);
});

test("a ride comes out the same in one go or in small frames", () => {
  const frames = newRide();
  for (let i = 0; i < 640; i += 1) advance(frames, usual, 1 / 64); // 1/64 has no rounding, so both add up to 10 s
  const whole = rideFor(usual, 10);
  near(frames.car.distance, whole.car.distance, 0.002); // a step more or less is under a millimetre
  near(frames.averages?.speed ?? 0, whole.averages?.speed ?? 1);
});

/* ---------- Words ---------- */

test("each setup gets the sentence that fits it", () => {
  const after = (settings: Settings, seconds: number) => verdict(rideFor(settings, seconds), settings);
  assert.match(after(usual, 2), /^Starting from rest/);
  assert.match(after(usual, 20), /^The tyres grip all the way through/);
  assert.match(after(setups.small, 20), /^The tyres grip all the way through/);
  assert.match(after({ ...usual, swings: 1.2 }, 60), /^The front tyres have started to skid/);
  assert.match(after(setups.frantic, 20), /^The front tyres skid for most/);
  assert.match(after(setups.ice, 20), /^The front wheels slide from side to side/);
  assert.match(after(setups.lead, 20), /^With the wheels in front/);
  assert.match(after(setups.zero, 20), /^With the wheels right under the pivot/);
  assert.match(after({ ...usual, angle: 0 }, 20), /^No wiggle, no push/);
  assert.match(after({ ...usual, angle: 2 }, 20), /^Barely moving/);
});

test("numbers and names are written as people would", () => {
  assert.equal(signed(-1.26, 1), "−1.3");
  assert.equal(signed(-0.04, 1), "0.0");
  assert.equal(distanceFromStart(-3.21), "3.2 m behind the start");
  assert.equal(distanceFromStart(-0.04), "0.0 m from the start");
  assert.deepEqual([12, 0, -12].map(offsetName), ["12 cm behind", "none", "12 cm in front"]);
  assert.equal(floorName(usual.grip), "dry floor"); // as the table says
  assert.equal(floorName(setups.ice.grip), "ice");
});
