// The swing car seen from above, with no drawing in it. checks/explainers/swing-car.test.ts checks it against known answers.

/**
 * One rigid body on two axles. Lengths are in metres along the car from the rear axle, and masses in kilograms.
 * `spread` is the radius of gyration. `rolling` and `stiffness` are newtons for each metre a second of rolling or of sideways slip.
 */
export const car = {
  mass: 30,
  spread: 0.3,
  pivot: 0.7,
  centre: 0.28,
  rolling: 1.5,
  stiffness: 4000,
} as const;

export const weight = car.mass * 9.81;
export const inertia = car.mass * car.spread ** 2;

/** Seconds in one step of the simulation. */
export const timeStep = 0.0005;

/** What a reader can change. */
export interface Settings {
  /** How far the steering turns each way, in degrees. */
  angle: number;
  /** Full swings a second, there and back. */
  swings: number;
  /** How far the front wheels sit behind the steering pivot, in centimetres. Negative is in front of it. */
  offset: number;
  /** Most sideways force a tyre can give, as a share of the load on it. */
  grip: number;
}

export const settingNames = ["angle", "swings", "offset", "grip"] as const;

export const setups = {
  usual: { angle: 20, swings: 1, offset: 12, grip: 0.72 },
  zero: { angle: 20, swings: 1, offset: 0, grip: 0.72 },
  lead: { angle: 20, swings: 1, offset: -12, grip: 0.72 },
  ice: { angle: 20, swings: 1, offset: 12, grip: 0.03 },
  frantic: { angle: 50, swings: 2.6, offset: 12, grip: 0.72 },
  small: { angle: 10, swings: 1.6, offset: 12, grip: 0.72 },
} satisfies Record<string, Settings>;

/** A place on the floor, in metres. */
export interface Point {
  x: number;
  y: number;
}

/** The car at one moment. Angles are in radians, anticlockwise. */
export interface CarState {
  /** The centre of mass. */
  x: number;
  y: number;
  heading: number;
  velocityX: number;
  velocityY: number;
  turnRate: number;
  time: number;
  /** How far through its swings the steering is: 2π for each full swing. */
  phase: number;
  /** How wide the swings are now. It eases towards the setting, so moving a slider doesn't jerk the wheel. */
  amplitude: number;
  /** The front wheels' angle to the car. */
  steering: number;
  /** The average heading, which is the direction of the track. */
  track: number;
  /** Metres gained along the track. */
  distance: number;
  /** Grip on the front wheels, at right angles to them. */
  sideForce: number;
  /** The part of `sideForce` that points along the track. */
  push: number;
  /** What the rider's arms put in, in watts. */
  armPower: number;
  isSkidding: boolean;
}

export const atRest = (): CarState => ({
  x: 0,
  y: 0,
  heading: 0,
  velocityX: 0,
  velocityY: 0,
  turnRate: 0,
  time: 0,
  phase: 0,
  amplitude: 0,
  steering: 0,
  track: 0,
  distance: 0,
  sideForce: 0,
  push: 0,
  armPower: 0,
  isSkidding: false,
});

const limit = (value: number, most: number): number =>
  Math.max(-most, Math.min(most, value));

/** Moves the car on by one short step. */
export function step(
  now: CarState,
  settings: Settings,
  seconds = timeStep,
): void {
  const { mass, pivot, centre, rolling, stiffness } = car;
  const offset = settings.offset / 100;
  const frontLoad = (weight * centre) / (pivot - offset);
  const rearLoad = weight - frontLoad;

  // The steering follows a sine wave whose width eases towards the setting.
  const phaseRate = 2 * Math.PI * settings.swings;
  const amplitudeRate =
    ((settings.angle * Math.PI) / 180 - now.amplitude) / 0.4;
  now.amplitude += amplitudeRate * seconds;
  now.phase += phaseRate * seconds;
  const steering = now.amplitude * Math.sin(now.phase);
  const steeringRate =
    now.amplitude * phaseRate * Math.cos(now.phase) +
    amplitudeRate * Math.sin(now.phase);
  const cosSteering = Math.cos(steering);
  const sinSteering = Math.sin(steering);

  // From here to the forces, x is forward and y is left, as seen from the car.
  const cosHeading = Math.cos(now.heading);
  const sinHeading = Math.sin(now.heading);
  const forward = now.velocityX * cosHeading + now.velocityY * sinHeading;
  const sideways = now.velocityY * cosHeading - now.velocityX * sinHeading;

  const rearSide = limit(
    -stiffness * (sideways - centre * now.turnRate),
    settings.grip * rearLoad,
  );
  const rearRolling = -rolling * forward;

  // Where the front wheels touch the floor, from the centre of mass, and how fast the arms move that point.
  const frontX = pivot - centre - offset * cosSteering;
  const frontY = -offset * sinSteering;
  const armVelocityX = offset * sinSteering * steeringRate;
  const armVelocityY = -offset * cosSteering * steeringRate;
  const frontVelocityX = forward - now.turnRate * frontY + armVelocityX;
  const frontVelocityY = sideways + now.turnRate * frontX + armVelocityY;

  const frontSide = limit(
    -stiffness * (frontVelocityY * cosSteering - frontVelocityX * sinSteering),
    settings.grip * frontLoad,
  );
  const frontRolling =
    -rolling * (frontVelocityX * cosSteering + frontVelocityY * sinSteering);
  const frontForceX = frontRolling * cosSteering - frontSide * sinSteering;
  const frontForceY = frontSide * cosSteering + frontRolling * sinSteering;
  const forceX = rearRolling + frontForceX;
  const forceY = rearSide + frontForceY;

  now.track += ((now.heading - now.track) * seconds) / 5;
  now.steering = steering;
  now.sideForce = frontSide;
  now.push = -frontSide * Math.sin(steering + now.heading - now.track);
  now.armPower = -(frontForceX * armVelocityX + frontForceY * armVelocityY);
  now.isSkidding = Math.abs(frontSide) >= settings.grip * frontLoad;

  // Velocities first, then positions from the new velocities.
  now.velocityX +=
    ((forceX * cosHeading - forceY * sinHeading) / mass) * seconds;
  now.velocityY +=
    ((forceX * sinHeading + forceY * cosHeading) / mass) * seconds;
  now.turnRate +=
    ((frontX * frontForceY - frontY * frontForceX - centre * rearSide) /
      inertia) *
    seconds;
  now.heading += now.turnRate * seconds;
  now.x += now.velocityX * seconds;
  now.y += now.velocityY * seconds;
  now.time += seconds;
  now.distance +=
    (now.velocityX * Math.cos(now.track) +
      now.velocityY * Math.sin(now.track)) *
    seconds;
}

/** Where a spot on the car is on the floor. `along` is measured from the rear axle, `across` to the left. */
export function placeOnCar(
  now: CarState,
  along: number,
  across: number,
): Point {
  const cos = Math.cos(now.heading);
  const sin = Math.sin(now.heading);
  const fromCentre = along - car.centre;
  return {
    x: now.x + fromCentre * cos - across * sin,
    y: now.y + fromCentre * sin + across * cos,
  };
}

/** Where the front wheels touch the floor. */
export function frontWheels(now: CarState, settings: Settings): Point {
  const offset = settings.offset / 100;
  return placeOnCar(
    now,
    car.pivot - offset * Math.cos(now.steering),
    -offset * Math.sin(now.steering),
  );
}

/* ---------- A ride: the car, its averages and what it leaves behind ---------- */

export interface Averages {
  /** Along the track, in metres a second. */
  speed: number;
  push: number;
  workPerMetre: number;
  /** Share of the time that the front tyres skid, from 0 to 1. */
  skidding: number;
}

/** Sums since the last end of half a swing. */
interface Totals {
  time: number;
  push: number;
  work: number;
  skidding: number;
  strongestGrip: number;
  startDistance: number;
}

export interface Moment {
  time: number;
  push: number;
  steering: number;
}

export interface Ride {
  car: CarState;
  /** Where the front wheels have been. */
  trail: Point[];
  /** The push over the last two swings. */
  trace: Moment[];
  /** Over the last complete half swing. Missing until there has been one. */
  averages: Averages | undefined;
  /** The strongest grip in that half swing, in newtons. Arrows are scaled to it. */
  strongestGrip: number;
  totals: Totals;
  /** When to add the next point to the trail and the trace. */
  nextPoint: number;
  /** Seconds asked for that don't fill a whole step yet. */
  owed: number;
}

const gentlestScale = 15; // newtons, so tiny forces don't get long arrows
const pointsPerSecond = 120;
const longestTrail = 900;

const noTotals = (startDistance: number): Totals => ({
  time: 0,
  push: 0,
  work: 0,
  skidding: 0,
  strongestGrip: 0,
  startDistance,
});

export const newRide = (): Ride => ({
  car: atRest(),
  trail: [],
  trace: [],
  averages: undefined,
  strongestGrip: gentlestScale,
  totals: noTotals(0),
  nextPoint: 0,
  owed: 0,
});

function addToTotals(totals: Totals, now: CarState): void {
  totals.time += timeStep;
  totals.push += now.push * timeStep;
  totals.work += now.armPower * timeStep;
  if (now.isSkidding) totals.skidding += timeStep;
  totals.strongestGrip = Math.max(
    totals.strongestGrip,
    Math.abs(now.sideForce),
  );
}

function finishHalfSwing(ride: Ride): void {
  const { totals } = ride;
  const metres = ride.car.distance - totals.startDistance;
  ride.averages = {
    speed: metres / totals.time,
    push: totals.push / totals.time,
    workPerMetre: totals.work / metres,
    skidding: totals.skidding / totals.time,
  };
  ride.strongestGrip = Math.max(gentlestScale, totals.strongestGrip);
  ride.totals = noTotals(ride.car.distance);
}

function addPoint(ride: Ride, settings: Settings): void {
  const { car: now, trail, trace } = ride;
  ride.nextPoint = now.time + 1 / pointsPerSecond;
  trail.push(frontWheels(now, settings));
  if (trail.length > longestTrail) trail.shift();

  trace.push({ time: now.time, push: now.push, steering: now.steering });
  const oldest = now.time - 2 / settings.swings;
  while (trace[0] && trace[0].time < oldest) trace.shift();
}

/** Half swings finished so far. */
const halfSwings = (now: CarState): number => Math.floor(now.phase / Math.PI);

/** Runs the ride on. Averages are taken over half a swing, because the two halves mirror each other, and `onHalfSwing` is called at the end of each. */
export function advance(
  ride: Ride,
  settings: Settings,
  seconds: number,
  onHalfSwing: () => void = () => {},
): void {
  const now = ride.car;
  ride.owed += seconds;
  for (; ride.owed >= timeStep; ride.owed -= timeStep) {
    const before = halfSwings(now);
    step(now, settings);
    addToTotals(ride.totals, now);
    if (halfSwings(now) > before) {
      finishHalfSwing(ride);
      onHalfSwing();
    }
    if (now.time >= ride.nextPoint) addPoint(ride, settings);
  }
}
