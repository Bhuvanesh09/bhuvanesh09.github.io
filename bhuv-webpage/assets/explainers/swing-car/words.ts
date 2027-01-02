// The words and numbers that change with the ride.
import type { Ride, Settings } from "./model.ts";

/** A number with a real minus sign, and none when it rounds to zero. */
export function signed(value: number, decimals: number): string {
  const size = Math.abs(value).toFixed(decimals);
  return value < 0 && Number(size) !== 0 ? `−${size}` : size;
}

export const distanceFromStart = (distance: number): string =>
  Math.abs(distance).toFixed(1) +
  (distance <= -0.05 ? " m behind the start" : " m from the start");

export function offsetName(offset: number): string {
  if (offset > 0) return `${offset} cm behind`;
  return offset < 0 ? `${-offset} cm in front` : "none";
}

export function floorName(grip: number): string {
  if (grip < 0.08) return "ice";
  if (grip < 0.3) return "slippery";
  return grip < 0.6 ? "dusty floor" : "dry floor";
}

/** One sentence or two on what the car is doing and why. */
export function verdict(ride: Ride, settings: Settings): string {
  const { averages } = ride;
  const { time } = ride.car;
  if (settings.angle === 0)
    return "No wiggle, no push. Any speed you had fades away.";
  if (settings.offset === 0)
    return "With the wheels right under the pivot, twisting only turns them on the spot. Nothing is pushed sideways, so nothing drives the car.";
  if (!averages || time < 4)
    return "Starting from rest. It takes about half a minute to reach full speed.";

  const speed = Math.abs(averages.speed);
  if (settings.grip < 0.15 && averages.skidding > 0.5 && speed < 0.15)
    return "The front wheels slide from side to side with almost nothing to push against, so the car barely moves.";
  if (time > 10 && speed < 0.05)
    return "Barely moving. Try a bigger angle, a faster wiggle or more offset.";
  return movingVerdict(averages.skidding, averages.push, settings.offset);
}

function movingVerdict(skidding: number, push: number, offset: number): string {
  if (offset < 0)
    return "With the wheels in front of the pivot, the push flips and the car drives itself backward.";
  if (skidding > 0.5)
    return "The front tyres skid for most of each swing. Your arms work harder, and part of that goes into scrubbing the floor.";
  if (skidding > 0.03)
    return "The front tyres have started to skid at the hardest part of each swing.";
  if (push <= 0)
    return "The whole car snakes so widely that the front wheels alone no longer explain the motion.";
  return "The tyres grip all the way through. The push points forward and backward by turns, and forward wins.";
}
