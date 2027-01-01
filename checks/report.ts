import { fileURLToPath } from "node:url";

export const hugoDir = fileURLToPath(new URL("../bhuv-webpage/", import.meta.url));
export const publicDir = `${hugoDir}public/`;
export const siteUrl = "https://bhuvanesh09.github.io/";

/** Prints every problem and fails the command if there are any. */
export function report(name: string, problems: string[]): void {
  if (problems.length === 0) {
    console.log(`${name}: ok`);
    return;
  }
  for (const problem of problems) console.error(`${name}: ${problem}`);
  process.exitCode = 1;
}
