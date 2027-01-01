// Builds the site the way it is published, and fails on any warning.
import { spawnSync } from "node:child_process";
import { rmSync } from "node:fs";
import { hugoDir, publicDir, report, siteUrl } from "./report.ts";

// A template in a theme that this site doesn't use isn't a mistake here.
export const isProblem = (line: string): boolean =>
  /^(WARN|ERROR)/.test(line) && !/is unused, source ".*\/themes\//.test(line);

if (import.meta.main) {
  rmSync(publicDir, { recursive: true, force: true });
  const flags = ["--gc", "--minify", "--printPathWarnings", "--printUnusedTemplates", "--baseURL", siteUrl];
  const hugo = spawnSync("hugo", flags, { cwd: hugoDir, encoding: "utf8", env: { ...process.env, HUGO_ENVIRONMENT: "production" } });
  if (hugo.error) throw hugo.error;
  const problems = `${hugo.stdout}\n${hugo.stderr}`.split("\n").filter(isProblem);
  if (hugo.status !== 0 && problems.length === 0) problems.push(`hugo exited with ${hugo.status}: ${hugo.stderr}`);
  report("build", problems);
}
