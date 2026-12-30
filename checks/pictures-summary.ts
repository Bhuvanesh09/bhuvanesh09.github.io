// Lists the pages that look different, for the summary of the run on GitHub.
import { readFileSync } from "node:fs";

interface Suite { suites?: Suite[]; specs?: { title: string; ok: boolean; tests: { projectName: string }[] }[] }

const specs = (suite: Suite): NonNullable<Suite["specs"]> => [...(suite.specs ?? []), ...(suite.suites ?? []).flatMap(specs)];
const results = specs(JSON.parse(readFileSync("pictures/results.json", "utf8")) as Suite);
const changed = results.filter((s) => !s.ok).map((s) => `- ${s.title} on ${s.tests[0]?.projectName}`);

console.log(changed.length === 0
  ? `All ${results.length} pictures look the same as before.`
  : `${changed.length} of ${results.length} pictures look different. The "pictures" file below holds before and after.\n\n${changed.join("\n")}`);
