// Lists the pages that look different, for the summary of the run on GitHub.
import { readFileSync } from "node:fs";
import { z } from "zod";

const spec = z.object({ title: z.string(), tests: z.array(z.object({ projectName: z.string(), status: z.string() })) });
const file = z.object({ suites: z.array(z.object({ specs: z.array(spec) })) });

const pictures = file
  .parse(JSON.parse(readFileSync("pictures/results.json", "utf8")))
  .suites.flatMap((suite) => suite.specs)
  .flatMap(({ title, tests }) => tests.map((test) => ({ name: `${title} on ${test.projectName}`, same: test.status === "expected" })));
const changed = pictures.filter((picture) => !picture.same).map((picture) => `- ${picture.name}`);

console.log(
  changed.length === 0
    ? `All ${pictures.length} pictures look the same as before.`
    : `${changed.length} of ${pictures.length} pictures look different. The "pictures" file below holds before and after.\n\n${changed.join("\n")}`,
);
