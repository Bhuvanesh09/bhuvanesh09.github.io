// The fields each kind of page may have. A field or value that isn't listed here fails.
import { globSync, readFileSync } from "node:fs";
import { parse } from "smol-toml";
import { z } from "zod";
import { hugoDir, report } from "./report.ts";

const date = z.string().regex(/^\d{4}-\d{2}-\d{2}$/, 'write the date as "2026-12-30"');
const tags = z.array(z.string().min(1));

const post = z.strictObject({
  title: z.string().min(1),
  date,
  category: z.enum(["musing", "treatise"]),
  tags,
  author: z.string().optional(),
  type: z.literal("posts").optional(),
  math: z.boolean().optional(),
  plotly: z.boolean().optional(),
  weight: z.number().int().positive().optional(),
  draft: z.boolean().optional(),
});

const explainer = z.strictObject({
  title: z.string().min(1),
  date,
  format: z.enum(["Interactive", "Still"]),
  description: z.string().min(1),
  draft: z.boolean().optional(),
});

const publication = z.strictObject({
  title: z.string().min(1),
  author: z.string().min(1),
  description: z.string().min(1),
  date,
  journal: z.string().min(1),
  tags,
});

const section = z.strictObject({
  title: z.string().min(1),
  description: z.string().optional(),
  date: date.optional(),
  author: z.string().optional(),
  tags: tags.optional(),
  type: z.literal("about").optional(),
  layout: z.literal("aboutlayout").optional(),
  aliases: z.array(z.string()).optional(),
});

const single: Record<string, z.ZodType> = { posts: post, explainers: explainer, publications: publication };

export function checkFrontMatter(path: string, text: string): string[] {
  const block = /^\s*\+\+\+\r?\n([\s\S]*?)\r?\n\+\+\+/.exec(text)?.[1];
  if (block === undefined) return [`${path}: no +++ front matter block at the top`];

  const isSection = path.endsWith("_index.md");
  const folder = path.split("/")[0] ?? "";
  const schema = isSection ? section : single[folder];
  if (!schema) return [`${path}: "${folder}" has no field list, add one in checks/content.ts`];

  let fields: unknown;
  try {
    fields = parse(block);
  } catch (error) {
    return [`${path}: ${error instanceof Error ? error.message : String(error)}`];
  }
  const result = schema.safeParse(fields);
  return result.success ? [] : result.error.issues.map((i) => `${path}: ${i.path.join(".") || "front matter"}: ${i.message}`);
}

if (import.meta.main) {
  const root = `${hugoDir}content/`;
  const files = globSync("**/*.md", { cwd: root }).sort();
  report("content", files.flatMap((f) => checkFrontMatter(f, readFileSync(root + f, "utf8"))));
}
