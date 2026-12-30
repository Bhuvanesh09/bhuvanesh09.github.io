// Rules on the finished pages in bhuv-webpage/public.
import { existsSync, globSync, readFileSync, statSync } from "node:fs";
import { parse, type DefaultTreeAdapterTypes as Tree } from "parse5";
import { publicDir, report, siteUrl } from "./report.ts";

export interface Page {
  url: string;
  ids: Set<string>;
  links: string[];
  redirect: boolean;
  analyticsTags: number;
  rawMaths: boolean;
  loadsKatex: boolean;
  classes: Set<string>;
  styles: string;
}

const isElement = (node: Tree.Node): node is Tree.Element => "tagName" in node;

export function readPage(url: string, html: string): Page {
  const page: Page = { url, ids: new Set(), links: [], redirect: false, analyticsTags: 0, rawMaths: false, loadsKatex: false, classes: new Set(), styles: "" };
  let text = "";
  const visit = (node: Tree.Node, isCode: boolean): void => {
    if (node.nodeName === "#text" && "value" in node && !isCode) text += node.value;
    if (node.nodeName === "#text" && "value" in node && node.parentNode?.nodeName === "style") page.styles += node.value;
    if (isElement(node)) {
      const attribute = (name: string) => node.attrs.find((a) => a.name === name)?.value;
      const id = attribute("id");
      if (id) page.ids.add(id);
      for (const name of (attribute("class") ?? "").split(/\s+/).filter(Boolean)) page.classes.add(name);
      if (node.tagName === "meta" && attribute("http-equiv")?.toLowerCase() === "refresh") page.redirect = true;
      for (const name of ["href", "src"]) {
        const value = attribute(name);
        if (value === undefined) continue;
        page.links.push(value);
        if (value.startsWith("https://www.googletagmanager.com/gtag/js")) page.analyticsTags += 1;
        if (value.includes("katex")) page.loadsKatex = true;
      }
      isCode ||= ["script", "style", "code", "pre", "head"].includes(node.tagName);
    }
    if ("childNodes" in node) for (const child of node.childNodes) visit(child, isCode);
  };
  visit(parse(html), false);
  page.rawMaths = /\$\$[^$]+\$\$/.test(text);
  return page;
}

export function checkPages(pages: Page[], fileExists: (path: string) => boolean): string[] {
  const problems: string[] = [];
  const byUrl = new Map(pages.map((p) => [p.url, p]));
  for (const page of pages) {
    const where = page.url.replace(siteUrl, "/");
    if (!page.redirect && page.analyticsTags !== 1)
      problems.push(`${where} has ${page.analyticsTags} analytics tags, it needs exactly 1 (layouts/partials/head.html)`);
    if (page.rawMaths && !page.loadsKatex) problems.push(`${where} has $$ formulas but no KaTeX, add "math = true" to its front matter`);
    for (const link of page.links) {
      if (/^(data|mailto|javascript|tel):/.test(link)) continue;
      const target = new URL(link, page.url);
      if (!target.href.startsWith(siteUrl)) continue;
      const path = decodeURIComponent(target.pathname);
      const url = siteUrl + path.slice(1).replace(/index\.html$/, "").replace(/([^/])$/, (end) => (/\.[a-z0-9]+$/i.test(path) ? end : `${end}/`));
      const linked = byUrl.get(url);
      if (!linked && !fileExists(path)) problems.push(`${where} points to ${link}, which doesn't exist`);
      const anchor = decodeURIComponent(target.hash.slice(1));
      if (linked && anchor && !linked.ids.has(anchor)) problems.push(`${where} points to ${link}, but that page has no "${anchor}"`);
    }
  }
  return problems;
}

// Names that scripts and Hugo use, which need no style of their own.
const unstyled = /^(plotly|giscus|not-prose|language-.+)$/;

/** A class without a rule in any stylesheet is a style that silently does nothing. */
export function checkClasses(pages: Page[], css: string): string[] {
  const problems = new Map<string, string>();
  const namesIn = (text: string) => new Set(Array.from(text.matchAll(/\.(-?[_a-zA-Z][\w-]*)/g), (match) => match[1]));
  const shared = namesIn(css);
  for (const page of pages) {
    const own = namesIn(page.styles);
    for (const name of page.classes)
      if (!shared.has(name) && !own.has(name) && !unstyled.test(name) && !problems.has(name))
        problems.set(name, `${page.url.replace(siteUrl, "/")} uses class "${name}", which no stylesheet has a rule for`);
  }
  return [...problems.values()];
}

/** Addresses people may have saved. Each must stay a page or a redirect. */
export function checkAddresses(published: string[], known: string[]): string[] {
  const now = published.filter((u) => !/^\/(tags|categories)\/|\/page\/\d+\/$|^\/404\.html$/.test(u));
  return [
    ...known.filter((u) => !published.includes(u)).map((u) => `${u} is no longer published. Keep it, or add it to "aliases" on the page that replaces it`),
    ...now.filter((u) => !known.includes(u)).map((u) => `${u} is new. Add it to checks/addresses.txt so it can't disappear by accident`),
  ];
}

if (import.meta.main) {
  const files = globSync("**/*.html", { cwd: publicDir }).sort();
  const pages = files.map((f) => readPage(siteUrl + f.replace(/index\.html$/, ""), readFileSync(publicDir + f, "utf8")));
  const isFile = (path: string) => existsSync(publicDir + path) && statSync(publicDir + path).isFile();
  const known = readFileSync(new URL("addresses.txt", import.meta.url), "utf8").split("\n").filter(Boolean);
  const css = globSync("**/*.css", { cwd: publicDir }).map((f) => readFileSync(publicDir + f, "utf8")).join("\n");
  if (pages.length === 0) report("site", ["nothing is built yet, run npm run build first"]);
  else report("site", [...checkPages(pages, isFile), ...checkClasses(pages, css), ...checkAddresses(pages.map((p) => p.url.replace(siteUrl, "/")), known)]);
}
