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
const notRead = new Set(["script", "style", "code", "pre", "head"]);

function readElement(element: Tree.Element, page: Page): void {
  const attributes = new Map(element.attrs.map((a) => [a.name, a.value]));
  const id = attributes.get("id");
  if (id) page.ids.add(id);
  for (const name of (attributes.get("class") ?? "").split(/\s+/).filter(Boolean)) page.classes.add(name);
  if (element.tagName === "meta" && attributes.get("http-equiv")?.toLowerCase() === "refresh") page.redirect = true;

  for (const link of [attributes.get("href"), attributes.get("src")]) {
    if (link === undefined) continue;
    page.links.push(link);
    if (link.startsWith("https://www.googletagmanager.com/gtag/js")) page.analyticsTags += 1;
    if (link.includes("katex")) page.loadsKatex = true;
  }
}

export function readPage(url: string, html: string): Page {
  const page: Page = {
    url,
    ids: new Set(),
    links: [],
    redirect: false,
    analyticsTags: 0,
    rawMaths: false,
    loadsKatex: false,
    classes: new Set(),
    styles: "",
  };
  let text = "";
  const visit = (node: Tree.Node, parent: string, isRead: boolean): void => {
    if (node.nodeName === "#text" && "value" in node) {
      if (isRead) text += node.value;
      if (parent === "style") page.styles += node.value;
    }
    if (isElement(node)) readElement(node, page);
    if ("childNodes" in node) for (const child of node.childNodes) visit(child, node.nodeName, isRead && !notRead.has(node.nodeName));
  };
  visit(parse(html), "", true);
  page.rawMaths = /\$\$[^$]+\$\$/.test(text);
  return page;
}

/** What is wrong with a link on `page`, or undefined if it leads somewhere. */
function checkLink(link: string, page: Page, byUrl: Map<string, Page>, fileExists: (path: string) => boolean): string | undefined {
  if (/^(data|mailto|javascript|tel):/.test(link)) return undefined;
  const target = new URL(link, page.url);
  if (!target.href.startsWith(siteUrl)) return undefined;

  const path = decodeURIComponent(target.pathname);
  const isFile = /\.[a-z0-9]+$/i.test(path);
  const url = siteUrl + (isFile ? path.replace(/index\.html$/, "") : `${path}/`.replace(/\/+$/, "/")).slice(1);
  const linked = byUrl.get(url);
  if (!linked) return fileExists(path) ? undefined : "which doesn't exist";
  const anchor = decodeURIComponent(target.hash.slice(1));
  return anchor && !linked.ids.has(anchor) ? `but that page has no "${anchor}"` : undefined;
}

export function checkPages(pages: Page[], fileExists: (path: string) => boolean): string[] {
  const problems: string[] = [];
  const byUrl = new Map(pages.map((p) => [p.url, p]));
  for (const page of pages) {
    const where = page.url.replace(siteUrl, "/");
    if (!page.redirect && page.analyticsTags !== 1)
      problems.push(`${where} has ${page.analyticsTags} analytics tags, it needs exactly 1 (layouts/_partials/head.html)`);
    if (page.rawMaths && !page.loadsKatex) problems.push(`${where} has $$ formulas but no KaTeX, add "math = true" to its front matter`);
    for (const link of page.links) {
      const problem = checkLink(link, page, byUrl, fileExists);
      if (problem) problems.push(`${where} points to ${link}, ${problem}`);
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
    ...known
      .filter((u) => !published.includes(u))
      .map((u) => `${u} is no longer published. Keep it, or add it to "aliases" on the page that replaces it`),
    ...now.filter((u) => !known.includes(u)).map((u) => `${u} is new. Add it to checks/addresses.txt so it can't disappear by accident`),
  ];
}

if (import.meta.main) {
  const files = globSync("**/*.html", { cwd: publicDir }).toSorted();
  const pages = files.map((f) => readPage(siteUrl + f.replace(/index\.html$/, ""), readFileSync(publicDir + f, "utf8")));
  const isFile = (path: string) => existsSync(publicDir + path) && statSync(publicDir + path).isFile();
  const known = readFileSync(new URL("addresses.txt", import.meta.url), "utf8")
    .split("\n")
    .filter(Boolean);
  const css = globSync("**/*.css", { cwd: publicDir })
    .map((f) => readFileSync(publicDir + f, "utf8"))
    .join("\n");
  if (pages.length === 0) report("site", ["nothing is built yet, run npm run build first"]);
  else
    report("site", [
      ...checkPages(pages, isFile),
      ...checkClasses(pages, css),
      ...checkAddresses(
        pages.map((p) => p.url.replace(siteUrl, "/")),
        known,
      ),
    ]);
}
