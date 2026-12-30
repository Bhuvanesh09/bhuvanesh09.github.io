// Rules on the finished pages in bhuv-webpage/public.
import { existsSync, globSync, readFileSync, statSync } from "node:fs";
import { parse, type DefaultTreeAdapterTypes as Tree } from "parse5";
import { publicDir, report, siteUrl } from "./report.ts";

export interface Page {
  url: string;
  ids: Set<string>;
  links: string[];
  /** Pictures, videos and scripts, which a reader downloads without asking. */
  downloads: string[];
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

  const source = attributes.get("src");
  if (source !== undefined) page.downloads.push(source);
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
    downloads: [],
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

/** A colour or size name that nothing defines does nothing, without an error. */
export function checkVariables(pages: Page[], css: string): string[] {
  const all = [css, ...pages.map((page) => page.styles)].join("\n");
  const defined = new Set(Array.from(all.matchAll(/(--[\w-]+)\s*:/g), (match) => match[1]));
  const used = new Set(Array.from(all.matchAll(/var\(\s*(--[\w-]+)/g), (match) => match[1] ?? ""));
  return [...used]
    .filter((name) => !defined.has(name))
    .map((name) => `var(${name}) is used, but nothing defines it. Colours are in assets/css/colours.css`);
}

const largest = 2_000_000;

/** `sizeOf` gives the size in bytes of a file on this site, or undefined when there is none. */
export function checkSizes(pages: Page[], sizeOf: (path: string) => number | undefined): string[] {
  const problems = new Map<string, string>();
  for (const page of pages) {
    for (const link of page.downloads) {
      const target = new URL(link, page.url);
      const size = target.href.startsWith(siteUrl) ? sizeOf(decodeURIComponent(target.pathname)) : undefined;
      if (size !== undefined && size > largest)
        problems.set(
          target.pathname,
          `${target.pathname} is ${(size / 1e6).toFixed(1)} MB, the limit is ${largest / 1e6} MB. Use the image or video shortcode, or compress it`,
        );
    }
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
      ...checkVariables(pages, css),
      ...checkSizes(pages, (path) => (isFile(path) ? statSync(publicDir + path).size : undefined)),
      ...checkAddresses(
        pages.map((p) => p.url.replace(siteUrl, "/")),
        known,
      ),
    ]);
}
