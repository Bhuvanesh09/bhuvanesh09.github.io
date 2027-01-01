// Each rule must catch the mistake it exists for, and accept a correct page.
import assert from "node:assert/strict";
import { test } from "node:test";
import { isProblem } from "./build.ts";
import { checkFrontMatter } from "./content.ts";
import { brokenText } from "./exercise.ts";
import { siteUrl } from "./report.ts";
import { checkAddresses, checkClasses, checkPages, checkSizes, checkVariables, readPage } from "./site.ts";

const good = 'title = "T"\ndate = "2026-01-01"\ncategory = "musing"\ntags = []';
const post = (fields: string) => checkFrontMatter("posts/a.md", `+++\n${fields}\n+++\ntext`);

test("front matter", () => {
  assert.deepEqual(post(good), []);
  assert.match(post(good.replace("musing", "musnig")).join(), /category/);
  assert.match(post(good.replace("category", "kind")).join(), /kind/);
  assert.match(post(good.replace(/date.*\n/, "")).join(), /date/);
  assert.match(checkFrontMatter("talks/a.md", "+++\n+++").join(), /field list|front matter/);
});

const tag = '<script src="https://www.googletagmanager.com/gtag/js?id=G"></script>';
const check = (body: string, head = tag) =>
  checkPages([readPage(siteUrl, `<head>${head}</head><body>${body}</body>`)], (path) => path === "/a.png");

test("finished pages", () => {
  assert.deepEqual(check('<h1 id="x">T</h1><a href="#x">x</a><img src="a.png"><code>$$ not maths $$</code>'), []);
  assert.match(check("", tag + tag).join(), /2 analytics tags/);
  assert.match(check("", "").join(), /0 analytics tags/);
  assert.match(check('<a href="/gone/">x</a>').join(), /doesn't exist/);
  assert.match(check('<img src="b.png">').join(), /doesn't exist/);
  assert.match(check('<a href="#gone">x</a>').join(), /has no "gone"/);
  assert.match(check("$$x^2$$").join(), /KaTeX/);
});

test("classes", () => {
  const page = readPage(siteUrl, '<style>.b{}</style><p class="a b language-js"></p><p class="mt-13"></p>');
  assert.deepEqual(checkClasses([page], ".a:hover{}.mt-13{}"), []);
  assert.match(checkClasses([page], ".a{}").join(), /"mt-13"/);
});

test("colour names", () => {
  const page = readPage(siteUrl, "<style>p{--own:1;color:var(--own)}</style>");
  assert.deepEqual(checkVariables([page], ":root{--blue:#4a90c0}a{color:var(--blue)}"), []);
  assert.match(checkVariables([page], ":root{--blue:#4a90c0}a{color:var(--bleu)}").join(), /--bleu/);
});

test("file sizes", () => {
  const page = readPage(siteUrl, '<img src="a.gif"><a href="big.zip">x</a>');
  assert.deepEqual(
    checkSizes([page], () => 1_000_000),
    [],
  );
  assert.match(checkSizes([page], () => 9_000_000).join(), /a\.gif is 9\.0 MB/);
  assert.doesNotMatch(checkSizes([page], () => 9_000_000).join(), /big\.zip/);
});

test("addresses", () => {
  assert.deepEqual(checkAddresses(["/a/", "/tags/x/"], ["/a/"]), []);
  assert.match(checkAddresses([], ["/a/"]).join(), /no longer published/);
  assert.match(checkAddresses(["/b/"], []).join(), /is new/);
});

test("build warnings", () => {
  assert.ok(isProblem('WARN  Template /x.html is unused, source "/site/layouts/x.html"'));
  assert.ok(!isProblem("Total in 100 ms"));
});

test("broken numbers in text", () => {
  assert.deepEqual(brokenText("wait NaN h"), ["NaN"]);
  assert.deepEqual(brokenText("8.0 h, undefinedness"), []);
});
