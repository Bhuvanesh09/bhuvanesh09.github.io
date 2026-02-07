# Changelog

## 2026-02-08 — TOC Sidebar

Added a LessWrong-style scrolling Table of Contents sidebar for blog posts.

**What changed:**
- `hugo.toml` — Added `[markup.tableOfContents]` config (h2-h3) and `tocMinHeadings` param
- `layouts/_default/single.html` — Created project-level override with TOC `<aside>` element
- `assets/custom.css` — Added TOC positioning, active state, responsive hiding, dark mode styles
- `static/toc.js` — Scroll-tracking script that highlights current section in TOC

**Behavior:**
- Fixed sidebar in left margin on viewports >= 1280px
- Hidden on narrower screens (phones, tablets)
- Only renders on posts with >= `tocMinHeadings` headings (default: 3)
- Current section highlights as you scroll; click to smooth-scroll

## 2026-01-18 — Reading Pills

Added musing/treatise category badges to blog post listings.

## 2026-01-18 — Spectral Font

Switched body typography to self-hosted Spectral font, JunicodeVF for headings.

## 2026-01-05 — Initial Blog Posts

First posts published: "The Epidemic of Performative Reading", site setup with Paper theme.
