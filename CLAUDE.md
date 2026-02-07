# Project Guide

## Quick Start

```bash
cd bhuv-webpage
hugo server
```

The Hugo site lives in `bhuv-webpage/`, not the repo root. Always run Hugo commands from there.

## Project Structure

```
bhuv-webpage/
  content/posts/          # Blog posts (some as .md, some as folder/index.md with assets)
  content/about.md        # About page (type "page", not "posts")
  content/publications.md # Publications page
  layouts/_default/       # Project-level overrides of theme templates
    single.html           # Post/page layout (overrides theme — includes TOC sidebar)
    list.html             # List/home layout (overrides theme — includes reading pills)
    baseof.html           # Base layout override
  assets/custom.css       # All custom styles (fonts, TOC, reading pills, dark mode)
  static/toc.js           # Scroll-tracking JS for TOC sidebar
  static/fonts/           # Self-hosted fonts
  themes/paper/           # Paper theme (frozen git submodule, DO NOT edit)
  themes/hugo-notice/     # Notice shortcode theme (frozen git submodule, DO NOT edit)
  hugo.toml               # Site config
```

## Key Conventions

### Themes are frozen submodules
Both `themes/paper` and `themes/hugo-notice` are pinned git submodules. They will never change unless explicitly updated. Override theme templates by placing files in `layouts/`, never edit files inside `themes/`.

### Template overrides
`layouts/_default/single.html` is a copy of the theme's `single.html` with TOC sidebar added. If you ever update the Paper theme submodule, you must diff and re-sync this file.

### Front matter format
Posts use TOML front matter (`+++`). Key fields:
- `title` — post title
- `date` — publish date (YYYY-MM-DD)
- `category` — `"musing"` or `"treatise"` (controls reading pill badge)
- `tags` — array of tag strings

### Content types matter
- `type "posts"` — blog posts, get TOC sidebar + reading pills
- `type "page"` — static pages (about, publications), no TOC or pills

### Styling
- **Body font**: Spectral (self-hosted)
- **Heading font**: JunicodeVF (self-hosted)
- **Dark mode**: Uses `.dark` class on `<html>`, toggled by theme JS
- **All custom CSS** goes in `assets/custom.css` — the theme picks it up automatically
- Reading pills: `.reading-pill-musing` (orange) and `.reading-pill-treatise` (purple)

## Configurable Parameters (hugo.toml `[params]`)

| Param | Default | Description |
|---|---|---|
| `tocMinHeadings` | `3` | Minimum number of headings in a post before the TOC sidebar is shown |
| `color` | `"linen"` | Theme background color |
| `monoDarkIcon` | `true` | Monochrome dark mode toggle icon |

## Things to Watch Out For

- Posts can be either standalone `.md` files or `folder/index.md` (page bundles with local assets). Both patterns are used.
- The `list.html` has reading pill logic that auto-categorizes posts without a `category` field based on reading time (<=4 min = musing, >4 min = treatise).
- `hugo.toml` has `[markup.goldmark.renderer] unsafe = true` — raw HTML in markdown is allowed.
- The TOC sidebar only appears on viewports >= 1280px wide. On narrower screens it's hidden via CSS.
