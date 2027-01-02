# Design language of bhuv's notebook

How the site should look, for anyone (or any agent) adding a page, a plot or an explainer.
This page has no colour codes or sizes on purpose. They live in the stylesheets, so there is one place to change them.

## Where things are

| What | Where |
|------|-------|
| Every colour, light and dark | `bhuv-webpage/assets/css/colours.css` |
| Fonts | `bhuv-webpage/assets/css/base.css` |
| Written content: headings, lists, quotes, code | `bhuv-webpage/assets/css/prose.css` |
| Page frame, post lists, buttons, labels | `bhuv-webpage/assets/css/site.css` |
| Explainers | `bhuv-webpage/assets/css/explainers.css` |
| Python plots in the same colours | `design_config.py` |

The linter fails on a colour written anywhere else in the stylesheets.

## Colours

- The page is cream paper with dark text. In dark mode the page is near black with light text.
- Blue, orange, purple, green and red are for lines and fills in plots and drawings, in that order.
- Those five are too light for text on the paper. For text in the same colours use the names ending in `-t`, like `--blue-t`. A test checks that they stay readable in both modes.
- Everything a reader can press works from the keyboard too, and shows when it has focus. `checks/accessibility.spec.ts` checks this on every page.
- One idea keeps one colour everywhere it appears: the drawing, the label and the sentence.

## Type

- Headings are in Junicode, bold and slightly narrow. The site loads a trimmed copy. `fonts/trim_junicode.py` makes it and says how to add a character.
- Headings go down one level at a time: `##` under the page title, then `###`. Screen reader users move around by them.
- Everything else is in Spectral.
- Code in explainers is in Fira Code. Code in posts uses the monospace font of the reader's own device.

## Plots

- The background is the paper colour, so a plot sits on the page without a box.
- Use lines with markers, a thin grid, and the series colours in order. `create_plotly_layout` and `create_trace_style` in `design_config.py` do this.

## Pictures and animations

- Use the `image` and `video` shortcodes, with a sentence in `alt` that says what is shown.
- Pictures are resized and converted when the site is built. Animations are MP4 files, not GIFs. The command to convert one is in `bhuv-webpage/layouts/_shortcodes/video.html`.
- Nothing a page loads may be over 2 MB, and the whole page has limits too, in `checks/weight.ts`. A check fails above them.

## Character

- **Clean and minimal:** generous white space, simple layouts
- **Technical and academic:** precise data visualisations
- **Approachable:** soft pastels, warm backgrounds
- **Professional:** consistent typography, clear hierarchy

When two of these pull apart: clarity first, then consistency, then readability, then simplicity.
