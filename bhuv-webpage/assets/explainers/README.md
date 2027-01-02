# Explainers

Each explainer is a page in `content/explainers/<name>/` and its working parts in `assets/explainers/<name>/`. Use the same `<name>` for both.

| File | What goes in it |
| --- | --- |
| `content/explainers/<name>/index.md` | title, date, format and description, no text |
| `content/explainers/<name>/thumb.svg` | the picture for the list of explainers |
| `assets/explainers/<name>/piece.html` | the words and the empty places for drawings, with ids. No scripts or styles |
| `assets/explainers/<name>/piece.css` | styles for this piece only. Colours come from `assets/css/colours.css` |
| `assets/explainers/<name>/model.ts` | the calculations, with nothing about the page |
| `assets/explainers/<name>/main.ts` | drawing and controls. Use the helpers in `assets/ts/explainer.ts`, and `assets/ts/canvas.ts` for a canvas |
| `checks/explainers/<name>.test.ts` | the calculations against known answers |

`queue-formula` is the one to copy.

Take the known answers from outside the code: a textbook value, a number quoted in the text, a limit such as zero load, or a simulation that doesn't use the formula. An answer copied from the program's own output proves nothing.

Then add the address to `checks/addresses.txt` and run `npm run check` in `checks/`.

A few explainers still have everything in `content/explainers/<name>/piece.html`, with `assets/explainers.js` behind them. Don't copy those.
