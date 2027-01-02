# bhuv's notebook

A personal site built with Hugo. Only what you can't see in the code is here.

## Before you start

- This repository is public, and a push to `main` publishes the site. Work on a branch and open a pull request. Bhuvanesh merges it.
- Often nobody reads the code, so the checks stand in for a review. Fix what a check finds, and don't loosen a check to get through. When something breaks that no check caught, add a check for it: that helps more than another line in this file.

## Checks

In `checks/`, with Node 24 and the Hugo version named in `.github/actions/install-hugo/action.yml`:

    npm ci && npx playwright install chromium
    npm run check

Every pull request runs the same as "Site checks". The "Pictures" run never fails: open its summary to see which pages look different, and make sure you meant each one. `leave-20-percent-empty` moves and `reasoning-gym` shuffles its questions, so those two can differ on every run.

## Where to look

| To | Read |
| --- | --- |
| add or change an explainer | `bhuv-webpage/assets/explainers/README.md` |
| choose a colour, font, plot style or picture format | `design-language.md` |
| know which fields a page may have | `checks/content.ts` |
| move or rename a page | the message of the address check in `checks/site.ts`. Old addresses must keep working |

## Easy to get wrong

- Hugo's template folders are `layouts/_partials` and `layouts/_shortcodes`. Many examples online still use the older names. There is no theme: every template is in `layouts/`.
- The charts in "Are in-house LLMs cheaper than API" are made by `PlotsAndNotebooks/generate_blog_plots.py`, and the charts and animations in the matrix post by `PlotsAndNotebooks/matrix_multiplication_blog/` and `ContextAnimation/MatrixMultiplication/`. Change the source, not only the output. Commit the finished file into the post, never the renderer's working files.
- Dependabot updates the npm packages and the GitHub actions. Nothing updates Hugo, Node, or Plotly and KaTeX in `layouts/_partials/`. Change those by hand, one per pull request.
- The checks don't run the publishing workflow, `.github/workflows/hugo.yaml`. After a change to it is merged, watch its run.
