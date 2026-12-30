"""
The site's colours for plots, read from the stylesheet the site itself uses.

There is no list of colours in this file. To change one, edit
bhuv-webpage/assets/css/colours.css, and pages, explainers and new plots follow.

    from design_config import create_plotly_layout, create_trace_style

    fig = go.Figure(go.Scatter(x=x, y=y, name="A", **create_trace_style(0)))
    fig.update_layout(create_plotly_layout("Title", "X axis", "Y axis"))
"""

import re
from pathlib import Path
from typing import Any

STYLESHEET = Path(__file__).parent / "bhuv-webpage" / "assets" / "css" / "colours.css"


def read_colours(css: str) -> dict[str, str]:
    """The light mode colours, by name: {"paper": "#...", "blue": "#...", ...}."""
    light = css.split("\n.dark {")[0]
    return dict(re.findall(r"--([\w-]+): (#[0-9a-f]{3,6});", light))


COLOURS = read_colours(STYLESHEET.read_text(encoding="utf-8"))

# Use these in order: the first series is blue, the second orange.
PLOT_COLOURS = [COLOURS[name] for name in ("blue", "orange", "purple", "green", "red")]


def get_plot_color(index: int) -> str:
    """The colour of a series by its number, starting again after the fifth."""
    return PLOT_COLOURS[index % len(PLOT_COLOURS)]


def create_plotly_layout(
    title: str = "", xaxis_title: str = "", yaxis_title: str = "", **kwargs: Any
) -> dict[str, Any]:
    """A Plotly layout on the site's paper colour. Anything in kwargs replaces the default."""
    grid = {"gridcolor": COLOURS["line"], "gridwidth": 1}
    layout: dict[str, Any] = {
        "plot_bgcolor": COLOURS["paper"],
        "paper_bgcolor": COLOURS["paper"],
        "width": 800,
        "height": 600,
        "xaxis": {"title": {"text": xaxis_title}, **grid},
        "yaxis": {"title": {"text": yaxis_title}, **grid},
    }
    if title:
        layout["title"] = {"text": title}
    return layout | kwargs


def create_trace_style(
    color_index: int = 0, mode: str = "lines+markers"
) -> dict[str, Any]:
    """The line and marker style of one Plotly series."""
    color = get_plot_color(color_index)
    return {
        "mode": mode,
        "line": {"color": color, "width": 2},
        "marker": {"color": color, "size": 8},
    }


def configure_matplotlib() -> None:
    """Make new matplotlib figures look like the site."""
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.rcParams.update(
        {
            "figure.facecolor": COLOURS["paper"],
            "axes.facecolor": COLOURS["paper"],
            "axes.edgecolor": COLOURS["line"],
            "axes.grid": True,
            "grid.color": COLOURS["line"],
            "grid.linewidth": 0.5,
            "axes.prop_cycle": cycler("color", PLOT_COLOURS),
            "font.family": "monospace",
            "font.size": 10,
            "figure.figsize": (10, 6),
        }
    )


if __name__ == "__main__":
    for name, value in COLOURS.items():
        print(f"{name:20} {value}")
