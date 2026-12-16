"""Shared matplotlib style for the project's figures (``scripts/plot_*.py``, sweeps, comparisons).

Every figure uses the same inks and series colours, so a controller has the same
colour in every plot, the web viewer and the rendered videos::

    from quadrl.plotting import TEXT, style_axes, use_style

    use_style()
    fig, ax = plt.subplots()
    ...
    style_axes(ax)

Importing this module does not import matplotlib; :func:`use_style` does.
"""

from __future__ import annotations

from typing import Any

from quadrl.viz import PALETTE

__all__ = ["GRID", "PALETTE", "PURPLE", "TEXT", "TEXT2", "style_axes", "use_style"]

#: Primary text ink, secondary text / tick ink and grid-line colour.
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
#: Fifth series colour, after the four of :data:`quadrl.viz.PALETTE`.
PURPLE = "#6a4ce2"


def use_style() -> None:
    """Set the project's base ``rcParams``: font and text colour."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})


def style_axes(ax: Any) -> None:
    """Light axes: no top/right spines, grey ticks, horizontal grid lines behind the data."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
