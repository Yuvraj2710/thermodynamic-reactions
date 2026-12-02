"""Figure helpers for plotting reaction results with matplotlib.

matplotlib stays optional: it is imported only when a figure is made, so the
rest of the package never needs it.
"""

from __future__ import annotations

# Categorical palette in fixed order: blue, orange, aqua, yellow, magenta,
# green, violet, red. Neighbouring hues stay distinguishable under the common
# forms of colour-vision deficiency, so series are told apart by colour alone;
# assign them in this order rather than cycling past the eighth.
COLORS = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
]

TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def setup_figure(nrows: int = 1, ncols: int = 1, width: float = 6.4, height: float = 4.0,
                 **subplots_kw):
    """A figure styled for reaction results, and its axes.

    The grid is light and drawn below the data, the top and right spines are
    removed, and successive lines take COLORS in order.

    Parameters:
        nrows, ncols: grid of axes
        width, height: size of each axes panel [inch]
        **subplots_kw: passed on to matplotlib.pyplot.subplots

    Returns:
        (figure, axes), axes being a single Axes for one panel and an array
        otherwise, as from matplotlib.pyplot.subplots
    """
    try:
        import matplotlib.pyplot as plt
        from cycler import cycler
    except ImportError as exc:
        raise ImportError(
            "Plotting needs matplotlib: pip install matplotlib (or the 'plots' extra)."
        ) from exc

    subplots_kw.setdefault("figsize", (width * ncols, height * nrows))
    subplots_kw.setdefault("constrained_layout", True)
    figure, axes = plt.subplots(nrows, ncols, **subplots_kw)

    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        ax.set_prop_cycle(cycler(color=COLORS))
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=TEXT)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)

    return figure, axes
