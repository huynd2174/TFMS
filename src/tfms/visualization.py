"""Plot style and helpers. One categorical palette, fixed per ticker, used in every figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Colour-blind-checked categorical order; each ticker always gets the same colour.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TICKER_COLORS = {"AAPL": PALETTE[0], "AMZN": PALETTE[1], "GOOG": PALETTE[2], "MSFT": PALETTE[3], "TSLA": PALETTE[4]}
NEUTRAL = "#5f5f5f"      # benchmarks and baselines
HIGHLIGHT = "#257de0"    # the model or series the chart is about
MUTED = "#b9b9b9"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f2a3a3", "#c62f30"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#9dc8f7", "#257de0", "#0e3d7e"])


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cfcfcf",
        "axes.grid": True,
        "grid.color": "#ececec",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.labelsize": 10.5,
        "axes.labelcolor": "#333333",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "legend.frameon": False,
        "font.size": 10.5,
        "lines.linewidth": 1.8,
    })


def save(fig, name: str, fig_dir: Path | str | None) -> None:
    """Save a figure as PNG when an output folder is configured."""
    if fig_dir is None:
        return
    path = Path(fig_dir)
    path.mkdir(parents=True, exist_ok=True)
    fig.savefig(path / f"{name}.png", bbox_inches="tight")


def pct_axis(ax, axis: str = "y", decimals: int = 0) -> None:
    from matplotlib.ticker import PercentFormatter

    fmt = PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def label_line_ends(ax, ends, x, log: bool = False, min_gap: float = 0.045, fontsize: float = 9.5) -> None:
    """Direct labels at the right end of lines, nudged apart so they never overlap.

    ``ends`` is a list of (y value, text). ``min_gap`` is a fraction of the axis height.
    """
    import numpy as np

    lo, hi = ax.get_ylim()
    tf = (np.log10 if log else (lambda v: v))
    span = tf(hi) - tf(lo)
    pos = sorted(((tf(y) - tf(lo)) / span, y, t) for y, t in ends)
    placed = []
    for frac, _, text in pos:
        if placed and frac - placed[-1][0] < min_gap:
            frac = placed[-1][0] + min_gap
        placed.append((frac, text))
    for frac, text in placed:
        ax.annotate(text, xy=(x, frac), xycoords=("data", "axes fraction"), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=fontsize, color="#191919", annotation_clip=False)
