"""Figures for scenario S0."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

BLUE, ORANGE, GREY = "#1F5A92", "#C8641B", "#6B6B6B"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def bilirubin_shape(x: np.ndarray, path: Path) -> None:
    """Histogram, boxplot and Q-Q plot of bilirubin on the raw and log scales."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), layout="constrained")
    rows = [(x, "Bilirubin (mg/dl)", "Raw scale", ORANGE),
            (np.log(x), "ln(bilirubin)", "Log scale", BLUE)]
    for (hist, box, qq), (v, label, title, color) in zip(axes, rows):
        hist.hist(v, bins=30, color=color, rwidth=0.92)
        hist.set(xlabel=label, ylabel="Number of patients", title=f"{title}: histogram")
        box.boxplot(v, orientation="horizontal", widths=0.5, medianprops={"color": "black", "linewidth": 2},
                    flierprops={"marker": "o", "markersize": 3, "markeredgecolor": color})
        box.set(xlabel=label, yticks=[], title="Boxplot")
        (theory, ordered), (slope, intercept, _) = stats.probplot(v)
        qq.plot(theory, ordered, "o", ms=3, color=color)
        qq.plot(theory, intercept + slope * theory, color="black", lw=1)
        qq.set(xlabel="Theoretical normal quantiles", ylabel=label, title="Q-Q plot")
    _save(fig, path)


def missingness_by_group(table: pd.DataFrame, path: Path) -> None:
    """Percentage of missing values per column, by subgroup."""
    wide = table.pivot(index="column", columns="group", values="missing_pct")
    wide = wide[wide.max(axis=1) > 0].sort_values(list(wide.columns)[::-1])
    y = np.arange(len(wide))
    fig, ax = plt.subplots(figsize=(7, 0.36 * len(wide) + 1.6), layout="constrained")
    ax.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#CCCCCC", lw=1.5, zorder=1)
    for col, color, marker in zip(wide.columns, (BLUE, ORANGE), ("o", "s")):
        n = table.loc[table["group"] == col, "n"].iloc[0]
        ax.scatter(wide[col], y, color=color, marker=marker, s=36, zorder=2, label=f"{col} (n = {n})")
    ax.set(yticks=y, yticklabels=wide.index, xlabel="Missing values (%)", xlim=(-3, 103))
    ax.grid(axis="x", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(loc="outside lower center", ncols=2)
    _save(fig, path)
