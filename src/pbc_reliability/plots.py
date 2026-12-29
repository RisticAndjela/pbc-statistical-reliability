"""Figures for all scenarios."""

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


def duplication_intervals(widths: pd.DataFrame, cover: pd.DataFrame, patient: float, path: Path) -> None:
    """Interval width on the real cohort and coverage in simulation, against the number of copies."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    styles = {"t interval on rows": (ORANGE, "o", "-"), "bootstrap over rows": (GREY, "s", "--"),
              "bootstrap over patients": (BLUE, "^", "-")}
    for method, (color, marker, dash) in styles.items():
        d = widths[widths["method"] == method]
        left.plot(d["copies"], d["relative_width"], color=color, marker=marker, ls=dash, label=method)
    left.set(title="Real cohort: interval width", ylabel="Width relative to unique patients", ylim=(0, 1.15))
    for (name, d), marker in zip(cover.groupby("population", sort=False), ("o", "s", "D")):
        right.plot(d["copies"], 100 * d["coverage"], color=ORANGE, marker=marker, ls="none", mfc="none", ms=8,
                   label=f"t on rows, {name}")
    theory = cover.drop_duplicates("copies")
    right.plot(theory["copies"], 100 * theory["expected"], color="black", lw=1, label="t on rows, normal theory")
    right.axhline(100 * patient, color=BLUE, ls="--", label="bootstrap over patients, log-normal")
    right.set(title="Simulation: coverage of the 95% interval", ylabel="Coverage (%)", ylim=(0, 105))
    for ax in (left, right):
        ax.set(xlabel="Copies of each patient", xticks=sorted(cover["copies"].unique()))
        ax.legend(loc="lower left", fontsize=8)
    _save(fig, path)


def duplication_tests(rates: pd.DataFrame, path: Path) -> None:
    """Rejection rate against the true difference, before and after restoring the 5% error rate."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, layout="constrained")
    shades = ("black", BLUE, "#8A5FA8", ORANGE)
    for ax, column, title in zip(axes, ("rejected", "adjusted"),
                                 ("Rows counted as patients", "Error rate restored to 5%")):
        for (k, d), color, marker in zip(rates.groupby("copies"), shades, ("o", "s", "D", "^")):
            ax.plot(d["d"], 100 * d[column], color=color, marker=marker, ms=5, label=f"\u00d7{k}")
        ax.axhline(5, color=GREY, ls=":", lw=1)
        ax.set(title=title, xlabel="True difference (standard deviations)")
    axes[0].set(ylabel="Tests with p < 0.05 (%)", ylim=(0, 103))
    axes[0].legend(title="Copies", loc="lower right", bbox_to_anchor=(1, 0.08))
    axes[1].text(0.5, 25, "all four curves coincide", ha="right", color=GREY)
    _save(fig, path)


def missing_mechanisms(table: pd.DataFrame, path: Path) -> None:
    """Bias and coverage against the share of missing values: one column per mechanism, one line per method."""
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey="row", layout="constrained")
    styles = {"complete cases": (ORANGE, "o", "-"), "mean imputation": (GREY, "s", "--"),
              "multiple imputation": (BLUE, "^", "-")}
    for (bias, cover), (mechanism, group) in zip(axes.T, table.groupby("mechanism", sort=False)):
        for method, (color, marker, dash) in styles.items():
            d = group[group["method"] == method]
            bias.plot(100 * d["missing"], d["bias_pct"], color=color, marker=marker, ls=dash, label=method)
            cover.plot(100 * d["missing"], 100 * d["coverage"], color=color, marker=marker, ls=dash)
        bias.axhline(0, color="black", lw=0.8)
        cover.axhline(95, color="black", lw=0.8)
        bias.set(title=mechanism)
        cover.set(xlabel="Missing bilirubin values (%)", xticks=100 * table["missing"].unique(), ylim=(0, 103))
    axes[0, 0].set_ylabel("Bias of the mean (%)")
    axes[1, 0].set_ylabel("Coverage of the 95% interval (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    _save(fig, path)
