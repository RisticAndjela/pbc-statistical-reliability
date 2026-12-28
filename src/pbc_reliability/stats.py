"""Descriptive statistics and baseline 95% confidence intervals."""

import numpy as np
import pandas as pd
from scipy import stats

from .config import ALPHA


def describe(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for col in cols:
        x = df[col].dropna().to_numpy(float)
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        rows.append({"column": col, "n": len(x), "missing": int(df[col].isna().sum()),
                     "mean": x.mean(), "sd": x.std(ddof=1), "median": med,
                     "mode": pd.Series(x).mode().iloc[0], "q1": q1, "q3": q3, "iqr": q3 - q1,
                     "cv": x.std(ddof=1) / x.mean(), "skewness": stats.skew(x, bias=False),
                     "min": x.min(), "max": x.max()})
    return pd.DataFrame(rows)


def missingness(df: pd.DataFrame, by: pd.Series | None = None) -> pd.DataFrame:
    """Number and percentage of missing values, overall or by subgroup."""
    cols = [c for c in df.columns if c != "id"]
    groups = {"all": df} if by is None else {k: g for k, g in df.groupby(by)}
    rows = [{"group": k, "column": c, "n": len(g), "missing": int(g[c].isna().sum()),
             "missing_pct": 100 * g[c].isna().mean()} for k, g in groups.items() for c in cols]
    return pd.DataFrame(rows)


def t_interval(x: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """t interval for the mean; assumes that every element is an independent patient."""
    x = np.asarray(x, float)
    half = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean() - half, x.mean() + half


def bootstrap_means(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Means of samples drawn with replacement; one element = one patient."""
    x = np.asarray(x, float)
    return x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)


def percentile_interval(draws: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def baseline_intervals(x: np.ndarray, n_boot: int, rng: np.random.Generator) -> pd.DataFrame:
    """Baseline intervals: t and bootstrap for the mean, t on the log scale for the geometric mean."""
    x = np.asarray(x, float)
    log_ci = t_interval(np.log(x))
    rows = [("mean, t interval", x.mean(), *t_interval(x)),
            ("mean, patient bootstrap", x.mean(), *percentile_interval(bootstrap_means(x, n_boot, rng))),
            ("geometric mean, t on log scale", np.exp(np.log(x).mean()), *np.exp(log_ci))]
    out = pd.DataFrame(rows, columns=["method", "estimate", "lower", "upper"])
    out["width"] = out["upper"] - out["lower"]
    out.insert(1, "n", len(x))
    return out


def normality(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, float)
    raw, log = stats.shapiro(x), stats.shapiro(np.log(x))
    return {"W_raw": raw.statistic, "p_raw": raw.pvalue, "W_log": log.statistic, "p_log": log.pvalue,
            "skew_raw": stats.skew(x, bias=False), "skew_log": stats.skew(np.log(x), bias=False)}
