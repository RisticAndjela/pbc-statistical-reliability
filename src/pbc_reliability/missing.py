"""S2: values removed under known rules, and three ways of handling the gaps.

Every simulated cohort holds albumin (always observed) and bilirubin (partly removed). The target is mean
bilirubin, whose true value is known.
"""

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import stats as sps
from scipy.special import expit

from .config import ALPHA
from .duplication import cohens_d
from .simulation import proportion_se
from .stats import t_interval

MECHANISMS = ["MCAR", "MAR", "MNAR"]
SLOPE = 1.0  # log-odds of being missing per standard deviation of the driving variable


class Population:
    """Source of (albumin, bilirubin) pairs with a known mean bilirubin."""

    def __init__(self, albumin: np.ndarray, bilirubin: np.ndarray, parametric: bool):
        self.albumin, self.log_bili, self.parametric = albumin, np.log(bilirubin), parametric
        self.a_mean, self.a_sd = albumin.mean(), albumin.std(ddof=1)
        fit = sps.linregress(albumin, self.log_bili)
        self.slope, self.intercept = fit.slope, fit.intercept
        self.resid_sd = np.sqrt(((self.log_bili - fit.intercept - fit.slope * albumin) ** 2).sum()
                                / (len(albumin) - 2))
        self.y_mean = self.intercept + self.slope * self.a_mean
        self.y_sd = np.hypot(self.slope * self.a_sd, self.resid_sd)
        self.truth = np.exp(self.y_mean + self.y_sd**2 / 2) if parametric else bilirubin.mean()

    def sample(self, rng: np.random.Generator, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Albumin and ln(bilirubin), either from the fitted normal model or by drawing real patients."""
        if self.parametric:
            a = rng.normal(self.a_mean, self.a_sd, size)
            return a, rng.normal(self.intercept + self.slope * a, self.resid_sd)
        i = rng.integers(0, len(self.albumin), size)
        return self.albumin[i], self.log_bili[i]

    def driver(self, mechanism: str, a: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Standardised variable that decides who is missing: nothing, low albumin or high bilirubin."""
        if mechanism == "MCAR":
            return np.zeros_like(a)
        if mechanism == "MAR":
            return -(a - self.a_mean) / self.a_sd
        if mechanism == "MNAR":
            return (y - self.y_mean) / self.y_sd
        raise ValueError(mechanism)


def calibrate(z: np.ndarray, rate: float) -> float:
    """Intercept for which expit(intercept + SLOPE * z) averages to the wanted missing rate."""
    return optimize.brentq(lambda c: expit(c + SLOPE * z).mean() - rate, -20, 20)


def complete_case(v: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean of the observed values. Returns estimate, standard error and degrees of freedom."""
    n = seen.sum(axis=1)
    mean = np.where(seen, v, 0).sum(axis=1) / n
    ss = (np.where(seen, v - mean[:, None], 0) ** 2).sum(axis=1)
    return mean, np.sqrt(ss / (n - 1) / n), n - 1


def mean_imputation(v: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fill gaps with the observed mean, then treat the filled values as measured."""
    mean, se, df = complete_case(v, seen)
    n, total = df + 1, v.shape[1]
    ss = se**2 * n * df  # filled values sit at the mean and add nothing to the sum of squares
    return mean, np.sqrt(ss / (total - 1) / total), np.full_like(n, total - 1)


def multiple_imputation(a: np.ndarray, y: np.ndarray, seen: np.ndarray, m: int,
                        rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute ln(bilirubin) from albumin m times with parameter uncertainty; combine by Rubin's rules."""
    n, total = seen.sum(axis=1), a.shape[1]
    pick = lambda q: np.where(seen, q, 0).sum(axis=1)
    a_bar, y_bar = pick(a) / n, pick(y) / n
    ac = a - a_bar[:, None]
    sxx = pick(ac**2)
    slope = pick(ac * (y - y_bar[:, None])) / sxx
    sse = pick((y - y_bar[:, None] - slope[:, None] * ac) ** 2)
    observed = np.where(seen, np.exp(y), 0)
    means, variances = [], []
    for _ in range(m):
        sigma = np.sqrt(sse / rng.chisquare(n - 2))
        level = y_bar + sigma / np.sqrt(n) * rng.normal(size=len(n))
        tilt = slope + sigma / np.sqrt(sxx) * rng.normal(size=len(n))
        filled = level[:, None] + tilt[:, None] * ac + sigma[:, None] * rng.normal(size=a.shape)
        v = np.where(seen, observed, np.exp(filled))
        means.append(v.mean(axis=1))
        variances.append(v.var(axis=1, ddof=1) / total)
    within, between = np.mean(variances, axis=0), np.var(means, axis=0, ddof=1)
    combined = within + (1 + 1 / m) * between
    share = (1 + 1 / m) * between / combined
    # Barnard-Rubin degrees of freedom, which never exceed those of the complete data
    complete_df = total / (total + 2) * (total - 1) * (1 - share)
    return np.mean(means, axis=0), np.sqrt(combined), 1 / (share**2 / (m - 1) + 1 / complete_df)


def experiment(pop: Population, mechanism: str, rate: float, n: int, n_sim: int, m: int,
               rng: np.random.Generator, chunk: int = 500) -> pd.DataFrame:
    """Bias, coverage and width of the 95% interval for each method."""
    a, y = pop.sample(rng, (400, 1000))
    cut = calibrate(pop.driver(mechanism, a, y), rate)
    results: dict[str, list] = {"complete cases": [], "mean imputation": [], "multiple imputation": []}
    kept = []
    for start in range(0, n_sim, chunk):
        a, y = pop.sample(rng, (min(chunk, n_sim - start), n))
        seen = rng.random(a.shape) >= expit(cut + SLOPE * pop.driver(mechanism, a, y))
        v = np.exp(y)
        kept.append(seen.sum(axis=1))
        results["complete cases"].append(complete_case(v, seen))
        results["mean imputation"].append(mean_imputation(v, seen))
        results["multiple imputation"].append(multiple_imputation(a, y, seen, m, rng))
    rows = []
    for method, parts in results.items():
        estimate, se, df = (np.concatenate(q) for q in zip(*parts))
        half = sps.t.ppf(1 - ALPHA / 2, df) * se
        cover = (np.abs(estimate - pop.truth) <= half).mean()
        rows.append({"mechanism": mechanism, "missing": rate, "method": method,
                     "patients_observed": np.concatenate(kept).mean(), "bias": estimate.mean() - pop.truth,
                     "bias_pct": 100 * (estimate.mean() / pop.truth - 1),
                     "bias_mc_se": estimate.std(ddof=1) / np.sqrt(n_sim), "coverage": cover,
                     "coverage_mc_se": proportion_se(cover, n_sim), "mean_width": 2 * half.mean()})
    return pd.DataFrame(rows)


def compare_groups(df: pd.DataFrame, group: pd.Series, cols: list[str]) -> pd.DataFrame:
    """Welch tests of fully observed variables between two groups, with Bonferroni-adjusted p-values."""
    rows = []
    for col in cols:
        x, y = df.loc[group, col].to_numpy(float), df.loc[~group, col].to_numpy(float)
        p = sps.ttest_ind(x, y, equal_var=False).pvalue
        rows.append({"variable": col, "mean_in_trial": x.mean(), "mean_outside": y.mean(),
                     "cohens_d": cohens_d(x, y), "p": p, "p_bonferroni": min(1.0, p * len(cols))})
    return pd.DataFrame(rows)


def cholesterol_example(chol: pd.Series) -> pd.DataFrame:
    """The filling used in dataset C, applied to the real gaps in cholesterol."""
    rows = []
    for name, x in (("complete cases", chol.dropna()), ("mean imputation", chol.fillna(chol.mean()))):
        lo, hi = t_interval(x.to_numpy())
        rows.append({"method": name, "n": len(x), "mean": x.mean(), "sd": x.std(), "lower": lo, "upper": hi,
                     "width": hi - lo})
    return pd.DataFrame(rows)
