"""S1: what happens to intervals and tests when copies are counted as new patients."""

import numpy as np
import pandas as pd
from scipy import stats as sps

from .config import ALPHA


def duplicate(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """Repeat every row k times; copies keep the patient's ID."""
    return df.loc[df.index.repeat(k)].reset_index(drop=True)


def patient_bootstrap_means(ids: np.ndarray, x: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Resample patients, not rows; a drawn patient brings all of its rows along."""
    _, code = np.unique(ids, return_inverse=True)
    totals, sizes = np.bincount(code, weights=x), np.bincount(code)
    draws = rng.integers(0, len(sizes), size=(n_boot, len(sizes)))
    return totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)


def expected_coverage(n: int, k: int, alpha: float = ALPHA) -> float:
    """Exact coverage of the naive t interval for a normal population when n patients are copied k times.

    The copies leave the mean unchanged, but the naive standard error becomes s * sqrt((n-1) / (n(kn-1))).
    """
    limit = sps.t.ppf(1 - alpha / 2, k * n - 1) * np.sqrt((n - 1) / (k * n - 1))
    return float(2 * sps.t.cdf(limit, n - 1) - 1)


def expected_width_ratio(n: int, k: int, alpha: float = ALPHA) -> float:
    """Width of the naive t interval on k copies, relative to the interval on unique patients."""
    q = 1 - alpha / 2
    return float(sps.t.ppf(q, k * n - 1) / sps.t.ppf(q, n - 1) * np.sqrt((n - 1) / (k * n - 1)))


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    pooled = ((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / (len(x) + len(y) - 2)
    return float((np.mean(x) - np.mean(y)) / np.sqrt(pooled))
