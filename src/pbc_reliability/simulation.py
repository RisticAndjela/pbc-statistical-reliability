"""Monte Carlo experiments for S1: the true mean and the true difference are known by construction.

Copying a sample k times leaves its mean unchanged and multiplies its sum of squares by k. The statistics on
copied data therefore follow exactly from the original sample, without building the k-times larger arrays.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats as sps

from .config import ALPHA
from .stats import bootstrap_means, percentile_interval

Sampler = Callable[[np.random.Generator, tuple[int, int]], np.ndarray]


def populations(x: np.ndarray) -> dict[str, tuple[Sampler, float]]:
    """Three populations modelled on the observed values, each with its known true mean."""
    mean, sd = x.mean(), x.std(ddof=1)
    mu, sigma = np.log(x).mean(), np.log(x).std(ddof=1)
    return {
        "normal": (lambda rng, size: rng.normal(mean, sd, size), mean),
        "log-normal": (lambda rng, size: rng.lognormal(mu, sigma, size), np.exp(mu + sigma**2 / 2)),
        "cohort as population": (lambda rng, size: rng.choice(x, size), mean),
    }


def proportion_se(p: float, n: int) -> float:
    """Monte Carlo standard error of an estimated proportion (binomial)."""
    return float(np.sqrt(p * (1 - p) / n))


def coverage(sampler: Sampler, truth: float, n: int, copies: list[int], n_sim: int,
             rng: np.random.Generator) -> pd.DataFrame:
    """Coverage of the t interval that treats every one of the k*n rows as a patient."""
    samples = sampler(rng, (n_sim, n))
    means = samples.mean(axis=1)
    ss = ((samples - means[:, None]) ** 2).sum(axis=1)
    rows = []
    for k in copies:
        half = sps.t.ppf(1 - ALPHA / 2, k * n - 1) * np.sqrt(k * ss / (k * n - 1) / (k * n))
        hit = np.abs(means - truth) <= half
        rows.append({"copies": k, "rows": k * n, "coverage": hit.mean(), "mc_se": proportion_se(hit.mean(), n_sim),
                     "mean_width": 2 * half.mean()})
    return pd.DataFrame(rows)


def patient_bootstrap_coverage(sampler: Sampler, truth: float, n: int, n_sim: int, n_boot: int,
                               rng: np.random.Generator) -> dict[str, float]:
    """Coverage of the percentile bootstrap over patients.

    With even duplication it gives the same interval for every k, so one run covers all of them.
    """
    hits, widths = 0, 0.0
    for sample in sampler(rng, (n_sim, n)):
        lo, hi = percentile_interval(bootstrap_means(sample, n_boot, rng))
        hits += lo <= truth <= hi
        widths += hi - lo
    p = hits / n_sim
    return {"coverage": p, "mc_se": proportion_se(p, n_sim), "mean_width": widths / n_sim}


def _welch(x: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Welch t statistic and p-value per simulation, with every value copied k times."""
    nx, ny = k * x.shape[1], k * y.shape[1]
    vx = k * x.var(axis=1) * x.shape[1] / (nx - 1) / nx
    vy = k * y.var(axis=1) * y.shape[1] / (ny - 1) / ny
    t = (x.mean(axis=1) - y.mean(axis=1)) / np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx**2 / (nx - 1) + vy**2 / (ny - 1))
    return t, 2 * sps.t.sf(np.abs(t), df)


def rejection_rates(n1: int, n2: int, effects: list[float], copies: list[int], n_sim: int,
                    rng: np.random.Generator) -> pd.DataFrame:
    """Share of Welch tests with p < alpha for two normal groups that differ by d standard deviations.

    At d = 0 this is the type I error. `adjusted` rejects only beyond the 95% quantile of |t| simulated under
    the null, so the test has its nominal error rate again and its power can be compared fairly.
    """
    x, y = rng.normal(size=(n_sim, n1)), rng.normal(size=(n_sim, n2))
    null_x, null_y = rng.normal(size=(n_sim, n1)), rng.normal(size=(n_sim, n2))
    rows = []
    for k in copies:
        critical = np.quantile(np.abs(_welch(null_x, null_y, k)[0]), 1 - ALPHA)
        for d in effects:
            t, p = _welch(x + d, y, k)
            rate = (p < ALPHA).mean()
            rows.append({"copies": k, "d": d, "rejected": rate, "mc_se": proportion_se(rate, n_sim),
                         "adjusted": (np.abs(t) > critical).mean()})
    return pd.DataFrame(rows)
