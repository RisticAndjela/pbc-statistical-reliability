import numpy as np
import pytest
from scipy import stats as sps

from pbc_reliability import stats


def test_t_interval_matches_scipy():
    x = np.random.default_rng(0).lognormal(size=50)
    expected = sps.t.interval(0.95, 49, loc=x.mean(), scale=sps.sem(x))
    assert np.allclose(stats.t_interval(x), expected)


def test_duplication_shrinks_t_interval_by_known_factor():
    x = np.random.default_rng(0).normal(size=400)
    width = lambda v: np.diff(stats.t_interval(v))[0]
    assert width(np.repeat(x, 5)) / width(x) == pytest.approx(1 / np.sqrt(5), rel=0.01)
