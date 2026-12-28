import numpy as np
import pytest
from scipy import stats as sps

from pbc_reliability import duplication as dup
from pbc_reliability import simulation as sim


def normal(rng, size):
    return rng.normal(0, 1, size)


def test_welch_shortcut_equals_scipy_on_copied_data():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(3, 20)), rng.normal(0.5, 2, size=(3, 30))
    t, p = sim._welch(x, y, 5)
    expected = sps.ttest_ind(np.repeat(x, 5, axis=1), np.repeat(y, 5, axis=1), axis=1, equal_var=False)
    assert np.allclose(t, expected.statistic) and np.allclose(p, expected.pvalue)


def test_coverage_agrees_with_theory():
    out = sim.coverage(normal, 0.0, 40, [1, 2, 10], 20_000, np.random.default_rng(1)).set_index("copies")
    for k in (1, 2, 10):
        assert out.loc[k, "coverage"] == pytest.approx(dup.expected_coverage(40, k), abs=0.015)


def test_type_one_error_rises_only_with_copies():
    out = sim.rejection_rates(50, 50, [0.0], [1, 5], 20_000, np.random.default_rng(2)).set_index("copies")
    assert out.loc[1, "rejected"] == pytest.approx(0.05, abs=0.01)
    assert out.loc[5, "rejected"] > 0.3
    assert out.loc[5, "adjusted"] == pytest.approx(0.05, abs=0.01)


def test_population_means_are_the_true_means():
    x = np.random.default_rng(3).lognormal(size=300)
    for sampler, truth in sim.populations(x).values():
        assert sampler(np.random.default_rng(4), (400, 1000)).mean() == pytest.approx(truth, rel=0.02)
