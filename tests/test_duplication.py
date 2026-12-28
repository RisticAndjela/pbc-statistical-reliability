import numpy as np
import pandas as pd
import pytest

from pbc_reliability import duplication as dup
from pbc_reliability import stats


def test_duplicate_keeps_patients_and_multiplies_rows():
    out = dup.duplicate(pd.DataFrame({"id": [1, 2], "x": [3.0, 4.0]}), 5)
    assert out["id"].value_counts().to_dict() == {1: 5, 2: 5}


def test_patient_bootstrap_ignores_even_duplication():
    x = np.random.default_rng(1).lognormal(size=60)
    ids = np.arange(60)
    once = dup.patient_bootstrap_means(ids, x, 200, np.random.default_rng(2))
    copied = dup.patient_bootstrap_means(np.repeat(ids, 10), np.repeat(x, 10), 200, np.random.default_rng(2))
    assert np.allclose(once, copied)


@pytest.mark.parametrize("k", [2, 5, 10])
def test_expected_width_ratio_matches_computed_intervals(k):
    x = np.random.default_rng(3).normal(size=80)
    width = lambda v: np.diff(stats.t_interval(v))[0]
    assert width(np.repeat(x, k)) / width(x) == pytest.approx(dup.expected_width_ratio(80, k))


def test_expected_coverage_is_nominal_without_copies():
    assert dup.expected_coverage(418, 1) == pytest.approx(0.95)
    assert dup.expected_coverage(418, 10) == pytest.approx(0.464, abs=0.002)


def test_cohens_d_known_value():
    assert dup.cohens_d(np.array([1.0, 2.0, 3.0]), np.array([0.0, 1.0, 2.0])) == pytest.approx(1.0)
