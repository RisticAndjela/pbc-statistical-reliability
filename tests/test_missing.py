import numpy as np
import pytest
from scipy import stats as sps
from scipy.special import expit

from pbc_reliability import missing as mis


@pytest.fixture
def cohort():
    rng = np.random.default_rng(0)
    a = rng.normal(3.5, 0.4, 400)
    return a, np.exp(4 - a + rng.normal(0, 0.8, 400))


def test_calibration_reaches_the_wanted_rate():
    z = np.random.default_rng(1).normal(size=50_000)
    assert expit(mis.calibrate(z, 0.3) + mis.SLOPE * z).mean() == pytest.approx(0.3)


def test_complete_case_and_mean_imputation_match_direct_calculation():
    rng = np.random.default_rng(2)
    v, seen = rng.lognormal(size=(1, 50)), rng.random((1, 50)) > 0.3
    x = v[0][seen[0]]
    mean, se, df = mis.complete_case(v, seen)
    assert (mean[0], se[0], df[0]) == pytest.approx((x.mean(), sps.sem(x), len(x) - 1))
    filled = np.where(seen[0], v[0], x.mean())
    mean, se, df = mis.mean_imputation(v, seen)
    assert (mean[0], se[0], df[0]) == pytest.approx((x.mean(), sps.sem(filled), 49))


def test_multiple_imputation_without_gaps_is_the_plain_mean(cohort):
    a, b = (q[None, :] for q in cohort)
    mean, se, _ = mis.multiple_imputation(a, np.log(b), np.ones_like(a, bool), 3, np.random.default_rng(3))
    assert (mean[0], se[0]) == pytest.approx((b.mean(), sps.sem(b[0])))


def test_known_behaviour_of_the_mechanisms(cohort):
    pop = mis.Population(*cohort, parametric=True)
    run = lambda mech: mis.experiment(pop, mech, 0.3, 400, 2000, 10, np.random.default_rng(4)).set_index("method")
    mcar, mar, mnar = map(run, mis.MECHANISMS)
    assert abs(mcar.loc["complete cases", "bias_pct"]) < 1
    assert mcar.loc["mean imputation", "coverage"] < 0.9
    assert mar.loc["complete cases", "bias_pct"] < -5
    assert abs(mar.loc["multiple imputation", "bias_pct"]) < 1.5
    assert mar.loc["multiple imputation", "coverage"] == pytest.approx(0.95, abs=0.02)
    assert mnar.loc["multiple imputation", "bias_pct"] < -5
