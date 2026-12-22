import math

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats as sps

import backtest_inference as bi


def test_clustered_t_by_hand() -> None:
    x = [2.0, 2.0, 0.0, 0.0, 4.0, 4.0]
    result = bi.clustered_t(x, ["a", "a", "b", "b", "c", "c"])
    # Mean 2; the clusters' residual sums are 0, -4 and 4.
    assert result.standard_error == pytest.approx(math.sqrt(32 * 3 / 2) / 6)
    assert (result.mean, result.degrees_of_freedom) == (2, 2)


def test_clustered_t_matches_statsmodels() -> None:
    rng = np.random.default_rng(0)
    group = rng.integers(0, 30, 400)
    x = rng.standard_normal(30)[group] + rng.standard_normal(400) + 0.2
    ours = bi.clustered_t(x, group)
    fit = sm.OLS(x, np.ones(400)).fit(cov_type="cluster", cov_kwds={"groups": group}, use_t=True)
    assert ours.t == pytest.approx(fit.tvalues[0])
    assert ours.p_value == pytest.approx(fit.pvalues[0])


def test_singleton_clusters_give_the_ordinary_t_test() -> None:
    x = np.random.default_rng(1).normal(0.1, 1, 50)
    ours, scipys = bi.clustered_t(x, np.arange(50)), sps.ttest_1samp(x, 0)
    assert (ours.t, ours.p_value) == pytest.approx((scipys.statistic, scipys.pvalue))


def test_mean_without_best() -> None:
    x = [0.1, -0.2, 5.0, 0.3, 2.0]
    assert bi.mean_without_best(x, 0) == pytest.approx(7.2 / 5)
    assert bi.mean_without_best(x, 2) == pytest.approx(0.2 / 3)
    values, token = [1.0, 1.0, 1.0, 9.0, -1.0, -1.0], ["a", "a", "a", "b", "c", "d"]
    assert bi.mean_without_best_clusters(values, token, 1) == pytest.approx(0.2)
    assert bi.mean_without_best_clusters(values, token, 2) == pytest.approx(-1)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="cannot remove"):
        bi.mean_without_best([1.0, 2.0], 2)
    with pytest.raises(ValueError, match="cannot remove"):
        bi.mean_without_best_clusters([1.0, 2.0], [0, 1], 2)
    with pytest.raises(ValueError, match="residuals sum to zero"):
        bi.clustered_t([1.0, 3.0, 2.0, 2.0], [0, 0, 1, 1])
