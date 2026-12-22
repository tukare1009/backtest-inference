import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import false_discovery_control
from statsmodels.stats.multitest import multipletests

import backtest_inference as bi

# Benjamini and Hochberg (1995), section 3.2: 15 tests from a clinical trial.
PAPER = [
    0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
    0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0000,
]  # fmt: skip


def test_the_1995_papers_example() -> None:
    """The paper rejects four hypotheses at a false discovery rate of 0.05."""
    assert (bi.benjamini_hochberg(PAPER) <= 0.05).sum() == 4
    assert (bi.holm(PAPER) <= 0.05).sum() == 3


@given(st.lists(st.floats(0, 1), min_size=1, max_size=40))
def test_against_scipy_and_statsmodels(p: list[float]) -> None:
    assert bi.benjamini_hochberg(p) == pytest.approx(false_discovery_control(p))
    assert bi.holm(p) == pytest.approx(multipletests(p, method="holm")[1])


def test_best_of_many() -> None:
    assert bi.best_of_many(0.05, 1) == pytest.approx(0.05)
    assert bi.best_of_many(0.01, 100) == pytest.approx(1 - 0.99**100)
    assert bi.best_of_many(1e-18, 10) == pytest.approx(1e-17)  # no loss for a tiny p
    assert bi.best_of_many(1.0, 5) == 1 and bi.best_of_many(0.0, 5) == 0
    smallest = np.random.default_rng(0).random((100_000, 20)).min(axis=1)
    assert (smallest <= 0.003).mean() == pytest.approx(bi.best_of_many(0.003, 20), abs=0.003)


def test_bad_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        bi.holm([0.1, 1.2])
    with pytest.raises(ValueError, match="NaN"):
        bi.benjamini_hochberg([0.1, float("nan")])
    with pytest.raises(ValueError, match="n_trials"):
        bi.best_of_many(0.1, 0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        bi.best_of_many(1.1, 2)
