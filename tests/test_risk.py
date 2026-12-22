"""Risk statistics by hand and against closed forms."""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
from scipy.stats import norm

import backtest_inference as bi


def test_total_return_and_drawdown_by_hand() -> None:
    r = [0.10, -0.50, 0.20, 1.00]
    assert float(bi.total_return(r)) == pytest.approx(1.1 * 0.5 * 1.2 * 2 - 1)
    assert float(bi.max_drawdown(r)) == pytest.approx(-0.5)
    assert float(bi.max_drawdown([0.1, 0.0, 0.2])) == 0


def test_a_loss_in_the_first_period_is_a_drawdown() -> None:
    assert float(bi.max_drawdown([-0.5, 0.1, 0.1])) == pytest.approx(-0.5)


def test_statistics_reduce_the_last_axis() -> None:
    paths = np.random.default_rng(0).normal(0, 0.01, (7, 50))
    for f in (bi.total_return, bi.max_drawdown, bi.value_at_risk, bi.expected_shortfall):
        assert f(paths) == pytest.approx([float(f(p)) for p in paths])


def test_tail_statistics_by_hand() -> None:
    r = np.array([-0.05, -0.03, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    assert float(bi.value_at_risk(r, 0.2)) == 0.03
    assert float(bi.expected_shortfall(r, 0.2)) == pytest.approx(0.04)
    # 25% of ten returns is two and a half of them.
    assert float(bi.expected_shortfall(r, 0.25)) == pytest.approx((0.05 + 0.03 + 0.005) / 2.5)
    assert float(bi.expected_shortfall(r, 0.05)) == 0.05
    assert float(bi.value_at_risk(r, 0.25)) == 0.01  # the third worst
    # 0.07 * 100 is 7.000000000000001 in floating point: still the seventh worst.
    hundred = np.arange(100.0)
    assert float(bi.value_at_risk(hundred, 0.07)) == -6
    assert float(bi.expected_shortfall(hundred, 0.07)) == pytest.approx(-3.0)


def test_tail_statistics_of_a_normal() -> None:
    x = np.random.default_rng(1).standard_normal(1_000_000)
    assert float(bi.value_at_risk(x)) == pytest.approx(norm.ppf(0.95), abs=0.01)
    assert float(bi.expected_shortfall(x)) == pytest.approx(
        norm.pdf(norm.ppf(0.05)) / 0.05, abs=0.01
    )
    with pytest.raises(ValueError, match="tail"):
        bi.value_at_risk(x, 0)


@pytest.mark.parametrize(
    "f", [bi.total_return, bi.max_drawdown, bi.value_at_risk, bi.expected_shortfall]
)
def test_bad_inputs_are_refused(f: Callable[[npt.ArrayLike], npt.NDArray[np.float64]]) -> None:
    masked = np.ma.masked_invalid([0.01, np.nan, -0.05])
    for bad in ([0.01, np.nan, -0.05], [0.01, np.inf], masked):
        with pytest.raises(ValueError, match="decide how to treat"):
            f(bad)
    for empty in ([], np.empty((3, 0)), np.empty((0, 3))):
        with pytest.raises(ValueError, match="at least 1"):
            f(empty)
    with pytest.raises(ValueError, match="single number"):
        f(0.1)


def test_a_loss_beyond_everything_is_refused() -> None:
    for f in (bi.total_return, bi.max_drawdown):
        with pytest.raises(ValueError, match="more than everything"):
            f([0.1, -1.5])
        assert float(f([0.1, -1.0, 0.5])) == -1  # losing exactly everything is allowed
