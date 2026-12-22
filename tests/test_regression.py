import numpy as np
import pytest
import statsmodels.api as sm

import backtest_inference as bi


@pytest.mark.parametrize("lags", [None, 0, 1, 12])
@pytest.mark.parametrize("units", [1.0, 1e-6])
def test_against_statsmodels(lags: int | None, units: float) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 3)) * [1, 0.01, 5] * units
    y = 0.02 + x @ [0.5, 2, 0] / units + rng.standard_t(4, 300)
    ours = bi.newey_west(y, x, lags)
    fit = sm.OLS(y, sm.add_constant(x)).fit(
        cov_type="HAC", cov_kwds={"maxlags": ours.lags, "use_correction": False}, use_t=True
    )
    assert ours.coefficients == pytest.approx(fit.params)
    assert ours.standard_errors == pytest.approx(fit.bse)
    assert ours.p_values == pytest.approx(fit.pvalues)
    assert ours.r_squared == pytest.approx(fit.rsquared)
    assert ours.lags == (5 if lags is None else lags)


def test_attribution_recovers_known_exposures() -> None:
    rng = np.random.default_rng(1)
    market, value = rng.normal(0.0004, 0.01, 5000), rng.normal(0, 0.005, 5000)
    r = 0.0003 + 1.2 * market - 0.4 * value + rng.normal(0, 0.004, 5000)
    result = bi.factor_attribution(r, {"market": market, "value": value})
    assert result.alpha == pytest.approx(0.0003, abs=0.00015)
    assert result.loadings["market"].beta == pytest.approx(1.2, abs=0.02)
    assert result.loadings["value"].beta == pytest.approx(-0.4, abs=0.04)
    assert result.alpha_t > 3 and result.r_squared > 0.8


def test_loadings_keep_their_names() -> None:
    """In the order given, which here is not alphabetical."""
    rng = np.random.default_rng(3)
    size, market = rng.standard_normal((2, 500))
    r = 2 * size - 1 * market + rng.normal(0, 0.1, 500)
    loadings = bi.factor_attribution(r, {"size": size, "market": market}).loadings
    assert loadings["size"].beta == pytest.approx(2, abs=0.05)
    assert loadings["market"].beta == pytest.approx(-1, abs=0.05)


def test_default_lags() -> None:
    # floor(4 (n / 100)^(2/9)): 4.00, 4.91, 6.67, 8.19.
    assert [bi.newey_west_lags(n) for n in (100, 252, 1000, 2520)] == [4, 4, 6, 8]


def test_units_of_a_regressor_do_not_matter() -> None:
    rng = np.random.default_rng(4)
    x = rng.standard_normal((200, 3))
    y = x @ [1.0, 2.0, 3.0] + rng.standard_normal(200)
    units = np.array([1e-10, 1.0, 1e10])
    plain, scaled = bi.newey_west(y, x), bi.newey_west(y, x * units)
    assert scaled.t == pytest.approx(plain.t)
    assert scaled.coefficients[1:] * units == pytest.approx(plain.coefficients[1:])


def test_bad_inputs_are_refused() -> None:
    x = np.random.default_rng(2).standard_normal((50, 2))
    y = x[:, 0] + 1.0
    with pytest.raises(ValueError, match="collinear"):
        bi.newey_west(y, np.column_stack([x[:, 0], 3 * x[:, 0]]))
    with pytest.raises(ValueError, match="collinear"):
        bi.newey_west(y, np.ones(50))
    with pytest.raises(ValueError, match="one row for each"):
        bi.newey_west(y, x[:40])
    with pytest.raises(ValueError, match="NaN"):
        bi.newey_west(y, np.full(50, np.nan))
    with pytest.raises(ValueError, match="cannot fit"):
        bi.newey_west(y[:3], x[:3])
    with pytest.raises(ValueError, match="lags"):
        bi.newey_west(y, x, lags=50)
    with pytest.raises(ValueError, match="fits exactly"):
        bi.newey_west(y, x)
    with pytest.raises(ValueError, match="fits exactly"):
        bi.newey_west(np.ones(50), x)
    with pytest.raises(ValueError, match="at least one factor"):
        bi.factor_attribution(y, {})
    with pytest.raises(ValueError, match="one value per return"):
        bi.factor_attribution(y, {"a": x[:40, 0]})
