"""The random-portfolio test: mechanics by enumeration, then size and power."""

from itertools import permutations

import numpy as np
import pytest

import backtest_inference as bi


def total(paths: np.ndarray) -> np.ndarray:
    return np.asarray(paths.sum(axis=-1))


def mean(paths: np.ndarray) -> np.ndarray:
    return np.asarray(paths.mean(axis=-1))


def pick_first(shape: tuple[int, ...]) -> np.ndarray:
    w = np.zeros(shape)
    w[:, :3] = 1 / 3
    return w


def test_relabel_matches_full_enumeration() -> None:
    rng = np.random.default_rng(0)
    r = rng.standard_normal((6, 5))
    w = np.zeros((6, 5))
    w[:3, 0], w[:3, 1], w[3:, 1], w[3:, 2] = 0.7, 0.3, 0.5, -0.5
    own = (w * r).sum()
    every = [(w * r[:, list(p)]).sum() for p in permutations(range(5))]
    result = bi.random_portfolio_test(r, w, statistic=total, samples=40_000)
    assert result.statistic == pytest.approx(own)
    assert result.p_value == pytest.approx(np.mean(np.array(every) >= own - 1e-12), abs=0.01)
    # Only outcomes that some relabelling can produce appear.
    gaps = np.abs(result.null_statistics[:500, None] - np.array(every)).min(axis=1)
    assert gaps.max() < 1e-12


def test_redraw_matches_full_enumeration() -> None:
    rng = np.random.default_rng(1)
    r = rng.standard_normal((4, 4))
    w = np.zeros((4, 4))
    w[:2, 0], w[2:, 3] = 1, 1
    first, second = r[:2].sum(axis=0), r[2:].sum(axis=0)
    every = np.add.outer(first, second).ravel()
    own = first[0] + second[3]
    result = bi.random_portfolio_test(r, w, null="redraw", statistic=total, samples=40_000)
    assert result.p_value == pytest.approx(np.mean(every >= own - 1e-12), abs=0.01)


def test_new_picks_start_on_the_flagged_rows() -> None:
    r = np.array([[0.0, 1.0], [0.0, 10.0], [0.0, 100.0], [0.0, 1000.0]])
    w = np.tile([1.0, 0.0], (4, 1))
    flags = np.array([True, False, True, False])
    result = bi.random_portfolio_test(
        r, w, null="redraw", rebalance=flags, statistic=total, samples=200
    )
    assert set(result.null_statistics) == {0.0, 11.0, 1100.0, 1111.0}


def test_the_units_of_returns_do_not_change_the_p_value() -> None:
    r = np.random.default_rng(6).standard_normal((60, 10))
    w = pick_first(r.shape)
    p = {
        bi.random_portfolio_test(r * unit, w, statistic=mean, samples=300).p_value
        for unit in (1e-12, 1.0, 1e6)
    }
    assert len(p) == 1


def test_a_portfolio_that_is_flat_but_for_rounding_has_no_sharpe_ratio() -> None:
    """Holding every asset earns exactly nothing against the equal-weighted market."""
    r = np.random.default_rng(7).normal(0, 0.01, (250, 10))
    r -= r.mean(axis=1, keepdims=True)
    everything = np.full_like(r, 0.1)
    with pytest.raises(ValueError, match="constant"):
        bi.random_portfolio_test(r, everything, samples=50)
    assert bi.random_portfolio_test(r, everything, statistic=mean, samples=50).p_value == 1


def test_redraw_only_picks_eligible_assets() -> None:
    r = np.tile([0.0, 1.0, 100.0], (4, 1))
    r[2:, 2] = np.nan
    w = np.tile([1.0, 0.0, 0.0], (4, 1))
    eligible = np.tile([True, True, False], (4, 1))
    result = bi.random_portfolio_test(
        r, w, null="redraw", eligible=eligible, statistic=total, samples=200
    )
    assert set(result.null_statistics) == {0.0, 4.0}


@pytest.mark.parametrize("null", ["relabel", "redraw"])
def test_holding_every_asset_is_never_skill(null: bi.Null) -> None:
    """Every random portfolio is then the strategy itself, so all of them tie."""
    for seed in range(20):
        r = np.random.default_rng(seed).normal(0, 0.01, (250, 10))
        result = bi.random_portfolio_test(r, np.full_like(r, 0.1), null=null, samples=50)
        assert result.p_value == 1


def pick(rng: np.random.Generator, periods: int, turnover: bool) -> np.ndarray:
    """Equal weights in 8 of 40 assets at random, for periods of 21 rows."""
    w = np.zeros((periods * 21, 40))
    names = rng.choice(40, 8, replace=False)
    for i in range(periods):
        if turnover:
            names = rng.choice(40, 8, replace=False)
        w[i * 21 : (i + 1) * 21, names] = 1 / 8
    return w


@pytest.mark.parametrize("turnover", [True, False])
def test_relabel_rejects_at_its_nominal_rate(turnover: bool) -> None:
    """No skill, though the assets differ in average return: p is uniform."""
    rng = np.random.default_rng(2)
    p = []
    for i in range(600):
        r = rng.normal(0, 0.02, (252, 40)) + rng.normal(0, 0.002, 40)
        p.append(bi.random_portfolio_test(r, pick(rng, 12, turnover), samples=99, seed=i).p_value)
    # 600 tests: the standard error of each rate is 0.9 and 1.6 points.
    assert np.mean(np.array(p) <= 0.05) == pytest.approx(0.05, abs=0.03)
    assert np.mean(np.array(p) <= 0.20) == pytest.approx(0.20, abs=0.055)


def test_redraw_over_rejects_for_a_strategy_that_holds() -> None:
    """The failure the docstring warns about, so the warning stays true."""
    rng = np.random.default_rng(3)
    p = []
    for i in range(200):
        r = rng.normal(0, 0.02, (252, 40)) + rng.normal(0, 0.002, 40)
        w = pick(rng, 12, turnover=False)
        monthly = np.arange(252) % 21 == 0
        p.append(
            bi.random_portfolio_test(
                r, w, null="redraw", rebalance=monthly, samples=99, seed=i
            ).p_value
        )
    assert np.mean(np.array(p) <= 0.05) > 0.12


def test_real_foresight_is_found() -> None:
    rng = np.random.default_rng(4)
    r = rng.normal(0, 0.02, (504, 40))
    score = r.reshape(24, 21, 40).sum(axis=1) + rng.normal(0, 0.5, (24, 40))
    w = np.zeros_like(r)
    for i, s in enumerate(score):
        w[i * 21 : (i + 1) * 21, np.argsort(s)[-8:]] = 1 / 8
    for null in ("relabel", "redraw"):
        assert bi.random_portfolio_test(r, w, null=null, samples=999).p_value < 0.01


def test_bad_inputs_are_refused() -> None:
    r = np.random.default_rng(5).standard_normal((10, 4))
    w = np.tile([1.0, 0.0, 0.0, 0.0], (10, 1))
    gap = r.copy()
    gap[3, 1] = np.nan
    cases = [
        ((r, w[:5]), {}, "same periods by assets"),
        ((r, np.zeros_like(w)), {}, "never holds"),
        ((r, np.full_like(w, np.nan)), {}, "weights contains NaN"),
        ((np.full_like(r, np.nan), w), {}, "return is missing"),
        ((gap, w), {}, "every asset on every row"),
        ((r, w), {"samples": 0}, "samples"),
        ((r, w), {"null": "other"}, "null must be"),
        ((r, w), {"eligible": np.ones_like(r, dtype=bool)}, "redraw"),
        ((r, w), {"null": "redraw", "rebalance": np.ones(10)}, "one True or False per row"),
        ((r, w), {"null": "redraw", "eligible": np.ones_like(r)}, "every row and asset"),
        ((r, w), {"null": "redraw", "eligible": w == 0}, "outside the eligible set"),
        ((gap, w), {"null": "redraw"}, "pass eligible"),
        ((r, w), {"statistic": lambda x: x.sum()}, "one number per path"),
        ((gap, w), {"null": "redraw", "eligible": w >= 0}, "missing returns"),
        ((r, w), {"statistic": lambda x: x.sum(axis=-1) * np.nan}, "not finite"),
    ]
    for args, kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            bi.random_portfolio_test(*args, **kwargs)
