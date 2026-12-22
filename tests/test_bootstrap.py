"""Bootstrap mechanics, the block-length rule and interval coverage."""

import math

import numpy as np
import pytest
from arch.bootstrap import optimal_block_length as arch_block_length
from scipy.signal import lfilter

import backtest_inference as bi


def ar1(rho: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return lfilter([1], [1, -rho], rng.standard_normal(n + 200))[200:]


@pytest.mark.parametrize("horizon", [40, 100, 150, 330])
def test_every_row_is_equally_likely_at_any_horizon(horizon: int) -> None:
    """A horizon that is not a multiple of n must not favour the early rows."""
    idx = bi.stationary_indices(100, 40_000, 8, np.random.default_rng(0), horizon=horizon)
    assert idx.shape == (40_000, horizon)
    share = np.bincount(idx.ravel(), minlength=100) / idx.size
    assert share == pytest.approx(np.full(100, 0.01), rel=0.05)


def test_blocks_are_geometric_and_wrap() -> None:
    idx = bi.stationary_indices(50, 4000, 5, np.random.default_rng(1))
    follows = np.diff(idx, axis=1) % 50 == 1
    # A new block lands on the next row by chance one time in 50.
    assert follows.mean() == pytest.approx(0.8 + 0.2 / 50, abs=0.003)
    assert (np.diff(idx, axis=1) == -49).any()
    whole = bi.stationary_indices(50, 3, 1e18, np.random.default_rng(1))
    assert ((np.diff(whole, axis=1) % 50) == 1).all()


def test_bootstrap_variance_matches_its_closed_form() -> None:
    """The exact variance of the resampled mean, derived rather than cited: two
    steps k apart share a block with probability (1 - p)^k, and then their
    covariance is the sample's circular autocovariance at k; otherwise it is 0."""
    x = ar1(0.6, 60, np.random.default_rng(2))
    n, p = x.size, 1 / 6
    d = x - x.mean()
    circular = [float(d @ np.roll(d, -k)) / n for k in range(n)]
    exact = (
        circular[0] + 2 * sum((1 - k / n) * (1 - p) ** k * circular[k] for k in range(1, n))
    ) / n
    means = x[bi.stationary_indices(n, 200_000, 6, np.random.default_rng(3))].mean(axis=1)
    assert means.mean() == pytest.approx(x.mean(), abs=4 * means.std() / math.sqrt(means.size))
    assert means.var() == pytest.approx(exact, rel=0.015)


@pytest.mark.parametrize(
    ("rho", "n", "best", "ratio"),
    # Patton, Politis and White (2009), tables 1 and 2.
    [(0.7, 200, 11.47, 0.859), (0.7, 800, 18.20, 0.927), (0.1, 800, 3.20, 0.881)],
)
def test_block_length_reproduces_the_papers_simulation(
    rho: float, n: int, best: float, ratio: float
) -> None:
    # For an AR(1): G = 2 rho / ((1 - rho)^2 (1 - rho^2)) and g(0) = 1 / (1 - rho)^2.
    g, long_run = 2 * rho / ((1 - rho) ** 2 * (1 - rho**2)), 1 / (1 - rho) ** 2
    assert (g**2 / long_run**2 * n) ** (1 / 3) == pytest.approx(best, abs=5e-3)
    rng = np.random.default_rng(4)
    found = np.array([bi.optimal_block_length(ar1(rho, n, rng)) for _ in range(1000)]) / best
    assert found.mean() == pytest.approx(ratio, abs=0.03)


def test_block_length_agrees_with_arch() -> None:
    """The two normalize autocorrelations differently, so a few cutoffs may differ."""
    rng = np.random.default_rng(5)
    same = 0
    for _ in range(200):
        x = ar1(0.8 * rng.random(), int(rng.integers(100, 1500)), rng)
        ours = bi.optimal_block_length(x)
        theirs = max(1.0, float(arch_block_length(x)["stationary"].iloc[0]))
        same += math.isclose(ours, theirs, rel_tol=1e-9)
    assert same >= 185


def test_interval_covers_the_mean_of_a_dependent_series() -> None:
    rng = np.random.default_rng(6)
    blocked = one_by_one = 0
    for _ in range(300):
        x = ar1(0.3, 500, rng)
        a = bi.bootstrap_interval(x, lambda p: p.mean(axis=-1), paths=400)
        b = bi.bootstrap_interval(x, lambda p: p.mean(axis=-1), paths=400, mean_block=1)
        blocked += a.low <= 0 <= a.high
        one_by_one += b.low <= 0 <= b.high
    assert 0.89 <= blocked / 300 <= 0.98
    assert one_by_one / 300 < 0.89  # ignoring the dependence undercovers


def test_simulated_paths() -> None:
    x = np.random.default_rng(7).normal(0.0005, 0.01, 500)
    a = bi.simulate_paths(x, horizon=700, mean_block=5, paths=8000, seed=1)
    assert a.total_return.shape == a.max_drawdown.shape == a.sharpe.shape == (8000,)
    # Resampled rows have mean return x.mean(), so log growth centres on n times the log mean.
    assert np.log1p(a.total_return).mean() == pytest.approx(700 * np.log1p(x).mean(), abs=0.015)
    assert (a.max_drawdown <= 0).all()
    b = bi.simulate_paths(x, horizon=700, mean_block=5, paths=8000, seed=1)
    assert (a.sharpe == b.sharpe).all()


def test_cluster_bootstrap_resamples_whole_clusters() -> None:
    rng = np.random.default_rng(8)
    day = np.repeat(np.arange(40), 25)
    x = rng.standard_normal(40)[day] + rng.normal(0, 0.2, 1000)
    interval = bi.cluster_bootstrap_mean(x, day)
    # Balanced clusters: the bootstrap variance is the variance of the day means over 40.
    se = x.reshape(40, 25).mean(axis=1).std() / math.sqrt(40)
    assert interval.high - interval.low == pytest.approx(2 * 1.96 * se, rel=0.05)
    assert interval.estimate == pytest.approx(x.mean())


def test_bad_inputs_are_refused() -> None:
    x = np.arange(20.0)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="mean_block"):
        bi.stationary_indices(10, 5, 0.5, rng)
    with pytest.raises(ValueError, match="positive"):
        bi.stationary_indices(10, 0, 2, rng)
    with pytest.raises(ValueError, match="paths"):
        bi.bootstrap_interval(x, paths=0)
    with pytest.raises(ValueError, match="horizon"):
        bi.simulate_paths(x, horizon=1)
    with pytest.raises(ValueError, match="not finite"):
        bi.bootstrap_interval(x, lambda p: np.full(p.shape[0], np.nan))
    with pytest.raises(ValueError, match="two clusters"):
        bi.cluster_bootstrap_mean(x, np.zeros(20))
    with pytest.raises(ValueError, match="clusters of shape"):
        bi.cluster_bootstrap_mean(x, np.zeros(3))
    flat = [0.01] * 50
    for f in (bi.optimal_block_length, bi.bootstrap_interval, bi.simulate_paths):
        with pytest.raises(ValueError, match="constant"):
            f(flat)
        with pytest.raises(ValueError, match="NaN"):
            f([*x, np.nan])
        with pytest.raises(ValueError, match="at least 10"):
            f([])
    with pytest.raises(ValueError, match="one number per path"):
        bi.bootstrap_interval(x, lambda p: p.mean(axis=0))
    with pytest.raises(ValueError, match="same mean"):
        bi.cluster_bootstrap_mean([1.0, 3.0, 2.0, 2.0], [0, 0, 1, 1])


def test_missing_cluster_labels_are_refused() -> None:
    x, nan = [1.0, 2.0, 3.0, 5.0], float("nan")
    dates = np.array(["2025-01-01", "NaT", "NaT", "2025-01-02"], dtype="datetime64[D]")
    masked = np.ma.masked_equal([1, 9, 9, 2], 9)
    for labels in ([1, nan, nan, 2], ["a", nan, nan, "b"], ["a", None, None, "b"], dates, masked):
        for f in (bi.cluster_bootstrap_mean, bi.clustered_t):
            with pytest.raises(ValueError, match="missing labels"):
                f(x, labels)
    assert bi.clustered_t(x, ["a", "nan", "nan", "b"]).degrees_of_freedom == 2


def test_a_path_that_never_moves_has_no_sharpe_ratio() -> None:
    x = np.zeros(100)
    x[:3] = [0.01, -0.02, 0.03]
    result = bi.simulate_paths(x, horizon=5, mean_block=2, paths=500)
    still = (result.total_return == 0) & (result.max_drawdown == 0)
    assert 0 < still.sum() < 500
    assert (np.isnan(result.sharpe) == still).all()


def test_block_length_is_capped() -> None:
    """ceil(min(3 sqrt(n), n / 3)): each side of the minimum binds in turn."""
    for n, period, cap in ((50, 10, 17), (400, 20, 60)):
        assert bi.optimal_block_length(np.sin(2 * np.pi * np.arange(n) / period)) == cap


def test_a_long_run_variance_estimate_that_is_not_positive_gives_the_cap() -> None:
    """The change in white noise has long-run variance zero, so its estimate is
    often negative. Squaring it regardless would give 27.8 here."""
    x = np.diff(np.random.default_rng(1).standard_normal(201))
    assert bi.optimal_block_length(x) == 43


def test_unequal_clusters_weigh_by_size() -> None:
    """The interval is for the mean trade, not for the mean of cluster means."""
    rng = np.random.default_rng(9)
    size = np.where(np.arange(60) % 2 == 0, 1, 9)
    day = np.repeat(np.arange(60), size)
    x = np.where(size[day] == 9, 1.0, 0.0) + rng.normal(0, 0.1, day.size)
    wide, narrow = (bi.cluster_bootstrap_mean(x, day, confidence=c) for c in (0.95, 0.5))
    assert wide.low < x.mean() < wide.high  # 0.9; the mean of cluster means is 0.5
    assert wide.low > 0.75
    assert narrow.high - narrow.low < 0.5 * (wide.high - wide.low)
