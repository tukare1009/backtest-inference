"""Bootstraps for serially dependent returns and for clustered trades.

The stationary bootstrap (Politis and Romano 1994) resamples blocks of random,
geometrically distributed length, so short-range dependence such as volatility
clustering survives. It assumes the series is stationary: it cannot show a
regime the sample does not contain, and it understates risk that comes from one.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from backtest_inference._input import FloatArray, constant, probability, refuse_constant, series
from backtest_inference.risk import max_drawdown, total_return
from backtest_inference.sharpe import sharpe_ratio

type Statistic = Callable[[FloatArray], FloatArray]
"""Reduces the last axis of a (paths, periods) array to one number per path."""

_CHUNK_VALUES = 4_000_000


@dataclass(frozen=True, slots=True)
class Interval:
    """A percentile bootstrap confidence interval."""

    estimate: float
    low: float
    high: float
    confidence: float
    mean_block: float


@dataclass(frozen=True, slots=True)
class SimulatedPaths:
    """Statistics of bootstrapped histories, one entry per path.

    `sharpe` is NaN for a path whose returns are all equal, which happens when
    the horizon is short or most returns are zero.
    """

    total_return: FloatArray
    max_drawdown: FloatArray
    sharpe: FloatArray
    mean_block: float


def stationary_indices(
    n: int,
    paths: int,
    mean_block: float,
    rng: np.random.Generator,
    *,
    horizon: int | None = None,
) -> npt.NDArray[np.int64]:
    """Row numbers of stationary bootstrap samples, shape (paths, horizon).

    Each step starts a new block at a uniformly random row with probability
    1 / mean_block and otherwise moves to the next row, wrapping from the last
    to the first. `horizon` defaults to `n`. Blocks always start in and wrap at
    `n`, so every row is equally likely whatever the horizon.
    """
    h = n if horizon is None else horizon
    if n < 1 or paths < 1 or h < 1:
        raise ValueError("n, paths and horizon must be positive")
    if not mean_block >= 1:
        raise ValueError(f"mean_block must be at least 1, got {mean_block}")
    new = rng.random((paths, h)) < 1 / mean_block
    new[:, 0] = True
    starts = rng.integers(0, n, (paths, h))
    step = np.arange(h)
    block_began = np.maximum.accumulate(np.where(new, step, 0), axis=1)
    result: npt.NDArray[np.int64] = (
        np.take_along_axis(starts, block_began, axis=1) + step - block_began
    ) % n
    return result


def optimal_block_length(x: npt.ArrayLike) -> float:
    """Mean block length for the stationary bootstrap of the mean of `x`.

    The automatic rule of Politis and White (2004) with the variance constant
    corrected by Patton, Politis and White (2009). It is tuned for the mean:
    for another statistic it is a starting point. At least 1; at most
    min(3 sqrt(n), n / 3), the cap used in the authors' code.
    """
    a = series(x, "x", min_size=10)
    refuse_constant(a, "x")
    n = a.size
    d = a - a.mean()
    run = max(5, math.ceil(math.log10(n)))
    lags = min(math.ceil(math.sqrt(n)) + run, n - 1)
    autocov = np.array([float(d[: n - k] @ d[k:]) / n for k in range(lags + 1)])
    small = np.abs(autocov[1:] / autocov[0]) < 2 * math.sqrt(math.log10(n) / n)
    # The cutoff is the first of `run` insignificant autocorrelations in a row,
    # as in the authors' code; without such a run, the last significant one.
    runs = (k + 1 for k in range(small.size - run + 1) if small[k : k + run].all())
    significant = np.flatnonzero(~small)
    cutoff = next(runs, int(significant[-1]) + 1 if significant.size else 1)
    bandwidth = min(2 * cutoff, lags)
    k = np.arange(1, bandwidth + 1)
    taper = np.minimum(1.0, 2 * (1 - k / bandwidth))  # the flat-top window
    g = 2 * float((taper * k * autocov[1 : bandwidth + 1]).sum())
    long_run_variance = float(autocov[0] + 2 * (taper * autocov[1 : bandwidth + 1]).sum())
    cap = math.ceil(min(3 * math.sqrt(n), n / 3))
    if long_run_variance <= 0:
        return float(cap)
    block = (2 * g**2 / (2 * long_run_variance**2)) ** (1 / 3) * n ** (1 / 3)
    return float(min(max(block, 1.0), cap))


def bootstrap_interval(
    returns: npt.ArrayLike,
    statistic: Statistic = sharpe_ratio,
    *,
    confidence: float = 0.95,
    mean_block: float | None = None,
    paths: int = 5000,
    seed: int = 0,
) -> Interval:
    """Percentile interval for `statistic` under the stationary bootstrap.

    `mean_block` defaults to `optimal_block_length`. The interval covers a
    little less often than stated on short or strongly dependent series
    (`docs/calibration.md`). It is a poor guide for extremes such as the
    maximum drawdown, whose bootstrap distribution is not centred on the
    observed value: use `simulate_paths` to describe those.
    """
    x = series(returns, min_size=10)
    refuse_constant(x)
    probability(confidence, "confidence")
    block = optimal_block_length(x) if mean_block is None else mean_block
    values = np.concatenate(
        [per_path(statistic, p) for p in _resamples(x, x.size, paths, block, seed)]
    )
    low, high = np.quantile(values, [0.5 - confidence / 2, 0.5 + confidence / 2])
    estimate = float(per_path(statistic, x[None, :])[0])
    return Interval(estimate, float(low), float(high), confidence, block)


def simulate_paths(
    returns: npt.ArrayLike,
    *,
    horizon: int | None = None,
    mean_block: float | None = None,
    paths: int = 10_000,
    seed: int = 0,
) -> SimulatedPaths:
    """Alternative histories of `horizon` periods built from blocks of `returns`.

    Describes what the same return process could have produced. The mean of the
    sample is taken as the true mean, so if the strategy was selected for its
    past return these paths are as optimistic as the backtest.
    """
    x = series(returns, min_size=10)
    refuse_constant(x)
    h = x.size if horizon is None else horizon
    if h < 2:
        raise ValueError(f"horizon must be at least 2, got {h}")
    block = optimal_block_length(x) if mean_block is None else mean_block
    parts = [
        (total_return(p), max_drawdown(p), _sharpe_or_nan(p))
        for p in _resamples(x, h, paths, block, seed)
    ]
    total, drawdown, sharpe = (np.concatenate(column) for column in zip(*parts, strict=True))
    return SimulatedPaths(total, drawdown, sharpe, block)


def cluster_bootstrap_mean(
    values: npt.ArrayLike,
    clusters: npt.ArrayLike,
    *,
    confidence: float = 0.95,
    paths: int = 5000,
    seed: int = 0,
) -> Interval:
    """Percentile interval for the mean when whole clusters are resampled.

    For trades that share a day or an event: the cluster, not the trade, is the
    independent observation. With few clusters (under about 30) the interval is
    too narrow. `mean_block` in the result is 1: clusters are drawn one by one.
    """
    x = series(values, "values")
    probability(confidence, "confidence")
    sums, counts = cluster_sums(x, clusters)
    residual = sums - counts * x.mean()
    if np.abs(residual).max() <= 1e-12 * x.size * np.abs(x).max():
        raise ValueError("every cluster has the same mean: the interval would have no width")
    pick = np.random.default_rng(seed).integers(0, sums.size, (paths, sums.size))
    means = sums[pick].sum(axis=1) / counts[pick].sum(axis=1)
    low, high = np.quantile(means, [0.5 - confidence / 2, 0.5 + confidence / 2])
    return Interval(float(x.mean()), float(low), float(high), confidence, 1.0)


def cluster_sums(x: FloatArray, clusters: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Sum and size of each cluster; at least two clusters are required."""
    if _missing_label(clusters):
        raise ValueError("clusters contains missing labels; which cluster are those values in?")
    labels = np.asarray(clusters)
    if labels.shape != x.shape:
        raise ValueError(f"{x.size} values but clusters of shape {labels.shape}")
    _, code = np.unique(labels, return_inverse=True)
    sums = np.bincount(code, weights=x).astype(np.float64)
    if sums.size < 2:
        raise ValueError("at least two clusters are needed")
    return sums, np.bincount(code).astype(np.float64)


def per_path(statistic: Statistic, returns: FloatArray) -> FloatArray:
    """`statistic` of (paths, periods) returns, checked: one finite number a path."""
    values = np.asarray(statistic(returns), dtype=np.float64)
    if values.shape != (returns.shape[0],):
        raise ValueError(
            f"the statistic must give one number per path: {returns.shape[0]} paths gave "
            f"shape {values.shape}. Does it reduce the last axis?"
        )
    if not np.isfinite(values).all():
        raise ValueError("the statistic is not finite on every path")
    return values


def _sharpe_or_nan(returns: FloatArray) -> FloatArray:
    out = np.full(returns.shape[0], np.nan)
    moving = ~constant(returns)
    if moving.any():
        out[moving] = sharpe_ratio(returns[moving])
    return out


def _missing_label(clusters: npt.ArrayLike) -> bool:
    if isinstance(clusters, np.ma.MaskedArray) and np.ma.getmaskarray(clusters).any():
        return True
    a = np.asarray(clusters)
    if a.dtype.kind in "biu":
        return False
    if a.dtype.kind in "fcmM":
        return bool((a != a).any())  # NaN and NaT differ from themselves
    # numpy turns a NaN among strings into the text "nan", so look before that.
    return any(_is_missing(label) for label in np.asarray(clusters, dtype=object).ravel())


def _is_missing(label: object) -> bool:
    try:
        return label is None or not bool(label == label)
    except TypeError:  # pandas.NA has no truth value
        return True


def _resamples(
    x: FloatArray, horizon: int, paths: int, mean_block: float, seed: int
) -> Iterator[FloatArray]:
    """Resampled series in chunks that bound the memory in use."""
    if paths < 1:
        raise ValueError(f"paths must be positive, got {paths}")
    rng = np.random.default_rng(seed)
    chunk = max(1, _CHUNK_VALUES // horizon)
    for done in range(0, paths, chunk):
        size = min(chunk, paths - done)
        yield x[stationary_indices(x.size, size, mean_block, rng, horizon=horizon)]
