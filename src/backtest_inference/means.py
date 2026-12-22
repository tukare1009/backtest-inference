"""Is the average trade above zero, and does it rest on a few of them?"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from backtest_inference._input import series
from backtest_inference.bootstrap import cluster_sums


@dataclass(frozen=True, slots=True)
class TTest:
    """A two-sided t-test of a zero mean."""

    mean: float
    standard_error: float
    t: float
    p_value: float
    degrees_of_freedom: int


def clustered_t(values: npt.ArrayLike, clusters: npt.ArrayLike) -> TTest:
    """t-test of the mean with standard errors clustered by `clusters`.

    Trades on one day share a market, and markets on one event settle together,
    so the cluster is the independent observation. The variance is the CR1 form
    in Cameron and Miller (2015), with their G / (G - 1) small-sample factor
    (the other factor is 1 when only a mean is estimated), read against a t
    distribution with G - 1 degrees of freedom. It rejects too often when there
    are few clusters or their sizes are very unequal.
    """
    x = series(values, "values")
    sums, counts = cluster_sums(x, clusters)
    g = sums.size
    mean = float(x.mean())
    residual = sums - counts * mean
    variance = g / (g - 1) * float((residual**2).sum()) / x.size**2
    scale = float(np.abs(x).max())
    if variance <= (1e-12 * scale) ** 2:
        raise ValueError("the clusters' residuals sum to zero: the standard error is undefined")
    se = math.sqrt(variance)
    t = mean / se
    return TTest(mean, se, t, float(2 * stats.t.sf(abs(t), g - 1)), g - 1)


def mean_without_best(values: npt.ArrayLike, k: int = 1) -> float:
    """Mean after removing the `k` largest values.

    A description, not a test: removing the best of anything lowers the mean.
    An edge that disappears without two trades is an edge in two trades.
    """
    x = np.sort(series(values, "values", min_size=1))
    if not 0 <= k < x.size:
        raise ValueError(f"cannot remove {k} of {x.size} values")
    return float(x[: x.size - k].mean())


def mean_without_best_clusters(values: npt.ArrayLike, clusters: npt.ArrayLike, k: int = 1) -> float:
    """Mean after removing the `k` clusters with the largest totals."""
    x = series(values, "values")
    sums, counts = cluster_sums(x, clusters)
    if not 0 <= k < sums.size:
        raise ValueError(f"cannot remove {k} of {sums.size} clusters")
    keep = np.argsort(sums, kind="stable")[: sums.size - k]
    return float(sums[keep].sum() / counts[keep].sum())
