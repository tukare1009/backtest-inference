"""Adjusted p-values for many tests at once.

Compare an adjusted p-value with the usual level: at most 0.05 means the test
survives. The family is every test that was run, not only the ones reported.
"""

import math

import numpy as np
import numpy.typing as npt

from backtest_inference._input import FloatArray, series


def _p_values(p: npt.ArrayLike) -> FloatArray:
    a = series(p, "p-values", min_size=1)
    if ((a < 0) | (a > 1)).any():
        raise ValueError("p-values must lie between 0 and 1")
    return a


def holm(p: npt.ArrayLike) -> FloatArray:
    """Holm (1979) step-down p-values.

    Controls the chance of any false rejection, whatever the dependence
    between the tests.
    """
    a = _p_values(p)
    order = np.argsort(a, kind="stable")
    adjusted = np.maximum.accumulate((a.size - np.arange(a.size)) * a[order])
    out = np.empty_like(a)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def benjamini_hochberg(p: npt.ArrayLike) -> FloatArray:
    """Benjamini and Hochberg (1995) step-up p-values.

    Controls the expected share of rejections that are false. Proved for
    independent tests; it can fail under some forms of dependence.
    """
    a = _p_values(p)
    order = np.argsort(a, kind="stable")
    scaled = a[order] * a.size / np.arange(1, a.size + 1)
    out = np.empty_like(a)
    out[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    return out


def best_of_many(p: float, n_trials: float) -> float:
    """Chance that the smallest of `n_trials` independent null p-values is at most `p`.

    1 - (1 - p)^n, the Sidak (1967) correction. For the best Sharpe ratio of a
    search, pass one minus its probabilistic Sharpe ratio against zero. Unlike
    the deflated Sharpe ratio this rejects at the stated rate when the trials
    are independent, and it does not use the spread of the trials.
    """
    if not 0 <= p <= 1:
        raise ValueError(f"p must lie between 0 and 1, got {p}")
    if not (n_trials >= 1 and math.isfinite(n_trials)):
        raise ValueError(f"n_trials must be a finite number of at least 1, got {n_trials}")
    if p == 1:
        return 1.0
    return -math.expm1(n_trials * math.log1p(-p))
