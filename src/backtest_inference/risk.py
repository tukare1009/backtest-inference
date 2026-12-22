"""Return and risk statistics that work on one series or on many simulated paths.

Every function reduces the last axis, so a (paths, periods) array gives one
number per path. That is the form `backtest_inference.bootstrap` needs.
Returns are simple returns per period: 0.01 is a 1% gain.
"""

import numpy as np
import numpy.typing as npt

from backtest_inference._input import FloatArray, paths, probability


def total_return(returns: npt.ArrayLike) -> FloatArray:
    """Compounded return over the whole series."""
    r = _simple_returns(returns)
    result: FloatArray = np.asarray(np.prod(1 + r, axis=-1) - 1)
    return result


def max_drawdown(returns: npt.ArrayLike) -> FloatArray:
    """Largest fall from a peak, as a negative fraction (0 if there was none).

    The starting capital counts as the first peak, so a loss in the first
    period is a drawdown. Taking the running peak over end-of-period equity
    alone misses it.
    """
    r = _simple_returns(returns)
    equity = np.cumprod(1 + r, axis=-1)
    peak = np.maximum(np.maximum.accumulate(equity, axis=-1), 1.0)
    result: FloatArray = np.asarray((equity / peak - 1).min(axis=-1))
    return np.minimum(result, 0.0)


def value_at_risk(returns: npt.ArrayLike, tail: float = 0.05) -> FloatArray:
    """Historical value at risk: the loss at the `tail` quantile, positive for a loss.

    The quantile is the smallest return whose empirical distribution function
    is at least `tail` (no interpolation).
    """
    r = np.sort(paths(returns), axis=-1)
    k = _tail_count(r.shape[-1], tail)
    result: FloatArray = np.asarray(-r[..., int(np.ceil(k)) - 1])
    return result


def expected_shortfall(returns: npt.ArrayLike, tail: float = 0.05) -> FloatArray:
    """Average loss over exactly the worst `tail` share of periods, positive for a loss.

    When `tail` times the number of periods is not whole, the next-worst return
    enters with the leftover fraction, so the average covers `tail` exactly.
    """
    r = np.sort(paths(returns), axis=-1)
    k = _tail_count(r.shape[-1], tail)
    whole = int(np.floor(k))
    total = r[..., :whole].sum(axis=-1)
    if k > whole:
        total = total + (k - whole) * r[..., whole]
    result: FloatArray = np.asarray(-total / k)
    return result


def _simple_returns(returns: npt.ArrayLike) -> FloatArray:
    r = paths(returns)
    if (r < -1).any():
        raise ValueError(
            "a return below -1 loses more than everything, so it cannot be compounded; "
            "are these percentages or log returns?"
        )
    return r


def _tail_count(n: int, tail: float) -> float:
    probability(tail, "tail")
    k = n * tail
    # 0.07 * 100 is 7.000000000000001; do not let that reach the next return.
    return float(round(k)) if abs(k - round(k)) < 1e-9 and round(k) > 0 else k
