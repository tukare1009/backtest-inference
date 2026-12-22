"""Did the choice of assets matter? A strategy against random portfolios.

The null keeps the strategy's weights (how many names, how concentrated, how
long or short, how much exposure on each day) and gives them to randomly chosen
assets. The p-value is the share of random portfolios that do at least as well.

What it does not separate: any tilt that pays in the sample counts as
selection. A strategy that only holds low-volatility names beats random picks on
Sharpe ratio without forecasting a single return. Factor attribution
(`backtest_inference.regression`) is the check for that. Returns are gross of
costs on both sides, and nothing here corrects for having tried many strategies.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from backtest_inference._input import FloatArray
from backtest_inference.sharpe import sharpe_ratio

type Null = Literal["relabel", "redraw"]

_CHUNK_VALUES = 8_000_000


@dataclass(frozen=True, slots=True)
class SkillTest:
    """A strategy's statistic, the random portfolios' statistics and the p-value."""

    statistic: float
    null_statistics: FloatArray
    p_value: float


def random_portfolio_test(
    asset_returns: npt.ArrayLike,
    weights: npt.ArrayLike,
    *,
    null: Null = "relabel",
    rebalance: npt.ArrayLike | None = None,
    eligible: npt.ArrayLike | None = None,
    statistic: Callable[[FloatArray], FloatArray] = sharpe_ratio,
    samples: int = 2000,
    seed: int = 0,
) -> SkillTest:
    """One-sided test that the assets chosen did better than random ones.

    asset_returns: periods by assets.
    weights: the same shape; row t holds the weights that earn row t's returns,
        so they must have been decided before it. Shorts are negative.
    null: "relabel" swaps the assets' identities once per random portfolio and
        keeps them swapped for the whole history. The random portfolio then has
        the strategy's turnover and holding periods. It needs every asset to be
        available throughout.
        "redraw" picks new random assets at every rebalance. It copes with a
        changing universe but turns over far more than a strategy that holds
        its names, and rejects too often for such a strategy when some assets
        simply have higher average returns than others
        (`docs/calibration.md`).
    rebalance: for "redraw", True on each row where new picks start. By default
        the rows where the weights change; pass it if weights drift with prices.
    eligible: for "redraw", True where an asset could be picked, read on the
        first row of each holding period. By default, assets with a return on
        every row of the period, which peeks: an asset that stops trading
        halfway is left out. Pass the point-in-time universe if it matters, with
        delisting returns filled in.
    statistic: larger is better; reduces the last axis.

    The p-value is (1 + number at least as good) / (samples + 1), so it is never
    zero and the test is valid at any number of samples.
    """
    if samples < 1:
        raise ValueError(f"samples must be positive, got {samples}")
    r = np.asarray(asset_returns, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if r.ndim != 2 or r.shape != w.shape:
        raise ValueError(
            f"asset_returns and weights must be the same periods by assets shape, "
            f"got {r.shape} and {w.shape}"
        )
    if not np.isfinite(w).all():
        raise ValueError("weights contains NaN or infinite values")
    if not np.isfinite(r[w != 0]).all():
        raise ValueError("the strategy holds an asset on a row where its return is missing")
    if not w.any():
        raise ValueError("the strategy never holds anything")

    if null == "relabel":
        if rebalance is not None or eligible is not None:
            raise ValueError('rebalance and eligible apply to null="redraw" only')
        if not np.isfinite(r).all():
            raise ValueError('null="relabel" needs a return for every asset on every row')
        starts = [0]
        pool = np.ones_like(r, dtype=bool)
    elif null == "redraw":
        starts = _period_starts(w, rebalance)
        pool = _pool(r, w, starts, eligible)
    else:
        raise ValueError(f'null must be "relabel" or "redraw", got {null!r}')

    rng = np.random.default_rng(seed)
    random_returns = np.zeros((samples, r.shape[0]))
    for a, b in zip(starts, [*starts[1:], r.shape[0]], strict=True):
        held = np.flatnonzero((w[a:b] != 0).any(axis=0))
        if held.size == 0:
            continue
        candidates = np.flatnonzero(pool[a])
        chunk = max(1, _CHUNK_VALUES // ((b - a) * held.size + candidates.size))
        for done in range(0, samples, chunk):
            size = min(chunk, samples - done)
            order = np.argsort(rng.random((size, candidates.size)), axis=1)
            picks = candidates[order[:, : held.size]]
            random_returns[done : done + size, a:b] = np.einsum(
                "th,tsh->st", w[a:b, held], r[a:b][:, picks]
            )

    own = float(statistic(np.where(w != 0, w * np.nan_to_num(r), 0.0).sum(axis=1)))
    others = np.asarray(statistic(random_returns), dtype=np.float64)
    if not np.isfinite(own) or not np.isfinite(others).all():
        raise ValueError("the statistic is not finite for the strategy or a random portfolio")
    # Summing the same numbers in another order moves the last digits. Count
    # those as the ties they are.
    tolerance = 1e-9 * max(1.0, abs(own))
    better = int((others >= own - tolerance).sum())
    return SkillTest(own, others, (1 + better) / (samples + 1))


def _period_starts(w: FloatArray, rebalance: npt.ArrayLike | None) -> list[int]:
    if rebalance is None:
        changed = (w[1:] != w[:-1]).any(axis=1)
    else:
        flags = np.asarray(rebalance)
        if flags.shape != (w.shape[0],) or flags.dtype != np.bool_:
            raise ValueError("rebalance must be one True or False per row")
        changed = flags[1:]
    return [0, *(np.flatnonzero(changed) + 1).tolist()]


def _pool(
    r: FloatArray, w: FloatArray, starts: list[int], eligible: npt.ArrayLike | None
) -> npt.NDArray[np.bool_]:
    """Which assets a random pick may use, set on the first row of each period."""
    pool = np.zeros(r.shape, dtype=bool)
    given = None if eligible is None else np.asarray(eligible)
    if given is not None and (given.shape != r.shape or given.dtype != np.bool_):
        raise ValueError("eligible must be True or False for every row and asset")
    for a, b in zip(starts, [*starts[1:], r.shape[0]], strict=True):
        complete = np.isfinite(r[a:b]).all(axis=0)
        held = (w[a:b] != 0).any(axis=0)
        pool[a] = complete if given is None else given[a]
        if not complete[pool[a]].all():
            raise ValueError(f"an eligible asset has missing returns in the period from row {a}")
        if not pool[a][held].all():
            raise ValueError(
                f"the strategy holds an asset outside the eligible set in the period from row {a}"
            )
    return pool
