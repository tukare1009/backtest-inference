"""Inference on Sharpe ratios, for one strategy and for the best of many.

Units: every Sharpe ratio here is per period (mean over standard deviation of
the returns as given) and is never annualized. Multiply by sqrt(periods per
year) for display only. Returns should already be in excess of the risk-free
rate. Kurtosis is raw: 3 for a normal distribution.

Treat all of these results as assuming independent returns. BLP 2012 (section
2.4) says the standard error appears to hold for any stationary and ergodic
returns, but in simulation positive autocorrelation makes it too confident:
`docs/calibration.md` measures how much. Use `backtest_inference.bootstrap` when
returns are serially dependent.

References are listed in `docs/methods.md`. Abbreviations below: BLP 2012 is
Bailey and Lopez de Prado, "The Sharpe Ratio Efficient Frontier"; BLP 2014 is
the same authors' "The Deflated Sharpe Ratio".
"""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import integrate
from scipy.special import log_ndtr
from scipy.stats import norm

from backtest_inference._input import (
    FloatArray,
    constant,
    finite,
    numbers,
    paths,
    probability,
    refuse_constant,
    series,
)


@dataclass(frozen=True, slots=True)
class Moments:
    """What the Sharpe ratio formulas need from a return series."""

    sharpe: float
    n: int
    skew: float
    kurtosis: float


@dataclass(frozen=True, slots=True)
class DeflatedSharpe:
    """A deflated Sharpe ratio with the pieces it was made from."""

    probability: float
    sharpe: float
    luck_level: float
    n_trials: float
    trial_variance: float


def moments(returns: npt.ArrayLike) -> Moments:
    """Sharpe ratio (standard deviation with n - 1), skewness and raw kurtosis.

    Skewness and kurtosis are the plain sample moments (dividing by n).
    Raises ValueError on fewer than 3 returns or a constant series.
    """
    x = series(returns, min_size=3)
    refuse_constant(x)
    d = x - x.mean()
    z = d / math.sqrt(float((d**2).mean()))
    return Moments(
        sharpe=float(x.mean() / x.std(ddof=1)),
        n=x.size,
        skew=float((z**3).mean()),
        kurtosis=float((z**4).mean()),
    )


def sharpe_standard_error(sharpe: float, n: int, skew: float = 0.0, kurtosis: float = 3.0) -> float:
    """Standard error of an estimated Sharpe ratio over `n` independent returns.

    sqrt((1 - skew * SR + (kurtosis - 1) / 4 * SR^2) / (n - 1)). This is the
    estimate in BLP 2012 section 2.5, which puts n - 1 where the variance in
    their eq. 8 has n. With skew 0 and kurtosis 3 it is Lo (2002) eq. 9, again
    with n - 1 for n.
    """
    for value, name in ((sharpe, "sharpe"), (skew, "skew"), (kurtosis, "kurtosis")):
        finite(value, name)
    if not n >= 2:
        raise ValueError(f"n must be at least 2, got {n}")
    if kurtosis < 1 + skew**2 - 1e-9:
        # True of every distribution and every sample, so this is a mistake in
        # the inputs, most often excess kurtosis passed as raw.
        raise ValueError(
            f"no distribution has skew {skew} and raw kurtosis {kurtosis}: "
            "kurtosis must be at least 1 + skew^2 (3 for a normal, not 0)"
        )
    variance = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    if variance <= 1e-12:
        raise ValueError("the standard error is zero: the returns take only two values")
    return math.sqrt(variance / (n - 1))


def sharpe_interval(returns: npt.ArrayLike, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided normal confidence interval for the per-period Sharpe ratio."""
    probability(confidence, "confidence")
    m = moments(returns)
    half = float(norm.ppf(0.5 + confidence / 2)) * sharpe_standard_error(
        m.sharpe, m.n, m.skew, m.kurtosis
    )
    return m.sharpe - half, m.sharpe + half


def probabilistic_sharpe(
    sharpe: float, n: int, skew: float = 0.0, kurtosis: float = 3.0, benchmark: float = 0.0
) -> float:
    """Probabilistic Sharpe ratio: BLP 2012 eq. 11.

    One minus the one-sided p-value of "the true Sharpe ratio is at most
    `benchmark`". It is often described as the probability that the true ratio
    exceeds the benchmark, which is not what a p-value measures.
    """
    finite(benchmark, "benchmark")
    z = (sharpe - benchmark) / sharpe_standard_error(sharpe, n, skew, kurtosis)
    return float(norm.cdf(z))


def min_track_record_length(
    sharpe: float,
    skew: float = 0.0,
    kurtosis: float = 3.0,
    benchmark: float = 0.0,
    confidence: float = 0.95,
) -> float:
    """Observations needed for the probabilistic Sharpe ratio to reach `confidence`.

    BLP 2012 eq. 13. Infinite when the observed ratio does not beat the
    benchmark.
    """
    probability(confidence, "confidence")
    finite(benchmark, "benchmark")
    unit = sharpe_standard_error(sharpe, 2, skew, kurtosis)
    if sharpe <= benchmark:
        return math.inf
    return 1 + (unit * float(norm.ppf(confidence)) / (sharpe - benchmark)) ** 2


def expected_max_sharpe(n_trials: float, trial_variance: float, *, exact: bool = False) -> float:
    """Expected best Sharpe ratio among `n_trials` independent trials with no skill.

    The trials' estimated ratios are taken as normal with mean 0 and variance
    `trial_variance`. The default is the closed form printed under BLP 2014
    eq. 2 (their eq. 1 with mean zero), which published figures use. It is
    within 3% from three trials up but falls apart below: 7.9% low at two and
    negative under 1.28. So under three trials the larger of the closed form
    and the exact value is returned. The two cross once, near 2.8, which makes
    the join continuous and the result never negative and never falling in
    `n_trials`. `exact=True` uses the exact value throughout.

    `n_trials` may be a fraction, as `effective_trials` gives. The maximum of N
    independent trials has distribution function F^N; for a fraction, F to that
    power is taken as the definition.
    """
    if not (n_trials >= 1 and math.isfinite(n_trials)):
        raise ValueError(f"n_trials must be a finite number of at least 1, got {n_trials}")
    if not (trial_variance >= 0 and math.isfinite(trial_variance)):
        raise ValueError(f"trial_variance must be finite and not negative, got {trial_variance}")
    if n_trials == 1:
        return 0.0
    standard = 0.0
    if exact or n_trials < 3:
        standard = _exact_standard_maximum(n_trials)
    if not exact:
        g = float(np.euler_gamma)
        # isf(p) is ppf(1 - p) without the rounding for a small p.
        closed = (1 - g) * norm.isf(1 / n_trials) + g * norm.isf(1 / (n_trials * math.e))
        standard = max(standard, float(closed))
    return math.sqrt(trial_variance) * standard


def _exact_standard_maximum(n: float) -> float:
    """Mean of the distribution Φ^n: the integral of 1 - Φ^n above zero less
    the integral of Φ^n below."""
    above = integrate.quad(lambda z: -math.expm1(n * log_ndtr(z)), 0, 12, limit=200)
    below = integrate.quad(lambda z: math.exp(n * log_ndtr(z)), -12, 0, limit=200)
    return float(above[0] - below[0])


def effective_trials(trial_returns: npt.ArrayLike) -> float:
    """Implied number of independent trials among correlated ones: BLP 2014 eq. 9.

    rho + (1 - rho) * M for M trials with average pairwise correlation rho.
    `trial_returns` is periods by trials. The formula interpolates between two
    known ends (rho 0 and 1); it is a rule of thumb, not a derived result. A
    negative average correlation is read as zero.
    """
    r = numbers(trial_returns, "trial_returns")
    if r.ndim != 2 or r.shape[0] < 3 or r.shape[1] < 1:
        raise ValueError(f"trial_returns must be periods by trials, got shape {r.shape}")
    if constant(r.T).any():
        raise ValueError("a trial has constant returns: its correlations are undefined")
    m = r.shape[1]
    if m == 1:
        return 1.0
    c = np.corrcoef(r, rowvar=False)
    rho = max(0.0, float((c.sum() - m) / (m * (m - 1))))
    return float(rho + (1 - rho) * m)


def deflated_sharpe(
    returns: npt.ArrayLike,
    n_trials: float,
    *,
    trial_sharpes: npt.ArrayLike | None = None,
    trial_variance: float | None = None,
) -> DeflatedSharpe:
    """Deflated Sharpe ratio of the selected strategy: BLP 2014 eq. 2.

    The probabilistic Sharpe ratio of `returns` against the best ratio that
    `n_trials` strategies with no skill would be expected to show.

    n_trials: every variant tried, including those abandoned. For correlated
        variants it may be their `effective_trials`, which is smaller than the
        number of `trial_sharpes`.
    trial_sharpes: the trials' per-period Sharpe ratios; their sample variance
        is the paper's V. It also grows when trials truly differ in skill or
        cost, which raises the bar.
    trial_variance: V itself, if already known. With neither, V is 1 / (n - 1),
        its value when no trial has skill and returns are normal.

    The usual reading is that 0.95 or more survives the search. As a test this
    is stricter than its 5% suggests: see `docs/calibration.md`.
    """
    if trial_sharpes is not None and trial_variance is not None:
        raise ValueError("give trial_sharpes or trial_variance, not both")
    m = moments(returns)
    if trial_sharpes is not None:
        s = series(trial_sharpes, "trial_sharpes")
        v = float(s.var(ddof=1))
    else:
        v = 1 / (m.n - 1) if trial_variance is None else trial_variance
    luck = expected_max_sharpe(n_trials, v)
    p = probabilistic_sharpe(m.sharpe, m.n, m.skew, m.kurtosis, luck)
    return DeflatedSharpe(p, m.sharpe, luck, n_trials, v)


def required_sharpe(
    n_trials: float,
    n: int,
    *,
    confidence: float = 0.95,
    trial_variance: float | None = None,
) -> float:
    """Smallest per-period Sharpe ratio whose deflated value reaches `confidence`.

    For normal returns over `n` periods after `n_trials` trials: the hurdle to
    write down before running the search. Raises ValueError when no ratio is
    enough, which happens on short samples because the standard error grows
    with the ratio itself.
    """
    probability(confidence, "confidence")
    if not n >= 2:
        raise ValueError(f"n must be at least 2, got {n}")
    v = 1 / (n - 1) if trial_variance is None else trial_variance
    luck = expected_max_sharpe(n_trials, v)
    # Solve (s - luck)^2 = c (1 + s^2 / 2), c = z^2 / (n - 1), for the root on
    # the side of `luck` that the sign of z asks for.
    z = float(norm.ppf(confidence))
    c = z**2 / (n - 1)
    a = 1 - c / 2
    if a <= 0:
        raise ValueError(f"{n} periods are too few for any Sharpe ratio to reach {confidence}")
    root = math.sqrt(luck**2 - a * (luck**2 - c))
    return (luck + math.copysign(root, z)) / a


def sharpe_ratio(returns: npt.ArrayLike) -> FloatArray:
    """Per-period Sharpe ratio along the last axis, for one series or many paths."""
    r = paths(returns, min_size=2)
    refuse_constant(r)
    result: FloatArray = np.asarray(r.mean(axis=-1) / r.std(axis=-1, ddof=1))
    return result
