"""Regression with Newey-West standard errors, and factor attribution."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from backtest_inference._input import FloatArray, is_constant, series


@dataclass(frozen=True, slots=True)
class Regression:
    """Least squares with an intercept; index 0 of every array is the intercept."""

    coefficients: FloatArray
    standard_errors: FloatArray
    t: FloatArray
    p_values: FloatArray
    r_squared: float
    n: int
    lags: int


@dataclass(frozen=True, slots=True)
class Loading:
    beta: float
    t: float
    p_value: float


@dataclass(frozen=True, slots=True)
class Attribution:
    """What factor exposure explains, and the average return per period it does not."""

    alpha: float
    alpha_t: float
    alpha_p_value: float
    loadings: dict[str, Loading]
    r_squared: float
    n: int
    lags: int


def newey_west_lags(n: int) -> int:
    """The common rule floor(4 (n / 100)^(2/9)); it ignores how dependent the data are."""
    return int(4 * (n / 100) ** (2 / 9))


def newey_west(y: npt.ArrayLike, x: npt.ArrayLike, lags: int | None = None) -> Regression:
    """Regress `y` on `x` (observations by regressors) and an added intercept.

    Standard errors use the Newey and West (1987) covariance with Bartlett
    weights 1 - l / (lags + 1), with no small-sample factor. p-values are
    two-sided, from a t distribution with n - k degrees of freedom. They are
    too small when dependence lasts longer than `lags`, and somewhat too small
    in short samples even when it does not.
    """
    a = series(y, "y")
    b = np.asarray(x, dtype=np.float64)
    if b.ndim == 1:
        b = b[:, None]
    if b.ndim != 2 or b.shape[0] != a.size:
        raise ValueError(f"x must have one row for each of {a.size} values of y, got {b.shape}")
    if not np.isfinite(b).all():
        raise ValueError("x contains NaN or infinite values")
    n = a.size
    design = np.column_stack([np.ones(n), b])
    k = design.shape[1]
    if n <= k:
        raise ValueError(f"{n} observations cannot fit {k} coefficients")
    # Scale the columns so that a regressor's units cannot hide or fake a
    # rank problem.
    scale = np.sqrt((design**2).sum(axis=0))
    if (scale == 0).any() or np.linalg.matrix_rank(design / scale) < k:
        raise ValueError("the regressors are collinear with each other or with the intercept")
    m = newey_west_lags(n) if lags is None else lags
    if not 0 <= m < n:
        raise ValueError(f"lags must be between 0 and {n - 1}, got {m}")
    q, r = np.linalg.qr(design / scale)
    beta = np.linalg.solve(r, q.T @ a) / scale
    residual = a - design @ beta
    # Scores in the orthonormal basis: cov(beta) = R^-1 S R^-T.
    u = q * residual[:, None]
    s = u.T @ u
    for lag in range(1, m + 1):
        gamma = u[lag:].T @ u[:-lag]
        s += (1 - lag / (m + 1)) * (gamma + gamma.T)
    r_inv = np.linalg.inv(r)
    se = np.sqrt(np.maximum(np.diag(r_inv @ s @ r_inv.T), 0.0)) / scale
    centred = a - a.mean()
    if residual @ residual <= 1e-20 * (a @ a) or is_constant(a):
        raise ValueError("the regression fits exactly: its standard errors are undefined")
    t = beta / se
    return Regression(
        coefficients=beta,
        standard_errors=se,
        t=t,
        p_values=np.asarray(2 * stats.t.sf(np.abs(t), n - k), dtype=np.float64),
        r_squared=float(1 - residual @ residual / (centred @ centred)),
        n=n,
        lags=m,
    )


def factor_attribution(
    excess_returns: npt.ArrayLike,
    factors: Mapping[str, npt.ArrayLike],
    lags: int | None = None,
) -> Attribution:
    """Split a strategy's returns into factor exposure and alpha.

    `excess_returns` are net of the risk-free rate, aligned row by row with
    each factor's returns. Factors must be returns of tradable portfolios (as
    the Fama-French factors are) for the intercept to read as alpha. Loadings
    are constant over the sample: a strategy that times a factor shows its
    timing as alpha.
    """
    if not factors:
        raise ValueError("at least one factor is needed")
    y = series(excess_returns, "excess_returns")
    columns = [series(f, name) for name, f in factors.items()]
    if any(c.size != y.size for c in columns):
        raise ValueError("every factor must have one value per return")
    fit = newey_west(y, np.column_stack(columns), lags)
    c, t, p = (v.tolist() for v in (fit.coefficients, fit.t, fit.p_values))
    return Attribution(
        alpha=c[0],
        alpha_t=t[0],
        alpha_p_value=p[0],
        loadings={name: Loading(c[i], t[i], p[i]) for i, name in enumerate(factors, start=1)},
        r_squared=fit.r_squared,
        n=fit.n,
        lags=fit.lags,
    )
