"""Input checks shared by every module: refuse bad data instead of dropping it."""

import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.float64]


def series(x: npt.ArrayLike, name: str = "returns", min_size: int = 2) -> FloatArray:
    """`x` as a finite one-dimensional float array of at least `min_size` values."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if a.size < min_size:
        raise ValueError(f"{name} needs at least {min_size} values, got {a.size}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinite values; decide how to treat them first")
    return a


def probability(p: float, name: str) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {p}")
    return p


def is_constant(a: FloatArray) -> bool:
    """True when the spread of `a` is zero or only rounding error.

    numpy's standard deviation of three copies of 0.1 is 1.7e-17, not 0, and
    dividing by it gives a Sharpe ratio of 6e15.
    """
    return bool(np.ptp(a) <= 1e-12 * np.abs(a).max(initial=0.0))
