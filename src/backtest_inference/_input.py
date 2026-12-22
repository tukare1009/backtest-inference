"""Input checks shared by every module: refuse bad data instead of dropping it."""

import math

import numpy as np
import numpy.typing as npt

type FloatArray = npt.NDArray[np.float64]


def numbers(x: npt.ArrayLike, name: str) -> FloatArray:
    """`x` as a float array of any shape, every value finite."""
    if isinstance(x, np.ma.MaskedArray) and np.ma.getmaskarray(x).any():
        raise ValueError(f"{name} has masked values; decide how to treat them first")
    a = np.asarray(x, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinite values; decide how to treat them first")
    return a


def series(x: npt.ArrayLike, name: str = "returns", min_size: int = 2) -> FloatArray:
    """`x` as a finite one-dimensional float array of at least `min_size` values."""
    a = numbers(x, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if a.size < min_size:
        raise ValueError(f"{name} needs at least {min_size} values, got {a.size}")
    return a


def paths(x: npt.ArrayLike, name: str = "returns", min_size: int = 1) -> FloatArray:
    """`x` as a finite array of one or more series laid along the last axis."""
    a = numbers(x, name)
    if a.ndim == 0:
        raise ValueError(f"{name} must be an array, got a single number")
    if a.shape[-1] < min_size or a.size == 0:
        raise ValueError(f"{name} needs at least {min_size} values in each series, got {a.shape}")
    return a


def finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value}")
    return value


def probability(p: float, name: str) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {p}")
    return p


def constant(a: FloatArray) -> npt.NDArray[np.bool_]:
    """For each series on the last axis, whether its spread is only rounding error.

    numpy's standard deviation of three copies of 0.1 is 1.7e-17, not 0, and
    dividing by it gives a Sharpe ratio of 6e15.
    """
    result: npt.NDArray[np.bool_] = np.asarray(np.ptp(a, axis=-1) <= 1e-12 * np.abs(a).max(axis=-1))
    return result


def refuse_constant(a: FloatArray, name: str = "returns") -> None:
    if constant(a).any():
        raise ValueError(f"{name} are constant: their Sharpe ratio and spread are undefined")
