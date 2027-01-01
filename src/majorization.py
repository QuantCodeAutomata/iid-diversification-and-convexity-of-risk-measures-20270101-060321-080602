"""Majorization order on the simplex (Section 2.1)."""

import numpy as np

from src import config


def check_simplex(w: np.ndarray) -> np.ndarray:
    """Return ``w`` as a float array after checking that it lies in the simplex."""
    weights = np.asarray(w, dtype=float)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("a weight vector must be one-dimensional and non-empty")
    if np.any(weights < -config.MAJORIZATION_TOL) or abs(weights.sum() - 1.0) > 1e-9:
        raise ValueError(f"weights must be non-negative and sum to 1, got {weights}")
    return weights


def pad_zeros(w: np.ndarray, length: int) -> np.ndarray:
    """Append zero coordinates to ``w`` up to ``length``."""
    return np.concatenate([w, np.zeros(length - len(w))])


def is_majorized(u: np.ndarray, v: np.ndarray) -> bool:
    """True if u is majorized by v (u is more balanced than v).

    Vectors of different lengths are compared after appending zeros.
    """
    u, v = check_simplex(u), check_simplex(v)
    length = max(len(u), len(v))
    u_sorted = np.sort(pad_zeros(u, length))[::-1]
    v_sorted = np.sort(pad_zeros(v, length))[::-1]
    gaps = np.cumsum(v_sorted)[:-1] - np.cumsum(u_sorted)[:-1]
    return bool(np.all(gaps >= -config.MAJORIZATION_TOL))


def robin_hood_transfer(v: np.ndarray, rich: int, poor: int, fraction: float) -> np.ndarray:
    """Move ``fraction`` of half the gap v[rich] - v[poor] from the larger coordinate.

    ``fraction`` in [0, 1] keeps the order of the two coordinates, so the result
    is majorized by ``v``.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    if v[rich] < v[poor]:
        rich, poor = poor, rich
    amount = fraction * (v[rich] - v[poor]) / 2.0
    result = np.array(v, dtype=float)
    result[rich] -= amount
    result[poor] += amount
    return result


def permutation_average(
    v: np.ndarray, permutations: list[np.ndarray], coefficients: np.ndarray
) -> np.ndarray:
    """Convex combination of permutations of ``v`` (majorized by ``v``)."""
    check_simplex(coefficients)
    return sum(c * np.asarray(v)[perm] for c, perm in zip(coefficients, permutations))


def equal_weights(n: int) -> np.ndarray:
    """Weights of the equally weighted pool X^[n]."""
    return np.full(n, 1.0 / n)


def single_exposure(n: int) -> np.ndarray:
    """The vertex (1, 0, ..., 0) of the simplex, i.e. the single loss X."""
    return pad_zeros(np.ones(1), n)
