"""Distributions of weighted sums X^w = w_1 X_1 + ... + w_n X_n of iid copies."""

from typing import NamedTuple

import numpy as np

from src import config


class Law(NamedTuple):
    """A discrete law; ``probs`` is None for an equally weighted sample."""

    values: np.ndarray
    probs: np.ndarray | None = None


def expectation(law: Law, transformed: np.ndarray | None = None) -> float:
    """E[f(X)] where ``transformed`` holds f at the atoms (default: f = identity)."""
    values = law.values if transformed is None else transformed
    if law.probs is None:
        return float(np.mean(values))
    return float(np.dot(law.probs, values))


def finite_law(values: np.ndarray, probs: np.ndarray) -> Law:
    """A validated finite-support law with sorted, merged atoms of positive mass."""
    values = np.asarray(values, dtype=float)
    probs = np.asarray(probs, dtype=float)
    if values.shape != probs.shape or values.size == 0:
        raise ValueError("values and probs must be non-empty arrays of equal length")
    if np.any(probs < 0) or abs(probs.sum() - 1.0) > 1e-9:
        raise ValueError("probabilities must be non-negative and sum to 1")
    order = np.argsort(values, kind="stable")
    values, probs = values[order], probs[order]
    # Merging by gaps, not by rounding, keeps equal atoms together whatever their size.
    starts = np.flatnonzero(np.diff(values, prepend=-np.inf) > config.ATOM_TOL)
    atoms, mass = values[starts], np.add.reduceat(probs, starts)
    return Law(atoms[mass > 0], mass[mass > 0])


def convolve(first: Law, second: Law) -> Law:
    """Law of the sum of two independent finite-support variables."""
    values = np.add.outer(first.values, second.values).ravel()
    probs = np.outer(first.probs, second.probs).ravel()
    return finite_law(values, probs / probs.sum())


class FiniteSource:
    """Iid copies of a finite-support loss; weighted sums are computed exactly."""

    def __init__(self, values: np.ndarray, probs: np.ndarray) -> None:
        self.law = finite_law(values, probs)

    def weighted_sum(self, w: np.ndarray) -> Law:
        """Exact law of X^w by repeated convolution."""
        total = Law(np.zeros(1), np.ones(1))
        for weight in np.asarray(w, dtype=float):
            if weight != 0.0:
                total = convolve(total, Law(weight * self.law.values, self.law.probs))
        return total

    def batch_laws(self, w: np.ndarray) -> tuple[Law, list[Law]]:
        """The exact law of X^w; there is no sampling error, hence no batches."""
        return self.weighted_sum(w), []


class SampleSource:
    """Iid copies drawn by Monte Carlo: column i holds the draws of X_i.

    All weight vectors reuse the same matrix (common random numbers).
    """

    def __init__(self, matrix: np.ndarray, n_batches: int = config.N_BATCHES) -> None:
        if matrix.ndim != 2 or matrix.shape[0] < n_batches:
            raise ValueError("matrix must be (samples, copies) with at least n_batches rows")
        if n_batches < 2:
            raise ValueError("at least two batches are needed for a standard error")
        self.matrix = matrix
        self.n_batches = n_batches

    def weighted_sum(self, w: np.ndarray) -> Law:
        """Empirical law of X^w."""
        w = np.asarray(w, dtype=float)
        if len(w) > self.matrix.shape[1]:
            raise ValueError(f"{len(w)} weights but only {self.matrix.shape[1]} iid copies")
        return Law(self.matrix[:, : len(w)] @ w)

    def batch_laws(self, w: np.ndarray) -> tuple[Law, list[Law]]:
        """The empirical law of X^w and its split into contiguous batches."""
        full = self.weighted_sum(w)
        return full, [Law(part) for part in np.array_split(full.values, self.n_batches)]
