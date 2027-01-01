"""Numerical checks of IDM, IDC, IPM and IPC (Definition 2.1).

Every check tests an inequality rho(X^a) <= rho(X^b). A :class:`SampleSource`
evaluates both sides on the same draws and estimates the standard error of the
difference from contiguous batches; a :class:`FiniteSource` is exact.
"""

from typing import Callable, NamedTuple

import numpy as np

from src import config
from src.laws import FiniteSource, Law, SampleSource
from src.majorization import equal_weights, is_majorized, single_exposure

Functional = Callable[[Law], float]
Source = FiniteSource | SampleSource

PROPERTIES = ("IDM", "IDC", "IPM", "IPC")


class Comparison(NamedTuple):
    """Outcome of the check rho(X^a) <= rho(X^b)."""

    lhs: float
    rhs: float
    diff: float  # lhs - rhs; positive values contradict the inequality
    std_error: float
    violated: bool


def judge(lhs: float, rhs: float, std_error: float) -> Comparison:
    """Apply the violation rule diff > Z_TOL * std_error + ABS_TOL."""
    diff = lhs - rhs
    violated = diff > config.Z_TOL * std_error + config.ABS_TOL
    return Comparison(lhs, rhs, diff, std_error, violated)


def evaluate(functional: Functional, source: Source, w: np.ndarray) -> tuple[float, np.ndarray]:
    """rho(X^w) and its values on the batches (empty for an exact source)."""
    full, batches = source.batch_laws(w)
    return functional(full), np.array([functional(batch) for batch in batches])


def compare(functional: Functional, source: Source, a: np.ndarray, b: np.ndarray) -> Comparison:
    """Check rho(X^a) <= rho(X^b)."""
    lhs, lhs_batches = evaluate(functional, source, a)
    rhs, rhs_batches = evaluate(functional, source, b)
    std_error = 0.0
    if lhs_batches.size:
        differences = lhs_batches - rhs_batches
        std_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
    return judge(lhs, rhs, std_error)


def weight_pairs(
    name: str,
    pairs: list[tuple[np.ndarray, np.ndarray]] | None = None,
    weights: list[np.ndarray] | None = None,
    pool_max_n: int = config.POOL_MAX_N,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The (a, b) weight vectors whose inequality rho(X^a) <= rho(X^b) defines ``name``.

    IDM uses majorization ``pairs`` u < v, IDC the simplex ``weights`` w against
    the single loss. IPM compares X^[n+1] with X^[n] for n = 1..``pool_max_n`` and
    IPC compares X^[n] with X for n = 2..``pool_max_n``.
    """
    if name == "IDM":
        if not pairs or not all(is_majorized(u, v) for u, v in pairs):
            raise ValueError("IDM needs pairs (u, v) with u majorized by v")
        return list(pairs)
    if name == "IDC":
        if not weights:
            raise ValueError("IDC needs weight vectors")
        return [(w, single_exposure(len(w))) for w in weights]
    if name == "IPM":
        return [(equal_weights(n + 1), equal_weights(n)) for n in range(1, pool_max_n + 1)]
    if name == "IPC":
        return [(equal_weights(n), np.ones(1)) for n in range(2, pool_max_n + 1)]
    raise ValueError(f"unknown property {name}")


def check_property(
    functional: Functional, source: Source, vectors: list[tuple[np.ndarray, np.ndarray]]
) -> list[Comparison]:
    """All comparisons of one property; repeated weight vectors are evaluated once."""
    cache: dict[tuple[float, ...], tuple[float, np.ndarray]] = {}

    def cached(w: np.ndarray) -> tuple[float, np.ndarray]:
        key = tuple(np.trim_zeros(np.asarray(w, dtype=float), "b"))
        if key not in cache:
            cache[key] = evaluate(functional, source, w)
        return cache[key]

    results = []
    for a, b in vectors:
        lhs, lhs_batches = cached(a)
        rhs, rhs_batches = cached(b)
        std_error = 0.0
        if lhs_batches.size:
            differences = lhs_batches - rhs_batches
            std_error = float(differences.std(ddof=1) / np.sqrt(differences.size))
        results.append(judge(lhs, rhs, std_error))
    return results


def summarize(results: list[Comparison]) -> dict[str, float | int]:
    """Number of checks and violations, largest difference and largest z-score."""
    if not results:
        raise ValueError("no comparisons to summarise")
    z_scores = [
        r.diff / r.std_error
        for r in results
        if r.std_error > 0 and abs(r.diff) > config.ABS_TOL
    ]
    return {
        "n_checks": len(results),
        "n_violations": sum(r.violated for r in results),
        "max_diff": max(r.diff for r in results),
        "max_z": max(z_scores) if z_scores else float("nan"),
    }
