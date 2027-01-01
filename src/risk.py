"""Law-invariant risk functionals of Sections 3-5, evaluated on a :class:`Law`."""

from typing import Callable

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src import config
from src.laws import Law, convolve, expectation

Function = Callable[[np.ndarray], np.ndarray]


def expected_loss(law: Law, loss: Function) -> float:
    """E_l(X) = E[l(X)] (Section 3.1)."""
    return expectation(law, loss(law.values))


def shortfall(law: Law, loss: Function) -> float:
    """Shortfall risk measure inf{m : E[l(X - m)] <= 0} (Section 3.2).

    ``loss`` must be strictly increasing with l(0) = 0, so that the root lies in
    [ess inf X, ess sup X].
    """
    low, high = float(np.min(law.values)), float(np.max(law.values))

    def objective(m: float) -> float:
        return expectation(law, loss(law.values - m))

    if low == high or objective(low) <= 0.0:
        return low
    if objective(high) >= 0.0:
        return high
    return float(brentq(objective, low, high, xtol=config.SOLVER_XTOL))


def oce(law: Law, loss: Function) -> float:
    """OCE in the form (3.6): E[X] + inf_m E[g(X - m)] with g(x) = l(x) - x.

    The search is over [ess inf X, ess sup X], which contains a minimiser when g
    is non-increasing below 0 and non-decreasing above 0 (convex losses and the
    loss of Example 3.4). It is not valid for the loss of Example 3.6, whose
    infimum is approached as m -> -infinity.
    """
    low, high = float(np.min(law.values)), float(np.max(law.values))

    def objective(m: float) -> float:
        shifted = law.values - m
        return expectation(law, loss(shifted) - shifted)

    if low == high:
        return low + objective(low)
    grid = np.linspace(low, high, config.OCE_GRID_POINTS)
    values = np.array([objective(m) for m in grid])
    best = float(values.min())
    padded = np.concatenate([[np.inf], values, [np.inf]])
    local_minima = np.flatnonzero((values <= padded[:-2]) & (values <= padded[2:]))
    for i in local_minima:
        bounds = (grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)])
        result = minimize_scalar(
            objective, bounds=bounds, method="bounded", options={"xatol": config.SOLVER_XTOL}
        )
        best = min(best, float(result.fun))
    return expectation(law) + best


def oce_limit(law: Law, gap: Function, m_sequence: tuple[float, ...]) -> float:
    """OCE (3.6) when inf_m E[g(X - m)] is approached as m -> -infinity (Example 3.6).

    The infimum is taken over ``m_sequence``, a decreasing sequence of levels.
    """
    best = min(expectation(law, gap(law.values - m)) for m in m_sequence)
    return expectation(law) + best


def distortion(law: Law, h: Function) -> float:
    """Distortion risk measure (4.1) of a finite-support or empirical law.

    With atoms x_1 < ... < x_k and h(0) = 0, h(1) = 1 the integral equals
    x_1 + sum_j h(P(X > x_j)) (x_{j+1} - x_j), which is exact for the law.
    """
    if law.probs is None:
        atoms = np.sort(law.values)
        n = atoms.size
        survival = np.arange(n - 1, 0, -1) / n
    else:
        order = np.argsort(law.values)
        atoms, probs = law.values[order], law.probs[order]
        survival = np.minimum(np.cumsum(probs[::-1])[::-1][1:], 1.0)
    return float(atoms[0] + np.dot(h(survival), np.diff(atoms)))


def mixture_distortion(
    atoms: list[tuple[float, float]],
    uniforms: list[tuple[float, float, float]],
    h: Function,
) -> float:
    """Distortion risk measure (4.1) of a mixture of point masses and uniforms.

    ``atoms`` holds (location, mass) and ``uniforms`` (low, high, mass). Between
    consecutive support points the survival function is linear, and each piece
    of the integral is evaluated by Gauss-Legendre quadrature.
    """
    locations = np.array([a for a, _ in atoms])
    masses = np.array([m for _, m in atoms])
    low = np.array([u[0] for u in uniforms])
    high = np.array([u[1] for u in uniforms])
    weight = np.array([u[2] for u in uniforms])
    if abs(masses.sum() + weight.sum() - 1.0) > 1e-9:
        raise ValueError("the masses of the mixture must sum to 1")
    points = np.unique(np.concatenate([locations, low, high]))
    nodes, node_weights = np.polynomial.legendre.leggauss(config.QUADRATURE_NODES)
    total = float(points[0])
    for left, right in zip(points[:-1], points[1:]):
        x = 0.5 * (right - left) * nodes + 0.5 * (right + left)
        survival = (locations > x[:, None]) @ masses
        survival += np.clip((high - x[:, None]) / (high - low), 0.0, 1.0) @ weight
        total += 0.5 * (right - left) * float(node_weights @ h(np.clip(survival, 0.0, 1.0)))
    return total


def moment_functional(law: Law) -> float:
    """Example 5.2: E[X] + E[(X - EX)^3] / Var(X)^2, and c for a constant c."""
    spread = float(np.ptp(law.values))
    if spread <= 1e-12 * max(1.0, float(np.abs(law.values).max())):
        return float(law.values[0])
    mean = expectation(law)
    centred = law.values - mean
    variance = expectation(law, centred**2)
    return mean + expectation(law, centred**3) / variance**2


class UndecidedMembership(ValueError):
    """Support counting cannot decide whether the law belongs to D_2."""


def same_law(first: Law, second: Law) -> bool:
    """Equality of two finite-support laws up to rounding."""
    return first.values.shape == second.values.shape and bool(
        np.allclose(first.values, second.values, rtol=0.0, atol=1e-9)
        and np.allclose(first.probs, second.probs, rtol=0.0, atol=1e-9)
    )


def in_d2(law: Law, half: Law | None = None) -> bool:
    """Membership in D_2, the laws of sums of two iid bounded variables.

    A witness ``half`` with half * half = law proves membership. Without one the
    support size m decides: a summand with 1, 2 or >= 3 atoms gives 1, 3 or >= 5
    atoms of the sum, so m = 2 and m = 4 are impossible, m = 1 is a constant and
    m = 3 requires equally spaced atoms with binomial probabilities.
    """
    if half is not None:
        if not same_law(convolve(half, half), law):
            raise ValueError("the witness does not reproduce the law")
        return True
    size = law.values.size
    if size == 1:
        return True
    if size in (2, 4):
        return False
    if size == 3:
        gaps = np.diff(law.values)
        low, middle, high = law.probs
        return bool(
            abs(gaps[1] - gaps[0]) <= 1e-9
            and abs(np.sqrt(low) + np.sqrt(high) - 1.0) <= 1e-9
            and abs(middle - 2.0 * np.sqrt(low * high)) <= 1e-9
        )
    raise UndecidedMembership(f"{size} atoms: support counting does not decide D_2")


def d2_functional(law: Law, half: Law | None = None) -> float:
    """Example 5.1: E[X] + (ess sup X - ess inf X) 1{L(X) not in D_2}."""
    penalty = 0.0 if in_d2(law, half) else float(law.values.max() - law.values.min())
    return expectation(law) + penalty
