"""Rational arithmetic for the finite-support instances of Examples 5.1 and 5.2."""

from fractions import Fraction

ExactLaw = dict[Fraction, Fraction]


def bernoulli(p: Fraction) -> ExactLaw:
    """Bernoulli(p) with 0 < p < 1."""
    if not 0 < p < 1:
        raise ValueError("p must lie in (0, 1)")
    return {Fraction(0): 1 - p, Fraction(1): p}


def weighted_sum(law: ExactLaw, weights: list[Fraction]) -> ExactLaw:
    """Law of sum_i w_i X_i for iid X_i distributed as ``law``."""
    total: ExactLaw = {Fraction(0): Fraction(1)}
    for weight in weights:
        if weight == 0:
            continue
        step: ExactLaw = {}
        for value, prob in total.items():
            for atom, mass in law.items():
                key = value + weight * atom
                step[key] = step.get(key, Fraction(0)) + prob * mass
        total = step
    return dict(sorted(total.items()))


def mean(law: ExactLaw) -> Fraction:
    """E[X]."""
    return sum(value * prob for value, prob in law.items())


def central_moment(law: ExactLaw, order: int) -> Fraction:
    """E[(X - EX)^order]."""
    centre = mean(law)
    return sum((value - centre) ** order * prob for value, prob in law.items())


def moment_functional(law: ExactLaw) -> Fraction:
    """Example 5.2 functional in exact arithmetic."""
    if len(law) == 1:
        return next(iter(law))
    return mean(law) + central_moment(law, 3) / central_moment(law, 2) ** 2


def d2_functional(law: ExactLaw, member: bool) -> Fraction:
    """Example 5.1 functional, given the D_2 membership of ``law``."""
    return mean(law) + (0 if member else max(law) - min(law))
