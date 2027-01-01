"""Example 5.1: a functional with IDC but without IPM.

rho(X) = EX + (ess sup X - ess inf X) 1{L(X) not in D_2}, where D_2 holds the
laws of sums of two iid bounded variables. Run with ``python -m exp.exp6``.
"""

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import random_finite_law, random_weights, rng_for, sample_matrix
from src import config, exact, risk
from src.laws import FiniteSource, Law, convolve, expectation, finite_law
from src.majorization import equal_weights, is_majorized
from src.reporting import claim, save_claims, save_figure, save_table

NAME = "exp6"


def bernoulli_pools() -> pd.DataFrame:
    """Exact rho(X^[n]) for X ~ Bernoulli(1/2) and n = 1, 2, 3."""
    x = exact.bernoulli(Fraction(config.EXP6_BERNOULLI_P))
    half = exact.weighted_sum(x, [Fraction(1, 2)])
    rows = []
    for n in config.EXP6_POOL_SIZES:
        pooled = exact.weighted_sum(x, [Fraction(1, n)] * n)
        member = pooled == exact.weighted_sum(half, [Fraction(1)] * 2)
        if not member and len(pooled) not in (2, 4):
            raise risk.UndecidedMembership(f"n = {n}: {len(pooled)} atoms without witness")
        rows.append(
            {
                "n": n,
                "atoms": " ".join(str(v) for v in pooled),
                "probabilities": " ".join(str(v) for v in pooled.values()),
                "in_D2": member,
                "rho_exact": str(exact.d2_functional(pooled, member)),
                "rho": float(exact.d2_functional(pooled, member)),
            }
        )
    return pd.DataFrame(rows)


def nonmember_idc() -> pd.DataFrame:
    """IDC for laws outside D_2 (2 or 4 atoms).

    rho(X^w) <= E X^w + range(X^w) whatever the status of X^w, so the bound
    against rho(X) is recorded; independence keeps the mean and both extremes.
    """
    rows = []
    for size in config.EXP6_NONMEMBER_ATOMS:
        rng = rng_for(config.SEEDS[0], "nonmember", str(size))
        excess, moment_gap = [], []
        for _ in range(config.EXP6_RANDOM_LAWS):
            source = FiniteSource(*random_finite_law(rng, size, config.EXP6_VALUE_BOUNDS))
            x = source.law
            rho_x = risk.d2_functional(x)
            for n in config.DIMENSIONS:
                for w in random_weights(n, config.N_RANDOM_WEIGHTS, config.SEEDS[0]):
                    y = source.weighted_sum(w)
                    bound = expectation(y) + float(np.ptp(y.values))
                    excess.append(bound - rho_x)
                    moment_gap.append(
                        max(
                            abs(expectation(y) - expectation(x)),
                            abs(y.values.min() - x.values.min()),
                            abs(y.values.max() - x.values.max()),
                        )
                    )
        rows.append(
            {
                "class": f"not in D2, {size} atoms",
                "n_checks": len(excess),
                "n_violations": int(np.sum(np.array(excess) > config.ABS_TOL)),
                "max_rho_w_bound_minus_rho_X": max(excess),
                "max_mean_or_extreme_gap": max(moment_gap),
            }
        )
    return pd.DataFrame(rows)


def member_idc() -> pd.DataFrame:
    """IDC for X = Z_1 + Z_2: X^w has the law of S + S' with S = sum w_i Z_i."""
    rows = []
    for size in config.EXP6_SUMMAND_ATOMS:
        rng = rng_for(config.SEEDS[0], "member", str(size))
        excess, gaps = [], []
        for _ in range(config.EXP6_RANDOM_LAWS):
            z = FiniteSource(*random_finite_law(rng, size, config.EXP6_VALUE_BOUNDS))
            x = FiniteSource(*convolve(z.law, z.law))
            rho_x = risk.d2_functional(x.law, half=z.law)
            for n in config.DIMENSIONS:
                for w in random_weights(n, config.N_RANDOM_WEIGHTS, config.SEEDS[0]):
                    # d2_functional raises unless S * S reproduces the law of X^w.
                    rho_w = risk.d2_functional(x.weighted_sum(w), half=z.weighted_sum(w))
                    excess.append(rho_w - rho_x)
                    gaps.append(abs(rho_w - expectation(x.law)))
        rows.append(
            {
                "class": f"in D2, summand with {size} atoms",
                "n_checks": len(excess),
                "n_violations": int(np.sum(np.array(excess) > config.ABS_TOL)),
                "max_rho_w_minus_rho_X": max(excess),
                "max_abs_rho_w_minus_EX": max(gaps),
            }
        )
    return pd.DataFrame(rows)


def uniform_member_check() -> pd.DataFrame:
    """The representation for X = Z_1 + Z_2 with uniform Z, on sampled copies."""
    top = max(config.DIMENSIONS)
    first = sample_matrix("uniform", config.N_SAMPLES, top, config.SEEDS[0])
    second = sample_matrix("uniform", config.N_SAMPLES, top, config.SEEDS[1])
    rows = []
    for n in config.DIMENSIONS:
        for w in random_weights(n, config.N_RANDOM_WEIGHTS, config.SEEDS[0]):
            x_w = (first[:, :n] + second[:, :n]) @ w
            s1, s2 = first[:, :n] @ w, second[:, :n] @ w
            rows.append(
                {
                    "n": n,
                    "representation_error": float(np.abs(x_w - (s1 + s2)).max()),
                    "correlation_of_sums": float(np.corrcoef(s1, s2)[0, 1]),
                    "abs_mean_gap": abs(float(x_w.mean()) - 2 * float(np.mean(config.UNIFORM_BOUNDS))),
                }
            )
    return pd.DataFrame(rows).groupby("n", as_index=False).max()


def axiom_checks() -> pd.DataFrame:
    """Normalisation, law invariance, cash additivity and positive homogeneity."""
    member_half = finite_law(np.array([0.0, 1.0]), np.array([0.7, 0.3]))
    cases: dict[str, tuple[Law, Law | None]] = {
        "two atoms, not in D2": (finite_law(np.array([-1.0, 2.0]), np.array([0.7, 0.3])), None),
        "four atoms, not in D2": (
            finite_law(np.array([0.0, 1.0, 2.0, 5.0]), np.array([0.1, 0.4, 0.3, 0.2])),
            None,
        ),
        "three atoms, not in D2": (
            finite_law(np.array([-2.0, 0.0, 3.0]), np.array([0.3, 0.5, 0.2])),
            None,
        ),
        "binomial, in D2": (convolve(member_half, member_half), member_half),
    }
    rows = []
    zero = finite_law(np.zeros(1), np.ones(1))
    rng = rng_for(config.SEEDS[0], "axioms")
    for label, (law, half) in cases.items():
        base = risk.d2_functional(law, half)
        order = rng.permutation(law.values.size)
        shuffled = finite_law(law.values[order], law.probs[order])
        cash, scaled = [], []
        for c in config.EXP6_SHIFTS:
            moved = Law(law.values + c, law.probs)
            moved_half = None if half is None else Law(half.values + c / 2, half.probs)
            cash.append(abs(risk.d2_functional(moved, moved_half) - base - c))
        for a in config.EXP6_SCALES:
            moved = Law(a * law.values, law.probs)
            moved_half = None if half is None else Law(a * half.values, half.probs)
            scaled.append(abs(risk.d2_functional(moved, moved_half) - a * base))
        rows.append(
            {
                "law": label,
                "rho": base,
                "abs_rho_zero": abs(risk.d2_functional(zero)),
                "law_invariance_error": abs(risk.d2_functional(shuffled, half) - base),
                "cash_additivity_error": max(cash),
                "homogeneity_error": max(scaled),
            }
        )
    return pd.DataFrame(rows)


def plot_pools(pools: pd.DataFrame) -> None:
    """rho(X^[n]) for the Bernoulli(1/2) pools."""
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.bar(pools["n"], pools["rho"], color=["C1" if not m else "C0" for m in pools["in_D2"]])
    for row in pools.itertuples():
        axis.annotate(row.rho_exact, (row.n, row.rho), ha="center", va="bottom")
    axis.set(
        xlabel="pool size n",
        ylabel=r"$\rho(X^{[n]})$",
        title=r"Example 5.1, Bernoulli(1/2): orange $\notin D_2$",
        xticks=list(config.EXP6_POOL_SIZES),
        ylim=(0, 1.75),
    )
    save_figure(figure, f"{NAME}_pools")


def main() -> None:
    """Run the Example 5.1 checks and save tables, claims and a figure."""
    pools = bernoulli_pools()
    save_table(pools, f"{NAME}_bernoulli_pools")
    outside = nonmember_idc()
    save_table(outside, f"{NAME}_idc_nonmembers")
    inside = member_idc()
    save_table(inside, f"{NAME}_idc_members")
    uniform = uniform_member_check()
    save_table(uniform, f"{NAME}_uniform_representation")
    axioms = axiom_checks()
    save_table(axioms, f"{NAME}_axioms")

    rho = {row.n: Fraction(row.rho_exact) for row in pools.itertuples()}
    third = pools.set_index("n").loc[3]
    u, v = equal_weights(3), np.array([0.5, 0.5, 0.0])
    axiom_error = float(axioms.filter(regex="error|zero").to_numpy().max())
    claims = [
        claim(NAME, "X^[2] belongs to D_2 and rho(X^[2]) = 1/2", "1/2", str(rho[2]),
              rho[2] == Fraction(1, 2)),
        claim(NAME, "X^[3] has the four atoms 0, 1/3, 2/3, 1, so it is not in D_2",
              "0, 1/3, 2/3, 1", f"{third['atoms']}; in D2: {third['in_D2']}",
              third["atoms"] == "0 1/3 2/3 1" and not third["in_D2"]),
        claim(NAME, "rho(X^[3]) = 3/2", "3/2", str(rho[3]), rho[3] == Fraction(3, 2)),
        claim(NAME, "IPM fails", "rho(X^[3]) > rho(X^[2])", f"{rho[3]} > {rho[2]}",
              rho[3] > rho[2]),
        claim(NAME, "IDM fails: (1/3,1/3,1/3) is majorised by (1/2,1/2,0)", "fails",
              f"rho(X^u) = {rho[3]}, rho(X^v) = {rho[2]}",
              is_majorized(u, v) and rho[3] > rho[2]),
        claim(NAME, "IPC holds for the Bernoulli pools (Table 2)", "holds",
              f"rho(X^[n]) <= rho(X) = {rho[1]}", all(value <= rho[1] for value in rho.values())),
        claim(NAME, "IDC holds for X not in D_2", "holds",
              f"{int(outside['n_violations'].sum())} violations in "
              f"{int(outside['n_checks'].sum())} checks",
              int(outside["n_violations"].sum()) == 0),
        claim(NAME, "IDC holds with rho(X^w) = rho(X) = EX for X in D_2", "equality",
              f"max |rho(X^w) - EX| = {inside['max_abs_rho_w_minus_EX'].max():.1e} over "
              f"{int(inside['n_checks'].sum())} checks",
              bool(inside["max_abs_rho_w_minus_EX"].max() < 1e-9)),
        claim(NAME, "X^w = S_1 + S_2 with uncorrelated sums for uniform Z", "iid sums",
              f"max error {uniform['representation_error'].max():.1e}, max |corr| "
              f"{uniform['correlation_of_sums'].abs().max():.4f}",
              bool(uniform["representation_error"].max() < 1e-9
                   and uniform["correlation_of_sums"].abs().max() < 0.01)),
        claim(NAME, "normalised, law invariant, cash additive, positively homogeneous", "holds",
              f"max error {axiom_error:.1e}", axiom_error < 1e-9),
    ]
    save_claims(claims, NAME)
    plot_pools(pools)


if __name__ == "__main__":
    main()
