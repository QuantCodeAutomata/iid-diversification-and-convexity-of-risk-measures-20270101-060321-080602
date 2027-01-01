"""Example 5.2: a functional with IPM but without IDC.

rho(X) = E[X] + E[(X - EX)^3] / Var(X)^2, with rho(c) = c for constants.
Run with ``python -m exp.exp7``.
"""

from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import (
    DISTRIBUTIONS,
    exact_sources,
    random_weights,
    rng_for,
    sample_matrix,
)
from src import config, exact, risk
from src.laws import FiniteSource, Law, SampleSource, expectation, finite_law
from src.majorization import equal_weights, is_majorized, single_exposure
from src.properties import compare
from src.reporting import claim, save_claims, save_figure, save_table

NAME = "exp7"
MC_LAWS = (*DISTRIBUTIONS, "beta_right", "beta_left")


def bernoulli_instance() -> pd.DataFrame:
    """Exact moments and rho for X ~ Bernoulli(1/3) and Y = X_1/3 + 2 X_2/3."""
    x = exact.bernoulli(Fraction(*config.EXP7_BERNOULLI_P))
    y = exact.weighted_sum(x, [Fraction(*w) for w in config.EXP7_WEIGHTS])
    rows = []
    for label, law in (("X", x), ("Y", y)):
        rows.append(
            {
                "variable": label,
                "atoms": " ".join(str(v) for v in law),
                "probabilities": " ".join(str(v) for v in law.values()),
                "mean": str(exact.mean(law)),
                "variance": str(exact.central_moment(law, 2)),
                "third_central_moment": str(exact.central_moment(law, 3)),
                "rho": str(exact.moment_functional(law)),
                "rho_float": float(exact.moment_functional(law)),
            }
        )
    return pd.DataFrame(rows)


def central(law: Law, order: int) -> float:
    """E[(X - EX)^order]."""
    return expectation(law, (law.values - expectation(law)) ** order)


def exact_pooling() -> pd.DataFrame:
    """rho(X^[n]) and the two scaling identities on the finite-support laws."""
    rows = []
    for name, source in exact_sources().items():
        base = risk.moment_functional(source.law)
        variance, third = central(source.law, 2), central(source.law, 3)
        for n in range(1, config.EXP7_POOL_MAX_N + 1):
            pooled = source.weighted_sum(equal_weights(n))
            rows.append(
                {
                    "law": name,
                    "n": n,
                    "rho_pool_minus_rho_X": risk.moment_functional(pooled) - base,
                    "variance_identity_error": central(pooled, 2) - variance / n,
                    "third_moment_identity_error": central(pooled, 3) - third / n**2,
                }
            )
    return pd.DataFrame(rows)


def monte_carlo_pooling() -> pd.DataFrame:
    """rho(X^[n]) against rho(X) on samples; a gap beyond Z_TOL errors is a violation."""
    rows = []
    for name in MC_LAWS:
        for seed in config.SEEDS:
            matrix = sample_matrix(name, config.EXP7_MC_SAMPLES, config.EXP7_POOL_MAX_N, seed)
            source = SampleSource(matrix)
            single = Law(matrix[:, 0])
            variance, third = central(single, 2), central(single, 3)
            for n in range(1, config.EXP7_POOL_MAX_N + 1):
                w = equal_weights(n)
                result = compare(risk.moment_functional, source, w, np.ones(1))
                pooled = source.weighted_sum(w)
                noise = config.Z_TOL * result.std_error + config.ABS_TOL
                rows.append(
                    {
                        "law": name,
                        "seed": seed,
                        "n": n,
                        "rho_X": result.rhs,
                        "rho_pool": result.lhs,
                        "diff": result.diff,
                        "std_error": result.std_error,
                        "violated": abs(result.diff) > noise,
                        "variance_ratio": central(pooled, 2) / (variance / n),
                        "third_moment_error": central(pooled, 3) - third / n**2,
                    }
                )
    table = pd.DataFrame(rows)
    return (
        table.assign(
            abs_diff=table["diff"].abs(),
            z=table["diff"].abs() / table["std_error"].where(table["std_error"] > 0),
            variance_ratio_error=(table["variance_ratio"] - 1).abs(),
            abs_third_error=table["third_moment_error"].abs(),
        )
        .groupby("law", as_index=False)
        .agg(
            rho_X=("rho_X", "mean"),
            n_checks=("violated", "size"),
            n_violations=("violated", "sum"),
            max_abs_diff=("abs_diff", "max"),
            max_abs_z=("z", "max"),
            max_variance_ratio_error=("variance_ratio_error", "max"),
            max_third_moment_error=("abs_third_error", "max"),
        )
    )


def unequal_weights(seed: int) -> list[np.ndarray]:
    """Random simplex weights; Dirichlet draws have unequal coordinates."""
    return [
        w
        for n in config.DIMENSIONS
        for w in random_weights(n, config.EXP7_RANDOM_WEIGHTS // len(config.DIMENSIONS), seed)
    ]


def exact_idc() -> pd.DataFrame:
    """IDC on finite-support laws.

    For iid copies rho(X^w) - rho(X) = m3 / Var^2 * (sum w^3 / (sum w^2)^2 - 1),
    and the factor in brackets is non-negative, so IDC fails iff m3 > 0.
    """
    sources = dict(exact_sources())
    # Left-skewed mirror image of the skewed law: the functional then satisfies IDC.
    law = sources["skewed"].law
    sources["skewed_mirrored"] = FiniteSource(-law.values, law.probs)
    rows = []
    for name, source in sources.items():
        base = risk.moment_functional(source.law)
        ratio = central(source.law, 3) / central(source.law, 2) ** 2
        diffs, errors = [], []
        for w in unequal_weights(config.SEEDS[0]):
            diff = risk.moment_functional(source.weighted_sum(w)) - base
            predicted = ratio * (np.sum(w**3) / np.sum(w**2) ** 2 - 1)
            diffs.append(diff)
            errors.append(abs(diff - predicted))
        rows.append(
            {
                "law": name,
                "third_central_moment": central(source.law, 3),
                "n_weights": len(diffs),
                "n_idc_violations": int(np.sum(np.array(diffs) > config.ABS_TOL)),
                "min_diff": min(diffs),
                "max_diff": max(diffs),
                "max_closed_form_error": max(errors),
            }
        )
    return pd.DataFrame(rows)


def monte_carlo_idc() -> pd.DataFrame:
    """IDC on samples of all test distributions, random unequal weights."""
    top = max(config.DIMENSIONS)
    rows = []
    for name in MC_LAWS:
        results = []
        for seed in config.SEEDS:
            source = SampleSource(sample_matrix(name, config.EXP7_MC_SAMPLES, top, seed))
            results += [
                compare(risk.moment_functional, source, w, single_exposure(len(w)))
                for w in unequal_weights(seed)
            ]
        rows.append(
            {
                "law": name,
                "n_checks": len(results),
                "n_significant_violations": sum(r.violated for r in results),
                "min_diff": min(r.diff for r in results),
                "max_diff": max(r.diff for r in results),
            }
        )
    return pd.DataFrame(rows)


def axiom_checks() -> pd.DataFrame:
    """Normalisation, law invariance and cash additivity."""
    rng = rng_for(config.SEEDS[0], "axioms-5.2")
    zero = risk.moment_functional(finite_law(np.zeros(1), np.ones(1)))
    rows = []
    for name in MC_LAWS:
        values = sample_matrix(name, config.N_SAMPLES, 1, config.SEEDS[0])[:, 0]
        base = risk.moment_functional(Law(values))
        cash = [
            abs(risk.moment_functional(Law(values + c)) - base - c) for c in config.EXP7_SHIFTS
        ]
        constants = [
            abs(risk.moment_functional(Law(np.full(values.size, c))) - c)
            for c in config.EXP7_SHIFTS
        ]
        rows.append(
            {
                "law": name,
                "rho": base,
                "abs_rho_zero": abs(zero),
                "constant_error": max(constants),
                "law_invariance_error": abs(
                    risk.moment_functional(Law(rng.permutation(values))) - base
                ),
                "cash_additivity_error": max(cash),
            }
        )
    return pd.DataFrame(rows)


def plot_weights() -> None:
    """rho(w X_1 + (1 - w) X_2) - rho(X) for the Bernoulli(1/3) loss."""
    p = Fraction(*config.EXP7_BERNOULLI_P)
    source = FiniteSource(np.array([0.0, 1.0]), np.array([float(1 - p), float(p)]))
    base = risk.moment_functional(source.law)
    grid = np.linspace(0.0, 1.0, config.EXP7_CURVE_POINTS)
    gaps = [
        risk.moment_functional(source.weighted_sum(np.array([w, 1 - w]))) - base for w in grid
    ]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot(grid, gaps, label=r"$\rho(wX_1+(1-w)X_2)-\rho(X)$")
    w_example = float(Fraction(*config.EXP7_WEIGHTS[0]))
    gap_example = risk.moment_functional(
        source.weighted_sum(np.array([w_example, 1 - w_example]))
    ) - base
    axis.plot(w_example, gap_example, "o", color="C1", label="w = 1/3: 3/25")
    axis.axhline(0.0, color="grey", linewidth=0.8)
    axis.set(xlabel="weight w", ylabel="difference", title="Example 5.2, Bernoulli(1/3)")
    axis.legend()
    save_figure(figure, f"{NAME}_weights")


def main() -> None:
    """Run the Example 5.2 checks and save tables, claims and a figure."""
    instance = bernoulli_instance()
    save_table(instance, f"{NAME}_bernoulli_instance")
    pooling = exact_pooling()
    save_table(
        pooling.groupby("law", as_index=False).agg(lambda s: s.abs().max()).drop(columns="n"),
        f"{NAME}_exact_pooling",
    )
    sampled = monte_carlo_pooling()
    save_table(sampled, f"{NAME}_mc_pooling")
    idc = exact_idc()
    save_table(idc, f"{NAME}_exact_idc")
    sampled_idc = monte_carlo_idc()
    save_table(sampled_idc, f"{NAME}_mc_idc")
    axioms = axiom_checks()
    save_table(axioms, f"{NAME}_axioms")
    plot_weights()

    x, y = instance.set_index("variable").loc[["X", "Y"]].to_dict("records")
    gap = Fraction(y["rho"]) - Fraction(x["rho"])
    moments = (x["variance"], x["third_central_moment"])
    ratios = (
        Fraction(y["variance"]) / Fraction(x["variance"]),
        Fraction(y["third_central_moment"]) / Fraction(x["third_central_moment"]),
    )
    pool_error = float(pooling["rho_pool_minus_rho_X"].abs().max())
    identity_error = float(pooling.filter(regex="identity").abs().to_numpy().max())
    by_law = idc.set_index("law")
    positive = by_law[by_law["third_central_moment"] > 0]
    negative = by_law[by_law["third_central_moment"] < 0]
    sampled_by_law = sampled_idc.set_index("law")
    axiom_error = float(axioms.filter(regex="error|zero").to_numpy().max())
    u, v = equal_weights(2), np.array([1 / 3, 2 / 3])
    claims = [
        claim(NAME, "Var(X) = 2/9 and E[(X-EX)^3] = 2/27 for Bernoulli(1/3)", "2/9, 2/27",
              f"{moments[0]}, {moments[1]}", moments == ("2/9", "2/27")),
        claim(NAME, "Var(Y) = (5/9) Var(X) and third moment of Y is 1/3 of that of X",
              "5/9, 1/3", f"{ratios[0]}, {ratios[1]}",
              ratios == (Fraction(5, 9), Fraction(1, 3))),
        claim(NAME, "rho(Y) - rho(X) = 3/25 > 0", "3/25", str(gap), gap == Fraction(3, 25)),
        claim(NAME, "IDM fails: (1/2,1/2) is majorised by (1/3,2/3) and IPM keeps rho(X^[2]) = rho(X)",
              "fails", f"rho(X^u) - rho(X^v) = {-gap}" if gap < 0 else f"rho(X^v) - rho(X^u) = {gap}",
              is_majorized(u, v) and gap > 0),
        claim(NAME, "Var(X^[n]) = Var(X)/n and third moment = m3/n^2 (exact laws)", "identity",
              f"max error {identity_error:.1e}", identity_error < 1e-8),
        claim(NAME, "rho(X^[n]) = rho(X) for n = 1..10 (exact laws)", "equality",
              f"max |difference| {pool_error:.1e}", pool_error < 1e-7),
        claim(NAME, "rho(X^[n]) = rho(X) for n = 1..10 (Monte Carlo)", "equality",
              f"{int(sampled['n_violations'].sum())} violations in "
              f"{int(sampled['n_checks'].sum())} checks",
              int(sampled["n_violations"].sum()) == 0),
        claim(NAME, "IDC fails for positively skewed finite laws", "fails",
              f"{int(positive['n_idc_violations'].sum())} of {int(positive['n_weights'].sum())} "
              f"weights violate, max difference {positive['max_diff'].max():.4g}",
              bool((positive["n_idc_violations"] > 0).all())),
        claim(NAME, "IDC fails on samples of the Bernoulli, two-point and Beta(1,4) losses", "fails",
              ", ".join(
                  f"{n}: {int(sampled_by_law.loc[n, 'n_significant_violations'])}"
                  f"/{int(sampled_by_law.loc[n, 'n_checks'])}"
                  for n in ("bernoulli", "two_point", "beta_right")
              ),
              bool((sampled_by_law.loc[["bernoulli", "two_point", "beta_right"],
                                       "n_significant_violations"] > 0).all())),
        claim(NAME, "normalised, law invariant, cash additive", "holds",
              f"max error {axiom_error:.1e}", axiom_error < 1e-7),
    ]
    save_claims(claims, NAME)
    print(f"negatively skewed laws without IDC violation: {list(negative.index)}, "
          f"violations {int(negative['n_idc_violations'].sum())}")


if __name__ == "__main__":
    main()
