"""Distortion risk measures: Theorem 4.2, Lemma 4.1 and Example 4.3.

Run with ``python -m exp.exp5``.
"""

from functools import partial
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import integrate, stats

from data.generate_synthetic import (
    DISTRIBUTIONS,
    ess_inf,
    exact_sources,
    proof_law_matrix,
    random_finite_law,
    random_weights,
    rng_for,
    sample_matrix,
)
from src import config, generators, risk
from src.laws import FiniteSource, Law, SampleSource, expectation, finite_law
from src.majorization import equal_weights
from src.properties import Functional, compare
from src.reporting import claim, save_claims, save_figure, save_table
from src.risk import Function
from src.search import random_idm_search
from src.suite import by_functional, diversification_suite

NAME = "exp5"

DISTORTIONS: dict[str, Function] = {
    "sqrt": generators.distortion_sqrt,
    "cvar": generators.distortion_cvar,
    "square": generators.distortion_square,
    "essinf": generators.distortion_essinf,
}
CONCAVE_FUNCTIONALS: dict[str, Functional] = {
    f"distortion_{name}": partial(risk.distortion, h=DISTORTIONS[name])
    for name in ("sqrt", "cvar")
}
RHO_SQUARE = partial(risk.distortion, h=generators.distortion_square)
RHO_ESSINF = partial(risk.distortion, h=generators.distortion_essinf)


def cvar_rockafellar(law: Law, alpha: float) -> float:
    """CVaR as min_m {m + E[(X - m)_+] / (1 - alpha)}, attained at an atom."""
    return min(
        float(m) + expectation(law, np.maximum(law.values - m, 0.0)) / (1.0 - alpha)
        for m in law.values
    )


def formula_checks() -> pd.DataFrame:
    """The exact sum against quadrature, the CVaR formula and closed forms."""
    rows = []
    for law_name, source in exact_sources().items():
        rows.append(
            {
                "check": "cvar_vs_min_formula",
                "law": law_name,
                "abs_error": abs(
                    risk.distortion(source.law, generators.distortion_cvar)
                    - cvar_rockafellar(source.law, config.CVAR_ALPHA)
                ),
            }
        )
    mean, std = config.TRUNC_NORMAL_MEAN_STD
    low, high = config.TRUNC_NORMAL_BOUNDS
    frozen = {
        "uniform": stats.uniform(
            config.UNIFORM_BOUNDS[0], config.UNIFORM_BOUNDS[1] - config.UNIFORM_BOUNDS[0]
        ),
        "trunc_normal": stats.truncnorm(
            (low - mean) / std, (high - mean) / std, loc=mean, scale=std
        ),
    }
    for law_name, law in frozen.items():
        sample = Law(sample_matrix(law_name, config.N_SAMPLES, 1, config.SEEDS[0])[:, 0])
        a, b = law.support()
        for h_name in ("sqrt", "cvar", "square"):
            h = DISTORTIONS[h_name]
            kink = [float(law.ppf(config.CVAR_ALPHA))] if h_name == "cvar" else None
            integral = integrate.quad(lambda t: float(h(law.sf(t))), a, b, points=kink)[0]
            rows.append(
                {
                    "check": f"empirical_vs_quad_{h_name}",
                    "law": law_name,
                    "abs_error": abs(risk.distortion(sample, h) - (a + integral)),
                }
            )
    return pd.DataFrame(rows)


def axiom_checks() -> pd.DataFrame:
    """Normalisation, monotonicity, cash additivity, scaling and law invariance."""
    rng = rng_for(config.SEEDS[0], "axioms")
    errors = {
        (h, axiom): 0.0
        for h in DISTORTIONS
        for axiom in ("normalised", "monotone", "cash_additive", "homogeneous", "law_invariant")
    }
    for _ in range(config.EXP5_AXIOM_TRIALS):
        values, probs = random_finite_law(rng, 5, config.EXP5_RANDOM_VALUE_BOUNDS)
        sample = rng.normal(size=1000)
        increase = rng.uniform(0.0, 1.0, size=values.size)
        shift, scale = rng.uniform(-3.0, 3.0), rng.uniform(0.1, 5.0)
        law = finite_law(values, probs)
        for name, h in DISTORTIONS.items():
            rho = partial(risk.distortion, h=h)
            base = rho(law)
            observed = {
                "normalised": abs(rho(finite_law(np.zeros(1), np.ones(1)))),
                "monotone": max(0.0, base - rho(finite_law(values + increase, probs))),
                "cash_additive": abs(rho(finite_law(values + shift, probs)) - base - shift),
                "homogeneous": abs(rho(finite_law(scale * values, probs)) - scale * base),
                "law_invariant": abs(rho(Law(sample)) - rho(Law(rng.permutation(sample)))),
            }
            for axiom, error in observed.items():
                errors[name, axiom] = max(errors[name, axiom], error)
    return pd.DataFrame(
        [{"distortion": h, "axiom": a, "max_error": e} for (h, a), e in errors.items()]
    )


def bernoulli_search() -> pd.DataFrame:
    """h(p) = p^2: u = (1/2, 1/2) against v = (lambda, 1 - lambda) on Bernoulli(p)."""
    rows = []
    u = equal_weights(2)
    for p, lam in product(
        np.linspace(*config.EXP5_SEARCH_P), np.linspace(*config.EXP5_SEARCH_LAMBDA)
    ):
        source = FiniteSource(np.array([0.0, 1.0]), np.array([1.0 - p, p]))
        result = compare(RHO_SQUARE, source, u, np.array([lam, 1.0 - lam]))
        rows.append(
            {
                "p": p,
                "lambda": lam,
                "rho_u": result.lhs,
                "rho_v": result.rhs,
                "rho_u_minus_rho_v": result.diff,
                "idm_violated": result.violated,
            }
        )
    return pd.DataFrame(rows)


def proof_construction() -> pd.DataFrame:
    """The construction of the proof of Theorem 4.2 with iid copies of Y_eta.

    u = (1-2e, e, e) is majorised by v = (1-2e, 2e, 0). As e, eta -> 0 the
    difference rho(Y^u) - rho(Y^v), divided by e, tends to
    h(x+d) + h(x-d) - 2 h(x).
    """
    x, p, d = config.EXP5_PROOF_X_P_D
    q, r = x - d / (1.0 - p), d / (p * (1.0 - p))
    rows = []
    for eta in config.EXP5_PROOF_ETAS:
        source = SampleSource(
            proof_law_matrix(eta, q, r, p, config.EXP5_PROOF_SAMPLES, 3, config.SEEDS[0])
        )
        for name in ("square", "sqrt", "cvar"):
            h = DISTORTIONS[name]
            predicted = float(h(x + d) + h(x - d) - 2.0 * h(x))
            for eps in config.EXP5_PROOF_EPSILONS:
                u = np.array([1.0 - 2.0 * eps, eps, eps])
                v = np.array([1.0 - 2.0 * eps, 2.0 * eps, 0.0])
                result = compare(partial(risk.distortion, h=h), source, u, v)
                rows.append(
                    {
                        "distortion": name,
                        "eta": eta,
                        "epsilon": eps,
                        "predicted_limit": predicted,
                        "difference_over_eps": result.diff / eps,
                        "std_error_over_eps": result.std_error / eps,
                        "idm_violated": result.violated,
                    }
                )
    return pd.DataFrame(rows)


def lemma_checks() -> pd.DataFrame:
    """Lemma 4.1: finite-eps difference quotient against the integral (4.3).

    V = B_1 + B_2 and W = 2 B_1 with Bernoulli(p) variables.
    """
    p, r = config.EXP5_LEMMA_P, config.EXP5_LEMMA_ATOM_MASS
    uniforms = config.EXP5_LEMMA_UNIFORMS
    q = sum(mass for a, _, mass in uniforms if a > 0)
    laws = {
        "V": ((0.0, (1 - p) ** 2), (1.0, 2 * p * (1 - p)), (2.0, p**2)),
        "W": ((0.0, 1 - p), (2.0, p)),
    }

    def perturbed(h: Function, eps: float, law: tuple) -> float:
        scale = 1.0 - 2.0 * eps
        atoms = [(eps * value, r * prob) for value, prob in law]
        pieces = [
            (scale * a + eps * value, scale * b + eps * value, mass * prob)
            for a, b, mass in uniforms
            for value, prob in law
        ]
        return risk.mixture_distortion(atoms, pieces, h)

    rows = []
    for name in ("square", "sqrt"):
        h = DISTORTIONS[name]
        limit = float(h(q + r * (2 * p - p**2)) + h(q + r * p**2) - 2.0 * h(q + r * p))
        for eps in config.EXP5_LEMMA_EPSILONS:
            quotient = (perturbed(h, eps, laws["V"]) - perturbed(h, eps, laws["W"])) / eps
            rows.append(
                {
                    "distortion": name,
                    "epsilon": eps,
                    "difference_quotient": quotient,
                    "integral_4.3": limit,
                    "abs_error": abs(quotient - limit),
                }
            )
    return pd.DataFrame(rows)


def essinf_exact_checks() -> pd.DataFrame:
    """rho_h for h = 1{p = 1} is the smallest atom, and IDM holds with equality."""
    suite = diversification_suite({"essinf": RHO_ESSINF}, distributions=())
    rows = []
    for law_name, source in exact_sources().items():
        gaps = [abs(RHO_ESSINF(source.law) - source.law.values.min())]
        for n in config.DIMENSIONS:
            for w in random_weights(n, config.N_RANDOM_WEIGHTS, config.SEEDS[0]):
                gaps.append(abs(RHO_ESSINF(source.weighted_sum(w)) - source.law.values.min()))
        table = suite[suite["law"] == law_name]
        rows.append(
            {
                "law": law_name,
                "max_abs_rho_minus_essinf_X": max(gaps),
                "max_abs_idm_difference": float(
                    table.loc[table["property"] == "IDM", "max_diff"].abs().max()
                ),
                "n_checks": int(table["n_checks"].sum()),
                "n_violations": int(table["n_violations"].sum()),
            }
        )
    return pd.DataFrame(rows)


def essinf_bias_study() -> pd.DataFrame:
    """Bias of the sample minimum of X^w as an estimate of ess inf X."""
    largest = max(config.EXP5_ESSINF_SAMPLE_SIZES)
    rows = []
    for law_name in DISTRIBUTIONS:
        matrix = sample_matrix(law_name, largest, max(config.DIMENSIONS), config.SEEDS[0])
        for n in (1, *config.DIMENSIONS):
            w = equal_weights(n)
            for size in config.EXP5_ESSINF_SAMPLE_SIZES:
                value = RHO_ESSINF(Law(matrix[:size, :n] @ w))
                rows.append(
                    {"law": law_name, "n": n, "samples": size, "bias": value - ess_inf(law_name)}
                )
    return pd.DataFrame(rows)


def nonconvexity_check() -> pd.DataFrame:
    """Example 4.3: X ~ Unif[0, 1] and Y = 1 - X, so (X + Y)/2 = 1/2."""
    x = rng_for(config.SEEDS[0], "nonconvex").random(config.N_SAMPLES)
    y = 1.0 - x
    return pd.DataFrame(
        [
            {
                "rho_X": RHO_ESSINF(Law(x)),
                "rho_Y": RHO_ESSINF(Law(y)),
                "rho_half_sum": RHO_ESSINF(Law((x + y) / 2.0)),
                "samples": config.N_SAMPLES,
            }
        ]
    )


def plot_results(search: pd.DataFrame, lemma: pd.DataFrame, bias: pd.DataFrame) -> None:
    """Violation map of h = p^2, Lemma 4.1 convergence and sample-minimum bias."""
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    grid = search.pivot(index="lambda", columns="p", values="rho_u_minus_rho_v")
    bound = float(np.abs(grid.values).max())
    mesh = axes[0].pcolormesh(
        grid.columns, grid.index, grid.values, cmap="RdBu_r", vmin=-bound, vmax=bound
    )
    figure.colorbar(mesh, ax=axes[0])
    axes[0].set(xlabel="Bernoulli p", ylabel=r"$\lambda$",
                title=r"$h=p^2$: $\rho(X^u)-\rho(X^v)$ (positive: IDM fails)")
    for name, table in lemma.groupby("distortion", sort=False):
        axes[1].loglog(table["epsilon"], table["abs_error"], marker="o", label=f"h = {name}")
    axes[1].set(xlabel=r"$\varepsilon$", ylabel="|quotient - integral|", title="Lemma 4.1")
    axes[1].legend()
    uniform = bias[bias["law"] == "uniform"]
    for n, table in uniform.groupby("n"):
        axes[2].loglog(table["samples"], table["bias"], marker="o", label=f"n = {n}")
    axes[2].set(xlabel="samples", ylabel="sample minimum - ess inf",
                title="Example 4.3: bias, uniform losses")
    axes[2].legend()
    figure.tight_layout()
    save_figure(figure, f"{NAME}_distortion")


def main() -> None:
    """Run all distortion checks and save tables, claims and a figure."""
    formulas = formula_checks()
    save_table(formulas, f"{NAME}_formula_checks")
    axioms = axiom_checks()
    save_table(axioms, f"{NAME}_axioms")
    concave = diversification_suite(CONCAVE_FUNCTIONALS)
    save_table(concave, f"{NAME}_concave_properties")
    convex_h = diversification_suite({"distortion_square": RHO_SQUARE})
    save_table(convex_h, f"{NAME}_square_properties")
    search = bernoulli_search()
    save_table(search, f"{NAME}_bernoulli_search")
    random_idm, worst = random_idm_search(
        RHO_SQUARE,
        config.EXP5_RANDOM_INSTANCES,
        config.EXP5_RANDOM_ATOMS,
        config.EXP5_RANDOM_VALUE_BOUNDS,
        (2, 3),
        config.SEEDS[0],
    )
    save_table(pd.DataFrame([random_idm]).drop(columns="max_z"), f"{NAME}_random_search")
    if worst is not None:
        save_table(
            pd.DataFrame(
                [{k: np.array2string(v, separator=" ") if isinstance(v, np.ndarray) else v
                  for k, v in worst.items()}]
            ),
            f"{NAME}_worst_random_instance",
        )
    proof = proof_construction()
    save_table(proof, f"{NAME}_theorem42_construction")
    lemma = lemma_checks()
    save_table(lemma, f"{NAME}_lemma41")
    essinf = essinf_exact_checks()
    save_table(essinf, f"{NAME}_essinf_exact")
    bias = essinf_bias_study()
    save_table(bias, f"{NAME}_essinf_bias")
    nonconvex = nonconvexity_check()
    save_table(nonconvex, f"{NAME}_essinf_nonconvexity")

    idm = concave[concave["property"] == "IDM"]
    formula_error = formulas.groupby(formulas["check"].str.split("_vs_").str[0])[
        "abs_error"
    ].max()
    axiom_error = float(axioms["max_error"].max())
    square = by_functional(convex_h).set_index("property")
    claims = [
        claim(NAME, "rho_h: exact sum, CVaR formula and quadrature agree", "identity",
              f"max error {formula_error['cvar']:.1e} (CVaR formula), "
              f"{formula_error['empirical']:.1e} (samples vs quadrature)",
              formula_error["cvar"] < 1e-9 and formula_error["empirical"] < 0.02),
        claim(NAME, "rho_h is normalised, monetary, positively homogeneous, law invariant",
              "holds", f"max error {axiom_error:.1e}", axiom_error < 1e-9),
        claim(NAME, "concave h: IDM holds (Theorem 4.2)", "holds",
              f"{int(idm['n_violations'].sum())} violations in {int(idm['n_checks'].sum())} checks",
              int(idm["n_violations"].sum()) == 0),
        claim(NAME, "concave h: IDC, IPM, IPC hold (Proposition 2.2)", "hold",
              f"{int(concave['n_violations'].sum())} violations over all four properties",
              int(concave["n_violations"].sum()) == 0),
        claim(NAME, "h = p^2: IDM fails (Theorem 4.2)", "fails",
              f"{int(search['idm_violated'].sum())} of {len(search)} Bernoulli instances "
              f"(max {search['rho_u_minus_rho_v'].max():.4f}), {random_idm['n_violations']} of "
              f"{random_idm['n_checks']} random instances, "
              f"{int(square.loc['IDM', 'n_violations'])} of {int(square.loc['IDM', 'n_checks'])} "
              "checks on the common test laws",
              bool(search["idm_violated"].any())),
    ]
    square_proof = proof[proof["distortion"] == "square"]
    concave_proof = proof[proof["distortion"] != "square"]
    finest = square_proof[square_proof["epsilon"] == square_proof["epsilon"].min()]
    claims += [
        claim(NAME, "proof of Theorem 4.2: u=(1-2e,e,e), v=(1-2e,2e,0) violates IDM for h = p^2",
              f"limit {square_proof['predicted_limit'].iloc[0]:.4f}",
              ", ".join(f"{r.difference_over_eps:.4f} at eta={r.eta:g}"
                        for r in finest.itertuples())
              + f" (e={finest['epsilon'].iloc[0]:g})",
              bool(square_proof["idm_violated"].all())),
        claim(NAME, "same construction, concave h: no violation", "no violation",
              f"{int(concave_proof['idm_violated'].sum())} of {len(concave_proof)} violated",
              not concave_proof["idm_violated"].any()),
    ]
    smallest = lemma[lemma["epsilon"] == lemma["epsilon"].min()]
    relative = smallest["abs_error"] / smallest["integral_4.3"].abs()
    claims += [
        claim(NAME, "Lemma 4.1: difference quotient tends to the integral (4.3)", "limit",
              f"max relative error {relative.max():.1e} at e = {lemma['epsilon'].min():g}",
              bool(relative.max() < 0.1)),
        claim(NAME, "Example 4.3: rho_h = ess inf X", "equality",
              f"max |rho(X^w) - ess inf X| = {essinf['max_abs_rho_minus_essinf_X'].max():.1e}",
              essinf["max_abs_rho_minus_essinf_X"].max() < 1e-9),
        claim(NAME, "Example 4.3: IDM holds with equality", "equality",
              f"max |rho(X^u) - rho(X^v)| = {essinf['max_abs_idm_difference'].max():.1e}, "
              f"{int(essinf['n_violations'].sum())} violations in {int(essinf['n_checks'].sum())}",
              essinf["max_abs_idm_difference"].max() < 1e-9
              and int(essinf["n_violations"].sum()) == 0),
    ]
    row = nonconvex.iloc[0]
    claims.append(
        claim(NAME, "Example 4.3: convexity and quasi-convexity fail for Y = 1 - X", "fail",
              f"rho(X) = {row['rho_X']:.1e}, rho(Y) = {row['rho_Y']:.1e}, "
              f"rho((X+Y)/2) = {row['rho_half_sum']:.6f}",
              row["rho_half_sum"] > max(row["rho_X"], row["rho_Y"]) + 0.4)
    )
    save_claims(claims, NAME)
    plot_results(search, lemma, bias)


if __name__ == "__main__":
    main()
