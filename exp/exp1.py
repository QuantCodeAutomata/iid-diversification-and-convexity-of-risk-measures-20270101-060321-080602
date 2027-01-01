"""Implication hierarchy among convexity and iid diversification (Proposition 2.2).

Run with ``python -m exp.exp1``.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import (
    DISTRIBUTIONS,
    dependent_pairs,
    exact_sources,
    majorized_pairs,
    random_weights,
    sample_matrix,
)
from src import config, generators, risk
from src.laws import FiniteSource, Law, SampleSource, convolve, finite_law
from src.majorization import equal_weights, is_majorized, single_exposure
from src.properties import PROPERTIES, Functional, check_property, judge, summarize, weight_pairs
from src.reporting import claim, save_claims, save_figure, save_table
from src.suite import by_functional, diversification_suite

NAME = "exp1"

FUNCTIONALS: dict[str, Functional] = {
    "expected_loss_x^2": partial(risk.expected_loss, loss=generators.loss_square),
    "shortfall_exp(x)-1": partial(risk.shortfall, loss=generators.loss_expm1),
    "distortion_sqrt(p)": partial(risk.distortion, h=generators.distortion_sqrt),
    "distortion_cvar": partial(risk.distortion, h=generators.distortion_cvar),
}

CONVEX_ORDER_FUNCTIONALS: dict[str, Functional] = {
    f"E[{name}]": partial(risk.expected_loss, loss=phi)
    for name, phi in generators.CONVEX_TEST_FUNCTIONS
}


def majorization_checks() -> pd.DataFrame:
    """Reference chain, zero padding and the generated pairs of Section 2.1."""
    half, skew, vertex = np.array([0.5, 0.5]), np.array([0.75, 0.25]), np.array([1.0, 0.0])
    pairs = [
        pair
        for seed in config.SEEDS
        for pair in majorized_pairs(config.DIMENSIONS, config.N_MAJORIZED_PAIRS, seed)
    ]
    sizes = range(1, config.POOL_MAX_N + 1)
    weights = [
        w
        for seed in config.SEEDS
        for n in config.DIMENSIONS
        for w in random_weights(n, config.N_RANDOM_WEIGHTS, seed)
    ]
    checks = {
        "(1/2,1/2) < (3/4,1/4) < (1,0)": [is_majorized(half, skew), is_majorized(skew, vertex)],
        "reverse of the reference chain": [is_majorized(skew, half), is_majorized(vertex, skew)],
        "generated pairs u < v": [is_majorized(u, v) for u, v in pairs],
        "IPM weights e/(n+1) < e/n (zero padding)": [
            is_majorized(equal_weights(n + 1), equal_weights(n)) for n in sizes
        ],
        "IDC weights w < (1,0,...,0)": [is_majorized(w, single_exposure(len(w))) for w in weights],
        "IPC weights e/n < (1)": [
            is_majorized(equal_weights(n), np.ones(1)) for n in sizes
        ],
    }
    return pd.DataFrame(
        [
            {
                "check": name,
                "n_cases": len(values),
                "n_true": sum(values),
                "expected_true": 0 if name.startswith("reverse") else len(values),
            }
            for name, values in checks.items()
        ]
    )


def mixture_checks(functionals: dict[str, Functional]) -> pd.DataFrame:
    """CX and QC on random dependent pairs (X, Y) of a finite probability space."""
    instances = dependent_pairs(
        config.EXP1_N_DEPENDENT_PAIRS, config.EXP1_DEPENDENT_ATOMS, config.SEEDS[0]
    )
    rows = []
    for name, functional in functionals.items():
        convex, quasiconvex = [], []
        for probs, x, y in instances:
            rho_x = functional(finite_law(x, probs))
            rho_y = functional(finite_law(y, probs))
            for lam in config.EXP1_MIXING_WEIGHTS:
                mixed = functional(finite_law(lam * x + (1 - lam) * y, probs))
                convex.append(judge(mixed, lam * rho_x + (1 - lam) * rho_y, 0.0))
                quasiconvex.append(judge(mixed, max(rho_x, rho_y), 0.0))
        for prop, results in (("CX", convex), ("QC", quasiconvex)):
            rows.append({"functional": name, "property": prop, **summarize(results)})
    return pd.DataFrame(rows)


def spread_checks(functionals: dict[str, Functional]) -> pd.DataFrame:
    """CC on mean-preserving spreads X <=_cx X + e, e = +-d independent of X."""
    rows = []
    for name, functional in functionals.items():
        results = []
        for source in exact_sources().values():
            for d in config.EXP1_SPREADS:
                noise = Law(np.array([-d, d]), np.array([0.5, 0.5]))
                spread = convolve(source.law, noise)
                results.append(judge(functional(source.law), functional(spread), 0.0))
        rows.append({"functional": name, "property": "CC", **summarize(results)})
    return pd.DataFrame(rows)


def pooling_chain(functional: Functional, source: FiniteSource | SampleSource) -> list[float]:
    """rho(X^[n]) for n = 1..POOL_MAX_N+1."""
    return [
        functional(source.weighted_sum(equal_weights(n)))
        for n in range(1, config.POOL_MAX_N + 2)
    ]


def plot_results(convex_order_source: SampleSource) -> None:
    """Convex-order scatter and pooling curves on one sampled law."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    pairs = majorized_pairs(config.DIMENSIONS, config.N_MAJORIZED_PAIRS, config.SEEDS[0])
    for name, functional in CONVEX_ORDER_FUNCTIONALS.items():
        results = check_property(
            functional, convex_order_source, weight_pairs("IDM", pairs=pairs)
        )
        axes[0].scatter([r.rhs for r in results], [r.lhs for r in results], s=14, label=name)
    limits = axes[0].get_xlim()
    axes[0].plot(limits, limits, color="grey", linewidth=0.8, label="diagonal")
    axes[0].set(
        xlabel=r"$E[\phi(X^v)]$",
        ylabel=r"$E[\phi(X^u)]$",
        title=r"Convex order for $u \prec v$, uniform X",
    )
    axes[0].legend()
    sizes = range(1, config.POOL_MAX_N + 2)
    for name, functional in FUNCTIONALS.items():
        axes[1].plot(sizes, pooling_chain(functional, convex_order_source), marker="o", label=name)
    axes[1].set(xlabel="pool size n", ylabel=r"$\rho(X^{[n]})$", title="iid pooling, uniform X")
    axes[1].legend()
    save_figure(figure, f"{NAME}_convex_order_and_pooling")


def main() -> None:
    """Run all checks of Proposition 2.2 and save tables, claims and a figure."""
    majorization = majorization_checks()
    save_table(majorization, f"{NAME}_majorization")

    convex_order = diversification_suite(CONVEX_ORDER_FUNCTIONALS)
    save_table(convex_order, f"{NAME}_convex_order")
    diversification = diversification_suite(FUNCTIONALS)
    save_table(diversification, f"{NAME}_diversification")

    convexity = pd.concat(
        [mixture_checks(FUNCTIONALS), spread_checks(FUNCTIONALS)], ignore_index=True
    )
    save_table(convexity, f"{NAME}_convexity")

    totals = by_functional(diversification)
    save_table(totals, f"{NAME}_totals")

    def violations(table: pd.DataFrame, prop: str) -> tuple[int, int]:
        rows = table[table["property"] == prop]
        return int(rows["n_violations"].sum()), int(rows["n_checks"].sum())

    claims = []

    def add(statement: str, paper: str, counts: tuple[int, int], extra: bool = True) -> None:
        observed = f"{counts[0]} violations in {counts[1]} checks"
        claims.append(claim(NAME, statement, paper, observed, counts[0] == 0 and extra))

    majorization_ok = bool((majorization["n_true"] == majorization["expected_true"]).all())
    claims.append(
        claim(
            NAME,
            "majorization order and weight vectors behind (v)-(viii)",
            "Section 2.1",
            f"{int(majorization['n_cases'].sum())} cases, all as expected: {majorization_ok}",
            majorization_ok,
        )
    )
    add(
        "u < v implies E[phi(X^u)] <= E[phi(X^v)] for convex phi",
        "X^u <=_cx X^v",
        (int(convex_order[convex_order["property"] == "IDM"]["n_violations"].sum()),
         int(convex_order[convex_order["property"] == "IDM"]["n_checks"].sum())),
    )
    add("test functionals are CX", "premise of (i)", violations(convexity, "CX"))
    add("(i) CX => QC", "holds", violations(convexity, "QC"))
    add("(ii) QC + LSC => CC (mean-preserving spreads)", "holds", violations(convexity, "CC"))
    add("(iii), (iv) QC or CC => IDM", "holds", violations(diversification, "IDM"))
    add("(v) IDM => IPM", "holds", violations(diversification, "IPM"), majorization_ok)
    add("(vi) IDM => IDC", "holds", violations(diversification, "IDC"), majorization_ok)
    add("(vii), (viii) IPM or IDC => IPC", "holds", violations(diversification, "IPC"))

    chains = []
    for law in DISTRIBUTIONS:
        source = SampleSource(
            sample_matrix(law, config.N_SAMPLES, config.POOL_MAX_N + 1, config.SEEDS[0])
        )
        for name, functional in FUNCTIONALS.items():
            values = pooling_chain(functional, source)
            chains.append(
                {"functional": name, "law": law}
                | {f"rho_pool_{n}": value for n, value in enumerate(values, start=1)}
            )
    save_table(pd.DataFrame(chains), f"{NAME}_pooling_chain")

    save_claims(claims, NAME)
    print(totals.to_string(index=False))
    assert set(totals["property"]) == set(PROPERTIES)
    plot_results(
        SampleSource(
            sample_matrix("uniform", config.N_SAMPLES, config.POOL_MAX_N + 1, config.SEEDS[0])
        )
    )


if __name__ == "__main__":
    main()
