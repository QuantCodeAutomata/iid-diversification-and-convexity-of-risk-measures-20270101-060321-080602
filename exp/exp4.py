"""Optimized certainty equivalents: Theorem 3.5, Examples 3.6 and 3.7.

Run with ``python -m exp.exp4``.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from data.generate_synthetic import (
    DISTRIBUTIONS,
    dependent_pairs,
    exact_sources,
    sample_matrix,
)
from src import config, generators, risk
from src.generators import gap_ex36, loss_ex34, loss_ex36, loss_ex36_d2, loss_expm1
from src.laws import FiniteSource, Law, expectation, finite_law
from src.majorization import equal_weights
from src.properties import Functional, compare
from src.reporting import claim, save_claims, save_figure, save_table
from src.risk import Function
from src.search import random_idm_search, random_pooling_search
from src.suite import by_functional, diversification_suite

NAME = "exp4"

RHO_EX37 = partial(risk.oce, loss=loss_ex34)
RHO_EX36 = partial(risk.oce_limit, gap=gap_ex36, m_sequence=config.EXP4_EX36_M_SEQUENCE)
CONVEX_LOSSES: dict[str, Function] = {
    "exp(x)-1": loss_expm1,
    "two_slope": generators.loss_expectile,
}
CONVEX_FUNCTIONALS: dict[str, Functional] = {
    f"oce_{name}": partial(risk.oce, loss=loss) for name, loss in CONVEX_LOSSES.items()
}


def test_laws() -> dict[str, Law]:
    """The finite-support laws and one Monte Carlo sample of each distribution."""
    laws = {f"exact_{name}": source.law for name, source in exact_sources().items()}
    laws |= {
        f"sample_{name}": Law(sample_matrix(name, config.N_SAMPLES, 1, config.SEEDS[0])[:, 0])
        for name in DISTRIBUTIONS
    }
    return laws


def direct_oce(law: Law, loss: Function) -> float:
    """inf_m {m + E[l(X - m)]} of (3.5), minimised directly (convex objective)."""
    bounds = (float(law.values.min()) - 1.0, float(law.values.max()) + 1.0)
    result = minimize_scalar(
        lambda m: m + expectation(law, loss(law.values - m)),
        bounds=bounds,
        method="bounded",
        options={"xatol": config.SOLVER_XTOL},
    )
    return float(result.fun)


def bounds_checks() -> pd.DataFrame:
    """E[X] <= rho(X) <= E[l(X)] for all generators, and (3.5) against (3.6)."""
    generators_and_rho = {
        **{name: (loss, partial(risk.oce, loss=loss)) for name, loss in CONVEX_LOSSES.items()},
        "example_3.4": (loss_ex34, RHO_EX37),
        "example_3.6": (loss_ex36, RHO_EX36),
    }
    rows = []
    for law_name, law in test_laws().items():
        for name, (loss, rho) in generators_and_rho.items():
            value = rho(law)
            mean, upper = expectation(law), risk.expected_loss(law, loss)
            row = {
                "generator": name,
                "law": law_name,
                "E_X": mean,
                "oce": value,
                "E_l_X": upper,
                "within_bounds": mean - config.ABS_TOL <= value <= upper + config.ABS_TOL,
                "abs_diff_direct_form": np.nan,
            }
            if name in CONVEX_LOSSES:
                row["abs_diff_direct_form"] = abs(value - direct_oce(law, loss))
            rows.append(row)
    return pd.DataFrame(rows)


def gap_checks() -> pd.DataFrame:
    """Assumptions of Example 3.7 for g(x) = l(x) - x with the Example 3.4 loss."""
    x = np.linspace(*config.EXP4_G_GRID)
    gap = loss_ex34(x) - x
    y = np.exp(x / 2.0)
    identity = y**2 - y - np.log(y)
    relative_error = np.abs(gap - identity) / np.maximum(1.0, np.abs(gap))
    rows = [
        ("min g on grid", float(gap.min())),
        ("argmin g", float(x[np.argmin(gap)])),
        ("min g for |x| >= 1", float(gap[np.abs(x) >= 1.0].min())),
        ("g at left end of grid", float(gap[0])),
        ("g at right end of grid", float(gap[-1])),
        ("max relative error of g = y^2 - y - log y", float(relative_error.max())),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def construction_checks() -> pd.DataFrame:
    """IDM on the two-point construction of the proof of Theorem 3.5.

    Y takes z and 0 with probabilities p and 1 - p; u = (1/2, 1/2) is majorised
    by v = (lambda, 1 - lambda).
    """
    rows = []
    u = equal_weights(2)
    for z in config.EXP4_PROOF_Z:
        for lam in config.EXP4_PROOF_LAMBDA:
            v = np.array([lam, 1.0 - lam])
            limit_difference = float(
                2.0 * loss_ex34(z / 2.0) - loss_ex34(lam * z) - loss_ex34((1.0 - lam) * z)
            )
            for p in config.EXP4_PROOF_P:
                source = FiniteSource(np.array([z, 0.0]), np.array([p, 1.0 - p]))
                result = compare(RHO_EX37, source, u, v)
                rows.append(
                    {
                        "z": z,
                        "lambda": lam,
                        "p": p,
                        "limit_difference_over_p": limit_difference,
                        "difference_over_p": result.diff / p,
                        "rho_u": result.lhs,
                        "rho_v": result.rhs,
                        "idm_violated": result.violated,
                    }
                )
    return pd.DataFrame(rows)


def limit_checks() -> pd.DataFrame:
    """rho(Y^w) / p -> l(w_1 z) + l(w_2 z) as p -> 0, equation (3.8)."""
    rows = []
    for z in config.EXP4_PROOF_Z:
        for lam in (0.5, *config.EXP4_PROOF_LAMBDA):
            limit = float(loss_ex34(lam * z) + loss_ex34((1.0 - lam) * z))
            for p in config.EXP4_LIMIT_P:
                source = FiniteSource(np.array([z, 0.0]), np.array([p, 1.0 - p]))
                ratio = RHO_EX37(source.weighted_sum(np.array([lam, 1.0 - lam]))) / p
                rows.append({"z": z, "lambda": lam, "p": p, "abs_error": abs(ratio - limit)})
    return (
        pd.DataFrame(rows)
        .groupby("p", sort=False)["abs_error"]
        .max()
        .reset_index(name="max_abs_error")
    )


def search_checks() -> tuple[pd.DataFrame, dict | None]:
    """Random wide-range laws: IDM violations and IDC/IPM of the Example 3.7 OCE."""
    idm, worst = random_idm_search(
        RHO_EX37,
        config.EXP4_RANDOM_INSTANCES,
        config.EXP4_RANDOM_ATOMS,
        config.EXP4_RANDOM_VALUE_BOUNDS,
        (2, 3),
        config.SEEDS[0],
    )
    pooling = random_pooling_search(
        RHO_EX37,
        config.EXP4_WIDE_INSTANCES,
        config.EXP4_RANDOM_ATOMS,
        config.EXP4_RANDOM_VALUE_BOUNDS,
        config.EXP4_DIMENSIONS,
        config.EXP4_POOL_MAX_N,
        config.SEEDS[0],
    )
    rows = [{"property": "IDM", **idm}] + [
        {"property": prop, **summary} for prop, summary in pooling.items()
    ]
    return pd.DataFrame(rows).drop(columns="max_z"), worst


def example36_shape_checks() -> pd.DataFrame:
    """Smoothness, monotonicity and non-convexity of l_0 of equation (3.12)."""
    x = np.linspace(*config.EXP4_G_GRID)
    step = config.EXP4_DERIVATIVE_STEP

    def one_sided_d1(sign: float) -> float:
        points = np.array([0.0, sign * step, 2.0 * sign * step])
        values = loss_ex36(points)
        return float(sign * (-3.0 * values[0] + 4.0 * values[1] - values[2]) / (2.0 * step))

    d2_at_zero = loss_ex36_d2(np.array([-step, step]))
    rows = [
        ("l_0(0)", float(loss_ex36(np.array(0.0)))),
        ("left derivative at 0", one_sided_d1(-1.0)),
        ("right derivative at 0", one_sided_d1(1.0)),
        ("jump of l_0'' across 0 (points +-step)", float(abs(np.diff(d2_at_zero)[0]))),
        ("min first difference on grid", float(np.diff(loss_ex36(x)).min())),
        ("min l_0(x) - x on grid", float(gap_ex36(x).min())),
        ("l_0''(2)", float(loss_ex36_d2(np.array(2.0)))),
        ("midpoint gap at (1.5, 2.5)", float(
            loss_ex36(np.array(2.0)) - 0.5 * (loss_ex36(np.array(1.5)) + loss_ex36(np.array(2.5)))
        )),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value"])


def example36_limit_checks() -> pd.DataFrame:
    """E[g_0(X - m)] along m -> -infinity, maximised over the test laws."""
    laws = test_laws()
    rows = []
    for m in config.EXP4_EX36_M_SEQUENCE:
        values = [expectation(law, gap_ex36(law.values - m)) for law in laws.values()]
        rows.append({"m": m, "max_E_g0": max(values), "min_E_g0": min(values)})
    return pd.DataFrame(rows)


def example36_convexity_checks() -> pd.DataFrame:
    """Convexity of rho_{l_0} on dependent pairs (X, Y) of a finite space."""
    gaps = []
    for probs, x, y in dependent_pairs(
        config.EXP1_N_DEPENDENT_PAIRS, config.EXP1_DEPENDENT_ATOMS, config.SEEDS[0]
    ):
        for lam in config.EXP1_MIXING_WEIGHTS:
            mixed = RHO_EX36(finite_law(lam * x + (1 - lam) * y, probs))
            bound = lam * RHO_EX36(finite_law(x, probs)) + (1 - lam) * RHO_EX36(
                finite_law(y, probs)
            )
            gaps.append(mixed - bound)
    return pd.DataFrame(
        [
            {
                "n_checks": len(gaps),
                "n_violations": int(np.sum(np.array(gaps) > config.ABS_TOL)),
                "max_mixed_minus_bound": max(gaps),
            }
        ]
    )


def plot_results(construction: pd.DataFrame, limits36: pd.DataFrame) -> None:
    """Gap functions, the IDM differences and the Example 3.6 limit."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    x = np.linspace(-10.0, 12.0, 1000)
    axes[0].plot(x, loss_ex34(x) - x, label="Example 3.4/3.7: g = l - x")
    axes[0].plot(x, gap_ex36(x), label="Example 3.6: g_0 = l_0 - x")
    axes[0].set(xlabel="x", ylabel="g(x)", title="Uniform gap condition", ylim=(0, 6))
    axes[0].legend()
    axes[1].scatter(
        construction["limit_difference_over_p"],
        construction["difference_over_p"],
        c=np.where(construction["idm_violated"], "red", "blue"),
        s=14,
    )
    axes[1].axhline(0.0, color="grey", linewidth=0.8)
    axes[1].axvline(0.0, color="grey", linewidth=0.8)
    axes[1].set(
        xlabel=r"$2\ell(z/2)-\ell(\lambda z)-\ell((1-\lambda)z)$",
        ylabel=r"$[\rho(Y^u)-\rho(Y^v)]/p$",
        title="Theorem 3.5 construction (red: IDM fails)",
    )
    axes[2].semilogy(limits36["m"], limits36["max_E_g0"], marker="o", label="max over test laws")
    axes[2].set(xlabel="m", ylabel="E[g_0(X - m)]", title="Example 3.6: infimum 0 as m -> -inf")
    axes[2].legend()
    figure.tight_layout()
    save_figure(figure, f"{NAME}_oce")


def suite_claims(convex: pd.DataFrame, nonconvex: pd.DataFrame, search: pd.DataFrame,
                 construction: pd.DataFrame) -> list[dict]:
    """Claims on IDM for convex losses and on the Example 3.7 OCE."""
    idm = convex[convex["property"] == "IDM"]
    claims = [
        claim(NAME, "convex l: IDM holds (Theorem 3.5)", "holds",
              f"{int(idm['n_violations'].sum())} violations in {int(idm['n_checks'].sum())} checks",
              int(idm["n_violations"].sum()) == 0),
        claim(NAME, "convex l: IDC, IPM, IPC hold (Proposition 2.2)", "hold",
              f"{int(convex['n_violations'].sum())} violations over all four properties",
              int(convex["n_violations"].sum()) == 0),
    ]
    for prop in ("IDC", "IPM", "IPC"):
        rows = nonconvex[nonconvex["property"] == prop]
        violations, checks = int(rows["n_violations"].sum()), int(rows["n_checks"].sum())
        if prop != "IPC":
            wide = search[search["property"] == prop].iloc[0]
            violations += int(wide["n_violations"])
            checks += int(wide["n_checks"])
        claims.append(
            claim(NAME, f"Example 3.7: {prop} holds", "holds",
                  f"{violations} violations in {checks} checks", violations == 0)
        )
    wide_idm = search[search["property"] == "IDM"].iloc[0]
    narrow = nonconvex[nonconvex["property"] == "IDM"]
    claims += [
        claim(NAME, "Example 3.7: IDM and convexity fail (construction of Theorem 3.5)", "fail",
              f"{int(construction['idm_violated'].sum())} of {len(construction)} instances, "
              f"max [rho(Y^u)-rho(Y^v)]/p = {construction['difference_over_p'].max():.4g}",
              bool(construction["idm_violated"].any())),
        claim(NAME, "Example 3.7: IDM fails (random search)", "fails",
              f"{int(wide_idm['n_violations'])} violations in {int(wide_idm['n_checks'])} random "
              f"wide-range instances; {int(narrow['n_violations'].sum())} in "
              f"{int(narrow['n_checks'].sum())} checks on the common test laws",
              int(wide_idm["n_violations"]) > 0),
    ]
    return claims


def shape_claims(gap: pd.DataFrame, shape36: pd.DataFrame) -> list[dict]:
    """Claims on the generators of Examples 3.7 and 3.6."""
    g = dict(zip(gap["quantity"], gap["value"]))
    s = dict(zip(shape36["quantity"], shape36["value"]))
    slope_jump = abs(s["right derivative at 0"] - s["left derivative at 0"])
    return [
        claim(NAME, "Example 3.7: g >= 0 with equality only at 0 (uniform gap)", "holds",
              f"min g = {g['min g on grid']:.2e} at x = {g['argmin g']:.2e}, "
              f"min over |x|>=1 is {g['min g for |x| >= 1']:.4f}",
              abs(g["min g on grid"]) < 1e-9 and g["min g for |x| >= 1"] > 0),
        claim(NAME, "Example 3.7: g = y^2 - y - log y with y = e^{x/2}", "identity",
              f"max relative error {g['max relative error of g = y^2 - y - log y']:.2e}",
              g["max relative error of g = y^2 - y - log y"] < 1e-10),
        claim(NAME, "Example 3.6: l_0 is C^2, increasing, l_0(0)=0, l_0(x)>=x", "holds",
              f"slope jump {slope_jump:.1e}, curvature jump "
              f"{s[chr(106) + 'ump of l_0' + chr(39) * 2 + ' across 0 (points +-step)']:.1e}, "
              f"min increment {s['min first difference on grid']:.1e}",
              s["l_0(0)"] == 0 and slope_jump < 1e-6
              and s["jump of l_0'' across 0 (points +-step)"] < 1e-4
              and s["min first difference on grid"] > 0 and s["min l_0(x) - x on grid"] >= 0),
        claim(NAME, "Example 3.6: l_0 is not convex, l_0''(2) = -e^{-2}", "l_0''(2) < 0",
              f"l_0''(2) = {s[chr(108) + '_0' + chr(39) * 2 + '(2)']:.6f}",
              abs(s["l_0''(2)"] + np.exp(-2.0)) < 1e-12),
    ]


def main() -> None:
    """Run all OCE checks and save tables, claims and a figure."""
    bounds = bounds_checks()
    save_table(bounds, f"{NAME}_bounds")
    gap = gap_checks()
    save_table(gap, f"{NAME}_gap_example37")

    convex = diversification_suite(CONVEX_FUNCTIONALS)
    save_table(convex, f"{NAME}_convex_properties")
    nonconvex = diversification_suite(
        {"oce_example_3.7": RHO_EX37},
        dimensions=config.EXP4_DIMENSIONS,
        pool_max_n=config.EXP4_POOL_MAX_N,
    )
    save_table(nonconvex, f"{NAME}_example37_properties")

    construction = construction_checks()
    save_table(construction, f"{NAME}_idm_construction")
    limit = limit_checks()
    save_table(limit, f"{NAME}_limit_38")
    search, worst = search_checks()
    save_table(search, f"{NAME}_random_search")
    if worst is not None:
        save_table(
            pd.DataFrame(
                [{k: np.array2string(v, separator=" ") if isinstance(v, np.ndarray) else v
                  for k, v in worst.items()}]
            ),
            f"{NAME}_worst_random_instance",
        )

    shape36 = example36_shape_checks()
    save_table(shape36, f"{NAME}_example36_shape")
    limits36 = example36_limit_checks()
    save_table(limits36, f"{NAME}_example36_limit")
    properties36 = diversification_suite({"oce_example_3.6": RHO_EX36})
    save_table(properties36, f"{NAME}_example36_properties")
    convexity36 = example36_convexity_checks()
    save_table(convexity36, f"{NAME}_example36_convexity")

    claims = [
        claim(NAME, "E[X] <= rho(X) <= E[l(X)]", "holds",
              f"{int(bounds['within_bounds'].sum())} of {len(bounds)} cases within bounds",
              bool(bounds["within_bounds"].all())),
        claim(NAME, "convex l: (3.5) equals E[X] + inf E[g(X-m)] (3.6)", "identity",
              f"max absolute difference {bounds['abs_diff_direct_form'].max():.2e}",
              bounds["abs_diff_direct_form"].max() < 1e-8),
    ]
    claims += shape_claims(gap, shape36)
    claims += suite_claims(convex, nonconvex, search, construction)
    final_error = float(limit.loc[limit["p"].idxmin(), "max_abs_error"])
    claims.append(
        claim(NAME, "rho(Y^w)/p -> l(w1 z) + l(w2 z), equation (3.8)", "limit",
              f"max error {final_error:.2e} at p = {limit['p'].min():.0e}",
              bool(limit["max_abs_error"].is_monotonic_decreasing))
    )
    error36 = float((bounds.query("generator == 'example_3.6'")["oce"]
                     - bounds.query("generator == 'example_3.6'")["E_X"]).abs().max())
    idm36 = properties36[properties36["property"] == "IDM"]
    claims += [
        claim(NAME, "Example 3.6: rho(X) = E[X]", "equality",
              f"max |rho(X) - E[X]| = {error36:.2e}", error36 < 1e-9),
        claim(NAME, "Example 3.6: rho is convex although l_0 is not", "convex",
              f"{int(convexity36['n_violations'].iloc[0])} convexity violations in "
              f"{int(convexity36['n_checks'].iloc[0])}; {int(idm36['n_violations'].sum())} IDM "
              f"violations in {int(idm36['n_checks'].sum())}",
              int(convexity36["n_violations"].iloc[0]) == 0
              and int(idm36["n_violations"].sum()) == 0),
    ]
    save_claims(claims, NAME)
    print(by_functional(nonconvex).to_string(index=False))
    plot_results(construction, limits36)


if __name__ == "__main__":
    main()
