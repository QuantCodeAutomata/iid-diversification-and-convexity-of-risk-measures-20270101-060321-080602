"""Shortfall risk measures: Theorem 3.2, Proposition 3.3 and Example 3.4.

Run with ``python -m exp.exp3``.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from data.generate_synthetic import DISTRIBUTIONS, exact_sources, sample_matrix
from src import config, generators, risk
from src.generators import loss_ex34, loss_ex34_d1, loss_ex34_d2, loss_expm1
from src.laws import FiniteSource, Law, SampleSource, expectation
from src.majorization import equal_weights
from src.properties import Functional, compare
from src.reporting import claim, save_claims, save_figure, save_table
from src.search import random_idm_search, random_pooling_search
from src.suite import by_functional, diversification_suite

NAME = "exp3"

RHO_EX34 = partial(risk.shortfall, loss=loss_ex34)
CONVEX_FUNCTIONALS: dict[str, Functional] = {
    "shortfall_exp(x)-1": partial(risk.shortfall, loss=loss_expm1),
    "shortfall_two_slope": partial(risk.shortfall, loss=generators.loss_expectile),
}


def entropic_check() -> pd.DataFrame:
    """For l(x) = e^x - 1 the shortfall risk measure equals log E[e^X]."""
    laws = {f"exact_{name}": source.law for name, source in exact_sources().items()}
    laws |= {
        f"sample_{name}": Law(sample_matrix(name, config.N_SAMPLES, 1, config.SEEDS[0])[:, 0])
        for name in DISTRIBUTIONS
    }
    rows = []
    for name, law in laws.items():
        solved = risk.shortfall(law, loss_expm1)
        closed_form = float(np.log(expectation(law, np.exp(law.values))))
        rows.append(
            {
                "law": name,
                "solver": solved,
                "log_E_exp": closed_form,
                "abs_error": abs(solved - closed_form),
            }
        )
    return pd.DataFrame(rows)


def loss_shape_checks() -> pd.DataFrame:
    """l(0) = 0, l' > 0, sign of l'' and the cross-zero identity of Example 3.4."""
    low, high, points = config.EXP3_SHAPE_GRID
    x = np.linspace(low, high, points)
    threshold = -np.log(16.0)
    step = config.EXP4_DERIVATIVE_STEP
    d1_error = np.abs((loss_ex34(x + step) - loss_ex34(x - step)) / (2 * step) - loss_ex34_d1(x))
    d2_error = np.abs(
        (loss_ex34_d1(x + step) - loss_ex34_d1(x - step)) / (2 * step) - loss_ex34_d2(x)
    )

    magnitudes = np.linspace(*config.EXP3_IDENTITY_GRID)
    neg, pos = np.meshgrid(-magnitudes, magnitudes, indexing="ij")
    lhs = loss_ex34(neg) + loss_ex34(pos) - 2.0 * loss_ex34((neg + pos) / 2.0)
    quarter_neg, quarter_pos = np.exp(neg / 4.0), np.exp(pos / 4.0)
    rhs = (quarter_neg - quarter_pos) ** 2 * ((quarter_neg + quarter_pos) ** 2 - 1.0)
    relative_error = np.abs(lhs - rhs) / np.maximum(1.0, np.abs(rhs))

    rows = [
        ("l(0)", float(loss_ex34(np.array(0.0))), 0.0),
        ("min l'(x) on grid", float(loss_ex34_d1(x).min()), np.nan),
        ("max l''(x) for x < -log 16", float(loss_ex34_d2(x[x < threshold]).max()), np.nan),
        ("min l''(x) for x > -log 16", float(loss_ex34_d2(x[x > threshold]).min()), np.nan),
        ("l''(-log 16)", float(loss_ex34_d2(np.array(threshold))), 0.0),
        ("max error of l' vs finite difference", float(d1_error.max()), 0.0),
        ("max error of l'' vs finite difference", float(d2_error.max()), 0.0),
        ("max relative error of the cross-zero identity", float(relative_error.max()), 0.0),
        ("min of l(x)+l(y)-2l((x+y)/2), x<0<y", float(lhs.min()), np.nan),
    ]
    return pd.DataFrame(rows, columns=["quantity", "value", "expected"])


def construction_checks() -> pd.DataFrame:
    """IDM on the two-point construction of the proof of Theorem 3.2.

    Y takes x - d and x + d with probabilities p and 1 - p, where p solves
    E[l(Y^u)] = 0 so that rho(Y^u) = 0; u = (1/2, 1/2) and
    v = ((1 - t/d)/2, (1 + t/d)/2), which majorizes u.
    """
    rows = []
    u = equal_weights(2)
    for x in config.EXP3_PROOF_X:
        for t in config.EXP3_PROOF_T:
            for margin in config.EXP3_PROOF_D_MARGINS:
                d = max(abs(x), t) + margin
                atoms = np.array([x - d, x + d])

                def pooled_loss(p: float) -> float:
                    source = FiniteSource(atoms, np.array([p, 1.0 - p]))
                    return risk.expected_loss(source.weighted_sum(u), loss_ex34)

                p = float(brentq(pooled_loss, 1e-12, 1.0 - 1e-12, xtol=1e-15))
                source = FiniteSource(atoms, np.array([p, 1.0 - p]))
                v = np.array([(1.0 - t / d) / 2.0, (1.0 + t / d) / 2.0])
                result = compare(RHO_EX34, source, u, v)
                second_difference = float(
                    loss_ex34(x - t) + loss_ex34(x + t) - 2.0 * loss_ex34(x)
                )
                rows.append(
                    {
                        "x": x,
                        "t": t,
                        "d": d,
                        "p": p,
                        "second_difference": second_difference,
                        "rho_u": result.lhs,
                        "rho_v": result.rhs,
                        "rho_u_minus_rho_v": result.diff,
                        "idm_violated": result.violated,
                    }
                )
    return pd.DataFrame(rows)


def proposition33_checks() -> pd.DataFrame:
    """Inequality (3.3) and rho((X_1+X_2)/2) <= rho(X) = 0 for x < 0 < y."""
    xs = np.linspace(*config.EXP3_PROP33_X)
    ys = np.linspace(*config.EXP3_PROP33_Y)
    expected_zero, midpoint, pooled = [], [], []
    for x in xs:
        for y in ys:
            lx, ly = float(loss_ex34(x)), float(loss_ex34(y))
            p = ly / (ly - lx)
            source = FiniteSource(np.array([x, y]), np.array([p, 1.0 - p]))
            expected_zero.append(
                abs(risk.expected_loss(source.law, loss_ex34)) / max(1.0, abs(lx), abs(ly))
            )
            midpoint.append(float(2.0 * loss_ex34((x + y) / 2.0) - lx - ly))
            pooled.append(risk.shortfall(source.weighted_sum(equal_weights(2)), loss_ex34))
    return pd.DataFrame(
        [
            {
                "n_pairs": len(pooled),
                "max_rel_abs_E_l_X": max(expected_zero),
                "max_2l_mid_minus_lx_ly": max(midpoint),
                "n_violations_3.3": int(np.sum(np.array(midpoint) > config.ABS_TOL)),
                "max_rho_pooled": max(pooled),
                "n_rho_pooled_positive": int(np.sum(np.array(pooled) > config.ABS_TOL)),
            }
        ]
    )


def search_checks() -> tuple[pd.DataFrame, dict | None]:
    """Random wide-range laws: IDM violations and IDC/IPM of Example 3.4."""
    idm, worst = random_idm_search(
        RHO_EX34,
        config.EXP3_RANDOM_INSTANCES,
        config.EXP3_RANDOM_ATOMS,
        config.EXP3_RANDOM_VALUE_BOUNDS,
        (2, 3),
        config.SEEDS[0],
    )
    pooling = random_pooling_search(
        RHO_EX34,
        config.EXP3_WIDE_INSTANCES,
        config.EXP3_RANDOM_ATOMS,
        config.EXP3_RANDOM_VALUE_BOUNDS,
        config.EXP3_DIMENSIONS,
        config.EXP3_POOL_MAX_N,
        config.SEEDS[0],
    )
    rows = [{"property": "IDM", **idm}] + [
        {"property": prop, **summary} for prop, summary in pooling.items()
    ]
    return pd.DataFrame(rows).drop(columns="max_z"), worst


def plot_results(construction: pd.DataFrame) -> None:
    """Loss function with its concave region and the IDM differences."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    low, high, points = config.EXP3_SHAPE_GRID
    x = np.linspace(low, 2.0, points)
    threshold = -np.log(16.0)
    axes[0].plot(x, loss_ex34(x), label=r"$\ell(x)=e^x-e^{x/2}+x/2$")
    axes[0].set(xlabel="x", ylabel="loss", title="Example 3.4 loss")
    axes[1].plot(x, loss_ex34_d2(x), label=r"$\ell''(x)$")
    axes[1].axhline(0.0, color="grey", linewidth=0.8)
    axes[1].set(xlabel="x", ylabel="second derivative", title="Concave for x < -log 16")
    for axis in axes[:2]:
        axis.axvline(threshold, color="red", linestyle="--", label="-log 16")
        axis.legend()
    axes[2].scatter(
        construction["second_difference"],
        construction["rho_u_minus_rho_v"],
        c=np.where(construction["idm_violated"], "red", "blue"),
        s=14,
    )
    axes[2].axhline(0.0, color="grey", linewidth=0.8)
    axes[2].axvline(0.0, color="grey", linewidth=0.8)
    axes[2].set_yscale("symlog", linthresh=1e-6)
    axes[2].set_xscale("symlog", linthresh=1e-3)
    axes[2].set(
        xlabel=r"$\ell(x-t)+\ell(x+t)-2\ell(x)$",
        ylabel=r"$\rho(Y^u)-\rho(Y^v)$",
        title="Theorem 3.2 construction (red: IDM fails)",
    )
    figure.tight_layout()
    save_figure(figure, f"{NAME}_example34")


def shape_claims(values: dict[str, float]) -> list[dict]:
    """Claims on the loss of Example 3.4 from :func:`loss_shape_checks`."""
    min_d1 = values["min l'(x) on grid"]
    left = values["max l''(x) for x < -log 16"]
    right = values["min l''(x) for x > -log 16"]
    identity_error = values["max relative error of the cross-zero identity"]
    return [
        claim(NAME, "Example 3.4: l(0) = 0 and l' > 0", "holds",
              f"l(0) = {values['l(0)']:.1g}, min l' = {min_d1:.4f}",
              values["l(0)"] == 0.0 and min_d1 > 0),
        claim(NAME, "Example 3.4: l'' < 0 exactly for x < -log 16", "holds",
              f"max l'' left {left:.2e}, min l'' right {right:.2e}", left < 0 < right),
        claim(NAME, "Example 3.4: cross-zero identity and midpoint convexity", "holds",
              f"max relative error {identity_error:.2e}",
              identity_error < 1e-10
              and values["min of l(x)+l(y)-2l((x+y)/2), x<0<y"] >= -config.ABS_TOL),
    ]


def main() -> None:
    """Run all shortfall checks and save tables, claims and a figure."""
    sanity = entropic_check()
    save_table(sanity, f"{NAME}_entropic_check")

    convex = diversification_suite(CONVEX_FUNCTIONALS)
    save_table(convex, f"{NAME}_convex_properties")

    nonconvex = diversification_suite(
        {"shortfall_example_3.4": RHO_EX34},
        dimensions=config.EXP3_DIMENSIONS,
        pool_max_n=config.EXP3_POOL_MAX_N,
    )
    save_table(nonconvex, f"{NAME}_example34_properties")

    shape = loss_shape_checks()
    save_table(shape, f"{NAME}_loss_shape")
    construction = construction_checks()
    save_table(construction, f"{NAME}_idm_construction")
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
    prop33 = proposition33_checks()
    save_table(prop33, f"{NAME}_proposition33")

    claims = []
    error = float(sanity["abs_error"].max())
    claims.append(
        claim(NAME, "solver: rho(X) = log E[e^X] for l = e^x - 1", "identity",
              f"max absolute error {error:.2e}", error < 1e-9)
    )
    convex_violations = int(convex["n_violations"].sum())
    claims.append(
        claim(NAME, "convex l: IDM holds (Theorem 3.2)", "holds",
              f"{int(convex[convex['property'] == 'IDM']['n_violations'].sum())} violations in "
              f"{int(convex[convex['property'] == 'IDM']['n_checks'].sum())} checks",
              int(convex[convex["property"] == "IDM"]["n_violations"].sum()) == 0)
    )
    claims.append(
        claim(NAME, "convex l: IDC, IPM, IPC hold (Proposition 2.2)", "hold",
              f"{convex_violations} violations over all four properties", convex_violations == 0)
    )
    claims += shape_claims(dict(zip(shape["quantity"], shape["value"])))
    for prop in ("IDC", "IPM", "IPC"):
        rows = nonconvex[nonconvex["property"] == prop]
        violations, checks = int(rows["n_violations"].sum()), int(rows["n_checks"].sum())
        if prop != "IPC":
            wide = search[search["property"] == prop].iloc[0]
            violations += int(wide["n_violations"])
            checks += int(wide["n_checks"])
        claims.append(
            claim(NAME, f"Example 3.4: {prop} holds", "holds",
                  f"{violations} violations in {checks} checks", violations == 0)
        )
    narrow = nonconvex[nonconvex["property"] == "IDM"]
    claims.append(
        claim(NAME, "Example 3.4: IDM fails (construction of Theorem 3.2)", "fails",
              f"{int(construction['idm_violated'].sum())} of {len(construction)} instances, "
              f"max rho(Y^u)-rho(Y^v) = {construction['rho_u_minus_rho_v'].max():.4g}",
              bool(construction["idm_violated"].any()))
    )
    wide_idm = search[search["property"] == "IDM"].iloc[0]
    claims.append(
        claim(NAME, "Example 3.4: IDM fails (random search)", "fails",
              f"{int(wide_idm['n_violations'])} violations in {int(wide_idm['n_checks'])} random "
              f"wide-range instances; {int(narrow['n_violations'].sum())} in "
              f"{int(narrow['n_checks'].sum())} checks on the common test laws",
              int(wide_idm["n_violations"]) > 0)
    )
    match = (construction["idm_violated"] == (construction["second_difference"] < 0)).mean()
    claims.append(
        claim(NAME, "IDM fails exactly where l(x-t)+l(x+t) < 2 l(x)", "proof of Theorem 3.2",
              f"sign agreement on {100 * match:.1f}% of instances", match == 1.0)
    )
    row = prop33.iloc[0]
    claims.append(
        claim(NAME, "Proposition 3.3: 2 l((x+y)/2) <= l(x) + l(y) for x < 0 < y", "holds",
              f"{int(row['n_violations_3.3'])} violations in {int(row['n_pairs'])} pairs",
              int(row["n_violations_3.3"]) == 0)
    )
    claims.append(
        claim(NAME, "E[l(X)] = 0 and rho((X1+X2)/2) <= 0 for p = l(y)/(l(y)-l(x))", "holds",
              f"max relative |E l(X)| {row['max_rel_abs_E_l_X']:.1e}, "
              f"max rho pooled {row['max_rho_pooled']:.3g}",
              row["max_rel_abs_E_l_X"] < 1e-12 and int(row["n_rho_pooled_positive"]) == 0)
    )
    save_claims(claims, NAME)
    print(by_functional(nonconvex).to_string(index=False))
    plot_results(construction)


if __name__ == "__main__":
    main()
