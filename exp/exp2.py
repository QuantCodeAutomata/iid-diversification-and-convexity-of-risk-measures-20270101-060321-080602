"""Expected-loss functionals: IPC characterises convexity of l (Proposition 3.1).

Run with ``python -m exp.exp2``.
"""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config, generators, risk
from src.risk import Function
from src.laws import FiniteSource
from src.majorization import equal_weights
from src.properties import PROPERTIES, Functional, compare
from src.reporting import claim, save_claims, save_figure, save_table
from src.suite import diversification_suite

NAME = "exp2"

CONVEX_LOSSES: dict[str, Function] = {
    "x^2": generators.loss_square,
    "exp(x)": generators.loss_exp,
    "max(0,x)": generators.loss_positive_part,
}
NONCONVEX_LOSSES: dict[str, Function] = {
    "sin(x)": generators.loss_sin,
    "x^4-2x^2": generators.loss_double_well,
    "example_3.4": generators.loss_ex34,
    "example_3.6": generators.loss_ex36,
}


def midpoint_gap(loss: Function, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Delta(x, y) = E_l(X^[2]) - E_l(X) = [l((x+y)/2) - (l(x) + l(y))/2] / 2."""
    return 0.5 * (loss((x + y) / 2.0) - 0.5 * (loss(x) + loss(y)))


def two_point_source(x: float, y: float) -> FiniteSource:
    """X taking the values x and y with probability 1/2 each."""
    return FiniteSource(np.array([x, y]), np.array([0.5, 0.5]))


def pooling_difference(loss: Function, x: float, y: float) -> float:
    """E_l(X^[2]) - E_l(X) from the exact laws of X^[2] and X."""
    source = two_point_source(x, y)
    pooled = risk.expected_loss(source.weighted_sum(equal_weights(2)), loss)
    return pooled - risk.expected_loss(source.law, loss)


def grid_search(name: str, loss: Function) -> dict:
    """Search the (x, y) grid for IPC violations and check the identity."""
    axis = np.linspace(*config.EXP2_GRID_BOUNDS, config.EXP2_GRID_POINTS)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    gap = midpoint_gap(loss, x, y)
    tolerance = config.ABS_TOL * max(1.0, float(np.abs(loss(axis)).max()))
    violating = (gap > tolerance) & (x < y)
    i, j = np.unravel_index(np.argmax(gap), gap.shape)
    step = max(1, config.EXP2_GRID_POINTS // 20)
    identity_error = max(
        abs(pooling_difference(loss, axis[a], axis[b]) - gap[a, b])
        / max(1.0, abs(loss(axis[a])), abs(loss(axis[b])))
        for a in range(0, axis.size, step)
        for b in range(0, axis.size, step)
    )
    return {
        "loss": name,
        "n_pairs": int((x < y).sum()),
        "n_violating_pairs": int(violating.sum()),
        "max_delta": float(gap[i, j]),
        "argmax_x": float(min(axis[i], axis[j])),
        "argmax_y": float(max(axis[i], axis[j])),
        "max_identity_rel_error": float(identity_error),
    }


def plot_gaps(losses: dict[str, Function]) -> None:
    """Heat maps of Delta(x, y); positive values are IPC violations."""
    axis = np.linspace(*config.EXP2_GRID_BOUNDS, config.EXP2_GRID_POINTS)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    figure, axes = plt.subplots(1, len(losses), figsize=(4.2 * len(losses), 3.6))
    for panel, (name, loss) in zip(axes, losses.items()):
        gap = midpoint_gap(loss, x, y)
        scale = float(np.abs(gap).max())
        image = panel.pcolormesh(axis, axis, gap, cmap="RdBu_r", vmin=-scale, vmax=scale)
        panel.set(title=f"$\\Delta(x,y)$, l = {name}", xlabel="x", ylabel="y")
        figure.colorbar(image, ax=panel)
    figure.tight_layout()
    save_figure(figure, f"{NAME}_midpoint_gap")


def main() -> None:
    """Convex case on all four properties, non-convex case by IPC violation."""
    functionals: dict[str, Functional] = {
        name: partial(risk.expected_loss, loss=loss) for name, loss in CONVEX_LOSSES.items()
    }
    convex = diversification_suite(functionals)
    save_table(convex, f"{NAME}_convex_properties")

    search = pd.DataFrame(
        [grid_search(name, loss) for name, loss in (CONVEX_LOSSES | NONCONVEX_LOSSES).items()]
    )
    save_table(search, f"{NAME}_ipc_search")
    print(search.to_string(index=False))

    claims = []
    for prop in PROPERTIES:
        rows = convex[convex["property"] == prop]
        violations, checks = int(rows["n_violations"].sum()), int(rows["n_checks"].sum())
        claims.append(
            claim(
                NAME,
                f"convex l: E_l satisfies {prop}",
                "holds",
                f"{violations} violations in {checks} checks",
                violations == 0,
            )
        )
    for row in search.itertuples():
        convex_loss = row.loss in CONVEX_LOSSES
        holds = row.n_violating_pairs == 0 if convex_loss else row.n_violating_pairs > 0
        if not convex_loss:
            example = compare(
                partial(risk.expected_loss, loss=NONCONVEX_LOSSES[row.loss]),
                two_point_source(row.argmax_x, row.argmax_y),
                equal_weights(2),
                np.ones(1),
            )
            holds = holds and example.violated
        claims.append(
            claim(
                NAME,
                f"{'convex' if convex_loss else 'non-convex'} l = {row.loss}: IPC",
                "holds" if convex_loss else "fails for some two-point X",
                f"{row.n_violating_pairs} violating pairs, max Delta {row.max_delta:.4g}",
                holds,
            )
        )
    error = float(search["max_identity_rel_error"].max())
    claims.append(
        claim(
            NAME,
            "E_l(X^[2]) - E_l(X) = [l((x+y)/2) - (l(x)+l(y))/2] / 2",
            "identity (proof of Proposition 3.1)",
            f"max relative error {error:.2e}",
            error < 1e-12,
        )
    )
    save_claims(claims, NAME)
    plot_gaps(
        {
            "x^2": generators.loss_square,
            "x^4-2x^2": generators.loss_double_well,
            "Example 3.4": generators.loss_ex34,
        }
    )


if __name__ == "__main__":
    main()
