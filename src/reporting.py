"""Saving of summary tables, claim verdicts and figures to ``results/``."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
CLAIM_COLUMNS = ["experiment", "claim", "paper", "observed", "holds"]


def save_table(table: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table to ``results/<name>.csv``."""
    if table.empty:
        raise ValueError(f"table {name} is empty")
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.10g")
    return path


def claim(experiment: str, statement: str, paper: str, observed: str, holds: bool) -> dict:
    """One comparison of a paper statement with the computed value."""
    return {
        "experiment": experiment,
        "claim": statement,
        "paper": paper,
        "observed": observed,
        "holds": bool(holds),
    }


def save_claims(claims: list[dict], experiment: str) -> pd.DataFrame:
    """Write and print the claim table of one experiment."""
    table = pd.DataFrame(claims, columns=CLAIM_COLUMNS)
    save_table(table, f"{experiment}_claims")
    print(table.drop(columns="experiment").to_string(index=False))
    return table


def save_figure(figure: plt.Figure, name: str) -> Path:
    """Write a static figure to ``results/<name>.png`` and close it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.png"
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path
