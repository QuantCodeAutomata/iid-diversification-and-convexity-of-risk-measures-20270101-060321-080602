"""Monte Carlo and exact sweep of IDM, IDC, IPM and IPC over the test laws."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd

from data.generate_synthetic import (
    DISTRIBUTIONS,
    exact_sources,
    majorized_pairs,
    random_weights,
    sample_matrix,
)
from src import config
from src.laws import SampleSource
from src.properties import PROPERTIES, Functional, Source, check_property, summarize, weight_pairs


def property_rows(
    functionals: dict[str, Functional],
    source: Source,
    law: str,
    seed: int,
    dimensions: tuple[int, ...],
    pool_max_n: int,
) -> list[dict]:
    """One row per functional and property for one source and one seed."""
    pairs = majorized_pairs(dimensions, config.N_MAJORIZED_PAIRS, seed)
    weights = [w for n in dimensions for w in random_weights(n, config.N_RANDOM_WEIGHTS, seed)]
    rows = []
    for name, functional in functionals.items():
        for prop in PROPERTIES:
            vectors = weight_pairs(prop, pairs=pairs, weights=weights, pool_max_n=pool_max_n)
            rows.append(
                {
                    "functional": name,
                    "law": law,
                    "method": "monte_carlo" if isinstance(source, SampleSource) else "exact",
                    "seed": seed,
                    "property": prop,
                    **summarize(check_property(functional, source, vectors)),
                }
            )
    return rows


def _task_rows(
    task: tuple[str, str, int],
    functionals: dict[str, Functional],
    dimensions: tuple[int, ...],
    pool_max_n: int,
    n_samples: int,
) -> list[dict]:
    method, law, seed = task
    if method == "monte_carlo":
        copies = max(max(dimensions), pool_max_n + 1)
        source: Source = SampleSource(sample_matrix(law, n_samples, copies, seed))
    else:
        source = exact_sources()[law]
    return property_rows(functionals, source, law, seed, dimensions, pool_max_n)


def diversification_suite(
    functionals: dict[str, Functional],
    dimensions: tuple[int, ...] = config.DIMENSIONS,
    pool_max_n: int = config.POOL_MAX_N,
    seeds: tuple[int, ...] = config.SEEDS,
    n_samples: int = config.N_SAMPLES,
    distributions: tuple[str, ...] = DISTRIBUTIONS,
    n_workers: int = config.N_WORKERS,
) -> pd.DataFrame:
    """Check the four properties on sampled and finite-support laws.

    ``functionals`` maps names to picklable functions of a law. The result has one
    row per (functional, law, method, property), aggregated over the seeds, with
    columns n_checks, n_violations, max_diff and max_z.
    """
    tasks = [("monte_carlo", law, seed) for law in distributions for seed in seeds]
    tasks += [("exact", law, seed) for law in exact_sources() for seed in seeds]
    worker = partial(
        _task_rows,
        functionals=functionals,
        dimensions=dimensions,
        pool_max_n=pool_max_n,
        n_samples=n_samples,
    )
    with ProcessPoolExecutor(n_workers) as pool:
        rows = [row for batch in pool.map(worker, tasks) for row in batch]
    keys = ["functional", "law", "method", "property"]
    return (
        pd.DataFrame(rows)
        .groupby(keys, sort=False)
        .agg(
            n_checks=("n_checks", "sum"),
            n_violations=("n_violations", "sum"),
            max_diff=("max_diff", "max"),
            max_z=("max_z", "max"),
        )
        .reset_index()
    )


def by_functional(table: pd.DataFrame) -> pd.DataFrame:
    """Totals of a suite table per functional and property."""
    return (
        table.groupby(["functional", "property"], sort=False)
        .agg(
            n_checks=("n_checks", "sum"),
            n_violations=("n_violations", "sum"),
            max_diff=("max_diff", "max"),
        )
        .reset_index()
    )
