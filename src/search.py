"""Searches over random finite-support laws, evaluated exactly."""

from data.generate_synthetic import random_finite_law, random_majorized_pair, rng_for
from src import config
from src.laws import FiniteSource
from src.majorization import equal_weights, single_exposure
from src.properties import Functional, compare, summarize


def random_idm_search(
    functional: Functional,
    n_instances: int,
    atoms: tuple[int, ...],
    bounds: tuple[float, float],
    dimensions: tuple[int, ...],
    seed: int,
) -> tuple[dict, dict | None]:
    """Check rho(X^u) <= rho(X^v) on random finite laws and random pairs u < v.

    Returns the summary of all instances and the instance with the largest
    violation (None if there is no violation).
    """
    rng = rng_for(seed, "idm-search")
    results, worst = [], None
    for i in range(n_instances):
        values, probs = random_finite_law(rng, atoms[i % len(atoms)], bounds)
        n = dimensions[i % len(dimensions)]
        u, v = random_majorized_pair(n, rng, "robin_hood" if i % 2 == 0 else "permutation")
        result = compare(functional, FiniteSource(values, probs), u, v)
        if result.violated and (worst is None or result.diff > worst["diff"]):
            worst = {
                "values": values,
                "probs": probs,
                "u": u,
                "v": v,
                "rho_u": result.lhs,
                "rho_v": result.rhs,
                "diff": result.diff,
            }
        results.append(result)
    return summarize(results), worst


def random_pooling_search(
    functional: Functional,
    n_instances: int,
    atoms: tuple[int, ...],
    bounds: tuple[float, float],
    dimensions: tuple[int, ...],
    pool_max_n: int,
    seed: int,
) -> dict[str, dict]:
    """IDC (random weights) and IPM (random pool size) on random finite laws."""
    rng = rng_for(seed, "pooling-search")
    idc, ipm = [], []
    for i in range(n_instances):
        values, probs = random_finite_law(rng, atoms[i % len(atoms)], bounds)
        source = FiniteSource(values, probs)
        w = rng.dirichlet([config.DIRICHLET_ALPHA] * dimensions[i % len(dimensions)])
        idc.append(compare(functional, source, w, single_exposure(len(w))))
        n = 1 + i % pool_max_n
        ipm.append(compare(functional, source, equal_weights(n + 1), equal_weights(n)))
    return {"IDC": summarize(idc), "IPM": summarize(ipm)}
