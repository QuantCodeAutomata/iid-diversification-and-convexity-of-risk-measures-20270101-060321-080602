"""Synthetic inputs: iid draws of bounded losses, random weights and random laws.

The paper specifies no simulation design; distributions and their parameters are
set in ``src/config.py``.
"""

import zlib

import numpy as np
from scipy import stats

from src import config
from src.laws import FiniteSource
from src.majorization import (
    is_majorized,
    permutation_average,
    robin_hood_transfer,
)

DISTRIBUTIONS = ("two_point", "bernoulli", "uniform", "trunc_normal", "mixture")


def rng_for(seed: int, *labels: str) -> np.random.Generator:
    """A generator that depends on the seed and on the labels of the configuration."""
    return np.random.default_rng([seed, *(zlib.crc32(label.encode()) for label in labels)])


def draw_losses(name: str, size: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Iid draws of the named bounded loss distribution."""
    if name == "two_point":
        return rng.choice(config.TWO_POINT_VALUES, size=size, p=config.TWO_POINT_PROBS)
    if name == "bernoulli":
        return (rng.random(size) < config.BERNOULLI_P).astype(float)
    if name == "uniform":
        return rng.uniform(*config.UNIFORM_BOUNDS, size=size)
    if name == "trunc_normal":
        mean, std = config.TRUNC_NORMAL_MEAN_STD
        low, high = config.TRUNC_NORMAL_BOUNDS
        return stats.truncnorm.rvs(
            (low - mean) / std, (high - mean) / std, loc=mean, scale=std,
            size=size, random_state=rng,
        )
    if name == "mixture":
        component = rng.choice(3, size=size, p=config.MIXTURE_WEIGHTS)
        first, second = (rng.uniform(*b, size=size) for b in config.MIXTURE_UNIFORMS)
        return np.select(
            [component == 0, component == 1], [first, second], default=config.MIXTURE_ATOM
        )
    if name in ("beta_right", "beta_left"):
        draws = rng.beta(*config.EXP7_BETA_SHAPE, size=size)
        return draws if name == "beta_right" else -draws
    raise ValueError(f"unknown distribution {name}")


def sample_matrix(name: str, n_samples: int, n_copies: int, seed: int) -> np.ndarray:
    """(n_samples, n_copies) matrix whose columns are iid copies of the loss."""
    return draw_losses(name, (n_samples, n_copies), rng_for(seed, name))


def ess_inf(name: str) -> float:
    """Essential infimum of the named bounded loss distribution."""
    lows = {
        "two_point": min(config.TWO_POINT_VALUES),
        "bernoulli": 0.0,
        "uniform": config.UNIFORM_BOUNDS[0],
        "trunc_normal": config.TRUNC_NORMAL_BOUNDS[0],
        "mixture": min(min(b[0] for b in config.MIXTURE_UNIFORMS), config.MIXTURE_ATOM),
    }
    return float(lows[name])


def proof_law_matrix(
    eta: float, q: float, r: float, p: float, n_samples: int, n_copies: int, seed: int
) -> np.ndarray:
    """Iid draws of Y_eta, equation (4.4).

    Unif[-eta, -eta/2], the atom 0, Unif[eta/2, eta] and Unif[1, 1 + eta] with
    probabilities 1 - q - r, r, q - p and p.
    """
    if not (0.0 < p < q < q + r < 1.0):
        raise ValueError("equation (4.4) needs 0 < p < q < q + r < 1")
    rng = rng_for(seed, "proof-law")
    size = (n_samples, n_copies)
    component = rng.choice(4, size=size, p=[1.0 - q - r, r, q - p, p])
    uniform = rng.random(size)
    return np.select(
        [component == 0, component == 1, component == 2],
        [-eta + uniform * eta / 2.0, 0.0, eta / 2.0 + uniform * eta / 2.0],
        default=1.0 + uniform * eta,
    )


def exact_sources() -> dict[str, FiniteSource]:
    """The finite-support test laws, evaluated without sampling."""
    return {
        name: FiniteSource(np.array(atoms), np.array(probs))
        for name, atoms, probs in config.EXACT_LAW_ATOMS
    }


def random_weights(n: int, count: int, seed: int) -> list[np.ndarray]:
    """Dirichlet draws on the simplex of dimension n."""
    rng = rng_for(seed, f"weights-{n}")
    return list(rng.dirichlet(np.full(n, config.DIRICHLET_ALPHA), size=count))


def random_majorized_pair(
    n: int, rng: np.random.Generator, method: str
) -> tuple[np.ndarray, np.ndarray]:
    """A random pair u < v with v Dirichlet and u obtained from v.

    ``method`` is "robin_hood" (transfers from a larger to a smaller coordinate)
    or "permutation" (a random convex combination of permutations of v).
    """
    v = rng.dirichlet(np.full(n, config.DIRICHLET_ALPHA))
    if method == "robin_hood":
        u = v
        for _ in range(config.N_ROBIN_HOOD_TRANSFERS):
            rich, poor = rng.choice(n, size=2, replace=False)
            u = robin_hood_transfer(u, rich, poor, rng.uniform(0.25, 1.0))
    elif method == "permutation":
        permutations = [rng.permutation(n) for _ in range(n)]
        u = permutation_average(v, permutations, rng.dirichlet(np.ones(n)))
    else:
        raise ValueError(f"unknown method {method}")
    u = u / u.sum()
    assert is_majorized(u, v), "generated pair violates the majorization order"
    return u, v


def majorized_pairs(
    dimensions: tuple[int, ...], count: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``count`` random pairs per dimension, alternating the two constructions."""
    rng = rng_for(seed, "pairs")
    return [
        random_majorized_pair(n, rng, "robin_hood" if i % 2 == 0 else "permutation")
        for n in dimensions
        for i in range(count)
    ]


def random_finite_law(
    rng: np.random.Generator, n_atoms: int, bounds: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Random atoms in ``bounds`` with Dirichlet probabilities."""
    return rng.uniform(*bounds, size=n_atoms), rng.dirichlet(np.ones(n_atoms))


def dependent_pairs(
    n_pairs: int, n_states: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Random (probabilities, X, Y) on a finite probability space, for CX and QC."""
    rng = rng_for(seed, "dependent")
    bounds = config.TRUNC_NORMAL_BOUNDS
    return [
        (
            rng.dirichlet(np.ones(n_states)),
            rng.uniform(*bounds, size=n_states),
            rng.uniform(*bounds, size=n_states),
        )
        for _ in range(n_pairs)
    ]
