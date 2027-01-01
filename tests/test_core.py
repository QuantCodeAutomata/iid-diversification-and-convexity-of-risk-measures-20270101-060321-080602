"""Unit tests of majorization, laws and the synthetic inputs."""

import numpy as np
import pytest

from data.generate_synthetic import (
    DISTRIBUTIONS,
    draw_losses,
    majorized_pairs,
    rng_for,
    sample_matrix,
)
from src import config
from src.laws import FiniteSource, SampleSource, expectation, finite_law
from src.majorization import (
    check_simplex,
    equal_weights,
    is_majorized,
    robin_hood_transfer,
    single_exposure,
)


def test_reference_majorization_chain() -> None:
    half, skew, vertex = np.array([0.5, 0.5]), np.array([0.75, 0.25]), np.array([1.0, 0.0])
    assert is_majorized(half, skew) and is_majorized(skew, vertex)
    assert not is_majorized(vertex, skew) and not is_majorized(skew, half)


def test_zero_padding_across_dimensions() -> None:
    assert is_majorized(equal_weights(3), equal_weights(2))
    assert is_majorized(equal_weights(5), np.ones(1))
    assert not is_majorized(np.ones(1), equal_weights(5))


def test_majorization_is_not_total() -> None:
    first, second = np.array([0.5, 0.25, 0.25]), np.array([0.4, 0.4, 0.2])
    assert not is_majorized(first, second) and not is_majorized(second, first)


@pytest.mark.parametrize("bad", [[], [0.5, 0.4], [1.2, -0.2]])
def test_invalid_weights_rejected(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        check_simplex(np.array(bad))


def test_robin_hood_transfer_balances() -> None:
    v = np.array([0.7, 0.2, 0.1])
    u = robin_hood_transfer(v, 0, 2, 1.0)
    assert np.allclose(u, [0.4, 0.2, 0.4]) and is_majorized(u, v)
    with pytest.raises(ValueError):
        robin_hood_transfer(v, 0, 2, 1.5)


def test_generated_pairs_are_majorized() -> None:
    pairs = majorized_pairs((2, 3, 5), 10, seed=1)
    assert len(pairs) == 30
    assert all(is_majorized(u, v) for u, v in pairs)
    assert np.allclose(single_exposure(3), [1.0, 0.0, 0.0])


def test_finite_law_merges_atoms() -> None:
    law = finite_law(np.array([1.0, 0.0, 1.0]), np.array([0.25, 0.5, 0.25]))
    assert np.allclose(law.values, [0.0, 1.0]) and np.allclose(law.probs, [0.5, 0.5])
    with pytest.raises(ValueError):
        finite_law(np.array([1.0]), np.array([0.5]))


def test_exact_weighted_sum_preserves_mean_and_support() -> None:
    source = FiniteSource(np.array([-1.0, 2.0]), np.array([0.7, 0.3]))
    law = source.weighted_sum(np.array([0.2, 0.3, 0.5]))
    assert expectation(law) == pytest.approx(-0.1)
    assert law.values.min() == pytest.approx(-1.0) and law.values.max() == pytest.approx(2.0)


def test_sample_source_uses_common_columns() -> None:
    matrix = sample_matrix("uniform", 100, 3, seed=5)
    source = SampleSource(matrix)
    assert np.allclose(source.weighted_sum(single_exposure(3)).values, matrix[:, 0])
    full, batches = source.batch_laws(equal_weights(2))
    assert len(batches) == config.N_BATCHES
    assert sum(batch.values.size for batch in batches) == full.values.size
    with pytest.raises(ValueError):
        source.weighted_sum(equal_weights(4))


@pytest.mark.parametrize("name", DISTRIBUTIONS)
def test_test_distributions_are_bounded_and_reproducible(name: str) -> None:
    first = draw_losses(name, (5000, 2), rng_for(3, name))
    second = draw_losses(name, (5000, 2), rng_for(3, name))
    assert np.array_equal(first, second)
    assert first.min() >= -3.0 and first.max() <= 2.0
    assert abs(np.corrcoef(first.T)[0, 1]) < 0.05
