"""Unit tests of the risk functionals, generators and property checks."""

from fractions import Fraction

import numpy as np
import pytest

from data.generate_synthetic import majorized_pairs, sample_matrix
from src import config, exact, generators, risk
from src.laws import FiniteSource, Law, SampleSource, finite_law
from src.majorization import equal_weights
from src.properties import check_property, compare, summarize, weight_pairs


def two_point(a: float, b: float, p: float) -> Law:
    return finite_law(np.array([a, b]), np.array([p, 1.0 - p]))


def test_shortfall_matches_entropic_closed_form() -> None:
    law = two_point(-1.0, 2.0, 0.6)
    expected = np.log(0.6 * np.exp(-1.0) + 0.4 * np.exp(2.0))
    assert risk.shortfall(law, generators.loss_expm1) == pytest.approx(expected, abs=1e-10)


def test_shortfall_sign_and_cash_additivity() -> None:
    law = two_point(-2.0, 1.0, 0.5)
    base = risk.shortfall(law, generators.loss_ex34)
    assert (base >= 0) == (risk.expected_loss(law, generators.loss_ex34) >= 0)
    shifted = Law(law.values + 0.7, law.probs)
    assert risk.shortfall(shifted, generators.loss_ex34) == pytest.approx(base + 0.7, abs=1e-9)


def test_constant_loss_is_its_own_risk() -> None:
    law = Law(np.full(5, 1.3))
    assert risk.shortfall(law, generators.loss_expm1) == pytest.approx(1.3)
    assert risk.oce(law, generators.loss_expm1) == pytest.approx(1.3)
    assert risk.distortion(law, generators.distortion_sqrt) == pytest.approx(1.3)
    assert risk.moment_functional(law) == pytest.approx(1.3)


def test_oce_matches_entropic_closed_form_and_bounds() -> None:
    law = two_point(-1.0, 2.0, 0.6)
    value = risk.oce(law, generators.loss_expm1)
    assert value == pytest.approx(np.log(0.6 * np.exp(-1.0) + 0.4 * np.exp(2.0)), abs=1e-9)
    for loss in (generators.loss_expm1, generators.loss_ex34, generators.loss_expectile):
        value = risk.oce(law, loss)
        assert 0.2 - 1e-9 <= value <= risk.expected_loss(law, loss) + 1e-9


def test_oce_finds_global_minimum_of_nonconvex_objective() -> None:
    law = two_point(-12.0, 0.0, 0.05)
    brute = min(
        m + risk.expected_loss(Law(law.values - m, law.probs), generators.loss_ex34)
        for m in np.linspace(-12.0, 0.0, 240_001)
    )
    assert risk.oce(law, generators.loss_ex34) == pytest.approx(brute, abs=1e-8)
    assert risk.oce(law, generators.loss_ex34) <= brute + 1e-12


def test_distortion_exact_values() -> None:
    law = two_point(-1.0, 3.0, 0.75)
    assert risk.distortion(law, generators.distortion_square) == pytest.approx(-1 + 4 / 16)
    assert risk.distortion(law, generators.distortion_sqrt) == pytest.approx(-1 + 4 * 0.5)
    assert risk.distortion(law, generators.distortion_essinf) == -1.0
    assert risk.distortion(law, lambda p: p) == pytest.approx(0.0)


def test_empirical_cvar_is_tail_mean() -> None:
    sample = np.random.default_rng(0).normal(size=1000)
    value = risk.distortion(Law(sample), generators.distortion_cvar)
    assert value == pytest.approx(np.sort(sample)[-100:].mean(), abs=1e-9)


@pytest.mark.parametrize(
    "loss", [generators.loss_ex34, generators.loss_ex36, generators.loss_expectile]
)
def test_losses_lie_above_identity(loss) -> None:
    grid = np.linspace(-20, 20, 4001)
    assert np.all(loss(grid) - grid >= -1e-12)
    assert loss(np.zeros(1))[0] == 0.0
    assert np.all(np.diff(loss(grid)) > 0)


@pytest.mark.parametrize(
    "loss, second",
    [(generators.loss_ex34, generators.loss_ex34_d2), (generators.loss_ex36, generators.loss_ex36_d2)],
)
def test_second_derivatives(loss, second) -> None:
    grid = np.array([-4.0, -1.0, 0.5, 2.0, 5.0])
    step = 1e-4
    numeric = (loss(grid + step) - 2 * loss(grid) + loss(grid - step)) / step**2
    assert np.allclose(numeric, second(grid), atol=1e-6)


def test_paper_nonconvexity_points() -> None:
    assert generators.loss_ex34_d2(np.array(-np.log(16) - 0.1)) < 0
    assert generators.loss_ex36_d2(np.array(2.0)) == pytest.approx(-np.exp(-2.0))


def test_moment_functional_example_52_is_three_over_twentyfive() -> None:
    x = exact.bernoulli(Fraction(1, 3))
    y = exact.weighted_sum(x, [Fraction(1, 3), Fraction(2, 3)])
    assert exact.moment_functional(y) - exact.moment_functional(x) == Fraction(3, 25)
    floats = risk.moment_functional(
        finite_law(np.array([float(v) for v in y]), np.array([float(p) for p in y.values()]))
    )
    assert floats == pytest.approx(float(exact.moment_functional(y)))


def test_d2_membership_rules() -> None:
    half = two_point(0.0, 0.5, 0.5)
    source = FiniteSource(np.array([0.0, 1.0]), np.array([0.5, 0.5]))
    pooled = [source.weighted_sum(equal_weights(n)) for n in (1, 2, 3)]
    assert [risk.in_d2(law) for law in pooled] == [False, True, False]
    assert risk.in_d2(pooled[1], half=half)
    assert [risk.d2_functional(law) for law in pooled] == pytest.approx([1.5, 0.5, 1.5])
    with pytest.raises(ValueError):
        risk.in_d2(pooled[2], half=half)
    with pytest.raises(risk.UndecidedMembership):
        risk.in_d2(source.weighted_sum(equal_weights(4)))
    assert not risk.in_d2(finite_law(np.array([0.0, 1.0, 3.0]), np.array([0.25, 0.5, 0.25])))


def test_convex_functional_satisfies_idm_exactly() -> None:
    source = FiniteSource(np.array([-3.0, 1.0]), np.array([0.2, 0.8]))
    pairs = weight_pairs("IDM", pairs=majorized_pairs((2, 3), 5, seed=2))
    results = check_property(
        lambda law: risk.shortfall(law, generators.loss_expm1), source, pairs
    )
    assert summarize(results)["n_violations"] == 0


def test_nonconvex_generator_violates_ipc() -> None:
    source = FiniteSource(np.array([-2.0, -1.0]), np.array([0.5, 0.5]))
    comparison = compare(
        lambda law: risk.expected_loss(law, generators.loss_double_well),
        source,
        equal_weights(2),
        np.ones(1),
    )
    assert not comparison.violated
    source = FiniteSource(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))
    comparison = compare(
        lambda law: risk.expected_loss(law, generators.loss_double_well),
        source,
        equal_weights(2),
        np.ones(1),
    )
    assert comparison.violated and comparison.diff == pytest.approx(0.5)


def test_monte_carlo_comparison_has_standard_error_and_detects_reverse() -> None:
    source = SampleSource(sample_matrix("uniform", 20_000, 2, seed=1))
    square = lambda law: risk.expected_loss(law, generators.loss_square)  # noqa: E731
    forward = compare(square, source, equal_weights(2), np.ones(1))
    backward = compare(square, source, np.ones(1), equal_weights(2))
    assert forward.std_error > 0 and not forward.violated
    assert backward.violated


def test_property_pairs_respect_definitions() -> None:
    ipm = weight_pairs("IPM", pool_max_n=4)
    assert [(len(a), len(b)) for a, b in ipm] == [(2, 1), (3, 2), (4, 3), (5, 4)]
    ipc = weight_pairs("IPC", pool_max_n=config.POOL_MAX_N)
    assert all(len(b) == 1 for _, b in ipc)
    with pytest.raises(ValueError):
        weight_pairs("IDM", pairs=[(np.ones(1), equal_weights(2))])
    with pytest.raises(ValueError):
        summarize([])
