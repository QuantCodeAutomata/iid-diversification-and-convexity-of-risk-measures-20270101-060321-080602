"""Integration tests of the experiment workflows at reduced Monte Carlo sizes."""

from fractions import Fraction

import numpy as np
import pytest

from exp import exp1, exp2, exp3, exp4, exp5, exp6, exp7
from src import config, risk
from src.generators import loss_exp, loss_square


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reduce the sample and repetition counts read at call time."""
    for name, value in (
        ("N_SAMPLES", 20_000),
        ("SEEDS", (11,)),
        ("EXP5_PROOF_SAMPLES", 100_000),
        ("EXP6_RANDOM_LAWS", 5),
        ("EXP7_MC_SAMPLES", 50_000),
    ):
        monkeypatch.setattr(config, name, value)


def test_exp1_majorization_reference_chain_and_generated_pairs() -> None:
    table = exp1.majorization_checks()
    assert (table["n_true"] == table["expected_true"]).all()


@pytest.mark.parametrize("loss", [loss_square, loss_exp])
def test_exp2_convex_loss_never_violates_ipc(loss) -> None:
    result = exp2.grid_search("convex", loss)
    assert result["n_violating_pairs"] == 0
    assert result["max_identity_rel_error"] < 1e-9


def test_exp2_nonconvex_loss_violates_ipc() -> None:
    result = exp2.grid_search("sin", np.sin)
    assert result["n_violating_pairs"] > 0 and result["max_delta"] > 0
    difference = exp2.pooling_difference(np.sin, result["argmax_x"], result["argmax_y"])
    assert difference == pytest.approx(result["max_delta"])


def test_exp3_construction_violates_idm_while_proposition33_holds() -> None:
    construction = exp3.construction_checks()
    nonconvex_here = construction["second_difference"] < 0
    assert nonconvex_here.any() and (~nonconvex_here).any()
    assert (construction["idm_violated"] == nonconvex_here).all()
    proposition = exp3.proposition33_checks().iloc[0]
    assert proposition["n_violations_3.3"] == 0
    assert proposition["n_rho_pooled_positive"] == 0


def test_exp4_example37_violates_idm_and_example36_infimum_vanishes() -> None:
    construction = exp4.construction_checks()
    small_p = construction["p"] <= 1e-3
    positive_limit = construction["limit_difference_over_p"] > 0
    assert (construction.loc[small_p, "idm_violated"] == positive_limit[small_p]).all()
    assert positive_limit.any()
    limits = exp4.example36_limit_checks().sort_values("m", ascending=False)
    assert (np.diff(limits["max_E_g0"]) < 0).all()
    assert limits["max_E_g0"].iloc[-1] < 1e-6


def test_exp4_oce_bounds(small: None) -> None:
    assert exp4.bounds_checks()["within_bounds"].all()


def test_exp5_essinf_satisfies_idm_with_equality_but_is_not_convex(small: None) -> None:
    assert exp5.essinf_exact_checks()["max_abs_idm_difference"].max() < 1e-9
    row = exp5.nonconvexity_check().iloc[0]
    assert row["rho_half_sum"] == pytest.approx(0.5)
    assert max(row["rho_X"], row["rho_Y"]) < 0.01


def test_exp5_proof_construction_separates_convex_and_concave(small: None) -> None:
    table = exp5.proof_construction()
    table = table[table["eta"] == table["eta"].min()].set_index(["distortion", "epsilon"])
    assert (table.loc["square", "predicted_limit"] > 0).all()
    assert (table.loc["sqrt", "predicted_limit"] < 0).all()
    smallest = table.xs(table.index.get_level_values("epsilon").min(), level="epsilon")
    gap = (smallest["difference_over_eps"] - smallest["predicted_limit"]).abs()
    assert (gap < 0.01).all()


def test_exp6_ipm_fails_and_idc_holds(small: None) -> None:
    pools = exp6.bernoulli_pools().set_index("n")
    assert [Fraction(v) for v in pools["rho_exact"]] == [
        Fraction(3, 2), Fraction(1, 2), Fraction(3, 2)
    ]
    assert exp6.nonmember_idc()["n_violations"].sum() == 0
    assert exp6.member_idc()["max_abs_rho_w_minus_EX"].max() < 1e-9


def test_exp6_axioms_and_undecided_membership(small: None) -> None:
    axioms = exp6.axiom_checks()
    assert axioms.filter(regex="error|zero").to_numpy().max() < 1e-9
    five = exp6.finite_law(np.arange(5.0), np.full(5, 0.2))
    with pytest.raises(risk.UndecidedMembership):
        risk.d2_functional(five)


def test_exp7_exact_instance_gives_three_twenty_fifths() -> None:
    table = exp7.bernoulli_instance().set_index("variable")
    assert Fraction(table.loc["Y", "rho"]) - Fraction(table.loc["X", "rho"]) == Fraction(3, 25)
    assert table.loc["Y", "atoms"] == "0 1/3 2/3 1"


def test_exp7_idc_fails_exactly_for_positive_skew() -> None:
    table = exp7.exact_idc()
    positive = table["third_central_moment"] > 0
    assert (table.loc[positive, "n_idc_violations"] == table.loc[positive, "n_weights"]).all()
    assert (table.loc[~positive, "n_idc_violations"] == 0).all()
    assert table["max_closed_form_error"].max() < 1e-9


def test_exp7_pooling_is_invariant_on_samples(small: None) -> None:
    table = exp7.monte_carlo_pooling()
    assert table["n_violations"].sum() == 0
    assert table["max_variance_ratio_error"].max() < 0.1
