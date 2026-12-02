import numpy as np
import pytest

from reactions.stoichiometry import build_stoichiometry_matrix, parse_reaction


def test_simple_reaction():
    p = parse_reaction("A <-> B")
    assert p.species_names == ["A", "B"]
    np.testing.assert_allclose(p.stoichiometry, [-1.0, 1.0])
    np.testing.assert_allclose(p.exponents_fwd, [1.0, 0.0])
    np.testing.assert_allclose(p.exponents_bwd, [0.0, 1.0])


def test_reaction_with_coefficients():
    p = parse_reaction("A + 2B <-> 3C")
    assert p.species_names == ["A", "B", "C"]
    np.testing.assert_allclose(p.stoichiometry, [-1.0, -2.0, 3.0])
    np.testing.assert_allclose(p.exponents_fwd, [1.0, 2.0, 0.0])
    np.testing.assert_allclose(p.exponents_bwd, [0.0, 0.0, 3.0])


def test_charged_species_names_preserved():
    p = parse_reaction("H2PO4- <-> HPO4-2 + H+")
    assert p.species_names == ["H2PO4-", "HPO4-2", "H+"]
    np.testing.assert_allclose(p.stoichiometry, [-1.0, 1.0, 1.0])


def test_alternative_arrow_syntax():
    for arrow in ["<->", "<=>", "<==>"]:
        p = parse_reaction(f"A {arrow} B")
        np.testing.assert_allclose(p.stoichiometry, [-1.0, 1.0])


def test_explicit_species_order():
    p = parse_reaction("A <-> B", species_order=["B", "A", "C"])
    assert p.species_names == ["B", "A", "C"]
    np.testing.assert_allclose(p.stoichiometry, [1.0, -1.0, 0.0])


def test_missing_arrow_raises():
    with pytest.raises(ValueError, match="Expected exactly one"):
        parse_reaction("A + B")


def test_unknown_species_raises():
    with pytest.raises(ValueError, match="not in species order"):
        parse_reaction("A <-> Z", species_order=["A", "B"])


def test_multi_reaction_matrix():
    names, S, E_fwd, E_bwd = build_stoichiometry_matrix(["A <-> B", "B <-> C"])
    assert names == ["A", "B", "C"]
    assert S.shape == (3, 2)
    np.testing.assert_allclose(S, [[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]])


def test_phosphate_cascade_matrix():
    names, S, _, _ = build_stoichiometry_matrix([
        "H3PO4 <-> H2PO4- + H+",
        "H2PO4- <-> HPO4-2 + H+",
        "HPO4-2 <-> PO4-3 + H+",
    ])
    assert S.shape == (5, 3)
    # H+ is produced by all three steps
    h_idx = names.index("H+")
    np.testing.assert_allclose(S[h_idx, :], [1.0, 1.0, 1.0])


# ── one-way reactions ─────────────────────────────────────────

def test_one_way_arrow_has_no_backward_term():
    p = parse_reaction("2 A + B -> C")
    assert not p.reversible
    np.testing.assert_array_equal(p.stoichiometry, [-2.0, -1.0, 1.0])
    np.testing.assert_array_equal(p.exponents_fwd, [2.0, 1.0, 0.0])
    np.testing.assert_array_equal(p.exponents_bwd, [0.0, 0.0, 0.0])


def test_reversible_arrows_stay_reversible():
    for arrow in ["<->", "<=>", "<==>"]:
        assert parse_reaction(f"A {arrow} B").reversible


def test_anion_before_a_one_way_arrow():
    # The '-' of a charge must not be read as part of the arrow.
    assert parse_reaction("Ac- -> X").species_names == ["Ac-", "X"]
    assert parse_reaction("Ac-->X").species_names == ["Ac-", "X"]


def test_two_arrows_are_rejected():
    with pytest.raises(ValueError, match="Expected exactly one"):
        parse_reaction("A -> B -> C")


def test_one_way_reaction_in_the_matrix_has_no_backward_exponents():
    _, S, E_fwd, E_bwd = build_stoichiometry_matrix(["A <-> B", "B -> C"])
    np.testing.assert_array_equal(E_bwd[:, 0], [0.0, 1.0, 0.0])
    np.testing.assert_array_equal(E_bwd[:, 1], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(S[:, 1], [0.0, -1.0, 1.0])
