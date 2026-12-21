import re

import numpy as np
import pytest

from reactions.core import Component
from reactions.equilibrium import (
    EquilibriumConstant,
    EquilibriumConstantCustom,
    EquilibriumConstantVantHoff,
    EquilibriumConstantVantHoffCp,
)
from reactions.rate_constants import RateConstantArrhenius, RateConstantFixed
from reactions.rate_laws import CustomRate, HillRate, MichaelisMenten
from reactions.reactions import (
    CustomReaction,
    EnzymaticReaction,
    MassActionReaction,
    ReactionModel,
    ThermodynamicReaction,
)


@pytest.fixture
def ab_components():
    return [Component("A"), Component("B")]


# ── mass action ───────────────────────────────────────────────

def test_mass_action_flux_sign_and_magnitude(ab_components):
    rxn = MassActionReaction("A <-> B", kf=2.0, kr=1.0)
    model = ReactionModel(ab_components, [rxn])
    state = model.make_state({"A": 10.0, "B": 4.0})
    aux = model.make_aux(state)
    # 2*10 - 1*4 = 16
    assert rxn.flux(state, aux, 298.15) == pytest.approx(16.0)


def test_mass_action_accepts_rate_constant_objects(ab_components):
    rxn = MassActionReaction(
        "A <-> B",
        kf=RateConstantArrhenius(A=1e4, Ea=10e3),
        kr=RateConstantFixed(1.0),
    )
    model = ReactionModel(ab_components, [rxn])
    state = model.make_state({"A": 1.0, "B": 0.0})
    aux = model.make_aux(state)
    hot = rxn.flux(state, aux, 350.0)
    cold = rxn.flux(state, aux, 300.0)
    assert hot > cold


def test_mass_action_equilibrium_gradient(ab_components):
    # The residual is Σ (e_bwd - e_fwd)_i ln c_i - ln(kf/kr). With the rate laws
    # kf c_A² and kr c_B the orders are -2 and 1, so the slope in c_k is order_k / c_k.
    rxn = MassActionReaction("A <-> B", kf=2.0, kr=0.5,
                             exponent_fwd=np.array([2.0, 0.0]), exponent_bwd=np.array([0.0, 1.0]))
    model = ReactionModel(ab_components, [rxn])

    def residual(c):
        state = model.make_state(np.asarray(c, dtype=float))
        return rxn.equilibrium_residual(state, model.make_aux(state), 298.15)

    def gradient(c):
        state = model.make_state(np.asarray(c, dtype=float))
        return rxn.equilibrium_residual_gradient(state, model.make_aux(state), 298.15,
                                                 np.zeros((2, 2)))

    assert gradient([3.0, 40.0]) == pytest.approx([-2.0 / 3.0, 1.0 / 40.0], rel=1e-15)
    h = 1e-6 * 3.0
    assert gradient([3.0, 40.0])[0] == pytest.approx(
        (residual([3.0 + h, 40.0]) - residual([3.0 - h, 40.0])) / (2.0 * h), rel=1e-8)
    # An absent species sits below the logarithm's floor, where the residual is flat.
    assert gradient([3.0, 0.0]) == pytest.approx([-2.0 / 3.0, 0.0], rel=1e-15)


# ── thermodynamic consistency ─────────────────────────────────

def test_thermodynamic_consistency_holds_across_temperatures(ab_components):
    # k_r = k_f / K(T) must hold at every temperature
    K_model = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    kf_model = RateConstantArrhenius(A=1e10, Ea=40e3)
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="kinetic",
        equilibrium_constant=K_model,
        rate_constant=kf_model,
    )
    model = ReactionModel(ab_components, [rxn])

    for T in (280.0, 298.15, 320.0, 350.0):
        K = K_model.K(T)
        # equilibrium composition for this K, total 1000
        c_A = 1000.0 / (1.0 + K)
        c_B = 1000.0 - c_A
        state = model.make_state({"A": c_A, "B": c_B}, T=T)
        aux = model.make_aux(state)
        assert rxn.flux(state, aux, T) == pytest.approx(0.0, abs=1e-9)


ABC = [Component("A"), Component("B"), Component("C")]


def _equil(stoichiometry, K):
    return ThermodynamicReaction(stoichiometry, mode="equil", equilibrium_constant=K)


def _kinetic(stoichiometry, K, kf=1.0):
    return ThermodynamicReaction(stoichiometry, mode="kinetic", equilibrium_constant=K,
                                 rate_constant=RateConstantFixed(kf))


@pytest.mark.parametrize("components, reactions, message", [
    # 2 · 3 · 1 = 6 around A -> B -> C -> A, so the reactions would turn the cycle
    # for ever and no equilibrium exists.
    (ABC, [_kinetic("A <-> B", EquilibriumConstant(2.0)),
           _kinetic("B <-> C", EquilibriumConstant(3.0)),
           _kinetic("C <-> A", EquilibriumConstant(1.0))],
     "'C <-> A' is -'A <-> B' - 'B <-> C', so its equilibrium constant follows: "
     "K = 0.166666666667 at 298.15 K, but it is 1."),
    # Two pathways of one reaction, such as with and without a catalyst, may
    # differ in k_f but not in K.
    (ABC[:2], [_kinetic("A <-> B", EquilibriumConstant(2.0)),
               _kinetic("A <-> B", EquilibriumConstant(2.5), kf=10.0)],
     "'A <-> B' is 'A <-> B', so its equilibrium constant follows: "
     "K = 2 at 298.15 K, but it is 2.5."),
    # A reaction that changes nothing combines none of the others, and has K = 1.
    (ABC[:1], [_kinetic("A <-> A", EquilibriumConstant(2.0))],
     "'A <-> A' changes no amount, so its equilibrium constant follows: "
     "K = 1 at 298.15 K, but it is 2."),
], ids=["cycle", "two pathways", "no change"])
def test_dependent_reactions_whose_constants_disagree_are_refused(components, reactions, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        ReactionModel(components, reactions)


def test_reaction_enthalpies_around_a_cycle_have_to_add_up():
    # Hess's law. The constants agree at 298.15 K, but the enthalpy of A <-> C is
    # 2 kJ/mol off the sum, so they would part as soon as the temperature moved.
    with pytest.raises(ValueError, match=re.escape(
            "so its reaction enthalpy follows: ΔrH = 15000 J/mol at 298.15 K, "
            "but it is 17000 J/mol.")):
        ReactionModel(ABC, [
            _equil("A <-> B", EquilibriumConstantVantHoff(-10e3, -20.0)),
            _equil("B <-> C", EquilibriumConstantVantHoff(25e3, 70.0)),
            _equil("A <-> C", EquilibriumConstantVantHoff(17e3, 50.0 + 2e3 / 298.15))])


def test_reaction_heat_capacities_around_a_cycle_have_to_add_up():
    # Constants and enthalpies agree at 298.15 K, but would part further away.
    with pytest.raises(ValueError, match=re.escape(
            "so its reaction heat capacity follows: ΔrCp = 30 J/(mol·K) at 298.15 K, "
            "but it is 40 J/(mol·K).")):
        ReactionModel(ABC, [
            _equil("A <-> B", EquilibriumConstantVantHoffCp(-10e3, -20.0, 50.0)),
            _equil("B <-> C", EquilibriumConstantVantHoffCp(25e3, 70.0, -20.0)),
            _equil("A <-> C", EquilibriumConstantVantHoffCp(15e3, 50.0, 40.0))])


_K_AB = EquilibriumConstantVantHoffCp(-10e3, -20.0, 50.0)
_K_BC = EquilibriumConstantVantHoffCp(25e3, 70.0, -20.0)


@pytest.mark.parametrize("components, reactions", [
    (ABC, [_equil("A <-> B", EquilibriumConstant(2.0)), _equil("B <-> C", EquilibriumConstant(3.0)),
           _equil("C <-> A", EquilibriumConstant(1.0 / 6.0))]),
    (ABC, [_equil("A <-> B", EquilibriumConstantVantHoff(-10e3, -20.0)),
           _equil("B <-> C", EquilibriumConstantVantHoff(25e3, 70.0)),
           _equil("A <-> C", EquilibriumConstantVantHoff(15e3, 50.0))]),
    (ABC, [_equil("A <-> B", _K_AB), _equil("B <-> C", _K_BC),
           _equil("A <-> C", EquilibriumConstantVantHoffCp(15e3, 50.0, 30.0))]),
    # Its enthalpy and heat capacity come from differences of K(T), and still agree.
    (ABC, [_equil("A <-> B", _K_AB), _equil("B <-> C", _K_BC),
           _equil("C <-> A", EquilibriumConstantCustom(lambda T: 1.0 / (_K_AB.K(T) * _K_BC.K(T))))]),
    (ABC, [_equil("2 A <-> B", EquilibriumConstant(4.0)), _equil("B <-> 2 C", EquilibriumConstant(9.0)),
           _equil("A <-> C", EquilibriumConstant(6.0))]),
    (ABC[:2], [_kinetic("A <-> B", EquilibriumConstant(2.0)),
               _kinetic("A <-> B", EquilibriumConstant(2.0), kf=10.0),
               _kinetic("B <-> A", EquilibriumConstant(0.5))]),
    # k_f and k_r of a mass-action reaction are independent by design.
    (ABC, [MassActionReaction("A <-> B", kf=2.0, kr=1.0), MassActionReaction("B <-> C", kf=3.0, kr=1.0),
           MassActionReaction("C <-> A", kf=1.0, kr=1.0)]),
], ids=["fixed", "van 't Hoff", "heat capacity", "custom", "multiples", "pathways",
        "mass action"])
def test_reactions_that_agree_around_a_cycle_are_accepted(components, reactions):
    ReactionModel(components, reactions)


def test_kinetic_mode_requires_rate_constant():
    with pytest.raises(ValueError, match="rate_constant is required"):
        ThermodynamicReaction(
            "A <-> B",
            mode="kinetic",
            equilibrium_constant=EquilibriumConstant(1.0),
        )


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="mode must be"):
        ThermodynamicReaction(
            "A <-> B",
            mode="bogus",
            equilibrium_constant=EquilibriumConstant(1.0),
        )


def test_equilibrium_residual_vanishes_at_equilibrium(ab_components):
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(4.0),
    )
    model = ReactionModel(ab_components, [rxn])
    state = model.make_state({"A": 200.0, "B": 800.0})
    aux = model.make_aux(state)
    assert rxn.equilibrium_residual(state, aux, 298.15) == pytest.approx(0.0, abs=1e-12)


# ── enzyme kinetics ───────────────────────────────────────────

def test_michaelis_menten_half_saturation():
    S = Component("S")
    P = Component("P")
    rate = MichaelisMenten(Vmax=10.0, Km=5.0, substrate="S")
    rxn = EnzymaticReaction("S <-> P", rate=rate)
    model = ReactionModel([S, P], [rxn])
    state = model.make_state({"S": 5.0, "P": 0.0})
    aux = model.make_aux(state)
    assert rxn.flux(state, aux, 298.15) == pytest.approx(5.0)


def test_michaelis_menten_saturates():
    S = Component("S")
    P = Component("P")
    rate = MichaelisMenten(Vmax=10.0, Km=5.0, substrate="S")
    rxn = EnzymaticReaction("S <-> P", rate=rate)
    model = ReactionModel([S, P], [rxn])
    state = model.make_state({"S": 1e6, "P": 0.0})
    aux = model.make_aux(state)
    assert rxn.flux(state, aux, 298.15) == pytest.approx(10.0, rel=1e-4)


def test_hill_rate_reduces_to_michaelis_menten_at_n_one():
    S = Component("S")
    P = Component("P")
    model_mm = ReactionModel(
        [S, P], [EnzymaticReaction("S <-> P", rate=MichaelisMenten(10.0, 5.0, "S"))]
    )
    model_hill = ReactionModel(
        [S, P], [EnzymaticReaction("S <-> P", rate=HillRate(10.0, 5.0, 1.0, "S"))]
    )
    state = model_mm.make_state({"S": 3.0, "P": 0.0})
    aux = model_mm.make_aux(state)
    mm = model_mm.reactions[0].flux(state, aux, 298.15)
    hill = model_hill.reactions[0].flux(state, aux, 298.15)
    assert hill == pytest.approx(mm)


def test_enzymatic_reaction_rejects_equilibrium_mode():
    S = Component("S")
    P = Component("P")
    rxn = EnzymaticReaction("S <-> P", rate=MichaelisMenten(10.0, 5.0, "S"))
    model = ReactionModel([S, P], [rxn])
    state = model.make_state({"S": 1.0, "P": 0.0})
    aux = model.make_aux(state)
    with pytest.raises(NotImplementedError):
        rxn.equilibrium_residual(state, aux, 298.15)


# ── ReactionModel assembly ────────────────────────────────────

def test_stoichiometry_matrix_assembly():
    A, B, C = Component("A"), Component("B"), Component("C")
    r1 = MassActionReaction("A <-> B", kf=1.0, kr=1.0)
    r2 = MassActionReaction("B <-> C", kf=1.0, kr=1.0)
    model = ReactionModel([A, B, C], [r1, r2])
    assert model.S.shape == (3, 2)
    np.testing.assert_allclose(model.S, [[-1.0, 0.0], [1.0, -1.0], [0.0, 1.0]])


def test_make_state_from_dict_maps_species_by_name():
    A, B = Component("A"), Component("B")
    model = ReactionModel([A, B], [MassActionReaction("A <-> B", kf=1.0, kr=1.0)])
    state = model.make_state({"B": 7.0})
    np.testing.assert_allclose(state.c, [0.0, 7.0])


def test_make_aux_computes_ionic_strength_and_gamma():
    na = Component("Na+", charge=+1)
    cl = Component("Cl-", charge=-1)
    rxn = MassActionReaction("Na+ <-> Cl-", kf=0.0, kr=0.0)
    model = ReactionModel([na, cl], [rxn])
    state = model.make_state({"Na+": 150.0, "Cl-": 150.0})
    aux = model.make_aux(state)
    assert aux.I == pytest.approx(150.0)
    np.testing.assert_allclose(aux.gamma, 1.0)  # ideal by default


def test_multi_species_component_flattens_into_species_list():
    from reactions.core import Solute

    phosphate = Component("phosphate", species=[
        Solute("H3PO4", charge=0),
        Solute("H2PO4-", charge=-1),
    ])
    h = Component("H+", charge=+1)
    rxn = ThermodynamicReaction(
        "H3PO4 <-> H2PO4- + H+",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(1e-3),
    )
    model = ReactionModel([phosphate, h], [rxn])
    assert model.species_names == ["H3PO4", "H2PO4-", "H+"]
    np.testing.assert_allclose(model.charges, [0.0, -1.0, 1.0])


def test_equilibrium_rows_match_each_reactions_own():
    # The rows of plain thermodynamic reactions are evaluated together; every
    # other reaction, and a subclass that redefines its residual, is asked for
    # its own. H3PO4 is absent, below the logarithm's floor.
    from reactions import common
    from reactions.activity import ActivityCoefficientDavies
    from reactions.equilibrium import pKa
    from reactions.reactions import _EquilibriumRows

    class Shifted(ThermodynamicReaction):
        def equilibrium_residual(self, state, aux, T):
            return super().equilibrium_residual(state, aux, T) - np.log(2.0)

    model = ReactionModel(
        [common.phosphate, common.H_plus, Component("X"), Component("Y")],
        [
            common.phosphate_equilibria()[0],
            ThermodynamicReaction("H2PO4- <-> HPO4-2 + H+", mode="kinetic",
                                  equilibrium_constant=pKa(7.198),
                                  rate_constant=RateConstantFixed(1e3)),
            Shifted("HPO4-2 <-> PO4-3 + H+", mode="equil", equilibrium_constant=pKa(12.35)),
            MassActionReaction("X <-> Y", kf=2.0, kr=0.5),
            CustomReaction("X <-> Y", mode="equil", rate=CustomRate(
                lambda s, a, idx: 2.0 * s.c[idx["X"]] - 0.5 * s.c[idx["Y"]])),
        ],
        activity_coefficient=ActivityCoefficientDavies(),
    )
    state = model.make_state({"H3PO4": 0.0, "H2PO4-": 40.0, "HPO4-2": 60.0, "PO4-3": 1e-3,
                              "H+": 1e-4, "X": 3.0, "Y": 7.0})
    aux = model.make_aux(state)
    dlngamma_dc = model._dlngamma_dc(state, aux)

    rows = _EquilibriumRows(model, list(range(5)), 298.15)
    values = rows.residuals(state, aux)
    gradients, exact = rows.gradients(state, aux, dlngamma_dc)

    assert list(rows.batched) == [True, True, False, False, False]
    for row, rxn in enumerate(model.reactions):
        assert values[row] == pytest.approx(rxn.equilibrium_residual(state, aux, 298.15),
                                            rel=1e-12, abs=1e-12)
        own = rxn.equilibrium_residual_gradient(state, aux, 298.15, dlngamma_dc)
        assert exact[row] == (own is not None)
        if own is not None:
            np.testing.assert_allclose(gradients[row], own, rtol=1e-12,
                                       atol=1e-15 * np.max(np.abs(own)))


def test_kinetic_fluxes_match_each_reactions_own():
    # Three or more kinetic reactions of one kind, thermodynamic or mass action,
    # are evaluated together; a subclass that redefines its flux, any other
    # reaction and an equilibrium one are not. The states take in an absent
    # species, under an order of 0.5 where the slope is infinite, and one an
    # integrator has left slightly negative.
    from reactions.activity import ActivityCoefficientDavies, water_relative_permittivity
    from reactions.ionic_strength import IonicStrengthBackground

    class Doubled(MassActionReaction):
        def flux(self, state, aux, T):
            return 2.0 * super().flux(state, aux, T)

    def kinetic(text, dS):
        return ThermodynamicReaction(text, mode="kinetic",
                                     equilibrium_constant=EquilibriumConstantVantHoff(dH=-2e4, dS=dS),
                                     rate_constant=RateConstantArrhenius(A=1e6, Ea=2e4))

    model = ReactionModel(
        [Component("A", charge=1), Component("B", charge=-1), Component("C"),
         Component("D", charge=2), Component("E")],
        [
            kinetic("A + B <-> C", -50.0),
            kinetic("C <-> D + 2 B", -60.0),
            kinetic("A <-> E", -55.0),
            MassActionReaction("A + B -> C", kf=0.3),
            MassActionReaction("C <-> E", kf=1.2, kr=0.4, exponent_fwd=np.array([0.5, 0.0]),
                               exponent_bwd=np.array([0.0, 1.5])),
            MassActionReaction("D <-> 2 E", kf=0.7, kr=0.2),
            Doubled("B <-> E", kf=1.0, kr=1.0),
            EnzymaticReaction("C -> D", rate=MichaelisMenten(Vmax=2.0, Km=5.0, substrate="C")),
            ThermodynamicReaction("A <-> D", mode="equil", equilibrium_constant=EquilibriumConstant(3.0)),
        ],
        ionic_strength=IonicStrengthBackground(I_bg=100.0),
        activity_coefficient=ActivityCoefficientDavies(epsilon_r=water_relative_permittivity),
    )
    assert [batch.rows for batch in model._kinetic.batches] == [[0, 1, 2], [3, 4, 5]]
    assert [row for row, _ in model._kinetic.others] == [6, 7]

    T = 310.0
    for c in ([40.0, 25.0, 10.0, 5.0, 60.0], [40.0, 25.0, 0.0, 5.0, 60.0],
              [40.0, 25.0, 10.0, 5.0, -1e-9]):
        state = model.make_state(np.array(c), T)
        aux = model.make_aux(state)
        dlngamma_dc = model._dlngamma_dc(state, aux)
        fluxes = model._kinetic.fluxes(state, aux, T)
        gradients, exact = model._kinetic.gradients(state, aux, T, dlngamma_dc)
        assert exact.all()
        own_fluxes = []
        for row, j in enumerate(model._kinetic.reactions):
            rxn = model.reactions[j]
            own_fluxes.append(rxn.flux(state, aux, T))
            assert fluxes[row] == pytest.approx(own_fluxes[-1], rel=1e-13, abs=1e-15)
            own = rxn.flux_gradient(state, aux, T, dlngamma_dc)
            np.testing.assert_allclose(gradients[row], own, rtol=1e-13,
                                       atol=1e-15 * np.max(np.abs(own[np.isfinite(own)])))
        if c[2] == 0.0:
            assert np.isinf(gradients[4, 2])   # C <-> E, with C to the power 0.5
        np.testing.assert_allclose(model.source_term(np.array(c), T),
                                   model.S[:, model._kinetic.reactions] @ own_fluxes,
                                   rtol=1e-13, atol=1e-12)


def test_a_kinetic_network_is_evaluated_without_asking_each_reaction(monkeypatch):
    # Ten mass-action reactions take their fluxes and gradients from one array
    # evaluation, so none is asked for its own.
    calls = []
    for method in ("flux", "flux_gradient"):
        def counted(self, *args, _own=getattr(MassActionReaction, method), _name=method):
            calls.append(_name)
            return _own(self, *args)
        monkeypatch.setattr(MassActionReaction, method, counted)

    model = ReactionModel([Component(f"X{i}") for i in range(11)],
                          [MassActionReaction(f"X{i} <-> X{i + 1}", kf=1.0, kr=0.5) for i in range(10)])
    c = np.linspace(1.0, 11.0, 11)
    source = model.source_term(c, 298.15)
    model.jacobian(c, None, 298.15)
    assert calls == []
    # X0 only reacts away and X10 only forms: 1·1 - 0.5·2 = 0 and 1·10 - 0.5·11 = 4.5.
    assert source[0] == pytest.approx(0.0, abs=1e-12)
    assert source[10] == pytest.approx(4.5)


def test_check_conservation_finds_isomerization_invariant(ab_components):
    rxn = MassActionReaction("A <-> B", kf=1.0, kr=1.0)
    model = ReactionModel(ab_components, [rxn])
    reports = model.check_conservation()
    # A + B is conserved -> exactly one invariant involving both species
    assert len(reports) == 1
    assert set(reports[0].components) == {"A", "B"}


# ── one-way reactions ─────────────────────────────────────────

def test_one_way_mass_action_has_no_backward_rate(ab_components):
    rxn = MassActionReaction("A -> B", kf=2.0)
    model = ReactionModel(ab_components, [rxn])
    state = model.make_state({"A": 10.0, "B": 999.0})
    aux = model.make_aux(state)
    assert not rxn.reversible
    assert rxn.flux(state, aux, 298.15) == pytest.approx(20.0)


def test_one_way_mass_action_rejects_a_backward_rate():
    with pytest.raises(ValueError, match="one-way"):
        MassActionReaction("A -> B", kf=2.0, kr=0.5)


def test_reversible_mass_action_needs_a_backward_rate():
    with pytest.raises(ValueError, match="needs kr"):
        MassActionReaction("A <-> B", kf=2.0)


def test_thermodynamic_reaction_cannot_be_one_way():
    # k_r = k_f / K makes it reversible by construction.
    with pytest.raises(ValueError, match="reversible by construction"):
        ThermodynamicReaction("A -> B", mode="kinetic",
                              equilibrium_constant=EquilibriumConstant(4.0),
                              rate_constant=RateConstantFixed(1.0))


# ── custom reactions ──────────────────────────────────────────

def _first_order(k):
    return CustomRate(lambda state, aux, idx: k * state.c[idx["A"]])


def test_custom_reaction_flux_is_its_rate(ab_components):
    rxn = CustomReaction("A -> B", rate=_first_order(0.5))
    model = ReactionModel(ab_components, [rxn])
    state = model.make_state({"A": 10.0, "B": 3.0})
    assert rxn.flux(state, model.make_aux(state), 298.15) == pytest.approx(5.0)


def test_custom_reaction_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="mode must be"):
        CustomReaction("A -> B", rate=_first_order(0.5), mode="fast")


def test_custom_equilibrium_residual_is_scale_free(ab_components):
    # The same rate law scaled by 1e9 must give the same residual: it measures
    # distance from rest in relative concentration, not in the rate's units.
    def net(scale):
        return CustomRate(lambda s, a, idx: scale * (2.0 * s.c[idx["A"]] - 0.5 * s.c[idx["B"]]))

    small = CustomReaction("A <-> B", rate=net(1.0), mode="equil")
    large = CustomReaction("A <-> B", rate=net(1e9), mode="equil")
    model = ReactionModel(ab_components, [small])
    state = model.make_state({"A": 300.0, "B": 700.0})
    aux = model.make_aux(state)
    model_large = ReactionModel(ab_components, [large])

    r_small = small.equilibrium_residual(state, aux, 298.15)
    r_large = large.equilibrium_residual(model_large.make_state({"A": 300.0, "B": 700.0}), aux, 298.15)
    assert r_large == pytest.approx(r_small, rel=1e-9)

    at_rest = model.make_state({"A": 200.0, "B": 800.0})
    assert small.equilibrium_residual(at_rest, model.make_aux(at_rest), 298.15) == pytest.approx(0.0, abs=1e-12)


# ── printed summaries ─────────────────────────────────────────

def test_documented_model_summary():
    # Documented: the phosphate model with water prints as
    # ReactionModel(4 components, 4 reactions, 7 dynamic species).
    from reactions import common
    model = ReactionModel(
        [common.phosphate, common.H_plus, common.OH_minus, common.water],
        [*common.phosphate_equilibria(), common.autoionization()],
    )
    assert repr(model) == "ReactionModel(4 components, 4 reactions, 7 dynamic species)"


def test_summary_uses_the_singular_for_one():
    model = ReactionModel([Component("A")], [MassActionReaction("A -> A", kf=1.0)])
    assert repr(model) == "ReactionModel(1 component, 1 reaction, 1 dynamic species)"


def test_reaction_prints_its_stoichiometry():
    rxn = ThermodynamicReaction("HAc <-> Ac- + H+", mode="equil",
                                equilibrium_constant=EquilibriumConstant(1.75e-5))
    assert repr(rxn) == "ThermodynamicReaction('HAc <-> Ac- + H+')"
    assert repr(MassActionReaction("A -> B", kf=1.0)) == "MassActionReaction('A -> B')"
