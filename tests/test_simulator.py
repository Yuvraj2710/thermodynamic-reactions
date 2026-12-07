import functools

import numpy as np
import pytest

from reactions.activity import (
    ActivityCoefficientCustom,
    ActivityCoefficientDavies,
    ActivityCoefficientDebyeHuckel,
    ActivityCoefficientIdeal,
    ActivityCoefficientSIT,
)
from reactions import common
from reactions.activity import water_relative_permittivity
from reactions.simulator import to_simulator_reaction
from reactions.core import Component
from reactions.equilibrium import EquilibriumConstant, EquilibriumConstantVantHoff
from reactions.ionic_strength import (
    IonicStrengthBackground,
    IonicStrengthFixed,
    IonicStrengthIdeal,
)
from reactions.rate_constants import RateConstantArrhenius, RateConstantFixed
from reactions.rate_laws import CustomRate, MichaelisMenten
from reactions.reactions import (
    CustomReaction,
    EnzymaticReaction,
    MassActionReaction,
    ReactionModel,
    ThermodynamicReaction,
)


def _kinetic_model(extra=(), **kwargs):
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="kinetic",
        equilibrium_constant=EquilibriumConstant(4.0),
        rate_constant=RateConstantFixed(2000.0),
    )
    return ReactionModel([A, B, *extra], [rxn], **kwargs)


def test_exports_the_expected_field_set():
    config = to_simulator_reaction(_kinetic_model())
    assert config["TYPE"] == "THERMODYNAMIC_REACTION"
    for field in ("THERMO_STOICHIOMETRY", "THERMO_EXPONENTS_FWD", "THERMO_EXPONENTS_BWD",
                  "THERMO_KFWD", "THERMO_KEQ", "THERMO_CHARGE", "THERMO_CREF",
                  "THERMO_ACTIVITY_MODEL", "THERMO_IONIC_STRENGTH_BG", "IS_KINETIC"):
        assert field in config


def test_stoichiometry_is_flattened_component_major():
    # The solver reads the matrix row-major with one row per component and one
    # column per reaction, so A <-> B then B <-> C gives [-1, 0, 1, -1, 0, 1].
    A, B, C = Component("A"), Component("B"), Component("C")
    model = ReactionModel([A, B, C], [
        MassActionReaction("A <-> B", kf=1.0, kr=1.0),
        MassActionReaction("B <-> C", kf=1.0, kr=1.0),
    ])
    config = to_simulator_reaction(model)
    assert config["THERMO_STOICHIOMETRY"] == [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0]
    assert len(config["THERMO_KFWD"]) == 2


def test_values_are_plain_python_floats():
    # A writer that rejects numpy scalars must still be able to serialise this.
    config = to_simulator_reaction(_kinetic_model())
    for field in ("THERMO_STOICHIOMETRY", "THERMO_KFWD", "THERMO_KEQ", "THERMO_CREF"):
        assert all(type(v) is float for v in config[field])
    assert type(config["THERMO_TEMPERATURE"]) is float


def test_temperature_dependence_is_evaluated_at_the_operating_point():
    A, B = Component("A"), Component("B")
    K_model = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    kf_model = RateConstantArrhenius(A=1e6, Ea=20e3)
    model = ReactionModel([A, B], [ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=K_model, rate_constant=kf_model,
    )])

    at_320 = to_simulator_reaction(model, T=320.0)
    assert at_320["THERMO_KEQ"][0] == pytest.approx(K_model.K(320.0))
    assert at_320["THERMO_KFWD"][0] == pytest.approx(kf_model.kf(320.0))
    assert at_320["THERMO_TEMPERATURE"] == 320.0

    # a different temperature must produce different constants
    at_298 = to_simulator_reaction(model, T=298.15)
    assert at_298["THERMO_KEQ"][0] != pytest.approx(at_320["THERMO_KEQ"][0])


def test_equilibrium_mode_sets_is_kinetic_zero():
    A, B = Component("A"), Component("B")
    model = ReactionModel([A, B], [ThermodynamicReaction(
        "A <-> B", mode="equil", equilibrium_constant=EquilibriumConstant(4.0),
    )])
    config = to_simulator_reaction(model)
    assert config["IS_KINETIC"] == [0]
    assert config["THERMO_KEQ"][0] == pytest.approx(4.0)


def test_mixed_modes_map_per_reaction():
    A, B, C = Component("A"), Component("B"), Component("C")
    model = ReactionModel([A, B, C], [
        ThermodynamicReaction("A <-> B", mode="kinetic",
                              equilibrium_constant=EquilibriumConstant(2.0),
                              rate_constant=RateConstantFixed(0.05)),
        ThermodynamicReaction("B <-> C", mode="equil",
                              equilibrium_constant=EquilibriumConstant(3.0)),
    ])
    config = to_simulator_reaction(model)
    assert config["IS_KINETIC"] == [1, 0]


def test_mass_action_reaction_converts_to_an_equilibrium_constant():
    A, B = Component("A"), Component("B")
    model = ReactionModel([A, B], [MassActionReaction("A <-> B", kf=2.0, kr=0.5)])
    config = to_simulator_reaction(model)
    assert config["THERMO_KFWD"][0] == pytest.approx(2.0)
    assert config["THERMO_KEQ"][0] == pytest.approx(4.0)


def test_irreversible_mass_action_is_rejected_with_an_explanation():
    A, B = Component("A"), Component("B")
    model = ReactionModel([A, B], [MassActionReaction("A <-> B", kf=2.0, kr=0.0)])
    with pytest.raises(ValueError, match="MASS_ACTION_LAW"):
        to_simulator_reaction(model)


def test_enzymatic_reaction_is_rejected_with_an_explanation():
    S, P = Component("S"), Component("P")
    model = ReactionModel([S, P], [
        EnzymaticReaction("S <-> P", rate=MichaelisMenten(10.0, 5.0, "S")),
    ])
    with pytest.raises(NotImplementedError, match="MICHAELIS_MENTEN"):
        to_simulator_reaction(model)


# ── activity and ionic strength mapping ───────────────────────

def test_ideal_activity_maps_to_ideal():
    config = to_simulator_reaction(_kinetic_model(activity_coefficient=ActivityCoefficientIdeal()))
    assert config["THERMO_ACTIVITY_MODEL"] == "IDEAL"
    assert "THERMO_DH_A" not in config


def test_davies_exports_its_coefficient():
    config = to_simulator_reaction(_kinetic_model(activity_coefficient=ActivityCoefficientDavies()))
    assert config["THERMO_ACTIVITY_MODEL"] == "DAVIES"
    assert config["THERMO_DH_A"] == pytest.approx(0.509)


def test_davies_temperature_corrected_coefficient_is_exported():
    # With a temperature dependent permittivity the exported A must be the value
    # at the operating temperature, not the 25 degC default.
    model = _kinetic_model(
        activity_coefficient=ActivityCoefficientDavies(epsilon_r=lambda T: 60.0)
    )
    config = to_simulator_reaction(model, T=330.0)
    assert config["THERMO_DH_A"] != pytest.approx(0.509)
    assert config["THERMO_DH_A"] > 0.509  # lower permittivity raises A


@pytest.mark.parametrize("make", [ActivityCoefficientDavies, ActivityCoefficientDebyeHuckel,
                                  functools.partial(ActivityCoefficientSIT, {})],
                         ids=["Davies", "Debye-Hückel", "SIT"])
def test_a_solution_in_water_exports_its_coefficients_at_the_temperature(make):
    # The activity model takes the permittivity of common.water, so the exported
    # coefficients are those at the operating temperature without epsilon_r.
    def coefficients(model, T):
        config = to_simulator_reaction(model, T=T)
        return {key: value for key, value in config.items() if key.startswith("THERMO_DH_")}

    in_water = _kinetic_model(extra=[common.water], activity_coefficient=make())
    given = _kinetic_model(activity_coefficient=make(epsilon_r=water_relative_permittivity))
    for T in (298.15, 323.15):
        assert coefficients(in_water, T) == pytest.approx(coefficients(given, T), rel=1e-14)
    assert coefficients(in_water, 298.15)["THERMO_DH_A"] == pytest.approx(0.509, rel=1e-14)
    assert coefficients(in_water, 323.15)["THERMO_DH_A"] > 0.53


def test_debye_huckel_exports_a_b_and_ion_size():
    config = to_simulator_reaction(
        _kinetic_model(activity_coefficient=ActivityCoefficientDebyeHuckel(a_ion=4e-10))
    )
    assert config["THERMO_ACTIVITY_MODEL"] == "DEBYE_HUECKEL"
    assert config["THERMO_DH_B"] == pytest.approx(3.28e9)
    assert config["THERMO_DH_A_ION"] == pytest.approx(4e-10)


def test_sit_exports_its_interaction_matrix_in_component_order():
    salt = [Component("Na+", charge=+1), Component("Cl-", charge=-1)]
    model = _kinetic_model(extra=salt, activity_coefficient=ActivityCoefficientSIT(
        {("Cl-", "Na+"): 0.03, ("A", "Na+"): 0.01}, Ba=1.2))
    config = to_simulator_reaction(model)
    assert config["THERMO_ACTIVITY_MODEL"] == "SIT"
    assert config["THERMO_DH_A"] == pytest.approx(0.509)
    assert config["THERMO_SIT_BA"] == 1.2
    # A, B, Na+, Cl-, one row per component
    assert config["THERMO_SIT_EPSILON"] == [0.0, 0.0, 0.01, 0.0,
                                            0.0, 0.0, 0.0, 0.0,
                                            0.01, 0.0, 0.0, 0.03,
                                            0.0, 0.0, 0.03, 0.0]
    assert all(type(v) is float for v in config["THERMO_SIT_EPSILON"])


def test_custom_activity_model_is_rejected():
    model = _kinetic_model(
        activity_coefficient=ActivityCoefficientCustom(lambda s, a, z: np.ones(2))
    )
    with pytest.raises(NotImplementedError, match="custom activity model"):
        to_simulator_reaction(model)


def test_ideal_ionic_strength_exports_zero_background():
    config = to_simulator_reaction(_kinetic_model(ionic_strength=IonicStrengthIdeal()))
    assert config["THERMO_IONIC_STRENGTH_BG"] == 0.0


def test_background_ionic_strength_is_exported():
    config = to_simulator_reaction(_kinetic_model(ionic_strength=IonicStrengthBackground(I_bg=150.0)))
    assert config["THERMO_IONIC_STRENGTH_BG"] == pytest.approx(150.0)


def test_fixed_ionic_strength_is_rejected_with_an_explanation():
    model = _kinetic_model(ionic_strength=IonicStrengthFixed(I=150.0))
    with pytest.raises(NotImplementedError, match="IonicStrengthBackground"):
        to_simulator_reaction(model)


def test_charges_and_reference_concentrations_follow_species_order():
    HA = Component("HA", charge=0)
    A_minus = Component("A-", charge=-1)
    H = Component("H+", charge=+1)
    model = ReactionModel([HA, A_minus, H], [ThermodynamicReaction(
        "HA <-> A- + H+", mode="equil", equilibrium_constant=EquilibriumConstant(1e-7),
    )])
    config = to_simulator_reaction(model)
    assert config["THERMO_CHARGE"] == [0.0, -1.0, 1.0]
    assert config["THERMO_CREF"] == [1000.0, 1000.0, 1000.0]


def test_empty_model_is_rejected():
    with pytest.raises(ValueError, match="no reactions"):
        to_simulator_reaction(ReactionModel([Component("A")], []))


def test_custom_reaction_is_rejected_with_an_explanation():
    S, P = Component("S"), Component("P")
    model = ReactionModel([S, P], [
        CustomReaction("S -> P", rate=CustomRate(lambda s, a, idx: s.c[idx["S"]])),
    ])
    with pytest.raises(NotImplementedError, match="custom rate law"):
        to_simulator_reaction(model)
