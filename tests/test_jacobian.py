"""ReactionModel.jacobian against finite differences of ReactionModel.residual.

Each case is a model at a state off equilibrium, so every term contributes. The
reference uses central differences with a step relative to each concentration,
accurate to about 1e-9, well inside the tolerance.
"""

import numpy as np
import pytest

import reactions as rx
from reactions import common


def fd_jacobian(model, c, T, prescribed=None):
    c = np.asarray(c, dtype=float)
    columns = []
    for k in range(c.size):
        h = 1e-6 * c[k]
        up, down = c.copy(), c.copy()
        up[k] += h
        down[k] -= h
        columns.append((model.residual(up, None, T, prescribed)
                        - model.residual(down, None, T, prescribed)) / (2.0 * h))
    return np.column_stack(columns)


def assert_matches_fd(model, c, T=298.15, prescribed=None):
    c = np.asarray(c, dtype=float)
    jac = model.jacobian(c, None, T, prescribed)
    reference = fd_jacobian(model, c, T, prescribed)
    scale = np.max(np.abs(reference))
    np.testing.assert_allclose(jac, reference, rtol=1e-6, atol=1e-9 * scale)
    return jac


def water_epsilon_r(T):
    t = T - 273.15
    return 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3


def thermo(stoichiometry, K, mode="kinetic", kf=1.0):
    kw = {"rate_constant": rx.RateConstantFixed(kf)} if mode == "kinetic" else {}
    return rx.ThermodynamicReaction(stoichiometry, mode=mode,
                                    equilibrium_constant=rx.EquilibriumConstant(K), **kw)


def neutral_and_anion(**kw):
    return rx.ReactionModel([rx.Component("A", charge=0), rx.Component("B-", charge=-1)], **kw)


# ── the documentation's own Jacobian checks ───────────────────

def test_documented_check_mass_action():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")],
                             [rx.MassActionReaction("A <-> B", kf=2.0, kr=0.5)])
    assert_matches_fd(model, [1.0, 0.5])


def test_documented_check_thermodynamic_kinetic():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")],
                             [thermo("A <-> B", 4.0, kf=2.0)])
    assert_matches_fd(model, [500.0, 200.0])


def test_documented_check_acetic_acid_equilibrium():
    # The documentation's own check reports a mismatch of 1.14e3 on this case;
    # the trace H+ and OH- rows, with derivatives near 1/c ~ 1e4, are the hard part.
    model = rx.ReactionModel(
        [common.acetic_acid, common.H_plus, common.OH_minus, rx.Component("H2O")],
        [*common.acetic_acid_equilibria(),
         rx.ThermodynamicReaction("H2O <-> H+ + OH-", mode="equil",
                                  equilibrium_constant=rx.EquilibriumConstant(1e-14))],
    )
    assert_matches_fd(model, [10.0, 90.0, 6.3e-5, 1.6e-4, 1000.0])


# ── activity coupling through the ionic strength ──────────────

def test_davies_coupling_in_a_kinetic_row():
    model = neutral_and_anion(reactions=[thermo("A <-> B-", 2.0)],
                              ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                              activity_coefficient=rx.ActivityCoefficientDavies())
    assert_matches_fd(model, [300.0, 700.0])


def test_davies_coupling_in_an_equilibrium_row():
    model = neutral_and_anion(reactions=[thermo("A <-> B-", 2.0, mode="equil")],
                              ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                              activity_coefficient=rx.ActivityCoefficientDavies())
    assert_matches_fd(model, [300.0, 700.0])


def test_debye_huckel_with_temperature_dependent_coefficients():
    model = neutral_and_anion(
        reactions=[thermo("A <-> B-", 2.0)],
        activity_coefficient=rx.ActivityCoefficientDebyeHuckel(epsilon_r=water_epsilon_r),
    )
    assert_matches_fd(model, [300.0, 70.0], T=310.0)


def test_fixed_ionic_strength_has_no_coupling():
    model = neutral_and_anion(reactions=[thermo("A <-> B-", 2.0)],
                              ionic_strength=rx.IonicStrengthFixed(I=150.0),
                              activity_coefficient=rx.ActivityCoefficientDavies())
    assert_matches_fd(model, [300.0, 700.0])


def test_the_coupling_term_matters_in_these_cases():
    # Dropping d ln(gamma)/dc must break the match, or the cases above would not
    # be testing the coupling at all.
    model = neutral_and_anion(reactions=[thermo("A <-> B-", 2.0)],
                              ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                              activity_coefficient=rx.ActivityCoefficientDavies())
    c = np.array([300.0, 700.0])
    model._dlngamma_dc = lambda state, aux: np.zeros((2, 2))
    reference = fd_jacobian(model, c, 298.15)
    assert not np.allclose(model.jacobian(c, None, 298.15), reference, rtol=1e-6)


# ── SIT: coupling through the interaction sum as well ─────────

NA, K, CL = (rx.Component("Na+", charge=+1), rx.Component("K+", charge=+1),
             rx.Component("Cl-", charge=-1))
ACETATE_IN_2M_SALT = [30.0, 70.0, 0.02, 2000.0, 1930.0]


def acetate_in_salt(mode):
    return rx.ReactionModel([common.acetic_acid, common.H_plus, NA, CL],
                            [thermo("HAc <-> Ac- + H+", 10**-4.756, mode=mode, kf=50.0)],
                            activity_coefficient=rx.ActivityCoefficientSIT(common.SIT_EPSILON))


@pytest.mark.parametrize("mode", ["kinetic", "equil"])
def test_sit_coupling_in_a_row(mode):
    assert_matches_fd(acetate_in_salt(mode), ACETATE_IN_2M_SALT)


def test_phosphate_cascade_with_sit_in_potassium_chloride():
    model = rx.ReactionModel([common.phosphate, common.H_plus, K, CL], common.phosphate_equilibria(),
                             activity_coefficient=rx.ActivityCoefficientSIT(common.SIT_EPSILON))
    assert_matches_fd(model, [1e-3, 50.0, 50.0, 1e-3, 6.3e-5, 1200.0, 1000.0])


def test_the_interaction_term_matters():
    # Ac- moves with Na+, and H+ with Cl-, directly and not only through the ionic
    # strength, so leaving out ∂ln γ/∂c at fixed I must break the match.
    model = acetate_in_salt("kinetic")
    c = np.array(ACETATE_IN_2M_SALT)
    reference = fd_jacobian(model, c, 298.15)
    model.activity_model.dlngamma_dc_at_fixed_I = lambda state, aux, charges: None
    assert not np.allclose(model.jacobian(c, None, 298.15), reference, rtol=1e-6)


def test_multivalent_higher_order_reaction():
    # 2 A- <-> B-2 exercises exponents above one and z^2 = 4 in the coupling.
    model = rx.ReactionModel(
        [rx.Component("A-", charge=-1), rx.Component("B-2", charge=-2)],
        [thermo("2 A- <-> B-2", 2.0)],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientDavies(),
    )
    assert_matches_fd(model, [300.0, 350.0])


def test_phosphate_cascade_with_davies():
    model = rx.ReactionModel([common.phosphate, common.H_plus], common.phosphate_equilibria(),
                             ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                             activity_coefficient=rx.ActivityCoefficientDavies())
    assert_matches_fd(model, [1e-3, 50.0, 50.0, 1e-3, 6.3e-5])


# ── other rate laws ───────────────────────────────────────────

def test_mass_action_with_empirical_exponents():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")], [rx.MassActionReaction(
        "A <-> B", kf=2.0, kr=0.5,
        exponent_fwd=np.array([2.0, 0.0]), exponent_bwd=np.array([0.0, 1.0]))])
    assert_matches_fd(model, [30.0, 70.0])


@pytest.mark.parametrize("rate", [
    rx.MichaelisMenten(Vmax=10.0, Km=5.0, substrate="S"),
    rx.HillRate(Vmax=10.0, Km=5.0, n=2.5, substrate="S"),
])
def test_saturation_rate_laws(rate):
    model = rx.ReactionModel([rx.Component("S"), rx.Component("P")],
                             [rx.EnzymaticReaction("S -> P", rate=rate)])
    assert_matches_fd(model, [3.0, 4.0])


# ── user-supplied functions, differenced numerically ──────────

def test_custom_rate_falls_back_to_differences():
    rate = rx.CustomRate(lambda s, a, idx: 0.3 * s.c[idx["A"]] ** 1.5 - 0.1 * s.c[idx["B"]])
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")],
                             [rx.CustomReaction("A <-> B", rate=rate)])
    assert_matches_fd(model, [20.0, 30.0])


def test_custom_equilibrium_row_falls_back_to_differences():
    rate = rx.CustomRate(lambda s, a, idx: 2.0 * s.c[idx["A"]] - 0.5 * s.c[idx["B"]])
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")],
                             [rx.CustomReaction("A <-> B", rate=rate, mode="equil")])
    assert_matches_fd(model, [300.0, 700.0])


def test_custom_activity_model_falls_back_to_differences():
    model = neutral_and_anion(
        reactions=[thermo("A <-> B-", 2.0)],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientCustom(
            lambda s, a, z: np.exp(-0.002 * a.I * z**2)),
    )
    assert_matches_fd(model, [300.0, 700.0])


# ── structure ─────────────────────────────────────────────────

def test_prescribed_rows_are_zero():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")],
                             [thermo("A <-> B", 4.0, kf=2.0)])
    jac = assert_matches_fd(model, [500.0, 200.0], prescribed={0})
    np.testing.assert_array_equal(jac[0], [0.0, 0.0])


def test_equilibrium_rows_replace_kinetic_rows_in_a_mixed_model():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B"), rx.Component("C")],
                             [thermo("A <-> B", 2.0), thermo("B <-> C", 3.0, mode="equil")])
    assert_matches_fd(model, [0.5, 0.2, 0.3])


def test_c_dot_does_not_enter():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")],
                             [thermo("A <-> B", 4.0, kf=2.0)])
    c = np.array([500.0, 200.0])
    np.testing.assert_array_equal(model.jacobian(c, np.array([3.0, -7.0]), 298.15),
                                  model.jacobian(c, None, 298.15))


def test_modulated_rate_falls_back_to_differences():
    # The modulator reads the proton activity, which moves with the ionic strength.
    rate = rx.ModulatedRate(rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S"),
                            rx.BellModulator(5.5, 8.5))
    model = rx.ReactionModel(
        [rx.Component("S"), rx.Component("P"), rx.Component("H+", charge=+1)],
        [rx.EnzymaticReaction("S -> P", rate=rate)],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientDavies(),
    )
    assert_matches_fd(model, [50.0, 10.0, 1e-4])
