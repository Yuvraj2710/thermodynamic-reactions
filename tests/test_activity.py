import functools
import warnings

import numpy as np
import pytest

from reactions import common
from reactions.activity import (
    EPSILON_R_25C,
    ActivityCoefficientCustom,
    ActivityCoefficientDavies,
    ActivityCoefficientDebyeHuckel,
    ActivityCoefficientIdeal,
    ActivityCoefficientSIT,
    water_relative_permittivity,
)
from reactions.core import AuxiliaryState, Component, Solvent, State
from reactions.ionic_strength import (
    IonicStrengthBackground,
    IonicStrengthFixed,
    IonicStrengthIdeal,
)
from reactions.reactions import ReactionModel


def _state_aux(I, T=298.15, n=1):
    state = State(c=np.full(n, 1e-4), T=T, species_names=[f"s{i}" for i in range(n)])
    aux = AuxiliaryState(I=I, c_ref=np.full(n, 1000.0), gamma=np.ones(n))
    return state, aux


SIT_NACL = functools.partial(ActivityCoefficientSIT, {("Na+", "Cl-"): 0.03})


# ── ionic strength ────────────────────────────────────────────

def test_ideal_ionic_strength():
    model = IonicStrengthIdeal()
    # 150 mol/m3 of a 1:1 salt -> I = 0.5*(150*1 + 150*1) = 150
    c = np.array([150.0, 150.0])
    z = np.array([+1.0, -1.0])
    assert model.compute(c, z) == pytest.approx(150.0)


def test_divalent_ion_scales_with_charge_squared():
    model = IonicStrengthIdeal()
    c = np.array([100.0, 200.0])
    z = np.array([+2.0, -1.0])
    # 0.5*(100*4 + 200*1) = 300
    assert model.compute(c, z) == pytest.approx(300.0)


def test_background_adds_offset():
    model = IonicStrengthBackground(I_bg=150.0)
    c = np.array([10.0, 10.0])
    z = np.array([+1.0, -1.0])
    assert model.compute(c, z) == pytest.approx(160.0)


def test_fixed_ignores_composition():
    model = IonicStrengthFixed(I=150.0)
    assert model.compute(np.array([999.0]), np.array([+1.0])) == pytest.approx(150.0)


# ── activity coefficients ─────────────────────────────────────

def test_ideal_gamma_is_unity():
    model = ActivityCoefficientIdeal()
    state, aux = _state_aux(I=150.0, n=3)
    np.testing.assert_allclose(model.activity(state, aux, np.array([0.0, 1.0, -2.0])), 1.0)


def test_davies_gamma_matches_documented_value():
    # Documented: gamma(H+) at I=150 mol/m3, 298.15 K = 0.7600
    model = ActivityCoefficientDavies()
    state, aux = _state_aux(I=150.0)
    gamma = model.activity(state, aux, np.array([+1.0]))
    assert float(gamma[0]) == pytest.approx(0.7600, abs=1e-4)


def test_davies_neutral_species_unaffected():
    model = ActivityCoefficientDavies()
    state, aux = _state_aux(I=150.0, n=2)
    gamma = model.activity(state, aux, np.array([0.0, +1.0]))
    assert float(gamma[0]) == pytest.approx(1.0)
    assert float(gamma[1]) < 1.0


def test_davies_scales_with_charge_squared():
    model = ActivityCoefficientDavies()
    state, aux = _state_aux(I=150.0, n=2)
    gamma = model.activity(state, aux, np.array([+1.0, +2.0]))
    # log gamma is proportional to z^2, so log(g2)/log(g1) == 4
    ratio = np.log10(gamma[1]) / np.log10(gamma[0])
    assert ratio == pytest.approx(4.0, rel=1e-9)


def test_davies_zero_ionic_strength_gives_unity():
    model = ActivityCoefficientDavies()
    state, aux = _state_aux(I=0.0)
    assert float(model.activity(state, aux, np.array([+1.0]))[0]) == pytest.approx(1.0)


def test_davies_temperature_dependence_via_epsilon_r():
    # Documented: with T-dependent A, gamma at 330 K = 0.7450 (vs 0.7600 fixed)
    def water_epsilon_r(T):
        # Standard correlation for water relative permittivity
        return 87.74 - 0.40008 * (T - 273.15) + 9.398e-4 * (T - 273.15) ** 2 \
            - 1.410e-6 * (T - 273.15) ** 3

    model = ActivityCoefficientDavies(epsilon_r=water_epsilon_r)
    state, aux = _state_aux(I=150.0, T=330.0)
    gamma = float(model.activity(state, aux, np.array([+1.0]))[0])
    # A rises with temperature, so gamma falls below the fixed-A value
    assert gamma < 0.7600


def test_davies_scalar_epsilon_r_override():
    model = ActivityCoefficientDavies(epsilon_r=33.0)
    state, aux = _state_aux(I=150.0)
    gamma = float(model.activity(state, aux, np.array([+1.0]))[0])
    # much lower permittivity -> much stronger non-ideality
    assert gamma < 0.5


def test_debye_huckel_gamma_below_unity():
    model = ActivityCoefficientDebyeHuckel(a_ion=3.0e-10)
    state, aux = _state_aux(I=50.0)
    gamma = float(model.activity(state, aux, np.array([+1.0]))[0])
    assert 0.0 < gamma < 1.0


def test_debye_huckel_warns_far_from_reference_temperature():
    model = ActivityCoefficientDebyeHuckel(a_ion=3.0e-10)
    state, aux = _state_aux(I=50.0, T=340.0)
    with pytest.warns(UserWarning, match="298.15 K"):
        model.activity(state, aux, np.array([+1.0]))


@pytest.mark.parametrize("make", [ActivityCoefficientDavies, SIT_NACL], ids=["Davies", "SIT"])
def test_davies_and_sit_warn_far_from_reference_temperature(make):
    model = make()
    state, aux = _state_aux(I=50.0, T=340.0)
    with pytest.warns(UserWarning, match="298.15 K"):
        model.activity(state, aux, np.array([+1.0]))


# ── the permittivity of the solvent ───────────────────────────

def _in_solvents(activity, *solvents):
    """The activity model a ReactionModel of protons in these solvents uses."""
    return ReactionModel([Component("H+", charge=+1), *solvents], [],
                         activity_coefficient=activity).activity_model


def _gamma(activity, T):
    state, aux = _state_aux(I=150.0, T=T, n=2)
    return activity.activity(state, aux, np.array([+1.0, -2.0]))


PERMITTIVITY_MODELS = pytest.mark.parametrize(
    "make", [ActivityCoefficientDavies, ActivityCoefficientDebyeHuckel, SIT_NACL],
    ids=["Davies", "Debye-Hückel", "SIT"])


@PERMITTIVITY_MODELS
def test_activity_models_take_the_permittivity_of_water(make):
    passed = make()
    used = _in_solvents(passed, common.water)
    given = make(epsilon_r=water_relative_permittivity)
    for T in (278.15, 323.15):
        assert _gamma(used, T) == pytest.approx(_gamma(given, T), rel=1e-14)
    assert passed.epsilon_r is None        # the model passed in is left as it was


def test_davies_a_in_water_rises_with_temperature():
    # A ∝ (ε_r T)^-1.5, and ε_r T falls from 23966 K at 0 °C to 22591 K at 50 °C.
    used = _in_solvents(ActivityCoefficientDavies(), common.water)
    assert [used.A_at(273.15 + t) for t in (0.0, 25.0, 50.0)] == pytest.approx(
        [0.4894, 0.509, 0.5347], abs=1e-4)


@PERMITTIVITY_MODELS
def test_in_water_the_coefficients_keep_their_25_c_values_at_25_c(make):
    # The defaults are water's at 25 °C, where its permittivity is 78.30.
    assert EPSILON_R_25C == pytest.approx(78.30, abs=5e-3)
    used = _in_solvents(make(), common.water)
    assert _gamma(used, 298.15) == pytest.approx(_gamma(make(), 298.15), rel=1e-14)


def test_in_water_davies_does_not_warn():
    used = _in_solvents(ActivityCoefficientDavies(), common.water)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _gamma(used, 340.0)


def test_an_activity_models_own_permittivity_comes_first():
    assert _in_solvents(ActivityCoefficientDavies(epsilon_r=60.0), common.water).epsilon_r == 60.0


def test_no_permittivity_without_a_single_solvent_that_has_one():
    # A mixture's permittivity is neither of its solvents', so it has to be given
    # as epsilon_r.
    cosolvent = Component("cosolvent", species=[
        Solvent("S", molar_mass=0.046, density=790.0, relative_permittivity=25.0)])
    plain_water = Component("water", species=[Solvent("H2O")])
    for solvents in ((), (common.water, cosolvent), (plain_water,)):
        assert _in_solvents(ActivityCoefficientDavies(), *solvents).epsilon_r is None


def test_models_without_a_permittivity_are_used_as_passed():
    for activity in (ActivityCoefficientIdeal(),
                     ActivityCoefficientCustom(lambda s, a, z: np.ones(len(s.c)))):
        assert _in_solvents(activity, common.water) is activity


def test_debye_huckel_and_davies_agree_at_low_ionic_strength():
    dh = ActivityCoefficientDebyeHuckel(a_ion=3.0e-10)
    dav = ActivityCoefficientDavies()
    state, aux = _state_aux(I=1.0)
    g_dh = float(dh.activity(state, aux, np.array([+1.0]))[0])
    g_dav = float(dav.activity(state, aux, np.array([+1.0]))[0])
    assert g_dh == pytest.approx(g_dav, abs=0.01)


# ── specific ion interaction theory ───────────────────────────

# Mean activity coefficients at 25 °C by molality [mol/kg], from Tables 4 and 16
# of Hamer and Wu, J. Phys. Chem. Ref. Data 1, 1047 (1972).
MEASURED_GAMMA_PM = {
    "NaCl": (("Na+", "Cl-"), {0.1: 0.779, 0.5: 0.681, 1.0: 0.657, 2.0: 0.668, 3.0: 0.714}),
    "HCl": (("H+", "Cl-"), {0.1: 0.797, 0.5: 0.759, 1.0: 0.811, 2.0: 1.009, 3.0: 1.316}),
}


def _salt_gamma(activity, cation, anion, molality):
    """γ± of a 1:1 salt, at c = 1000 m so that the model reads the molality itself."""
    model = ReactionModel([Component(cation, charge=+1), Component(anion, charge=-1)], [],
                          activity_coefficient=activity)
    gamma = model.make_aux(model.make_state(np.full(2, 1000.0 * molality), 298.15)).gamma
    return float(np.sqrt(gamma[0] * gamma[1]))


@pytest.mark.parametrize("salt", MEASURED_GAMMA_PM)
def test_sit_matches_measured_activity_coefficients_to_3_molal(salt):
    (cation, anion), measured = MEASURED_GAMMA_PM[salt]
    sit = ActivityCoefficientSIT(common.SIT_EPSILON)
    for molality, gamma in measured.items():
        assert np.log10(_salt_gamma(sit, cation, anion, molality)) == pytest.approx(
            np.log10(gamma), abs=0.01)


def test_documented_gamma_of_3_molal_sodium_chloride():
    # Measured 0.714: SIT gives 0.700 and Davies, past its range, 1.37.
    nacl = ("Na+", "Cl-", 3.0)
    assert _salt_gamma(ActivityCoefficientSIT(common.SIT_EPSILON), *nacl) == pytest.approx(
        0.700, abs=5e-4)
    assert _salt_gamma(ActivityCoefficientDavies(), *nacl) == pytest.approx(1.37, abs=5e-3)


def test_sit_a_in_water_follows_the_nea_table():
    # Table 2 of the NEA guideline TDB-2 (2013) gives 0.491, 0.509 and 0.534.
    used = _in_solvents(ActivityCoefficientSIT({}), common.water)
    assert [used.A_at(273.15 + t) for t in (0.0, 25.0, 50.0)] == pytest.approx(
        [0.491, 0.509, 0.534], abs=2e-3)


def test_sit_pairs_hold_in_either_order():
    either = [ActivityCoefficientSIT({pair: 0.03}) for pair in (("Na+", "Cl-"), ("Cl-", "Na+"))]
    assert _salt_gamma(either[0], "Na+", "Cl-", 2.0) == _salt_gamma(either[1], "Na+", "Cl-", 2.0)


def test_sit_refuses_a_pair_given_twice_with_two_values():
    with pytest.raises(ValueError, match="given twice"):
        ActivityCoefficientSIT({("Na+", "Cl-"): 0.03, ("Cl-", "Na+"): 0.05})


def test_sit_coefficients_stay_as_given():
    # The matrices built from them are kept, so they must not change underneath.
    sit = ActivityCoefficientSIT({("Na+", "Cl-"): 0.03})
    with pytest.raises(AttributeError):
        sit.epsilon = {("Na+", "Cl-"): 0.05}
    with pytest.raises(TypeError):
        sit.epsilon[("Cl-", "Na+")] = 0.05
    assert dict(sit.epsilon) == {("Cl-", "Na+"): 0.03}


def test_sit_skips_the_pairs_of_species_a_model_lacks():
    model = ReactionModel([Component("Na+", charge=+1), Component("Cl-", charge=-1)], [],
                          activity_coefficient=ActivityCoefficientSIT(common.SIT_EPSILON))
    np.testing.assert_array_equal(model.activity_model.epsilon_matrix(model.species_names),
                                  [[0.0, 0.03], [0.03, 0.0]])


def test_sit_refuses_a_pair_with_the_solvent():
    with pytest.raises(ValueError, match="H2O is a solvent"):
        _in_solvents(ActivityCoefficientSIT({("H+", "H2O"): 0.1}), common.water)


def test_sit_needs_a_state_that_names_its_species():
    state = State(c=np.full(2, 100.0), T=298.15)
    aux = AuxiliaryState(I=100.0, c_ref=np.full(2, 1000.0), gamma=np.ones(2))
    with pytest.raises(ValueError, match="names its species"):
        ActivityCoefficientSIT({}).activity(state, aux, np.array([+1.0, -1.0]))


def test_custom_activity_model():
    model = ActivityCoefficientCustom(lambda s, a, z: np.array([1.0, 0.7]))
    state, aux = _state_aux(I=150.0, n=2)
    np.testing.assert_allclose(model.activity(state, aux, np.array([0.0, 0.0])), [1.0, 0.7])
