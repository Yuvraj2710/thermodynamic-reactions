import numpy as np
import pytest

from reactions.activity import (
    ActivityCoefficientCustom,
    ActivityCoefficientDavies,
    ActivityCoefficientDebyeHuckel,
    ActivityCoefficientIdeal,
)
from reactions.core import AuxiliaryState, State
from reactions.ionic_strength import (
    IonicStrengthBackground,
    IonicStrengthFixed,
    IonicStrengthIdeal,
)


def _state_aux(I, T=298.15, n=1):
    state = State(c=np.full(n, 1e-4), T=T)
    aux = AuxiliaryState(I=I, c_ref=np.full(n, 1000.0), gamma=np.ones(n))
    return state, aux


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


def test_debye_huckel_and_davies_agree_at_low_ionic_strength():
    dh = ActivityCoefficientDebyeHuckel(a_ion=3.0e-10)
    dav = ActivityCoefficientDavies()
    state, aux = _state_aux(I=1.0)
    g_dh = float(dh.activity(state, aux, np.array([+1.0]))[0])
    g_dav = float(dav.activity(state, aux, np.array([+1.0]))[0])
    assert g_dh == pytest.approx(g_dav, abs=0.01)


def test_custom_activity_model():
    model = ActivityCoefficientCustom(lambda s, a, z: np.array([1.0, 0.7]))
    state, aux = _state_aux(I=150.0, n=2)
    np.testing.assert_allclose(model.activity(state, aux, np.array([0.0, 0.0])), [1.0, 0.7])
