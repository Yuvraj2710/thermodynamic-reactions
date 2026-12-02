"""Rate laws scaled by a modulator, such as a pH-dependent enzyme."""

import numpy as np
import pytest

import reactions as rx


def bell(pH, pKa1=5.5, pKa2=8.5):
    return 1.0 / (1.0 + 10.0 ** (pKa1 - pH) + 10.0 ** (pH - pKa2))


def enzyme_model(rate=None, **kw):
    rate = rate or rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S")
    return rx.ReactionModel(
        [rx.Component("S"), rx.Component("P"), rx.Component("H+", charge=+1)],
        [rx.EnzymaticReaction("S -> P", rate=rate)], **kw)


def at(model, concentrations):
    state = model.make_state(concentrations)
    return state, model.make_aux(state)


@pytest.mark.parametrize("pH, expected", [(4.0, 0.0306534), (7.0, 0.940517), (9.0, 0.240235)])
def test_documented_bell_active_fractions(pH, expected):
    # Documented for pKa 5.5 and 8.5: about 0.03 at pH 4, about 1 at pH 7, 0.24 at pH 9.
    model = enzyme_model()
    state, aux = at(model, {"S": 1.0, "H+": 10.0**-pH * 1000.0})
    factor = rx.BellModulator(pKa1=5.5, pKa2=8.5).factor(state, aux, model.species_index)
    assert factor == pytest.approx(expected, rel=1e-4)


def test_bell_reads_the_proton_activity():
    # With Davies at 150 mol/m3, gamma(H+) is about 0.76, so the same proton
    # concentration is a higher pH, and the active fraction follows the activity.
    c = {"S": 1.0, "H+": 10.0**-7.0 * 1000.0}
    ideal = enzyme_model()
    davies = enzyme_model(ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                          activity_coefficient=rx.ActivityCoefficientDavies())
    modulator = rx.BellModulator(5.5, 8.5)

    state, aux = at(davies, c)
    pH_activity = -np.log10(aux.gamma[2] * state.c[2] / 1000.0)
    factor = modulator.factor(state, aux, davies.species_index)
    assert factor == pytest.approx(bell(pH_activity), rel=1e-10)
    assert factor != pytest.approx(modulator.factor(*at(ideal, c), ideal.species_index), rel=1e-3)


def test_modulated_rate_scales_its_base_rate():
    model = enzyme_model()
    state, aux = at(model, {"S": 50.0, "H+": 1e-4})
    base = rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S")
    modulator = rx.BellModulator(5.5, 8.5)
    idx = model.species_index
    expected = modulator.factor(state, aux, idx) * base.rate(state, aux, idx)
    assert rx.ModulatedRate(base, modulator).rate(state, aux, idx) == pytest.approx(expected)


def test_no_protons_means_no_activity():
    model = enzyme_model()
    state, aux = at(model, {"S": 1.0, "H+": 0.0})
    assert rx.BellModulator(5.5, 8.5).factor(state, aux, model.species_index) == 0.0


@pytest.mark.parametrize("pH", [4.0, 7.0, 9.0])
def test_documented_ph_dependent_enzyme(pH):
    # Docs: S0 = 600 mol/m3 with the pH held by a pH-stat for 3000 s. A
    # Michaelis-Menten rate scaled by the active fraction f integrates to
    #   S0 - S + Km ln(S0 / S) = f Vmax t.
    rate = rx.ModulatedRate(rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S"),
                            rx.BellModulator(5.5, 8.5))
    model = enzyme_model(rate)
    c_h = 10.0**-pH * 1000.0
    sol = rx.simulate(model, c0={"S": 600.0, "H+": c_h}, t_span=(0.0, 3000.0),
                      prescribed={"H+": c_h})
    s = sol.y[0, -1]
    assert 600.0 - s + 200.0 * np.log(600.0 / s) == pytest.approx(bell(pH) * 3000.0, rel=1e-5)


def test_substrate_depletes_fastest_near_the_optimum():
    # Docs: fast at pH 7, barely at pH 4.
    rate = rx.ModulatedRate(rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S"),
                            rx.BellModulator(5.5, 8.5))
    model = enzyme_model(rate)
    remaining = {}
    for pH in (4.0, 7.0, 9.0):
        c_h = 10.0**-pH * 1000.0
        sol = rx.simulate(model, c0={"S": 600.0, "H+": c_h}, t_span=(0.0, 3000.0),
                          prescribed={"H+": c_h})
        remaining[pH] = sol.y[0, -1]
    assert remaining[7.0] < 1.0 < remaining[9.0] < remaining[4.0]
    assert remaining[4.0] > 500.0
