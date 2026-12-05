"""pH sweeps, analytic speciation and buffer capacity."""

import numpy as np
import pytest

import reactions as rx
from reactions import common

LN10 = np.log(10.0)
PHOSPHATE_PKAS = [2.148, 7.198, 12.35]
PHOSPHATE = ["H3PO4", "H2PO4-", "HPO4-2", "PO4-3"]


def phosphate_model(**kw):
    return rx.ReactionModel([common.phosphate, common.H_plus], common.phosphate_equilibria(), **kw)


def acetate_with_water():
    return rx.ReactionModel(
        [common.acetic_acid, common.H_plus, common.OH_minus, common.water],
        [*common.acetic_acid_equilibria(), common.autoionization()],
    )


# ── analytic speciation ───────────────────────────────────────

def test_documented_phosphate_fractions():
    # Documented H3PO4 at 100 mol/m3 total: 1.3857 at pH 4.0, 0.0004 at 7.2, 0.0000 at 10.0.
    h3po4 = 100.0 * rx.speciation_fractions([4.0, 7.2, 10.0], PHOSPHATE_PKAS)[:, 0]
    np.testing.assert_allclose(h3po4, [1.3857, 0.0004, 0.0000], atol=5e-5)


def test_monoprotic_acid_is_half_dissociated_at_its_pka():
    np.testing.assert_allclose(rx.speciation_fractions(4.756, [4.756]), [[0.5, 0.5]])


def test_fractions_sum_to_one_and_have_one_column_per_form():
    fractions = rx.speciation_fractions(np.linspace(0.0, 14.0, 29), PHOSPHATE_PKAS)
    assert fractions.shape == (29, 4)
    np.testing.assert_allclose(fractions.sum(axis=1), 1.0)


# ── sweeps ────────────────────────────────────────────────────

def test_sweep_matches_analytic_speciation():
    # Documented: the numerical sweep reproduces the analytic fractions, error ~0.
    pH = np.linspace(3.0, 12.0, 37)
    c0 = {name: 25.0 for name in PHOSPHATE}
    sweep = rx.solve_equilibrium_sweep(phosphate_model(), pH, c0)
    expected = 100.0 * rx.speciation_fractions(pH, PHOSPHATE_PKAS)
    for j, name in enumerate(PHOSPHATE):
        np.testing.assert_allclose(sweep[name], expected[:, j], rtol=1e-8, atol=1e-12)


def test_sweep_result_reads_like_the_documentation():
    pH = np.array([6.0, 7.0, 8.0])
    sweep = rx.solve_equilibrium_sweep(phosphate_model(), pH, {name: 25.0 for name in PHOSPHATE})
    np.testing.assert_array_equal(sweep["c"].sel(species="HPO4-2").values, sweep["HPO4-2"])
    np.testing.assert_array_equal(sweep["pH"], pH)
    assert sweep.c.shape == (3, 5)


def test_sweep_holds_the_proton_activity_under_davies():
    # pH is -log10 a(H+), so with Davies the concentration must make up for gamma.
    model = phosphate_model(ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                            activity_coefficient=rx.ActivityCoefficientDavies())
    pH = np.linspace(5.0, 9.0, 9)
    sweep = rx.solve_equilibrium_sweep(model, pH, {name: 25.0 for name in PHOSPHATE})
    h = model.species_index["H+"]
    for row, target in zip(sweep.c, pH):
        gamma = model.make_aux(model.make_state(row)).gamma[h]
        assert gamma * row[h] / 1000.0 == pytest.approx(10.0**-target, rel=1e-10)
        assert sum(row[model.species_index[n]] for n in PHOSPHATE) == pytest.approx(100.0, rel=1e-10)


def _evaluations_per_point(model, pH, c0):
    """How many times a sweep evaluates the model's activities at each pH, on average."""
    calls = 0
    make_aux = model.make_aux

    def counted(state):
        nonlocal calls
        calls += 1
        return make_aux(state)

    model.make_aux = counted
    rx.solve_equilibrium_sweep(model, pH, c0)
    return calls / len(pH)


def test_an_activity_model_adds_no_loop_of_solves_to_a_sweep():
    # The proton activity is held inside the solve, so γ(H+) settles along with
    # the composition. Settling it in a loop of whole solves instead cost about
    # eight times as many evaluations per pH under Davies as in ideal solution.
    pH = np.linspace(5.0, 9.0, 9)
    c0 = {name: 25.0 for name in PHOSPHATE}
    ideal = _evaluations_per_point(phosphate_model(), pH, c0)
    davies = _evaluations_per_point(
        phosphate_model(ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                        activity_coefficient=rx.ActivityCoefficientDavies()), pH, c0)
    assert davies < 2.0 * ideal


def test_sweep_of_a_model_without_reactions_holds_the_activity():
    # With nothing to react, holding the activity still has to settle γ(H+)
    # against the ionic strength the protons themselves add.
    model = rx.ReactionModel([common.H_plus, rx.Component("Cl-", charge=-1)], [],
                             activity_coefficient=rx.ActivityCoefficientDavies())
    sweep = rx.solve_equilibrium_sweep(model, [1.0, 2.0], {"Cl-": 50.0})
    for row, target in zip(sweep.c, [1.0, 2.0]):
        gamma = model.make_aux(model.make_state(row)).gamma[0]
        assert gamma * row[0] / 1000.0 == pytest.approx(10.0**-target, rel=1e-10)
        assert row[1] == pytest.approx(50.0, rel=1e-12)


def test_sweep_needs_a_proton_species():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")], [
        rx.ThermodynamicReaction("A <-> B", mode="equil",
                                 equilibrium_constant=rx.EquilibriumConstant(2.0))])
    with pytest.raises(ValueError, match="H\\+"):
        rx.solve_equilibrium_sweep(model, [7.0], {"A": 1.0})


# ── buffer capacity ───────────────────────────────────────────

def test_monoprotic_buffer_capacity_matches_van_slyke():
    # beta = ln10 c alpha (1 - alpha) for a monoprotic acid, without the water term.
    pH = np.linspace(3.5, 6.0, 11)
    beta = rx.buffer_capacity(acetate_with_water(), {"acetic_acid": 100.0}, pH)
    alpha = rx.speciation_fractions(pH, [4.756])[:, 1]
    np.testing.assert_allclose(beta["acetic_acid"], LN10 * 100.0 * alpha * (1.0 - alpha), rtol=1e-5)


def test_water_term_is_free_protons_and_hydroxide():
    # The solvent is held at its pure concentration, so a(OH-) = Kw / a(H+).
    pH = np.array([3.0, 7.0, 11.0])
    beta = rx.buffer_capacity(acetate_with_water(), {"acetic_acid": 100.0}, pH)
    c_h = 1000.0 * 10.0**-pH
    c_oh = 1000.0 * 10.0 ** (pH - 14.0)
    np.testing.assert_allclose(beta["water"], LN10 * (c_h + c_oh), rtol=1e-5)


def test_documented_phosphate_peaks():
    # Documented: three equal peaks of ln10 c / 4 at the three pKa values.
    beta = rx.buffer_capacity(phosphate_model(), {"phosphate": 100.0}, PHOSPHATE_PKAS)
    np.testing.assert_allclose(beta["phosphate"], LN10 * 100.0 / 4.0, rtol=1e-3)


def test_davies_moves_the_middle_peak_to_lower_ph():
    # Documented: at 150 mM the pKa2 peak moves to lower pH, towards 6.72.
    model = phosphate_model(ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                            activity_coefficient=rx.ActivityCoefficientDavies())
    pH = np.linspace(6.0, 8.0, 201)
    beta = rx.buffer_capacity(model, {"phosphate": 100.0}, pH)["phosphate"]
    assert 6.6 < pH[np.argmax(beta)] < 6.9


def test_unknown_component_raises():
    with pytest.raises(ValueError, match="not a component"):
        rx.buffer_capacity(phosphate_model(), {"citrate": 50.0}, [7.0])
