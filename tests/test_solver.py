import numpy as np
import pytest

from reactions.activity import ActivityCoefficientCustom, ActivityCoefficientDavies
from reactions.core import Component, Solute
from reactions.equilibrium import EquilibriumConstant, EquilibriumConstantVantHoff, pKa
from reactions.core import AuxiliaryState, State
from reactions.ionic_strength import IonicStrengthBackground, IonicStrengthFixed
from reactions.rate_constants import RateConstantFixed
from reactions.reactions import ReactionModel, ThermodynamicReaction
from reactions.solver import ConvergenceError, simulate, solve_equilibrium


@pytest.fixture
def ab_equilibrium_model():
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(4.0),
    )
    return ReactionModel([A, B], [rxn])


# ── equilibrium solver ────────────────────────────────────────

def test_documented_ab_equilibrium(ab_equilibrium_model):
    # Documented: K=4, c_tot=1000 -> c_A=200, c_B=800
    result = solve_equilibrium(ab_equilibrium_model, c0={"A": 500.0, "B": 500.0})
    assert result["A"] == pytest.approx(200.0, rel=1e-6)
    assert result["B"] == pytest.approx(800.0, rel=1e-6)


def test_equilibrium_satisfies_the_constant(ab_equilibrium_model):
    result = solve_equilibrium(ab_equilibrium_model, c0={"A": 500.0, "B": 500.0})
    assert result["B"] / result["A"] == pytest.approx(4.0, rel=1e-8)


def test_equilibrium_conserves_total_mass(ab_equilibrium_model):
    result = solve_equilibrium(ab_equilibrium_model, c0={"A": 300.0, "B": 700.0})
    assert result["A"] + result["B"] == pytest.approx(1000.0, rel=1e-8)


def test_equilibrium_independent_of_initial_guess(ab_equilibrium_model):
    a = solve_equilibrium(ab_equilibrium_model, c0={"A": 999.0, "B": 1.0})
    b = solve_equilibrium(ab_equilibrium_model, c0={"A": 1.0, "B": 999.0})
    assert a["A"] == pytest.approx(b["A"], rel=1e-6)
    assert a["B"] == pytest.approx(b["B"], rel=1e-6)


def test_documented_constant_gamma_shift():
    # Documented: K=4 with gamma_B=0.7 -> c_B/c_A = K/gamma_B = 5.7143
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(4.0),
    )
    custom = ActivityCoefficientCustom(lambda s, a, z: np.array([1.0, 0.7]))
    model = ReactionModel([A, B], [rxn], activity_coefficient=custom)
    result = solve_equilibrium(model, c0={"A": 500.0, "B": 500.0})
    assert result["B"] / result["A"] == pytest.approx(5.7143, rel=1e-4)


def test_temperature_shifts_equilibrium_per_vant_hoff():
    A, B = Component("A"), Component("B")
    K_model = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    rxn = ThermodynamicReaction("A <-> B", mode="equil", equilibrium_constant=K_model)
    model = ReactionModel([A, B], [rxn])

    for T in (298.15, 320.0):
        result = solve_equilibrium(model, c0={"A": 500.0, "B": 500.0}, T=T)
        assert result["B"] / result["A"] == pytest.approx(K_model.K(T), rel=1e-6)


def _monoprotic_model(ionic_strength, activity_coefficient, pKa_value=7.0):
    HA = Component("HA", charge=0)
    A_minus = Component("A-", charge=-1)
    H = Component("H+", charge=+1)
    rxn = ThermodynamicReaction(
        "HA <-> A- + H+",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(10.0**-pKa_value),
    )
    return ReactionModel(
        [HA, A_minus, H], [rxn],
        ionic_strength=ionic_strength,
        activity_coefficient=activity_coefficient,
    )


def test_documented_apparent_pka_shift_with_davies():
    # Documented: pKa 7.0 at I = 150 mol/m3 with Davies -> apparent pKa 6.762.
    # The apparent pKa is the pH at which the two forms are equally abundant.
    model = _monoprotic_model(IonicStrengthFixed(150.0), ActivityCoefficientDavies())
    result = solve_equilibrium(
        model,
        c0={"HA": 50.0, "A-": 50.0},
        prescribed={"H+": 10.0**-6.762 * 1000.0},
    )
    assert result["A-"] / result["HA"] == pytest.approx(1.0, abs=5e-3)


def test_apparent_pka_matches_the_analytic_activity_shift():
    # pKa_app = pKa + sum_i nu_i * log10(gamma_i); for HA <-> A- + H+ with a
    # neutral acid that is pKa + 2*log10(gamma_monovalent).
    davies = ActivityCoefficientDavies()
    state = State(c=np.array([1e-4]), T=298.15)
    aux = AuxiliaryState(I=150.0, c_ref=np.array([1000.0]), gamma=np.ones(1))
    gamma = float(davies.activity(state, aux, np.array([+1.0]))[0])
    pka_app = 7.0 + 2.0 * np.log10(gamma)

    model = _monoprotic_model(IonicStrengthFixed(150.0), davies)
    result = solve_equilibrium(
        model,
        c0={"HA": 50.0, "A-": 50.0},
        prescribed={"H+": 10.0**-pka_app * 1000.0},
    )
    assert result["A-"] / result["HA"] == pytest.approx(1.0, rel=1e-4)


def test_ideal_activity_gives_unshifted_pka():
    from reactions.activity import ActivityCoefficientIdeal

    model = _monoprotic_model(IonicStrengthFixed(150.0), ActivityCoefficientIdeal())
    result = solve_equilibrium(
        model,
        c0={"HA": 50.0, "A-": 50.0},
        prescribed={"H+": 10.0**-7.0 * 1000.0},
    )
    assert result["A-"] / result["HA"] == pytest.approx(1.0, rel=1e-6)


def test_background_ionic_strength_includes_species_contribution():
    # IonicStrengthBackground adds the dissolved species on top of I_bg, so a
    # charged buffer shifts its own apparent pKa further than I_bg alone would.
    davies = ActivityCoefficientDavies()
    fixed = _monoprotic_model(IonicStrengthFixed(150.0), davies)
    background = _monoprotic_model(IonicStrengthBackground(I_bg=150.0), davies)

    c0 = {"HA": 50.0, "A-": 50.0}
    presc = {"H+": 10.0**-6.762 * 1000.0}
    r_fixed = solve_equilibrium(fixed, c0=c0, prescribed=presc)
    r_bg = solve_equilibrium(background, c0=c0, prescribed=presc)

    assert r_bg["A-"] / r_bg["HA"] > r_fixed["A-"] / r_fixed["HA"]


def test_prescribed_species_is_held_fixed(ab_equilibrium_model):
    A, B = Component("A"), Component("B")
    H = Component("H+", charge=+1)
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(4.0),
    )
    model = ReactionModel([A, B, H], [rxn])
    result = solve_equilibrium(
        model, c0={"A": 500.0, "B": 500.0}, prescribed={"H+": 1e-4}
    )
    assert result["H+"] == pytest.approx(1e-4)


def test_missing_species_default_to_trace_amounts():
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="equil",
        equilibrium_constant=EquilibriumConstant(4.0),
    )
    model = ReactionModel([A, B], [rxn])
    # B omitted entirely from c0
    result = solve_equilibrium(model, c0={"A": 1000.0})
    assert result["B"] / result["A"] == pytest.approx(4.0, rel=1e-6)


def test_resolves_a_species_at_trace_level():
    # K = 1e-40 leaves B at about 1e-37 mol/m3, an activity of 1e-40. The
    # residual has to keep responding to B that far down, or Newton has no
    # direction in which to move it.
    A, B = Component("A"), Component("B")
    model = ReactionModel([A, B], [ThermodynamicReaction(
        "A <-> B", mode="equil", equilibrium_constant=EquilibriumConstant(1e-40),
    )])
    result = solve_equilibrium(model, c0={"A": 1000.0, "B": 0.0})
    # abs=0: approx's default absolute tolerance of 1e-12 would accept any
    # ratio below it, right or wrong.
    assert result["B"] / result["A"] == pytest.approx(1e-40, rel=1e-6, abs=0)
    assert result["A"] + result["B"] == pytest.approx(1000.0, rel=1e-12)


def test_unconverged_solve_raises_instead_of_returning(ab_equilibrium_model):
    # Running out of iterations must surface as an error, never as a result.
    with pytest.raises(ConvergenceError, match="did not converge"):
        solve_equilibrium(ab_equilibrium_model, c0={"A": 1000.0, "B": 0.0}, max_iter=0)


# ── kinetic solver ────────────────────────────────────────────

def test_kinetic_trajectory_reaches_equilibrium():
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="kinetic",
        equilibrium_constant=EquilibriumConstant(4.0),
        rate_constant=RateConstantFixed(2000.0),
    )
    model = ReactionModel([A, B], [rxn])
    sol = simulate(model, c0={"A": 1000.0, "B": 0.0}, t_span=(0.0, 10.0))
    assert sol.success
    assert sol.y[0, -1] == pytest.approx(200.0, rel=1e-4)
    assert sol.y[1, -1] == pytest.approx(800.0, rel=1e-4)


def test_kinetic_steady_state_matches_equilibrium_solver():
    A, B = Component("A"), Component("B")
    K = EquilibriumConstant(4.0)

    kinetic = ReactionModel([A, B], [ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=K, rate_constant=RateConstantFixed(2000.0),
    )])
    equil = ReactionModel([A, B], [ThermodynamicReaction(
        "A <-> B", mode="equil", equilibrium_constant=K,
    )])

    sol = simulate(kinetic, c0={"A": 1000.0, "B": 0.0}, t_span=(0.0, 10.0))
    eq = solve_equilibrium(equil, c0={"A": 1000.0, "B": 0.0})

    assert sol.y[0, -1] == pytest.approx(eq["A"], rel=1e-4)
    assert sol.y[1, -1] == pytest.approx(eq["B"], rel=1e-4)


def test_kinetic_conserves_mass_along_trajectory():
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="kinetic",
        equilibrium_constant=EquilibriumConstant(4.0),
        rate_constant=RateConstantFixed(2000.0),
    )
    model = ReactionModel([A, B], [rxn])
    sol = simulate(model, c0={"A": 1000.0, "B": 0.0}, t_span=(0.0, 10.0))
    totals = sol.y.sum(axis=0)
    np.testing.assert_allclose(totals, 1000.0, rtol=1e-6)


def _ramp_model(kf):
    A, B = Component("A"), Component("B")
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="kinetic",
        equilibrium_constant=EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
        rate_constant=RateConstantFixed(kf),
    )
    return ReactionModel([A, B], [rxn])


def test_callable_temperature_programme_tracks_final_temperature():
    # A fast reaction follows the moving equilibrium, so the end state is set
    # by K at the final temperature rather than the initial one.
    K_model = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    sol = simulate(
        _ramp_model(2e5),
        c0={"A": 1000.0, "B": 0.0},
        t_span=(0.0, 10.0),
        T=lambda t: 298.15 + 2.0 * t,
    )
    assert sol.success
    ratio = sol.y[1, -1] / sol.y[0, -1]
    assert ratio == pytest.approx(K_model.K(318.15), rel=1e-3)
    # and is clearly distinct from the initial-temperature equilibrium
    assert ratio != pytest.approx(K_model.K(298.15), rel=0.1)


def test_slower_reaction_lags_behind_the_moving_equilibrium():
    # The lag must shrink as the reaction gets faster relative to the ramp.
    K_target = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0).K(318.15)
    ramp = lambda t: 298.15 + 2.0 * t

    errors = []
    for kf in (2e2, 2e3, 2e4, 2e5):
        sol = simulate(_ramp_model(kf), c0={"A": 1000.0, "B": 0.0},
                       t_span=(0.0, 10.0), T=ramp)
        ratio = sol.y[1, -1] / sol.y[0, -1]
        errors.append(abs(ratio - K_target) / K_target)

    assert errors == sorted(errors, reverse=True)
    assert errors[0] > 0.1   # slowest clearly lags
    assert errors[-1] < 1e-2  # fastest effectively tracks


def test_prescribed_species_stays_constant_during_simulation():
    A, B = Component("A"), Component("B")
    H = Component("H+", charge=+1)
    rxn = ThermodynamicReaction(
        "A <-> B",
        mode="kinetic",
        equilibrium_constant=EquilibriumConstant(4.0),
        rate_constant=RateConstantFixed(2000.0),
    )
    model = ReactionModel([A, B, H], [rxn])
    sol = simulate(
        model,
        c0={"A": 1000.0, "B": 0.0, "H+": 1e-4},
        t_span=(0.0, 10.0),
        prescribed={"H+": 1e-4},
    )
    h_idx = model.species_index["H+"]
    np.testing.assert_allclose(sol.y[h_idx, :], 1e-4, rtol=1e-6)


# ── equilibrium reactions inside simulate ─────────────────────

def test_simulate_holds_an_equilibrium_reaction_throughout():
    # Documented: A <-> B kinetic feeding B <-> C at equilibrium. C has to form
    # alongside B, at c_B/c_C = 1/K = 1/3 at every output time.
    A, B, C = Component("A"), Component("B"), Component("C")
    model = ReactionModel([A, B, C], [
        ThermodynamicReaction("A <-> B", mode="kinetic",
                              equilibrium_constant=EquilibriumConstant(2.0),
                              rate_constant=RateConstantFixed(0.05)),
        ThermodynamicReaction("B <-> C", mode="equil",
                              equilibrium_constant=EquilibriumConstant(3.0)),
    ])
    sol = simulate(model, c0={"A": 1.0}, t_span=(0.0, 100.0))

    assert sol.success
    c_a, c_b, c_c = sol.y
    assert c_c[-1] > 1e-3
    np.testing.assert_allclose(c_b[1:] / c_c[1:], 1.0 / 3.0, rtol=1e-8)
    np.testing.assert_allclose(c_a + c_b + c_c, 1.0, rtol=1e-10)


def test_simulate_with_only_equilibrium_reactions_stays_at_equilibrium(ab_equilibrium_model):
    # With nothing kinetic the start is moved onto the equilibrium and stays.
    sol = simulate(ab_equilibrium_model, c0={"A": 1000.0}, t_span=(0.0, 10.0))
    np.testing.assert_allclose(sol.y[0], 200.0, rtol=1e-8)
    np.testing.assert_allclose(sol.y[1], 800.0, rtol=1e-8)


def test_equilibrium_follows_a_temperature_programme_without_lag():
    # A finite-rate reaction lags a temperature ramp; an equilibrium reaction
    # must sit at K(T(t)) at every output time.
    A, B = Component("A"), Component("B")
    K = EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    model = ReactionModel([A, B], [
        ThermodynamicReaction("A <-> B", mode="equil", equilibrium_constant=K),
    ])

    def ramp(t):
        return 298.15 + 2.185 * t          # 298.15 K to 320 K over 10 s

    sol = simulate(model, c0={"A": 1000.0}, t_span=(0.0, 10.0), T=ramp)

    expected = np.array([K.K(ramp(t)) for t in sol.t])
    np.testing.assert_allclose(sol.y[1] / sol.y[0], expected, rtol=1e-8)
    np.testing.assert_allclose(sol.y[0] + sol.y[1], 1000.0, rtol=1e-10)


def test_prescribed_species_with_an_equilibrium_inside_simulate():
    # The pH-stat pattern over time: H+ held at pH 5 fixes the acetate ratio
    # through its equilibrium, while the total acetate stays put.
    acetic = Component("acetic", species=[Solute("HAc", charge=0), Solute("Ac-", charge=-1)])
    model = ReactionModel([acetic, Component("H+", charge=+1)], [
        ThermodynamicReaction("HAc <-> Ac- + H+", mode="equil",
                              equilibrium_constant=pKa(4.756)),
    ])
    c_h = 10.0 ** -5.0 * 1000.0
    sol = simulate(model, c0={"HAc": 100.0}, t_span=(0.0, 10.0), prescribed={"H+": c_h})

    hac, ac, h = (sol.y[model.species_index[n]] for n in ("HAc", "Ac-", "H+"))
    np.testing.assert_allclose(ac / hac, 10.0 ** (5.0 - 4.756), rtol=1e-8)
    np.testing.assert_allclose(hac + ac, 100.0, rtol=1e-10)
    np.testing.assert_allclose(h, c_h, rtol=1e-12)
