import numpy as np
import pytest

from reactions.activity import ActivityCoefficientCustom, ActivityCoefficientDavies
from reactions.core import Component, Solute, Solvent
from reactions.equilibrium import EquilibriumConstant, EquilibriumConstantVantHoff, pKa
from reactions.core import AuxiliaryState, State
from reactions.ionic_strength import IonicStrengthBackground, IonicStrengthFixed
from reactions.rate_constants import RateConstantArrhenius, RateConstantFixed
from reactions.rate_laws import CustomRate, MichaelisMenten
from reactions.reactions import (
    CustomReaction,
    EnzymaticReaction,
    MassActionReaction,
    ReactionModel,
    ThermodynamicReaction,
)
import reactions.solver as solver_module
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


# One acid, base or salt dissolved in water: the acid system, what is dissolved
# [mol/m3], the pKa values, the charge of the fully protonated form and the net
# charge of the counter-ions [mol/L].
SINGLE_SOLUTES = {
    "acetic acid": ("acetic_acid", {"HAc": 100.0}, [4.756], 0, 0.0),
    "sodium acetate": ("acetic_acid", {"Ac-": 100.0, "Na+": 100.0}, [4.756], 0, 0.1),
    "KH2PO4": ("phosphate", {"H2PO4-": 25.0, "K+": 25.0}, [2.148, 7.198, 12.35], 0, 0.025),
    "phosphoric acid": ("phosphate", {"H3PO4": 10.0}, [2.148, 7.198, 12.35], 0, 0.0),
    "KH2 citrate": ("citric_acid", {"H2Cit-": 50.0, "K+": 50.0}, [3.128, 4.761, 6.396], 0, 0.05),
    "Tris base": ("tris", {"Tris": 50.0}, [8.072], +1, 0.0),
    "Tris hydrochloride": ("tris", {"TrisH+": 50.0, "Cl-": 50.0}, [8.072], +1, -0.05),
    "HEPES": ("hepes", {"HEPESH": 50.0}, [7.564], 0, 0.0),
}


def _single_solute(system, activity_coefficient=None):
    """The acid system with water and the counter-ions, solved for what is dissolved."""
    from reactions import common
    from reactions.formulation import Solution

    name, solutes = SINGLE_SOLUTES[system][:2]
    model = ReactionModel(
        [getattr(common, name), common.H_plus, common.OH_minus, common.water,
         Component("Na+", charge=+1), Component("K+", charge=+1), Component("Cl-", charge=-1)],
        [*getattr(common, f"{name}_equilibria")(), common.autoionization()],
        activity_coefficient=activity_coefficient,
    )
    solution = Solution(common.water, solutes=solutes)
    return model, solve_equilibrium(model, solution.c0, prescribed=solution.prescribed)


def _charge_balance_pH(pkas, total, charge_of_acid, counter_ions):
    """pH of an ideal solution of one acid system, from its charge balance alone."""
    from scipy.optimize import brentq

    K = 10.0 ** -np.asarray(pkas)

    def net_charge(pH):
        h = 10.0 ** -pH
        amounts = np.concatenate([[1.0], np.cumprod(K / h)])   # H_nA, H_(n-1)A, ...
        charges = charge_of_acid - np.arange(amounts.size)
        return h - 1e-14 / h + counter_ions + total * (amounts @ charges) / amounts.sum()

    return brentq(net_charge, 0.0, 14.0, xtol=1e-12)


@pytest.mark.parametrize("system", SINGLE_SOLUTES)
def test_ph_of_a_single_acid_base_or_salt(system):
    # In a solution of one substance the proton balance is zero and every species
    # in it starts at the 1e-10 mol/m3 default. Held as its difference over that
    # starting size, its row grew a billion-fold as the species rose and the solve
    # stalled; held as the balance of its two sides it stays of order one.
    _, solutes, pkas, charge_of_acid, counter_ions = SINGLE_SOLUTES[system]
    total = sum(c for name, c in solutes.items() if name not in ("Na+", "K+", "Cl-")) / 1000.0
    _, c = _single_solute(system)
    expected = _charge_balance_pH(pkas, total, charge_of_acid, counter_ions)
    assert -np.log10(c["H+"] / 1000.0) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize("system", SINGLE_SOLUTES)
def test_single_solute_with_davies_activities_settles(system):
    # The activity coefficients move with the ionic strength the solution makes
    # for itself: the result must be electroneutral and hold every equilibrium.
    model, c = _single_solute(system, ActivityCoefficientDavies())
    state = model.make_state(c)
    aux = model.make_aux(state)
    assert abs(model.charges @ state.c) < 1e-9 * aux.I
    for rxn in model.reactions:
        assert rxn.equilibrium_residual(state, aux, state.T) == pytest.approx(0.0, abs=1e-9)


def _phosphate_buffer(idle=0):
    """Phosphate and water with Davies activities, plus idle uncharged species."""
    from reactions import common
    return ReactionModel(
        [common.phosphate, common.H_plus, common.OH_minus, common.water,
         *[Component(f"X{k}") for k in range(idle)]],
        [*common.phosphate_equilibria(), common.autoionization()],
        activity_coefficient=ActivityCoefficientDavies(),
    )


def _mass_action_at_rest(idle=0):
    """A mass-action reaction, which solve_equilibrium holds where its net flux vanishes."""
    return ReactionModel(
        [Component("A"), Component("B"), *[Component(f"X{k}") for k in range(idle)]],
        [MassActionReaction("A <-> B", kf=2.0, kr=0.5,
                            exponent_fwd=np.array([2.0, 0.0]), exponent_bwd=np.array([0.0, 1.0]))],
    )


def _model_evaluations(model, c0, **kw):
    """How many times solve_equilibrium evaluates the model's activities."""
    calls = 0
    make_aux = model.make_aux

    def counted(state):
        nonlocal calls
        calls += 1
        return make_aux(state)

    model.make_aux = counted
    solve_equilibrium(model, c0, **kw)
    return calls


@pytest.mark.parametrize("build, c0, prescribed", [
    (_phosphate_buffer, {"H2PO4-": 50.0, "HPO4-2": 50.0, "H+": 1e-4, "OH-": 1e-4},
     {"H2O": 1000.0 / 0.018015}),
    (_mass_action_at_rest, {"A": 1000.0}, None),
], ids=["thermodynamic", "mass-action"])
def test_newton_steps_cost_the_same_however_many_species(build, c0, prescribed):
    # Differencing the Jacobian took two model evaluations per species at every
    # Newton step, so ten species that take part in nothing made each step twenty
    # evaluations dearer. The reactions' exact gradients cost one per step.
    idle = {f"X{k}": 1.0 for k in range(10)}
    few = _model_evaluations(build(), c0, prescribed=prescribed)
    many = _model_evaluations(build(idle=10), {**c0, **idle}, prescribed=prescribed)
    assert many == few


PHOSPHATE_START = {"H2PO4-": 50.0, "HPO4-2": 50.0, "H+": 1e-4, "OH-": 1e-4}
PHOSPHATE_WATER = {"H2O": 1000.0 / 0.018015}


def test_independent_reactions_are_solved_without_least_squares(monkeypatch):
    # Independent reactions give a square system, one row per free species, and
    # a direct solve of it costs a fraction of least squares. That holds for the
    # Newton steps and for the move onto the totals that starts each solve in
    # simulate, where a kinetic reaction keeps changing them.
    shapes = []
    lstsq = np.linalg.lstsq

    def counted(a, b, rcond=None):
        shapes.append(a.shape)
        return lstsq(a, b, rcond=rcond)

    monkeypatch.setattr(np.linalg, "lstsq", counted)
    solve_equilibrium(_phosphate_buffer(), PHOSPHATE_START, prescribed=PHOSPHATE_WATER)
    model = ReactionModel([Component("X"), Component("A"), Component("B")], [
        MassActionReaction("X -> A", kf=1.0),
        ThermodynamicReaction("A <-> B", mode="equil", equilibrium_constant=EquilibriumConstant(3.0)),
    ])
    c_x, c_a, c_b = simulate(model, {"X": 10.0, "A": 1.0}, t_span=(0.0, 2.0), n_points=5).y
    assert shapes == []
    assert c_b[-1] / c_a[-1] == pytest.approx(3.0, rel=1e-10)
    assert c_x[-1] + c_a[-1] + c_b[-1] == pytest.approx(11.0, rel=1e-10)


def test_least_squares_reaches_the_same_equilibrium(monkeypatch):
    # Least squares stays as the fallback, so it has to agree with the direct
    # solve wherever both apply.
    direct = solve_equilibrium(_phosphate_buffer(), PHOSPHATE_START, prescribed=PHOSPHATE_WATER)
    monkeypatch.setattr(solver_module, "_direct_solve", lambda a, b: None)
    fallback = solve_equilibrium(_phosphate_buffer(), PHOSPHATE_START, prescribed=PHOSPHATE_WATER)
    for name, value in direct.items():
        assert fallback[name] == pytest.approx(value, rel=1e-9), name


def test_least_squares_takes_over_from_a_direct_step_that_fails(monkeypatch, ab_equilibrium_model):
    # A square system singular to working precision gives a direct step made of
    # rounding. Turned uphill here, the step fails the line search, and least
    # squares has to take over rather than the solve stall.
    real = solver_module._direct_solve

    def uphill(a, b):
        x = real(a, b)
        return None if x is None else -x

    monkeypatch.setattr(solver_module, "_direct_solve", uphill)
    result = solve_equilibrium(ab_equilibrium_model, c0={"A": 500.0, "B": 500.0})
    assert result["A"] == pytest.approx(200.0, rel=1e-10)
    assert result["B"] == pytest.approx(800.0, rel=1e-10)


def test_direct_solve_leaves_what_it_cannot_solve_to_least_squares():
    assert solver_module._direct_solve(np.ones((2, 3)), np.ones(2)) is None
    assert solver_module._direct_solve(np.array([[1.0, 2.0], [2.0, 4.0]]), np.ones(2)) is None
    assert solver_module._direct_solve(np.diag([1e-300, 1.0]), np.array([1e10, 1.0])) is None
    np.testing.assert_allclose(
        solver_module._direct_solve(np.array([[2.0, 1.0], [0.0, 4.0]]), np.array([4.0, 4.0])),
        [1.5, 1.0])


class _NoGradient(ThermodynamicReaction):
    """A reaction that offers no gradient, as a user's own reaction class may not."""

    def equilibrium_residual_gradient(self, state, aux, T, dlngamma_dc):
        return None


@pytest.mark.parametrize("K", [3.0, 1e-40])
def test_a_reaction_without_a_gradient_is_differenced(K):
    # B <-> C has its row differenced while A <-> B keeps its exact one. K = 1e-40
    # leaves C at trace level, where the step has to grow with |ln c| to stay
    # above the rounding of ln(a).
    model = ReactionModel([Component("A"), Component("B"), Component("C")], [
        ThermodynamicReaction("A <-> B", mode="equil",
                              equilibrium_constant=EquilibriumConstant(2.0)),
        _NoGradient("B <-> C", mode="equil", equilibrium_constant=EquilibriumConstant(K)),
    ])
    result = solve_equilibrium(model, c0={"A": 1000.0})
    assert result["B"] / result["A"] == pytest.approx(2.0, rel=1e-8)
    assert result["C"] / result["B"] == pytest.approx(K, rel=1e-6, abs=0)
    assert result["A"] + result["B"] + result["C"] == pytest.approx(1000.0, rel=1e-12)


class _Shifted(ThermodynamicReaction):
    """Rests at Q = 2K: a reaction class that redefines its residual."""

    def equilibrium_residual(self, state, aux, T):
        return super().equilibrium_residual(state, aux, T) - np.log(2.0)


def test_a_reaction_that_redefines_its_residual_keeps_it():
    # The rows of plain thermodynamic reactions are evaluated together as
    # ν·ln a - ln K, which must not stand in for a subclass's own residual.
    model = ReactionModel([Component("A"), Component("B")], [_Shifted(
        "A <-> B", mode="equil", equilibrium_constant=EquilibriumConstant(4.0))])
    result = solve_equilibrium(model, c0={"A": 1000.0})
    assert result["B"] / result["A"] == pytest.approx(8.0, rel=1e-8)


class _CountedK(EquilibriumConstant):
    """A fixed K that counts how often it is asked for."""

    def __init__(self, K_eq):
        super().__init__(K_eq)
        self.calls = 0

    def K(self, T):
        self.calls += 1
        return super().K(T)


def test_k_is_worked_out_once_per_solve():
    # A start far from equilibrium takes several Newton steps and one at
    # equilibrium none, yet both ask for K equally often: once to check that
    # the reaction has an equilibrium, and once for the solve itself.
    counts = []
    for c0 in ({"A": 200.0, "B": 800.0}, {"A": 1000.0}):
        K = _CountedK(4.0)
        model = ReactionModel([Component("A"), Component("B")], [ThermodynamicReaction(
            "A <-> B", mode="equil", equilibrium_constant=K)])
        solve_equilibrium(model, c0=c0)
        counts.append(K.calls)
    assert counts[0] == counts[1]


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


def programme(t):
    return 500.0 + 100.0 * np.asarray(t)


@pytest.mark.parametrize("energy_balance", [False, True], ids=["isothermal", "energy-balance"])
@pytest.mark.parametrize("value", [700.0, programme], ids=["constant", "programme"])
def test_simulate_reports_a_prescribed_species_at_its_value(value, energy_balance):
    # c0 gives H+ another value, which only the starting state ever sees.
    water = Component("water", species=[
        Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])
    model = ReactionModel([Component("A"), Component("B"), Component("H+", charge=+1), water], [
        ThermodynamicReaction("A + H+ <-> B", mode="kinetic",
                              equilibrium_constant=EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
                              rate_constant=RateConstantArrhenius(A=1e10, Ea=40e3))])
    kw = {"solvent_composition": {"water": 1.0}} if energy_balance else {}
    sol = simulate(model, c0={"A": 1000.0, "H+": 5.0}, t_span=(0.0, 2.0), T=298.15,
                   prescribed={"H+": value}, **kw)

    def expected(t):
        return value(t) if callable(value) else np.full(np.shape(t), value)

    h = model.species_index["H+"]
    assert sol.y[0, -1] < 900.0          # A + H+ -> B has run
    np.testing.assert_allclose(sol.y[h], expected(sol.t), rtol=1e-14)
    assert sol.sol(1.234)[h] == pytest.approx(expected(1.234), rel=1e-14)
    times = np.array([0.5, 1.5])
    np.testing.assert_allclose(sol.sol(times)[h], expected(times), rtol=1e-14)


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


# ── kinetic reactions inside solve_equilibrium ────────────────

def _kinetic(stoichiometry, K, kf=2000.0):
    return ThermodynamicReaction(stoichiometry, mode="kinetic",
                                 equilibrium_constant=EquilibriumConstant(K),
                                 rate_constant=RateConstantFixed(kf))


def test_kinetic_reactions_rest_where_their_net_flux_vanishes():
    # A closed system's kinetics come to rest at zero net flux, which for a
    # thermodynamic reaction is Q = K: 200 / 800 for K = 4.
    model = ReactionModel([Component("A"), Component("B")], [_kinetic("A <-> B", 4.0)])
    result = solve_equilibrium(model, c0={"A": 1000.0})
    assert result["A"] == pytest.approx(200.0, rel=1e-8)
    assert result["B"] == pytest.approx(800.0, rel=1e-8)


def test_mixed_model_matches_the_state_simulate_relaxes_to():
    # A <-> B kinetic feeding B <-> C at equilibrium: B/A = 2 and C/B = 3, so
    # the unit total splits 1/9, 2/9, 6/9, which is where simulate ends up.
    model = ReactionModel([Component("A"), Component("B"), Component("C")], [
        _kinetic("A <-> B", 2.0),
        ThermodynamicReaction("B <-> C", mode="equil",
                              equilibrium_constant=EquilibriumConstant(3.0)),
    ])
    result = solve_equilibrium(model, c0={"A": 1.0})
    expected = {"A": 1 / 9, "B": 2 / 9, "C": 6 / 9}
    for name, value in expected.items():
        assert result[name] == pytest.approx(value, rel=1e-8)

    sol = simulate(model, c0={"A": 1.0}, t_span=(0.0, 20.0))
    for name, value in expected.items():
        assert sol.y[model.species_index[name], -1] == pytest.approx(value, rel=1e-6)


def test_mass_action_with_empirical_exponents_rests_at_zero_net_flux():
    # Rate laws kf c_A^2 and kr c_B: the net flux vanishes at c_B = (kf/kr) c_A^2,
    # not at c_B / c_A = kf / kr as the stoichiometry alone would say.
    model = ReactionModel([Component("A"), Component("B")], [MassActionReaction(
        "A <-> B", kf=2.0, kr=0.5,
        exponent_fwd=np.array([2.0, 0.0]), exponent_bwd=np.array([0.0, 1.0]),
    )])
    result = solve_equilibrium(model, c0={"A": 1000.0})

    c_a = (-1.0 + np.sqrt(1.0 + 16.0 * 1000.0)) / 8.0   # 4 c_A^2 + c_A = 1000
    assert result["A"] == pytest.approx(c_a, rel=1e-8)
    assert result["B"] == pytest.approx(4.0 * c_a**2, rel=1e-8)


def test_reaction_with_no_equilibrium_raises():
    # An irreversible or saturating reaction runs until a reactant is gone, so
    # there is no state of rest to solve for. That must be said, not skipped.
    A, B = Component("A"), Component("B")
    irreversible = ReactionModel([A, B], [MassActionReaction("A <-> B", kf=2.0, kr=0.0)])
    with pytest.raises(ValueError, match="no equilibrium"):
        solve_equilibrium(irreversible, c0={"A": 1000.0})

    enzymatic = ReactionModel([A, B], [EnzymaticReaction(
        "A <-> B", rate=MichaelisMenten(10.0, 5.0, "A"))])
    with pytest.raises(NotImplementedError, match="no equilibrium"):
        solve_equilibrium(enzymatic, c0={"A": 1000.0})


def test_inert_reaction_is_left_out():
    # A reaction whose rate constants are both zero cannot move, so it holds no
    # equilibrium and must not block the rest of the model.
    model = ReactionModel(
        [Component("A"), Component("B"), Component("C"), Component("D")],
        [ThermodynamicReaction("A <-> B", mode="equil",
                               equilibrium_constant=EquilibriumConstant(4.0)),
         MassActionReaction("C <-> D", kf=0.0, kr=0.0)],
    )
    result = solve_equilibrium(model, c0={"A": 1000.0, "C": 5.0, "D": 7.0})
    assert result["B"] / result["A"] == pytest.approx(4.0, rel=1e-8)
    assert result["C"] == pytest.approx(5.0)
    assert result["D"] == pytest.approx(7.0)


def test_thermodynamically_consistent_cycle_solves():
    # Around a cycle the equilibrium constants multiply to one, so a state with
    # every reaction at rest exists.
    model = ReactionModel([Component("A"), Component("B"), Component("C")], [
        _kinetic("A <-> B", 2.0), _kinetic("B <-> C", 3.0), _kinetic("C <-> A", 1.0 / 6.0),
    ])
    result = solve_equilibrium(model, c0={"A": 1.0})
    assert result["B"] / result["A"] == pytest.approx(2.0, rel=1e-8)
    assert result["C"] / result["B"] == pytest.approx(3.0, rel=1e-8)


def test_inconsistent_cycle_has_no_equilibrium_and_raises():
    # Constants multiplying to 30 around a cycle leave no state where every
    # reaction is at rest; the solver must say so rather than return one.
    model = ReactionModel([Component("A"), Component("B"), Component("C")], [
        _kinetic("A <-> B", 2.0), _kinetic("B <-> C", 3.0), _kinetic("C <-> A", 5.0),
    ])
    with pytest.raises(ConvergenceError):
        solve_equilibrium(model, c0={"A": 1.0})


def test_documented_one_way_enzymatic_reaction():
    # Docs: EnzymaticReaction("S -> P", ...) with Vmax = 1 mol/(m3 s), Km = 200
    # mol/m3 and S0 = 600 mol/m3. Michaelis-Menten integrates to
    # t = (S0 - S + Km ln(S0 / S)) / Vmax, leaving S = 0.547 mol/m3 at 2000 s.
    model = ReactionModel([Component("S"), Component("P")], [
        EnzymaticReaction("S -> P", rate=MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S")),
    ])
    sol = simulate(model, c0={"S": 600.0}, t_span=(0.0, 2000.0))
    s, p = sol.y

    assert np.all(np.diff(s) <= 1e-9)
    np.testing.assert_allclose(s + p, 600.0, rtol=1e-8)
    expected = (600.0 - s[-1] + 200.0 * np.log(600.0 / s[-1])) / 1.0
    assert expected == pytest.approx(2000.0, rel=1e-5)


# ── custom reactions ──────────────────────────────────────────

def test_custom_kinetic_reaction_integrates_its_rate():
    # First-order decay written as a custom rate: c_A = 1000 exp(-0.1 t).
    model = ReactionModel([Component("A"), Component("B")], [
        CustomReaction("A -> B", rate=CustomRate(lambda s, a, idx: 0.1 * s.c[idx["A"]])),
    ])
    sol = simulate(model, c0={"A": 1000.0}, t_span=(0.0, 10.0))
    np.testing.assert_allclose(sol.y[0], 1000.0 * np.exp(-0.1 * sol.t), rtol=1e-6)
    np.testing.assert_allclose(sol.y[0] + sol.y[1], 1000.0, rtol=1e-10)


@pytest.mark.parametrize("scale", [1e-15, 1.0, 1e9])
def test_custom_equilibrium_reaction_is_held_where_its_rate_vanishes(scale):
    # The rate 2 c_A - 0.5 c_B vanishes at c_B / c_A = 4, whatever its units.
    # A raw-rate residual would accept the starting guess at 1e-15 and never
    # converge at 1e9.
    rate = CustomRate(lambda s, a, idx: scale * (2.0 * s.c[idx["A"]] - 0.5 * s.c[idx["B"]]))
    model = ReactionModel([Component("A"), Component("B")], [
        CustomReaction("A <-> B", rate=rate, mode="equil"),
    ])
    result = solve_equilibrium(model, c0={"A": 1000.0})
    assert result["B"] / result["A"] == pytest.approx(4.0, rel=1e-8)
    assert result["A"] + result["B"] == pytest.approx(1000.0, rel=1e-10)


def test_custom_equilibrium_reaction_inside_simulate():
    # A <-> B kinetic feeding a custom B <-> C held at rest, where 3 c_B = c_C.
    model = ReactionModel([Component("A"), Component("B"), Component("C")], [
        _kinetic("A <-> B", 2.0, kf=0.05),
        CustomReaction("B <-> C", mode="equil",
                       rate=CustomRate(lambda s, a, idx: 3.0 * s.c[idx["B"]] - s.c[idx["C"]])),
    ])
    sol = simulate(model, c0={"A": 1.0}, t_span=(0.0, 100.0))
    c_a, c_b, c_c = sol.y
    assert c_c[-1] > 1e-3
    np.testing.assert_allclose(c_b[1:] / c_c[1:], 1.0 / 3.0, rtol=1e-8)
    np.testing.assert_allclose(c_a + c_b + c_c, 1.0, rtol=1e-10)
