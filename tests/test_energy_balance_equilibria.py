"""The energy balance with equilibrium-mode reactions: the heat of each equilibrium shift."""

import numpy as np
import pytest

import reactions as rx
from reactions.core import Solute

R = 8.314462618
T0 = 298.15
WATER = rx.Component("water", species=[
    rx.Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])
RHO_CP = 1000.0 / 0.018 * 75.3
IN_WATER = {"water": 1.0}


def water_epsilon_r(T):
    t = T - 273.15
    return 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3


def run(model, c0, t_end, **kw):
    return rx.simulate(model, c0=c0, t_span=(0.0, t_end), T=T0, solvent_composition=IN_WATER, **kw)


def drift(invariant):
    return np.ptp(invariant) / abs(invariant[0])


# ── kinetic A <-> B, with B <-> C held at equilibrium ─────────

K_AB = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
K_BC = rx.EquilibriumConstantVantHoff(dH=15e3, dS=60.0)
EQUILIBRIUM_BC = rx.ThermodynamicReaction("B <-> C", mode="equil", equilibrium_constant=K_BC)


def chain(second):
    """The documentation's kinetic A <-> B, followed by a second reaction B <-> C."""
    return rx.ReactionModel(
        [rx.Component("A"), rx.Component("B"), rx.Component("C"), WATER],
        [rx.ThermodynamicReaction("A <-> B", mode="kinetic", equilibrium_constant=K_AB,
                                  rate_constant=rx.RateConstantArrhenius(A=1e10, Ea=40e3)),
         second])


def fast_bc(kf):
    return rx.ThermodynamicReaction("B <-> C", mode="kinetic", equilibrium_constant=K_BC,
                                    rate_constant=rx.RateConstantFixed(kf))


def test_the_heat_of_an_equilibrium_shift_counts():
    # With h_A = 0, h_B = -20 kJ/mol and h_C = h_B + 15 kJ/mol, ρCp·T + Σ h_i c_i
    # is the adiabatic invariant. Leaving out the heat of B <-> C would move it
    # by 15 kJ/mol for every mole of C formed.
    result = run(chain(EQUILIBRIUM_BC), {"A": 1000.0}, 5.0)
    assert result.success
    assert drift(RHO_CP * result["T"] - 20e3 * result.y[1] - 5e3 * result.y[2]) < 1e-10
    assert result["T"][-1] == pytest.approx(300.1032, abs=1e-4)
    # Each reported composition is the equilibrium at the reported temperature.
    K = np.array([K_BC.K(T) for T in result["T"]])
    np.testing.assert_allclose(result.y[2] / result.y[1], K, rtol=1e-10)


def test_a_fast_kinetic_reaction_tends_to_the_equilibrium_one():
    # The kinetic path is independent of the equilibrium one. A fast B <-> C lags
    # its equilibrium by about 1/kf, so ten times faster comes ten times closer.
    equilibrium = run(chain(EQUILIBRIUM_BC), {"A": 1000.0}, 5.0)
    gaps = []
    for kf in (1e6, 1e7):
        fast = run(chain(fast_bc(kf)), {"A": 1000.0}, 5.0)
        gaps.append(np.max(np.abs(fast["T"] - equilibrium["T"])))
        np.testing.assert_allclose(fast.y, equilibrium.y, atol=0.1 * 1e7 / kf)
    assert gaps[1] < 5e-4
    assert 5.0 < gaps[0] / gaps[1] < 20.0


def test_a_custom_equilibrium_with_a_given_enthalpy():
    # A rate law that rests where c_C = K(T) c_B, with K's enthalpy given, is the
    # same equilibrium; its derivatives are all differenced.
    custom = rx.CustomReaction(
        "B <-> C", mode="equil", enthalpy=15e3,
        rate=rx.CustomRate(lambda s, a, idx: s.c[idx["B"]] - s.c[idx["C"]] / K_BC.K(s.T)))
    reference = run(chain(EQUILIBRIUM_BC), {"A": 1000.0}, 5.0)
    result = run(chain(custom), {"A": 1000.0}, 5.0)
    np.testing.assert_allclose(result["T"], reference["T"], atol=1e-7)
    np.testing.assert_allclose(result.y, reference.y, atol=1e-4)


# ── a buffer driven by a pH programme ─────────────────────────

ACID = rx.Component("acid", species=[Solute("HA", charge=0), Solute("A-", charge=-1)])
PROTON = rx.Component("H+", charge=+1)
PKA = rx.pKa(7.0, dH=30e3)
PH_RAMP = {"H+": lambda t: 1000.0 * 10.0 ** (-(6.0 + 2.0 * t / 100.0))}  # pH 6 to 8 in 100 s


def buffer(mode="equil", kf=None, extra_components=(), extra_reactions=()):
    kw = {"rate_constant": rx.RateConstantFixed(kf)} if kf else {}
    return rx.ReactionModel(
        [ACID, PROTON, WATER, *extra_components],
        [rx.ThermodynamicReaction("HA <-> A- + H+", mode=mode, equilibrium_constant=PKA, **kw),
         *extra_reactions],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientDavies(epsilon_r=water_epsilon_r))


def test_a_ph_programme_cools_through_the_heat_of_dissociation():
    # Nothing reacts kinetically: raising the pH alone dissociates the acid, which
    # takes up 30 kJ/mol. With H+ held from outside, ρCp·T + ΔH·c_A- is invariant.
    result = run(buffer(), {"HA": 50.0}, 100.0, prescribed=PH_RAMP)
    assert result.success
    assert result.y[1, -1] - result.y[1, 0] > 35.0
    assert drift(RHO_CP * result["T"] + 30e3 * result.y[1]) < 1e-7
    assert result["T"][-1] == pytest.approx(297.8640, abs=1e-4)

    start = {"HA": result.y[0, 0], "A-": result.y[1, 0]}
    fast = run(buffer("kinetic", kf=1e7), start, 100.0, prescribed=PH_RAMP)
    np.testing.assert_allclose(fast["T"], result["T"], atol=1e-5)


# ── equilibria that only take up heat ─────────────────────────

def test_an_equilibrium_adds_its_own_heat_capacity():
    # P <-> Q shares no species with the heat source X -> Y, but as the batch warms
    # it shifts towards Q and takes up 40 kJ/mol doing so: a heat capacity of
    # ΔH² / (R T²) · c_P c_Q / (c_P + c_Q) on top of ρCp.
    K_PQ = rx.EquilibriumConstantVantHoff(dH=40e3, dS=40e3 / T0)   # K = 1 at T0
    source = rx.MassActionReaction("X -> Y", kf=0.2, enthalpy=-50e3)
    plain = rx.ReactionModel([rx.Component("X"), rx.Component("Y"), WATER], [source])
    with_pq = rx.ReactionModel(
        [rx.Component("X"), rx.Component("Y"), WATER, rx.Component("P"), rx.Component("Q")],
        [source, rx.ThermodynamicReaction("P <-> Q", mode="equil", equilibrium_constant=K_PQ)])
    c0 = {"X": 100.0, "P": 250.0, "Q": 250.0}
    without, with_ = run(plain, c0, 20.0), run(with_pq, c0, 20.0)

    chemical = 40e3**2 / (R * T0**2) * (250.0 * 250.0 / 500.0)
    ratio = (with_["T"][-1] - T0) / (without["T"][-1] - T0)
    assert ratio == pytest.approx(RHO_CP / (RHO_CP + chemical), rel=1e-3)
    assert drift(RHO_CP * with_["T"] - 50e3 * with_.y[1] + 40e3 * with_.y[4]) < 1e-10


def test_a_redundant_equilibrium_changes_nothing():
    # A <-> C combines A <-> B and B <-> C, so it shifts with them and its heat is theirs.
    K_ac = rx.EquilibriumConstantVantHoff(dH=15e3, dS=50.0)

    def cycle(closed):
        reactions = [
            rx.MassActionReaction("X -> A", kf=1.0, enthalpy=-30e3),
            rx.ThermodynamicReaction("A <-> B", mode="equil",
                                     equilibrium_constant=rx.EquilibriumConstantVantHoff(-10e3, -20.0)),
            rx.ThermodynamicReaction("B <-> C", mode="equil",
                                     equilibrium_constant=rx.EquilibriumConstantVantHoff(25e3, 70.0)),
        ]
        if closed:
            reactions.append(rx.ThermodynamicReaction("A <-> C", mode="equil", equilibrium_constant=K_ac))
        return rx.ReactionModel([rx.Component(name) for name in "XABC"] + [WATER], reactions)

    closed = run(cycle(True), {"X": 300.0, "A": 1.0}, 5.0)
    open_ = run(cycle(False), {"X": 300.0, "A": 1.0}, 5.0)
    assert closed["T"][-1] > T0 + 2.0
    np.testing.assert_allclose(closed["T"], open_["T"], atol=1e-9)
    np.testing.assert_allclose(closed.y, open_.y, atol=1e-8)


def test_the_start_is_equilibrated_at_T():
    # The start moves onto the equilibrium at T, so T is the temperature once it
    # has settled, and with nothing driving it the batch then stays as it is.
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B"), WATER], [
        rx.ThermodynamicReaction("A <-> B", mode="equil",
                                 equilibrium_constant=rx.EquilibriumConstantVantHoff(-20e3, -50.0))])
    result = run(model, {"A": 1000.0}, 1.0)
    np.testing.assert_array_equal(result["T"], T0)
    K = rx.EquilibriumConstantVantHoff(-20e3, -50.0).K(T0)
    np.testing.assert_allclose(result.y[:2, -1], [1000.0 / (1.0 + K), 1000.0 * K / (1.0 + K)],
                               rtol=1e-10)


# ── energy_balance_rates ──────────────────────────────────────

def test_rates_of_a_kinetic_model_are_its_energy_balance():
    model = chain(fast_bc(50.0))
    c = np.array([600.0, 300.0, 100.0, 1000.0 / 0.018])
    c_dot, T_dot = model.energy_balance_rates(c, 305.0, RHO_CP, {1})
    expected = -model.energy_balance_residual(c, None, 305.0, None, RHO_CP, {1})
    np.testing.assert_allclose(c_dot, expected[:-1], rtol=1e-14)
    assert T_dot == pytest.approx(expected[-1], rel=1e-14)


def test_rates_hold_every_equilibrium_and_the_energy_balance():
    # A heat source X -> Y, a buffer whose K and activities depend on T, and H+
    # driven from outside: the rates keep d(ln Q - ln K)/dt at zero, and with
    # h_Y = -50 kJ/mol and h_A- = ΔH(T), ρCp·Ṫ + Σ h_i ċ_i = 0 over the free species.
    acid_K = rx.EquilibriumConstantVantHoffCp(dH=30e3, dS=-35.0, dCp=-150.0)

    def model_of(*others):
        return rx.ReactionModel(
            [ACID, PROTON, WATER, rx.Component("X"), rx.Component("Y")],
            [rx.ThermodynamicReaction("HA <-> A- + H+", mode="equil", equilibrium_constant=acid_K),
             *others],
            ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
            activity_coefficient=rx.ActivityCoefficientDavies(epsilon_r=water_epsilon_r))

    model = model_of(rx.MassActionReaction("X -> Y", kf=0.2, enthalpy=-50e3))
    T = 305.0
    # Solved without the one-way heat source, which has no state of rest.
    at_rest = rx.solve_equilibrium(model_of(), {"HA": 50.0, "X": 80.0, "Y": 20.0,
                                                "water": 1000.0 / 0.018}, T=T, prescribed={"H+": 1e-4})
    c = np.array([at_rest[name] for name in model.species_names])
    proton = model.species_index["H+"]
    c_dot, T_dot = model.energy_balance_rates(c, T, RHO_CP, {proton: -2e-6})

    assert c_dot[proton] == -2e-6
    row = model.species_index["A-"]                     # where the constraint sits
    constraint = (model.jacobian(c, None, T)[row] @ c_dot
                  + model.temperature_derivative(c, None, T)[row] * T_dot)
    assert abs(constraint) < 1e-12 * np.max(np.abs(model.jacobian(c, None, T)[row] * c_dot))
    heat = (RHO_CP * T_dot - 50e3 * c_dot[model.species_index["Y"]]
            + acid_K.reaction_enthalpy(T) * c_dot[row])
    assert abs(heat) < 1e-10 * RHO_CP * abs(T_dot)
    assert T_dot > 0.0


# ── what it refuses ───────────────────────────────────────────

def test_an_equilibrium_of_unknown_enthalpy_raises():
    custom = rx.CustomReaction("B <-> C", mode="equil",
                               rate=rx.CustomRate(lambda s, a, idx: s.c[idx["B"]] - s.c[idx["C"]]))
    with pytest.raises(ValueError, match="enthalpy"):
        run(chain(custom), {"A": 1000.0}, 1.0)
