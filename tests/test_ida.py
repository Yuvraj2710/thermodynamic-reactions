"""simulate(method="ida"): SUNDIALS IDA through scikits.odes."""

import sys

import numpy as np
import pytest

import reactions as rx
from reactions.core import Solute

try:
    from scikits.odes import dae
except ImportError:
    dae = None

needs_ida = pytest.mark.skipif(dae is None, reason="needs scikits.odes built against SUNDIALS")

A, B, C = rx.Component("A"), rx.Component("B"), rx.Component("C")


def kinetic(stoichiometry, K, kf):
    return rx.ThermodynamicReaction(stoichiometry, mode="kinetic",
                                    equilibrium_constant=rx.EquilibriumConstant(K),
                                    rate_constant=rx.RateConstantFixed(kf))


def equil(stoichiometry, K):
    return rx.ThermodynamicReaction(stoichiometry, mode="equil",
                                    equilibrium_constant=rx.EquilibriumConstant(K))


def mixed_model():
    # A <-> B kinetic feeding B <-> C at equilibrium, c_B / c_C = 1/3 throughout.
    return rx.ReactionModel([A, B, C], [kinetic("A <-> B", 2.0, 0.05), equil("B <-> C", 3.0)])


# ── kinetic reactions only ────────────────────────────────────

@needs_ida
def test_documented_kinetic_value():
    # Docs: K = 4, kf = 2000 mol/(m3 s), 1000 mol/m3 of A leaves c_A = 200.4425
    # at t = 3 s. In activities the relaxation rate is kf (1 + 1/K) / c_ref = 2.5 /s.
    model = rx.ReactionModel([A, B], [kinetic("A <-> B", 4.0, 2000.0)])
    sol = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 3.0), method="ida")

    assert sol.success
    assert sol.y[0, -1] == pytest.approx(200.4425, abs=5e-5)
    assert sol.y[1, -1] == pytest.approx(799.5575, abs=5e-5)
    np.testing.assert_allclose(sol.y[0], 200.0 + 800.0 * np.exp(-2.5 * sol.t), rtol=1e-6)
    np.testing.assert_allclose(sol["T"], 298.15)


@needs_ida
def test_prescribed_species_takes_part_in_a_kinetic_reaction():
    # H+ held at 1000 mol/m3 has unit activity, which leaves the documented
    # relaxation unchanged; without it the forward rate would vanish.
    model = rx.ReactionModel([A, B, rx.Component("H+", charge=+1)], [kinetic("A + H+ <-> B", 4.0, 2000.0)])
    sol = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 3.0), prescribed={"H+": 1000.0},
                      method="ida")
    np.testing.assert_allclose(sol.y[0], 200.0 + 800.0 * np.exp(-2.5 * sol.t), rtol=1e-6)
    np.testing.assert_array_equal(sol.y[model.species_index["H+"]], 1000.0)


@needs_ida
def test_documented_one_way_enzymatic_reaction():
    # Michaelis-Menten integrates to t = S0 - S + Km ln(S0 / S) for Vmax = 1.
    model = rx.ReactionModel([rx.Component("S"), rx.Component("P")], [
        rx.EnzymaticReaction("S -> P", rate=rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="S")),
    ])
    sol = rx.simulate(model, c0={"S": 600.0}, t_span=(0.0, 2000.0), method="ida")
    s, p = sol.y
    np.testing.assert_allclose(s + p, 600.0, rtol=1e-10)
    assert 600.0 - s[-1] + 200.0 * np.log(600.0 / s[-1]) == pytest.approx(2000.0, rel=1e-5)


# ── equilibrium reactions as algebraic rows ───────────────────

@needs_ida
def test_holds_an_equilibrium_reaction_throughout():
    sol = rx.simulate(mixed_model(), c0={"A": 1.0}, t_span=(0.0, 100.0), method="ida")
    c_a, c_b, c_c = sol.y
    assert sol.success
    assert c_c[-1] > 1e-3
    np.testing.assert_allclose(c_b[1:] / c_c[1:], 1.0 / 3.0, rtol=1e-10)
    np.testing.assert_allclose(c_a + c_b + c_c, 1.0, rtol=1e-12)


@needs_ida
def test_mixed_model_agrees_with_radau():
    model = mixed_model()
    ida = rx.simulate(model, c0={"A": 1.0}, t_span=(0.0, 100.0), method="ida")
    radau = rx.simulate(model, c0={"A": 1.0}, t_span=(0.0, 100.0), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(ida.t, radau.t)
    np.testing.assert_allclose(ida.y, radau.y, atol=1e-8)


@needs_ida
def test_equilibrium_follows_a_temperature_programme_without_lag():
    K = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    model = rx.ReactionModel([A, B], [
        rx.ThermodynamicReaction("A <-> B", mode="equil", equilibrium_constant=K)])

    def ramp(t):
        return 298.15 + 2.185 * t          # 298.15 K to 320 K over 10 s

    sol = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 10.0), T=ramp, method="ida")
    expected = np.array([K.K(ramp(t)) for t in sol.t])
    np.testing.assert_allclose(sol.y[1] / sol.y[0], expected, rtol=1e-10)
    np.testing.assert_allclose(sol.y[0] + sol.y[1], 1000.0, rtol=1e-10)
    assert sol["T"][-1] == pytest.approx(320.0)


@needs_ida
def test_ph_stat_holds_the_acid_ratio():
    acetic = rx.Component("acetic", species=[Solute("HAc", charge=0), Solute("Ac-", charge=-1)])
    model = rx.ReactionModel([acetic, rx.Component("H+", charge=+1)], [
        rx.ThermodynamicReaction("HAc <-> Ac- + H+", mode="equil", equilibrium_constant=rx.pKa(4.756)),
    ])
    c_h = 10.0 ** -5.0 * 1000.0
    sol = rx.simulate(model, c0={"HAc": 100.0}, t_span=(0.0, 10.0), prescribed={"H+": c_h},
                      method="ida")
    hac, ac, h = (sol.y[model.species_index[n]] for n in ("HAc", "Ac-", "H+"))
    np.testing.assert_allclose(ac / hac, 10.0 ** (5.0 - 4.756), rtol=1e-10)
    np.testing.assert_allclose(hac + ac, 100.0, rtol=1e-10)
    np.testing.assert_array_equal(h, c_h)


@needs_ida
def test_time_varying_prescribed_species_sets_the_equilibrium():
    # With A prescribed nothing is conserved: every variable is algebraic.
    model = rx.ReactionModel([A, B], [equil("A <-> B", 4.0)])
    sol = rx.simulate(model, c0={"B": 1.0}, t_span=(0.0, 10.0),
                      prescribed={"A": lambda t: 1.0 + t}, method="ida")
    np.testing.assert_allclose(sol.y[0], 1.0 + sol.t, rtol=1e-15)
    np.testing.assert_allclose(sol.y[1], 4.0 * (1.0 + sol.t), rtol=1e-10)


@needs_ida
def test_dependent_equilibria_around_a_cycle():
    # The third reaction follows from the other two, so it gets no row of its own.
    model = rx.ReactionModel([A, B, C], [
        equil("A <-> B", 2.0), equil("B <-> C", 3.0), equil("C <-> A", 1.0 / 6.0)])
    sol = rx.simulate(model, c0={"A": 1.0}, t_span=(0.0, 10.0), method="ida")
    for row, value in zip(sol.y, (1 / 9, 2 / 9, 6 / 9)):
        np.testing.assert_allclose(row, value, rtol=1e-10)


@needs_ida
def test_inconsistent_cycle_raises():
    model = rx.ReactionModel([A, B, C], [
        equil("A <-> B", 2.0), equil("B <-> C", 3.0), equil("C <-> A", 5.0)])
    with pytest.raises(rx.ConvergenceError):
        rx.simulate(model, c0={"A": 1.0}, t_span=(0.0, 10.0), method="ida")


@needs_ida
def test_buffer_with_davies_activities_agrees_with_radau():
    acetic = rx.Component("acetic", species=[Solute("HAc", charge=0), Solute("Ac-", charge=-1)])
    model = rx.ReactionModel(
        [acetic, rx.Component("H+", charge=+1), rx.Component("X")],
        [rx.ThermodynamicReaction("HAc <-> Ac- + H+", mode="equil", equilibrium_constant=rx.pKa(4.756)),
         kinetic("Ac- <-> X", 0.5, 20.0)],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientDavies(),
    )
    c0 = {"HAc": 100.0, "H+": 1.0}
    ida = rx.simulate(model, c0, t_span=(0.0, 200.0), method="ida")
    radau = rx.simulate(model, c0, t_span=(0.0, 200.0), rtol=1e-11, atol=1e-13)
    assert ida.success
    np.testing.assert_allclose(ida.y, radau.y, rtol=1e-6)


# ── what IDA does not do ──────────────────────────────────────

def test_energy_balance_is_not_supported():
    water = rx.Component("water", species=[
        rx.Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])
    model = rx.ReactionModel([A, B, water], [rx.ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
        rate_constant=rx.RateConstantArrhenius(A=1e10, Ea=40e3))])
    with pytest.raises(NotImplementedError, match="energy balance"):
        rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 5.0), T=298.15,
                    solvent_composition={"water": 1.0}, method="ida")


def test_missing_scikits_odes_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "scikits.odes", None)
    model = rx.ReactionModel([A, B], [kinetic("A <-> B", 4.0, 2000.0)])
    with pytest.raises(ImportError, match="scikits.odes"):
        rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 3.0), method="ida")
