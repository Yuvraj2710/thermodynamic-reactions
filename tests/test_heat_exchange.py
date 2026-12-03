"""Heat exchange with the surroundings: the energy balance of a batch that is not insulated."""

import numpy as np
import pytest

import reactions as rx

R = 8.314462618
T0 = 298.15
WATER = rx.Component("water", species=[
    rx.Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])
RHO_CP = 1000.0 / 0.018 * 75.3
TAU = 10.0                 # s, the thermal time constant ρCp / (UA/V)
UA = RHO_CP / TAU          # W/(m³·K)


def run(model, c0, t_end, T=T0, **kw):
    return rx.simulate(model, c0=c0, t_span=(0.0, t_end), T=T,
                       solvent_composition={"water": 1.0}, **kw)


def athermal():
    """A reaction with no heat of its own (K = 1 at every T), so only the exchange moves T."""
    return rx.ReactionModel([rx.Component("A"), rx.Component("B"), WATER], [
        rx.ThermodynamicReaction("A <-> B", mode="kinetic",
                                 equilibrium_constant=rx.EquilibriumConstant(1.0),
                                 rate_constant=rx.RateConstantFixed(10.0))])


def documented():
    return rx.ReactionModel([rx.Component("A"), rx.Component("B"), WATER], [
        rx.ThermodynamicReaction("A <-> B", mode="kinetic",
                                 equilibrium_constant=rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
                                 rate_constant=rx.RateConstantArrhenius(A=1e10, Ea=40e3))])


def test_a_warm_batch_cools_to_its_surroundings():
    # Newton cooling: T = T_s + (T0 - T_s) exp(-t/τ) with τ = ρCp / (UA/V).
    result = run(athermal(), {"A": 1.0}, 30.0, T=310.0, heat_transfer=UA, T_surroundings=T0)
    np.testing.assert_allclose(result["T"], T0 + (310.0 - T0) * np.exp(-result.t / TAU),
                               rtol=1e-8)


def test_the_surroundings_can_follow_a_programme():
    # A bath ramped at 0.1 K/s: the batch trails it, by 0.1 K/s · τ once the start has died away.
    result = run(athermal(), {"A": 1.0}, 30.0, heat_transfer=UA,
                 T_surroundings=lambda t: T0 + 0.1 * t)
    expected = T0 + 0.1 * result.t - 0.1 * TAU * (1.0 - np.exp(-result.t / TAU))
    np.testing.assert_allclose(result["T"], expected, rtol=1e-8)


def test_the_surroundings_default_to_the_starting_temperature():
    # The heat the reaction releases warms the batch, then flows back out to the bath.
    result = run(documented(), {"A": 1000.0}, 100.0, heat_transfer=UA)
    assert result["T"].max() > T0 + 3.0
    assert result["T"][-1] == pytest.approx(T0, abs=1e-3)


def test_strong_exchange_holds_the_temperature():
    # UA/V far above the heat the reaction releases per kelvin keeps the batch at
    # the bath's temperature, where it runs as the isothermal simulation does.
    held = run(documented(), {"A": 1000.0}, 5.0, heat_transfer=1e12)
    isothermal = rx.simulate(documented(), c0={"A": 1000.0}, t_span=(0.0, 5.0), T=T0)
    assert np.max(np.abs(held["T"] - T0)) < 1e-4
    np.testing.assert_allclose(held.y[:2], isothermal.y[:2], atol=1e-3)


def test_no_exchange_is_adiabatic():
    adiabatic = run(documented(), {"A": 1000.0}, 5.0)
    np.testing.assert_array_equal(run(documented(), {"A": 1000.0}, 5.0, heat_transfer=0.0)["T"],
                                  adiabatic["T"])


def test_an_equilibrium_slows_the_approach_to_the_surroundings():
    # As the batch cools, P <-> Q (K = 1 at T0, ΔH = 40 kJ/mol) shifts back and gives
    # off heat. That adds ΔH²/(RT²)·c_P c_Q/(c_P + c_Q) to ρCp, and the time
    # constant grows with it.
    K = rx.EquilibriumConstantVantHoff(dH=40e3, dS=40e3 / T0)
    model = rx.ReactionModel([rx.Component("P"), rx.Component("Q"), WATER], [
        rx.ThermodynamicReaction("P <-> Q", mode="equil", equilibrium_constant=K)])
    result = run(model, {"P": 250.0, "Q": 250.0}, 30.0, T=T0 + 0.1, heat_transfer=UA,
                 T_surroundings=T0)
    chemical = 40e3**2 / (R * T0**2) * (250.0 * 250.0 / 500.0)
    slope = np.polyfit(result.t, np.log(result["T"] - T0), 1)[0]
    assert -1.0 / slope == pytest.approx((RHO_CP + chemical) / UA, rel=1e-4)


def test_heat_flow_enters_the_residual_and_the_rates():
    model = documented()
    c = np.array([600.0, 400.0, 1000.0 / 0.018])
    adiabatic = model.energy_balance_residual(c, None, 305.0, None, RHO_CP)
    heated = model.energy_balance_residual(c, None, 305.0, None, RHO_CP, heat_flow=4.18e5)
    np.testing.assert_array_equal(heated[:-1], adiabatic[:-1])
    assert heated[-1] - adiabatic[-1] == pytest.approx(-4.18e5 / RHO_CP, rel=1e-12)
    _, T_dot = model.energy_balance_rates(c, 305.0, RHO_CP, heat_flow=4.18e5)
    assert T_dot == pytest.approx(-heated[-1], rel=1e-12)


def test_what_heat_exchange_refuses():
    with pytest.raises(ValueError, match="solvent_composition"):
        rx.simulate(documented(), c0={"A": 1.0}, t_span=(0.0, 1.0), heat_transfer=UA)
    with pytest.raises(ValueError, match="heat_transfer"):
        run(documented(), {"A": 1.0}, 1.0, T_surroundings=300.0)
    with pytest.raises(ValueError, match="negative"):
        run(documented(), {"A": 1.0}, 1.0, heat_transfer=-1.0)
