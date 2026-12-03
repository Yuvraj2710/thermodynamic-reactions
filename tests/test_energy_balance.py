"""The energy balance: reaction enthalpies, heat capacity, and temperature as a state."""

import numpy as np
import pytest

import reactions as rx

R = 8.314462618
WATER_M, WATER_RHO, WATER_CP = 0.018, 1000.0, 75.3        # the documentation's values
MECN_M, MECN_RHO, MECN_CP = 0.041, 786.0, 91.5


def solvent(name, molar_mass, density, heat_capacity):
    return rx.Component(name, species=[rx.Solvent(name, molar_mass=molar_mass, density=density,
                                                  heat_capacity=heat_capacity)])


def documented_model(dH=-20e3, extra=()):
    """The documentation's adiabatic example: A <-> B, van't Hoff K, Arrhenius kf."""
    K = rx.EquilibriumConstantVantHoff(dH=dH, dS=-50.0)
    return rx.ReactionModel(
        [rx.Component("A"), rx.Component("B"), solvent("water", WATER_M, WATER_RHO, WATER_CP),
         *extra],
        [rx.ThermodynamicReaction("A <-> B", mode="kinetic", equilibrium_constant=K,
                                  rate_constant=rx.RateConstantArrhenius(A=1e10, Ea=40e3))],
    )


def run(model, composition, t_end=5.0, T0=298.15, **kw):
    return rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, t_end), T=T0,
                       solvent_composition=composition, **kw)


# ── heat capacity ─────────────────────────────────────────────

def test_documented_heat_capacity_of_water():
    model = documented_model()
    c = np.array([0.0, 0.0, WATER_RHO / WATER_M])
    assert model.volumetric_heat_capacity(c) == pytest.approx(4.1833e6, rel=1e-4)


def test_heat_capacity_needs_a_species_that_has_one():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")], [
        rx.ThermodynamicReaction("A <-> B", mode="equil",
                                 equilibrium_constant=rx.EquilibriumConstant(2.0))])
    with pytest.raises(ValueError, match="heat capacity"):
        model.volumetric_heat_capacity(np.array([1.0, 1.0]))


# ── reaction enthalpies ───────────────────────────────────────

@pytest.mark.parametrize("K, T, expected", [
    (rx.EquilibriumConstant(4.0), 320.0, 0.0),
    (rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0), 320.0, -20e3),
    (rx.EquilibriumConstantVantHoffCp(dH=-20e3, dS=-50.0, dCp=200.0), 320.0,
     -20e3 + 200.0 * (320.0 - 298.15)),
    (rx.pKa(8.072, dH=47450.0), 310.0, 47450.0),
    # ln K = 1 + 0.02 T - 1e-5 T^2, so d ln K / dT = 0.02 - 2e-5 T
    (rx.EquilibriumConstantPolynomial([1.0, 0.02, -1e-5]), 320.0,
     R * 320.0**2 * (0.02 - 2e-5 * 320.0)),
    (rx.EquilibriumConstantCustom(lambda T: np.exp(2000.0 / T)), 320.0, -R * 2000.0),
    (rx.EquilibriumConstantTabulated([300.0, 340.0], [np.exp(3.0), np.exp(1.0)]), 320.0, None),
])
def test_reaction_enthalpy_of_each_equilibrium_constant(K, T, expected):
    if expected is None:
        # Linear interpolation of K: d ln K / dT = (dK/dT) / K at the midpoint.
        K_mid = 0.5 * (np.exp(3.0) + np.exp(1.0))
        expected = R * T**2 * ((np.exp(1.0) - np.exp(3.0)) / 40.0) / K_mid
    assert K.reaction_enthalpy(T) == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_thermodynamic_reaction_takes_its_enthalpy_from_K():
    rxn = rx.ThermodynamicReaction("A <-> B", mode="equil",
                                   equilibrium_constant=rx.EquilibriumConstantVantHoff(-20e3, -50.0))
    assert rxn.reaction_enthalpy(310.0) == pytest.approx(-20e3)


def test_mass_action_enthalpy_from_activation_energies():
    # kf / kr plays the part of K, so Ea_f - Ea_r is the reaction enthalpy.
    rxn = rx.MassActionReaction("A <-> B",
                                kf=rx.RateConstantArrhenius(A=1e6, Ea=40e3),
                                kr=rx.RateConstantArrhenius(A=1e7, Ea=60e3))
    assert rxn.reaction_enthalpy(310.0) == pytest.approx(-20e3, rel=1e-12)
    assert rxn.reaction_heat_capacity(310.0) == pytest.approx(0.0, abs=1e-6)
    assert rx.MassActionReaction("A <-> B", kf=2.0, kr=0.5).reaction_enthalpy(310.0) == 0.0


def test_enthalpy_is_unknown_without_thermodynamics_unless_given():
    mm = rx.MichaelisMenten(Vmax=1.0, Km=5.0, substrate="S")
    assert rx.EnzymaticReaction("S -> P", rate=mm).reaction_enthalpy(298.15) is None
    assert rx.MassActionReaction("S -> P", kf=1.0).reaction_enthalpy(298.15) is None
    assert rx.EnzymaticReaction("S -> P", rate=mm, enthalpy=-5e4).reaction_enthalpy(298.15) == -5e4
    assert rx.MassActionReaction("S -> P", kf=1.0, enthalpy=-1e4).reaction_enthalpy(298.15) == -1e4


# ── temperature as a state ────────────────────────────────────

def test_documented_adiabatic_run():
    # Documented: T rises from 298.150 K to 302.327 K and c_B reaches 873.74 mol/m3.
    result = run(documented_model(), {"water": 1.0})
    assert result.success
    assert result["T"][0] == pytest.approx(298.15)
    assert result["T"][-1] == pytest.approx(302.327, abs=1e-3)
    assert result.y[1, -1] == pytest.approx(873.74, abs=0.01)


@pytest.mark.parametrize("name, props", [
    ("water", (WATER_M, WATER_RHO, WATER_CP)),
    ("MeCN", (MECN_M, MECN_RHO, MECN_CP)),
])
def test_adiabatic_invariant(name, props):
    # With constant enthalpy and heat capacity, rho*Cp*T + dH*c_B cannot change.
    extra = () if name == "water" else (solvent(name, *props),)
    result = run(documented_model(extra=extra), {name: 1.0})
    rho_cp = props[1] / props[0] * props[2]
    invariant = rho_cp * result["T"] + (-20e3) * result.y[1]
    assert np.ptp(invariant) / abs(invariant[0]) < 1e-10


def test_acetonitrile_heats_more_than_water():
    # Its heat capacity per volume is 2.4 times lower, so the same heat warms it more.
    water_run = run(documented_model(), {"water": 1.0})
    mecn_run = run(documented_model(extra=(solvent("MeCN", MECN_M, MECN_RHO, MECN_CP),)),
                   {"MeCN": 1.0})
    assert mecn_run["T"][-1] - 298.15 > 2.0 * (water_run["T"][-1] - 298.15)


def test_solvent_gradient_sits_between_the_pure_solvents():
    extra = (solvent("MeCN", MECN_M, MECN_RHO, MECN_CP),)
    model = documented_model(extra=extra)
    gradient = run(model, {"water": lambda t: 1.0 - 0.4 * t / 5.0, "MeCN": lambda t: 0.4 * t / 5.0})
    water_only = run(model, {"water": 1.0})
    mecn_only = run(model, {"MeCN": 1.0})
    assert water_only["T"][-1] < gradient["T"][-1] < mecn_only["T"][-1]


def test_callable_fraction_matches_a_constant_one():
    model = documented_model()
    constant = run(model, {"water": 1.0})
    callable_ = run(model, {"water": lambda t: 1.0})
    np.testing.assert_allclose(callable_["T"], constant["T"], rtol=1e-12)


def test_endothermic_reaction_cools():
    result = run(documented_model(dH=20e3), {"water": 1.0})
    assert result["T"][-1] < 298.15


def test_enzymatic_reaction_with_a_given_enthalpy_heats():
    model = rx.ReactionModel(
        [rx.Component("S"), rx.Component("P"), solvent("water", WATER_M, WATER_RHO, WATER_CP)],
        [rx.EnzymaticReaction("S -> P", rate=rx.MichaelisMenten(Vmax=10.0, Km=50.0, substrate="S"),
                              enthalpy=-50e3)],
    )
    result = rx.simulate(model, c0={"S": 500.0}, t_span=(0.0, 200.0), T=298.15,
                         solvent_composition={"water": 1.0})
    rho_cp = WATER_RHO / WATER_M * WATER_CP
    invariant = rho_cp * result["T"] + (-50e3) * result.y[1]
    assert result["T"][-1] > 298.15
    assert np.ptp(invariant) / abs(invariant[0]) < 1e-10


# ── what the energy balance refuses ───────────────────────────

def test_temperature_programme_with_an_energy_balance_raises():
    with pytest.raises(ValueError, match="initial value"):
        rx.simulate(documented_model(), c0={"A": 1000.0}, t_span=(0.0, 5.0),
                    T=lambda t: 298.15 + t, solvent_composition={"water": 1.0})


def test_equilibrium_reactions_with_an_energy_balance_raise():
    model = rx.ReactionModel(
        [rx.Component("A"), rx.Component("B"), solvent("water", WATER_M, WATER_RHO, WATER_CP)],
        [rx.ThermodynamicReaction("A <-> B", mode="equil",
                                  equilibrium_constant=rx.EquilibriumConstant(2.0))])
    with pytest.raises(NotImplementedError, match="equilibrium-mode"):
        rx.simulate(model, c0={"A": 1.0}, t_span=(0.0, 1.0), solvent_composition={"water": 1.0})


def test_reaction_of_unknown_enthalpy_raises():
    model = rx.ReactionModel(
        [rx.Component("S"), rx.Component("P"), solvent("water", WATER_M, WATER_RHO, WATER_CP)],
        [rx.EnzymaticReaction("S -> P", rate=rx.MichaelisMenten(Vmax=1.0, Km=5.0, substrate="S"))])
    with pytest.raises(ValueError, match="enthalpy"):
        rx.simulate(model, c0={"S": 1.0}, t_span=(0.0, 1.0), solvent_composition={"water": 1.0})


def test_solvent_problems_raise():
    no_cp = rx.Component("water", species=[rx.Solvent("water", molar_mass=0.018, density=1000.0)])
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B"), no_cp], [
        rx.ThermodynamicReaction("A <-> B", mode="kinetic",
                                 equilibrium_constant=rx.EquilibriumConstant(2.0),
                                 rate_constant=rx.RateConstantFixed(1.0))])
    with pytest.raises(ValueError, match="heat_capacity"):
        rx.simulate(model, c0={"A": 1.0}, t_span=(0.0, 1.0), solvent_composition={"water": 1.0})
    with pytest.raises(ValueError, match="not a solvent"):
        rx.simulate(documented_model(), c0={"A": 1.0}, t_span=(0.0, 1.0),
                    solvent_composition={"ethanol": 1.0})
    with pytest.raises(ValueError, match="sum to 1"):
        rx.simulate(documented_model(), c0={"A": 1.0}, t_span=(0.0, 1.0),
                    solvent_composition={"water": 0.5})


# ── temperature in every result ───────────────────────────────

def test_every_result_reports_its_temperature():
    model = rx.ReactionModel([rx.Component("A"), rx.Component("B")], [
        rx.ThermodynamicReaction("A <-> B", mode="kinetic",
                                 equilibrium_constant=rx.EquilibriumConstant(4.0),
                                 rate_constant=rx.RateConstantFixed(2000.0))])
    constant = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 1.0), T=310.0)
    np.testing.assert_allclose(constant["T"], 310.0)

    ramp = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 1.0), T=lambda t: 300.0 + 5.0 * t)
    np.testing.assert_allclose(ramp["T"], 300.0 + 5.0 * ramp.t)

    equil = rx.ReactionModel([rx.Component("A"), rx.Component("B")], [
        rx.ThermodynamicReaction("A <-> B", mode="equil",
                                 equilibrium_constant=rx.EquilibriumConstant(4.0))])
    held = rx.simulate(equil, c0={"A": 1000.0}, t_span=(0.0, 1.0), T=305.0)
    np.testing.assert_allclose(held["T"], 305.0)
