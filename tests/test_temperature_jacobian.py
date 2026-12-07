"""The temperature block: ∂F/∂T and the energy balance Jacobian against finite differences.

References are central differences, in T with a 1e-3 K step and in c with a step
relative to each concentration, accurate to about 1e-9.
"""

import numpy as np
import pytest

import reactions as rx
from reactions import common
from reactions.core import Solute

R = 8.314462618
T_EVAL = 310.0
RHO_CP = 4.18e6


def water_epsilon_r(T):
    t = T - 273.15
    return 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3


def fd_temperature(model, c, T=T_EVAL, prescribed=None, h=1e-3):
    return (model.residual(c, None, T + h, prescribed)
            - model.residual(c, None, T - h, prescribed)) / (2.0 * h)


def assert_matches_fd(model, c, T=T_EVAL, prescribed=None):
    c = np.asarray(c, dtype=float)
    derivative = model.temperature_derivative(c, None, T, prescribed)
    reference = fd_temperature(model, c, T, prescribed)
    scale = np.max(np.abs(reference))
    assert scale > 0.0
    np.testing.assert_allclose(derivative, reference, rtol=1e-6, atol=1e-9 * scale)
    return derivative


A, B = rx.Component("A"), rx.Component("B")
ACID = rx.Component("acid", species=[Solute("HA", charge=0), Solute("A-", charge=-1)])
PROTON = rx.Component("H+", charge=+1)
WATER = rx.Component("water", species=[
    rx.Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])


def documented_reaction(**kw):
    return rx.ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
        rate_constant=rx.RateConstantArrhenius(A=1e10, Ea=40e3), **kw)


ACID_K = rx.EquilibriumConstantVantHoffCp(dH=5e3, dS=-80.0, dCp=-150.0)
ACID_KF = rx.RateConstantArrhenius(A=1e8, Ea=30e3)


def acid_reaction(mode="kinetic"):
    kw = {"rate_constant": ACID_KF} if mode == "kinetic" else {}
    return rx.ThermodynamicReaction("HA <-> A- + H+", mode=mode, equilibrium_constant=ACID_K, **kw)


def davies_acid_model(mode="kinetic", extra=()):
    return rx.ReactionModel([ACID, PROTON, *extra], [acid_reaction(mode)],
                            ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                            activity_coefficient=rx.ActivityCoefficientDavies(epsilon_r=water_epsilon_r))


# ── the constants ─────────────────────────────────────────────

EQUILIBRIUM_CONSTANTS = {
    "fixed": rx.EquilibriumConstant(4.0),
    "van't Hoff": rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0),
    "Kirchhoff": rx.EquilibriumConstantVantHoffCp(dH=5e3, dS=-80.0, dCp=-150.0),
    "polynomial": rx.EquilibriumConstantPolynomial([1.0, 0.01, -2e-5]),
    "custom": rx.EquilibriumConstantCustom(lambda T: np.exp(3000.0 / T - 8.0)),
    "tabulated": rx.EquilibriumConstantTabulated([280.0, 300.0, 320.0], [6.0, 4.0, 3.0]),
}


@pytest.mark.parametrize("K", EQUILIBRIUM_CONSTANTS.values(), ids=EQUILIBRIUM_CONSTANTS.keys())
def test_dlnK_dT_of_each_equilibrium_constant(K):
    h = 1e-3
    reference = (np.log(K.K(T_EVAL + h)) - np.log(K.K(T_EVAL - h))) / (2.0 * h)
    assert K.dlnK_dT(T_EVAL) == pytest.approx(reference, rel=1e-6, abs=1e-12)
    assert K.reaction_enthalpy(T_EVAL) == pytest.approx(R * T_EVAL**2 * K.dlnK_dT(T_EVAL), rel=1e-12,
                                                        abs=1e-9)


def test_closed_forms_are_exact():
    assert EQUILIBRIUM_CONSTANTS["van't Hoff"].dlnK_dT(T_EVAL) == -20e3 / (R * T_EVAL**2)
    assert EQUILIBRIUM_CONSTANTS["Kirchhoff"].reaction_heat_capacity(T_EVAL) == -150.0
    arrhenius = rx.RateConstantArrhenius(A=1e10, Ea=40e3)
    assert arrhenius.dkf_dT(T_EVAL) == arrhenius.kf(T_EVAL) * 40e3 / (R * T_EVAL**2)


@pytest.mark.parametrize("name, expected", [
    ("fixed", 0.0), ("van't Hoff", 0.0), ("Kirchhoff", -150.0),
    ("polynomial", None), ("custom", 0.0), ("tabulated", None),
])
def test_reaction_heat_capacity_of_each_equilibrium_constant(name, expected):
    # ΔrCp = dΔrH/dT; the custom K has ln K = 3000/T - 8, so ΔrH = -3000 R is constant.
    K = EQUILIBRIUM_CONSTANTS[name]
    if expected is None:
        h = 1e-2
        expected = (K.reaction_enthalpy(T_EVAL + h) - K.reaction_enthalpy(T_EVAL - h)) / (2.0 * h)
    assert K.reaction_heat_capacity(T_EVAL) == pytest.approx(expected, rel=1e-5, abs=1e-4)


@pytest.mark.parametrize("k", [
    rx.RateConstantFixed(5.0),
    rx.RateConstantArrhenius(A=1e10, Ea=40e3),
    rx.RateConstantPolynomial([2.0, 0.01]),
    rx.RateConstantTabulated([280.0, 300.0, 320.0], [1.0, 2.0, 5.0]),
], ids=["fixed", "Arrhenius", "polynomial", "tabulated"])
def test_dkf_dT_of_each_rate_constant(k):
    h = 1e-3
    reference = (k.kf(T_EVAL + h) - k.kf(T_EVAL - h)) / (2.0 * h)
    assert k.dkf_dT(T_EVAL) == pytest.approx(reference, rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("activity", [
    rx.ActivityCoefficientDavies(epsilon_r=water_epsilon_r),
    rx.ActivityCoefficientDavies(epsilon_r=70.0),
    rx.ActivityCoefficientDebyeHuckel(epsilon_r=water_epsilon_r),
    rx.ActivityCoefficientDebyeHuckel(epsilon_r=70.0),
    rx.ActivityCoefficientSIT({("H+", "A-"): 0.1}, epsilon_r=water_epsilon_r),
], ids=["Davies ε(T)", "Davies ε fixed", "Debye-Hückel ε(T)", "Debye-Hückel ε fixed", "SIT ε(T)"])
def test_activity_temperature_derivative(activity):
    model = rx.ReactionModel([ACID, PROTON], [], ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
                             activity_coefficient=activity)
    c = np.array([80.0, 20.0, 0.05])

    def ln_gamma(T):
        return np.log(model.make_aux(model.make_state(c, T)).gamma)

    state = model.make_state(c, T_EVAL)
    derivative = activity.dlngamma_dT(state, model.make_aux(state), model.charges)
    h = 1e-3
    reference = (ln_gamma(T_EVAL + h) - ln_gamma(T_EVAL - h)) / (2.0 * h)
    assert np.max(np.abs(reference)) > 1e-5
    np.testing.assert_allclose(derivative, reference, rtol=1e-6, atol=1e-12)


def test_activity_without_epsilon_r_does_not_move_with_temperature():
    model = rx.ReactionModel([ACID, PROTON], [])
    state = model.make_state(np.array([80.0, 20.0, 0.05]), T_EVAL)
    aux = model.make_aux(state)
    for activity in (rx.ActivityCoefficientIdeal(), rx.ActivityCoefficientDavies(),
                     rx.ActivityCoefficientDebyeHuckel(), rx.ActivityCoefficientSIT({})):
        np.testing.assert_array_equal(activity.dlngamma_dT(state, aux, model.charges), 0.0)


# ── dF/dT of the residual ─────────────────────────────────────

def test_documented_flux_temperature_derivative():
    # Docs: ∂φ/∂T = (d ln k_f/dT) φ + k_r (d ln K/dT) P_r. For A <-> B the A row of
    # the residual is ċ_A + φ, so its temperature derivative is ∂φ/∂T itself.
    model = rx.ReactionModel([A, B], [documented_reaction()])
    c = np.array([700.0, 300.0])
    K = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    kf = rx.RateConstantArrhenius(A=1e10, Ea=40e3)
    a_A, a_B = c / 1000.0
    flux = kf.kf(T_EVAL) * (a_A - a_B / K.K(T_EVAL))
    documented = (40e3 / (R * T_EVAL**2) * flux
                  + kf.kf(T_EVAL) / K.K(T_EVAL) * (-20e3 / (R * T_EVAL**2)) * a_B)
    derivative = assert_matches_fd(model, c)
    assert derivative[0] == pytest.approx(documented, rel=1e-12)


TEMPERATURE_CASES = {
    "Kirchhoff K, Davies ε(T)": (davies_acid_model(), [80.0, 20.0, 0.05]),
    "equilibrium row, Davies ε(T)": (davies_acid_model(mode="equil"), [80.0, 20.0, 0.05]),
    "equilibrium row, Davies in common.water": (rx.ReactionModel(
        [ACID, PROTON, common.water], [acid_reaction("equil")],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientDavies()),
        [80.0, 20.0, 0.05, 55.5e3]),
    "equilibrium row, SIT in common.water": (rx.ReactionModel(
        [ACID, PROTON, rx.Component("Na+", charge=+1), rx.Component("Cl-", charge=-1),
         common.water], [acid_reaction("equil")],
        activity_coefficient=rx.ActivityCoefficientSIT(
            {("Na+", "A-"): 0.08, ("H+", "Cl-"): 0.12, ("Na+", "Cl-"): 0.03})),
        [80.0, 20.0, 0.05, 1000.0, 980.0, 55.5e3]),
    "equilibrium row, Debye-Hückel": (rx.ReactionModel(
        [ACID, PROTON], [acid_reaction("equil")], ionic_strength=rx.IonicStrengthBackground(I_bg=50.0),
        activity_coefficient=rx.ActivityCoefficientDebyeHuckel(epsilon_r=water_epsilon_r)),
        [80.0, 20.0, 0.05]),
    "mass action, Arrhenius kf and kr": (rx.ReactionModel([A, B], [rx.MassActionReaction(
        "A <-> B", kf=rx.RateConstantArrhenius(A=1e6, Ea=50e3),
        kr=rx.RateConstantArrhenius(A=1e5, Ea=30e3))]), [700.0, 300.0]),
    "tabulated K, polynomial kf": (rx.ReactionModel([A, B], [rx.ThermodynamicReaction(
        "A <-> B", mode="kinetic",
        equilibrium_constant=rx.EquilibriumConstantTabulated([280.0, 300.0, 320.0], [6.0, 4.0, 3.0]),
        rate_constant=rx.RateConstantPolynomial([2.0, 0.01]))]), [700.0, 300.0]),
    "custom rate, differenced": (rx.ReactionModel([A, B], [rx.EnzymaticReaction(
        "A -> B", rate=rx.CustomRate(
            lambda s, a, idx: 1e-3 * np.exp(0.05 * (s.T - 298.15)) * s.c[idx["A"]]))]),
        [700.0, 300.0]),
    "custom equilibrium row, differenced": (rx.ReactionModel([A, B], [rx.CustomReaction(
        "A <-> B", mode="equil", rate=rx.CustomRate(
            lambda s, a, idx: np.exp(0.02 * (s.T - 298.15)) * 2.0 * s.c[idx["A"]] - 0.5 * s.c[idx["B"]]))]),
        [700.0, 300.0]),
    "custom activity model, differenced": (rx.ReactionModel(
        [ACID, PROTON], [acid_reaction()],
        activity_coefficient=rx.ActivityCoefficientCustom(
            lambda s, aux, z: np.exp(-1e-3 * (s.T - 298.15) * z**2))),
        [80.0, 20.0, 0.05]),
}


@pytest.mark.parametrize("model, c", TEMPERATURE_CASES.values(), ids=TEMPERATURE_CASES.keys())
def test_temperature_derivative_matches_differences(model, c):
    assert_matches_fd(model, c)


def test_the_activity_term_matters():
    # With A(T) through ε_r(T) the activities move with temperature. The documented
    # formula leaves that out and misses the reference by far more than the tolerance.
    model = davies_acid_model()
    c = np.array([80.0, 20.0, 0.05])
    state = model.make_state(c, T_EVAL)
    aux = model.make_aux(state)
    a = c * aux.gamma / 1000.0
    kf, K = ACID_KF.kf(T_EVAL), ACID_K.K(T_EVAL)
    flux = kf * (a[0] - a[1] * a[2] / K)
    without = (ACID_KF.dkf_dT(T_EVAL) / kf * flux + kf / K * ACID_K.dlnK_dT(T_EVAL) * a[1] * a[2])
    reference = fd_temperature(model, c)[0]          # the HA row is ċ_HA + φ
    assert abs(without - reference) > 1e-3 * abs(reference)
    assert model.temperature_derivative(c, None, T_EVAL)[0] == pytest.approx(reference, rel=1e-6)


def test_prescribed_rows_are_zero():
    model = davies_acid_model()
    c = np.array([80.0, 20.0, 0.05])
    derivative = assert_matches_fd(model, c, prescribed={2})
    assert derivative[2] == 0.0


# ── the energy balance ────────────────────────────────────────

def test_energy_balance_residual_is_the_documented_one():
    # F_c = ċ - S φ and F_T = Ṫ + ΔrH φ / ρC_p.
    model = rx.ReactionModel([A, B, WATER], [documented_reaction()])
    c = np.array([700.0, 300.0, 1000.0 / 0.018])
    K = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    flux = rx.RateConstantArrhenius(A=1e10, Ea=40e3).kf(T_EVAL) * (0.7 - 0.3 / K.K(T_EVAL))
    res = model.energy_balance_residual(c, np.array([1.0, 2.0, 0.0]), T_EVAL, 0.5, RHO_CP)
    np.testing.assert_allclose(res, [1.0 + flux, 2.0 - flux, 0.0, 0.5 - 20e3 * flux / RHO_CP],
                               rtol=1e-12)


def fd_energy_balance_jacobian(model, y, prescribed=None):
    def residual(y):
        return model.energy_balance_residual(y[:-1], None, y[-1], None, RHO_CP, prescribed)

    columns = []
    for k in range(y.size):
        h = 1e-3 if k == y.size - 1 else 1e-6 * abs(y[k])
        step = np.zeros_like(y)
        step[k] = h
        columns.append((residual(y + step) - residual(y - step)) / (2.0 * h))
    return np.column_stack(columns)


ACID_STATE = [80.0, 20.0, 0.05, 1000.0 / 0.018]
ENERGY_BALANCE_CASES = {
    # Kirchhoff K gives the temperature corner a ΔrCp term; Davies with ε_r(T)
    # couples the activities to both c and T.
    "Davies acid": (davies_acid_model(extra=(WATER,)), ACID_STATE, None),
    "Davies acid, H+ prescribed": (davies_acid_model(extra=(WATER,)), ACID_STATE, {2}),
    # kf/kr stands in for K, so ΔrH and ΔrCp are differenced from the rate constants.
    "mass action": (rx.ReactionModel([A, B, WATER], [rx.MassActionReaction(
        "A <-> B", kf=rx.RateConstantArrhenius(A=1e10, Ea=40e3),
        kr=rx.RateConstantPolynomial([-5.0, 0.02, -1e-5]))]), [600.0, 400.0, 1000.0 / 0.018], None),
}


@pytest.mark.parametrize("model, c, prescribed", ENERGY_BALANCE_CASES.values(),
                         ids=ENERGY_BALANCE_CASES.keys())
def test_energy_balance_jacobian_matches_differences(model, c, prescribed):
    y = np.append(c, T_EVAL)
    jac = model.energy_balance_jacobian(y[:-1], y[-1], RHO_CP, prescribed)
    reference = fd_energy_balance_jacobian(model, y, prescribed)
    for row, expected in zip(jac, reference):
        scale = max(np.max(np.abs(expected)), 1e-300)
        np.testing.assert_allclose(row, expected, rtol=1e-6, atol=1e-9 * scale)
    if prescribed:
        assert not np.any(jac[list(prescribed)])


def test_simulate_uses_the_energy_balance_jacobian(monkeypatch):
    model = rx.ReactionModel([A, B, WATER], [documented_reaction()])
    calls = []
    original = model.energy_balance_jacobian

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "energy_balance_jacobian", spy)
    result = rx.simulate(model, c0={"A": 1000.0}, t_span=(0.0, 5.0), T=298.15,
                         solvent_composition={"water": 1.0})
    assert calls
    assert result["T"][-1] == pytest.approx(302.327, abs=1e-3)
    assert result.y[1, -1] == pytest.approx(873.74, abs=0.01)


def test_energy_balance_residual_form_checks_the_model():
    # The residual form covers kinetic reactions; energy_balance_rates covers the rest.
    c = np.array([700.0, 300.0, 1000.0 / 0.018])
    with_equilibrium = rx.ReactionModel([A, B, WATER], [rx.ThermodynamicReaction(
        "A <-> B", mode="equil", equilibrium_constant=rx.EquilibriumConstant(4.0))])
    with pytest.raises(NotImplementedError, match="energy_balance_rates"):
        with_equilibrium.energy_balance_jacobian(c, T_EVAL, RHO_CP)
    with pytest.raises(NotImplementedError, match="energy_balance_rates"):
        with_equilibrium.energy_balance_residual(c, None, T_EVAL, None, RHO_CP)
    unknown_enthalpy = rx.ReactionModel([A, B, WATER], [rx.EnzymaticReaction(
        "A -> B", rate=rx.MichaelisMenten(Vmax=1.0, Km=200.0, substrate="A"))])
    with pytest.raises(ValueError, match="enthalpy"):
        unknown_enthalpy.energy_balance_residual(c, None, T_EVAL, None, RHO_CP)
