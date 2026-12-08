"""Fitting values to measurements, and the pH readings and titrations to fit them to."""

import numpy as np
import pytest

import reactions as rx
from reactions import common

KW = 1e-14
# acid in the sample and base in the titrant [mol/m³], and the sample's volume [mL]
C_ACID, C_BASE, V0 = 10.0, 100.0, 25.0
SODIUM_HYDROXIDE = {"Na+": C_BASE, "OH-": C_BASE}
VOLUMES = np.linspace(0.0, 4.0, 41)      # through the end point at 2.5 mL
PKA = 4.756


def weak_acid(pKa: float) -> rx.ReactionModel:
    """HA <-> A- + H+ and water, in ideal solution, with Kw fixed at 1e-14."""
    return rx.ReactionModel(
        components=[rx.Component("acid", species=[rx.Solute("HA"), rx.Solute("A-", charge=-1)]),
                    common.H_plus, common.OH_minus, common.water, rx.Component("Na+", charge=+1)],
        reactions=[rx.ThermodynamicReaction("HA <-> A- + H+", mode="equil",
                                            equilibrium_constant=rx.pKa(pKa)),
                   rx.ThermodynamicReaction("H2O <-> H+ + OH-", mode="equil",
                                            equilibrium_constant=rx.EquilibriumConstant(KW))],
    )


def titration(pKa: float) -> np.ndarray:
    return rx.titration_curve(weak_acid(pKa), {"HA": C_ACID}, SODIUM_HYDROXIDE, VOLUMES, V0)


def base_volume(pH: np.ndarray, pKa: float) -> np.ndarray:
    """The volume of base that brings the sample to pH, from its charge balance in mol/L:
    h + c_b·v/(V0 + v) = Kw/h + c_a·V0/(V0 + v) · Ka/(h + Ka)."""
    h, Ka = 10.0 ** -pH, 10.0 ** -pKa
    surplus = h - KW / h
    return V0 * (C_ACID / 1000.0 * Ka / (h + Ka) - surplus) / (C_BASE / 1000.0 + surplus)


def dpH_dpKa(pH: np.ndarray, pKa: float) -> np.ndarray:
    """The slope of the titration curve in pKa, from the same charge balance."""
    h, Ka = 10.0 ** -pH, 10.0 ** -pKa
    taken = C_ACID / 1000.0 * V0 / (V0 + VOLUMES) * Ka / (h + Ka) ** 2
    return taken / (1.0 + KW / h**2 + taken)


# ──────────────────────────────────────────────
# pH readings and titrations
# ──────────────────────────────────────────────

def test_a_titration_curve_is_the_exact_curve_of_a_weak_acid_and_a_strong_base():
    pH = titration(PKA)
    assert pH[0] < 3.5 and pH[-1] > 11.5
    np.testing.assert_allclose(base_volume(pH, PKA), VOLUMES, rtol=0.0, atol=1e-9)


def test_equilibrium_pH_is_of_the_proton_activity():
    model = rx.ReactionModel(
        components=[common.H_plus, common.OH_minus, common.water, rx.Component("Cl-", charge=-1)],
        reactions=[common.autoionization()],
        activity_coefficient=rx.ActivityCoefficientDavies(),
    )
    # 10 mM hydrochloric acid at 25 °C, where water gives Davies A = 0.509
    expected = 2.0 + 0.509 * (0.1 / 1.1 - 0.3 * 0.01)
    assert rx.equilibrium_pH(model, {"H+": 10.0, "Cl-": 10.0}, T=298.15) == pytest.approx(
        expected, rel=0.0, abs=1e-9)


@pytest.mark.parametrize("sample, volumes, sample_volume, match", [
    ({"NaOH": 1.0}, [0.0], V0, "no species 'NaOH'"),
    ({"HA": C_ACID}, [0.0, -1.0], V0, "not negative"),
    ({"HA": C_ACID}, [np.nan], V0, "finite"),
    ({"HA": C_ACID}, [0.0], 0.0, "sample_volume"),
], ids=["unknown species", "negative volume", "volume not finite", "no sample"])
def test_a_titration_that_cannot_be_made_up_is_refused(sample, volumes, sample_volume, match):
    with pytest.raises(ValueError, match=match):
        rx.titration_curve(weak_acid(PKA), sample, SODIUM_HYDROXIDE, volumes, sample_volume)


def test_a_model_without_protons_has_no_pH():
    model = rx.ReactionModel(components=[rx.Component("A"), rx.Component("B")], reactions=[
        rx.ThermodynamicReaction("A <-> B", mode="equil",
                                 equilibrium_constant=rx.EquilibriumConstant(4.0))])
    with pytest.raises(ValueError, match="no 'H\\+' species"):
        rx.equilibrium_pH(model, {"A": 1.0})


# ──────────────────────────────────────────────
# Fitting
# ──────────────────────────────────────────────

def test_a_pKa_is_fitted_to_a_titration_curve_with_its_standard_error():
    measured = titration(PKA)
    sigma = 0.01
    result = rx.fit(titration, measured, initial={"pKa": PKA - 0.5}, sigma=sigma)
    assert result.names == ["pKa"]
    assert result.values["pKa"] == pytest.approx(PKA, rel=0.0, abs=1e-9)
    # With sigma given, the covariance is σ²(JᵀJ)⁻¹, whatever the residuals are.
    exact = sigma / np.sqrt(np.sum(dpH_dpKa(measured, PKA) ** 2))
    assert result.standard_errors["pKa"] == pytest.approx(exact, rel=1e-6)
    np.testing.assert_allclose(result.predicted, measured, rtol=0.0, atol=1e-9)


def test_without_sigma_the_scatter_about_the_fit_sets_the_standard_error():
    measured = titration(PKA) + np.random.default_rng(79).normal(0.0, 0.01, VOLUMES.size)
    result = rx.fit(titration, measured, initial={"pKa": PKA - 0.5})
    fitted = result.values["pKa"]
    np.testing.assert_allclose(result.predicted, titration(fitted), rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(result.residuals, result.predicted - measured, rtol=0.0, atol=1e-15)
    scatter = np.sqrt(np.sum(result.residuals**2) / (VOLUMES.size - 1))
    exact = scatter / np.sqrt(np.sum(dpH_dpKa(result.predicted, fitted) ** 2))
    assert result.standard_errors["pKa"] == pytest.approx(exact, rel=1e-6)
    assert abs(fitted - PKA) < 3.0 * exact


def test_a_rate_constant_and_its_activation_energy_are_fitted_to_time_courses():
    """k_f(T) = k_ref exp(-Ea/R (1/T - 1/T_ref)) through simulate, against the exact
    relaxation of A <-> B: c_B = c_0 K/(1 + K) (1 - exp(-(k_f/c°)(1 + 1/K) t))."""
    R, T_ref, K, c0 = 8.314462618, 298.15, 4.0, 1000.0
    temperatures, times = (290.0, 310.0, 330.0), np.linspace(0.0, 60.0, 31)

    def exact(log10_k, Ea):
        rates = [10.0**log10_k * np.exp(-1e3 * Ea / R * (1.0 / T - 1.0 / T_ref)) / 1000.0
                 * (1.0 + 1.0 / K) for T in temperatures]
        return np.concatenate([c0 * K / (1.0 + K) * (1.0 - np.exp(-rate * times))
                               for rate in rates])

    def simulated(log10_k, Ea):          # Ea in kJ/mol
        model = rx.ReactionModel(
            components=[rx.Component("A"), rx.Component("B")],
            reactions=[rx.ThermodynamicReaction(
                "A <-> B", mode="kinetic", equilibrium_constant=rx.EquilibriumConstant(K),
                rate_constant=rx.RateConstantArrhenius(
                    A=10.0**log10_k * np.exp(1e3 * Ea / (R * T_ref)), Ea=1e3 * Ea))],
        )
        return np.concatenate([rx.simulate(model, {"A": c0}, (times[0], times[-1]), T=T,
                                           n_points=times.size, rtol=1e-10).y[1]
                               for T in temperatures])

    truth = np.array([np.log10(50.0), 50.0])
    sigma = 2.0
    result = rx.fit(simulated, exact(*truth), initial={"log10_k": 1.2, "Ea": 35.0}, sigma=sigma)
    assert result.values["log10_k"] == pytest.approx(truth[0], rel=0.0, abs=1e-9)
    assert result.values["Ea"] == pytest.approx(truth[1], rel=0.0, abs=1e-7)

    step = 1e-6
    jac = np.column_stack([(exact(*(truth + e)) - exact(*(truth - e))) / (2.0 * step)
                           for e in step * np.eye(2)]) / sigma
    np.testing.assert_allclose(result.covariance, np.linalg.inv(jac.T @ jac), rtol=1e-5)
    np.testing.assert_allclose(np.diag(result.correlation), 1.0, rtol=1e-12)


def test_a_bound_holds_the_fit_back():
    result = rx.fit(titration, titration(PKA), initial={"pKa": 4.0}, bounds={"pKa": (3.0, 4.5)})
    assert result.values["pKa"] == pytest.approx(4.5, rel=0.0, abs=1e-8)


def test_values_the_measurements_cannot_tell_apart_have_infinite_errors():
    x = np.arange(5.0)
    result = rx.fit(lambda a, b: (a + b) * x, 3.0 * x, initial={"a": 1.0, "b": 1.0}, sigma=0.1)
    assert result.values["a"] + result.values["b"] == pytest.approx(3.0, rel=1e-9)
    assert np.isinf(result.standard_errors["a"]) and np.isinf(result.standard_errors["b"])


def test_a_value_the_prediction_does_not_depend_on_leaves_the_others_determined():
    x = np.arange(5.0)
    result = rx.fit(lambda a, b: a * x, 3.0 * x, initial={"a": 1.0, "b": 1.0}, sigma=0.1)
    assert result.values == pytest.approx({"a": 3.0, "b": 1.0}, rel=1e-9)
    assert result.standard_errors["a"] == pytest.approx(0.1 / np.linalg.norm(x), rel=1e-6)
    assert np.isinf(result.standard_errors["b"])

    alone = rx.fit(lambda b: 3.0 * x, 3.0 * x, initial={"b": 1.0}, sigma=0.1)
    assert alone.values["b"] == 1.0 and np.isinf(alone.standard_errors["b"])


def test_a_step_into_a_solve_that_fails_is_taken_back():
    failed = []

    def predict(p):
        if p <= 1.0:
            failed.append(p)
            raise rx.ConvergenceError("no equilibrium found")
        return [np.log(p), np.log(p)]

    # The trust region starts as wide as the starting value, so the first step
    # goes from 100 to 0, where the solve fails.
    result = rx.fit(predict, [np.log(5.0)] * 2, initial={"p": 100.0})
    assert failed
    assert result.values["p"] == pytest.approx(5.0, rel=1e-9)


def test_a_solve_that_fails_at_the_initial_values_is_reported():
    def predict(p):
        raise rx.ConvergenceError("no equilibrium found")

    with pytest.raises(rx.ConvergenceError, match="no equilibrium found"):
        rx.fit(predict, [1.0], initial={"p": 0.0})


def test_a_fit_that_runs_out_of_evaluations_says_so():
    with pytest.raises(rx.ConvergenceError, match="before reaching max_evaluations \\(1\\)"):
        rx.fit(lambda p: [np.exp(p)] * 2, [np.exp(5.0)] * 2, initial={"p": 0.0}, max_evaluations=1)


@pytest.mark.parametrize("measured, initial, kwargs, match", [
    ([1.0], {"a": 0.0, "b": 0.0}, {}, "2 values cannot be fitted to 1 measurements"),
    ([1.0, 2.0, 3.0], {"a": 0.0}, {}, "shape \\(2,\\) for measurements of shape \\(3,\\)"),
    ([1.0, 2.0], {"a": 0.0}, {"sigma": [0.1, 0.0]}, "sigma"),
    ([1.0, 2.0], {"a": 0.0}, {"bounds": {"b": (0.0, 1.0)}}, "'b', which is not in initial"),
    ([1.0, 2.0], {"a": 2.0}, {"bounds": {"a": (0.0, 1.0)}}, "'a' lies outside its bounds"),
    ([1.0, 2.0], {"a": -1.0}, {}, "not finite at the initial values"),
    ([1.0, np.nan], {"a": 0.0}, {}, "measurements have to be finite"),
    ([1.0, 2.0], {"a": np.inf}, {}, "initial values have to be finite"),
    ([1.0, 2.0], {}, {}, "at least one value"),
], ids=["too few measurements", "shape", "sigma", "bound of no value", "outside bounds",
        "not finite", "measurement not finite", "initial not finite", "nothing to fit"])
def test_a_fit_that_is_not_posed_is_refused(measured, initial, kwargs, match):
    def predict(**values):
        a = values.get("a", 0.0)
        return [a if a > -0.5 else np.nan, a]

    with pytest.raises(ValueError, match=match):
        rx.fit(predict, measured, initial, **kwargs)
