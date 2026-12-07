"""The scripts in examples/: each one runs, and what its docstring says holds.

The column example needs the built solver and is left to the integration tests.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import reactions as rx

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
NAMES = ["phosphate_ph_sweep", "enzyme_in_a_buffer", "temperature_cycle", "reactor_scale_up",
         "ph_standards"]


def load(name):
    spec = importlib.util.spec_from_file_location(f"example_{name}", EXAMPLES / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def example():
    """Each example module with the results of its run(), computed once."""
    cache = {}

    def get(name):
        if name not in cache:
            module = load(name)
            cache[name] = (module, module.run())
        return cache[name]

    return get


# --- phosphate_ph_sweep ---------------------------------------------------------

def test_ideal_crossings_sit_at_the_pkas(example):
    module, results = example("phosphate_ph_sweep")
    assert results["cases"]["ideal"]["crossings"] == pytest.approx(module.PKAS, abs=1e-4)


def test_salt_moves_each_crossing_as_davies_predicts(example):
    # Where acid and base are equally abundant, pH = pKa + log10(γ_base / γ_acid).
    # For step k the acid has charge -(k-1) and the base -k, so Davies gives a
    # shift of -(2k - 1) A f(I) at the ionic strength of that point.
    module, results = example("phosphate_ph_sweep")
    model = module.build_model(salt=True)
    crossings = results["cases"]["150 mM salt"]["crossings"]
    shifts = crossings - np.array(module.PKAS)
    for k, (pH, shift) in enumerate(zip(crossings, shifts), start=1):
        sweep = rx.solve_equilibrium_sweep(model, [pH], {form: module.TOTAL / 4 for form in module.FORMS})
        I = model.make_aux(model.make_state(sweep.c[0])).I / 1000.0
        f = np.sqrt(I) / (1.0 + np.sqrt(I)) - 0.3 * I
        assert shift == pytest.approx(-(2 * k - 1) * 0.509 * f, abs=1e-4)
    assert shifts == pytest.approx([-0.12, -0.36, -0.62], abs=0.006)


def test_buffer_capacity_peaks_at_the_middle_crossing(example):
    _, results = example("phosphate_ph_sweep")
    pH = results["pH"]
    middle = (pH > 5.0) & (pH < 9.5)
    for case in results["cases"].values():
        peak = pH[middle][np.argmax(case["capacity"][middle])]
        assert peak == pytest.approx(case["crossings"][1], abs=0.03)


# --- enzyme_in_a_buffer ---------------------------------------------------------

def test_buffer_is_made_up_neutral(example):
    module, _ = example("enzyme_in_a_buffer")
    model = module.build_model(enzyme=False)
    for phosphate in module.PHOSPHATE:
        buffer = module.make_up_buffer(phosphate)
        c = np.array([buffer.get(name, 0.0) for name in model.species_names])
        assert model.charges @ c == pytest.approx(0.0, abs=1e-9 * phosphate)


def test_both_buffers_start_at_the_same_ph(example):
    module, cases = example("enzyme_in_a_buffer")
    for case in cases.values():
        assert case["pH"][0] == pytest.approx(module.PH_START, abs=1e-6)
        assert case["conversion"][0] == pytest.approx(0.0, abs=1e-12)


def test_strong_buffer_keeps_the_enzyme_working(example):
    _, cases = example("enzyme_in_a_buffer")
    strong = cases[200.0]
    hour = np.argmin(np.abs(strong["t"] - 3600.0))
    assert strong["pH"].min() == pytest.approx(6.5, abs=0.01)
    assert strong["conversion"][hour] > 0.999


def test_weak_buffer_runs_out_and_the_enzyme_stops(example):
    _, cases = example("enzyme_in_a_buffer")
    weak = cases[20.0]
    assert np.all(np.diff(weak["pH"]) < 1e-9)
    assert weak["pH"][-1] == pytest.approx(4.4, abs=0.01)
    assert weak["activity"][-1] < 0.05 * weak["activity"][0]
    assert weak["conversion"][-1] < 0.5


# --- temperature_cycle ----------------------------------------------------------

def test_equilibrium_fractions_along_the_programme(example):
    module, _ = example("temperature_cycle")
    fractions = [module.equilibrium_fraction(T) for T in (280.0, 310.0, 340.0)]
    assert fractions == pytest.approx([0.84, 0.50, 0.20], abs=0.005)


def test_rate_constant_acts_on_activities(example):
    # At 310 K, K = 1 and k_f = 10 mol/(m^3 s) on activities is 0.01 1/s each
    # way, so pure A relaxes to the 50/50 mixture with 1/(k_f + k_r) = 50 s.
    module, _ = example("temperature_cycle")
    result = rx.simulate(module.build_model(), {"A": module.TOTAL}, t_span=(0.0, 100.0),
                         T=310.0, n_points=5)
    x = result.y[1] / module.TOTAL
    assert x == pytest.approx(0.5 * (1.0 - np.exp(-result.t / 50.0)), abs=1e-6)


def test_every_cycle_keeps_up_while_hot(example):
    _, cases = example("temperature_cycle")
    for case in cases.values():
        hot = np.argmin(np.abs(case["t"] - 1.5))
        assert case["T"][hot] == pytest.approx(340.0)
        assert case["x"][hot] == pytest.approx(case["equilibrium"][hot], abs=1e-3)


def test_faster_cycles_lag_further_behind(example):
    module, cases = example("temperature_cycle")
    lags = []
    for label in module.PERIODS:
        second = cases[label]["t"] >= 1.0
        lags.append(np.max(np.abs(cases[label]["x"] - cases[label]["equilibrium"])[second]))
    assert lags[0] < 0.02
    assert lags == sorted(lags)


def test_fast_cycle_freezes_on_cooling(example):
    _, cases = example("temperature_cycle")
    fast = cases["15 minutes"]
    assert fast["T"][-1] == pytest.approx(280.0)
    assert fast["equilibrium"][-1] == pytest.approx(0.84, abs=0.005)
    assert fast["x"][-1] == pytest.approx(0.54, abs=0.005)


# --- reactor_scale_up -----------------------------------------------------------

def test_cooling_falls_with_the_cube_root_of_the_volume(example):
    module, _ = example("reactor_scale_up")
    cooling = [module.cooling(volume) for volume in module.VESSELS.values()]
    assert cooling == pytest.approx([15000.0, 15000.0 / 100.0**(1 / 3), 15000.0 / 1e4**(1 / 3)])


def test_insulated_batch_heats_by_the_adiabatic_rise(example):
    module, cases = example("reactor_scale_up")
    water = module.WATER.species[0]
    rise = -module.DH * module.C_A0 / (water.density / water.molar_mass * water.heat_capacity)
    assert rise == pytest.approx(35.9, abs=0.05)
    insulated = cases["insulated"]
    assert insulated["T"] - module.T0 == pytest.approx(rise * insulated["conversion"], abs=1e-6)
    assert insulated["conversion"][-1] == pytest.approx(1.0, abs=1e-9)


def test_larger_vessels_run_hotter(example):
    module, cases = example("reactor_scale_up")
    rise = {label: case["T"].max() - module.T0 for label, case in cases.items()}
    assert rise["1 L lab"] == pytest.approx(1.0, abs=0.1)
    assert rise["100 L pilot"] == pytest.approx(6.0, abs=0.5)
    assert rise["10 m³ plant"] == pytest.approx(26.5, abs=0.05)
    assert rise["1 L lab"] < rise["100 L pilot"] < rise["10 m³ plant"] < rise["insulated"]
    assert cases["1 L lab"]["conversion"][-1] < 0.9
    assert cases["10 m³ plant"]["conversion"][-1] > 0.999


# --- ph_standards ---------------------------------------------------------------

def _at_25(case, key):
    return case[key][case["t"] == 25.0][0]


def test_every_standard_is_within_0_02_at_25_c(example):
    _, results = example("ph_standards")
    model = {label: _at_25(case, "model") for label, case in results.items()}
    assert model == pytest.approx({"phosphate 1:1": 6.877, "phosphate 1:3.5": 7.421,
                                   "Tris 1:3": 7.680, "KH2 citrate": 3.769}, abs=5e-4)
    for label, case in results.items():
        assert abs(model[label] - _at_25(case, "certified")) < 0.02


def test_without_activities_phosphate_comes_out_0_33_high(example):
    _, results = example("ph_standards")
    for label in ("phosphate 1:1", "phosphate 1:3.5"):
        case = results[label]
        assert case["ideal at 25 °C"] - _at_25(case, "certified") == pytest.approx(0.33, abs=0.01)


def test_tris_falls_with_temperature_as_its_standard_does(example):
    _, results = example("ph_standards")
    tris = results["Tris 1:3"]
    assert tris["t"][[0, -1]] == pytest.approx([0.0, 50.0])
    assert tris["certified"][-1] - tris["certified"][0] == pytest.approx(-1.401)
    assert tris["model"][-1] - tris["model"][0] == pytest.approx(-1.399, abs=5e-4)
    gap = tris["model"] - tris["certified"]
    assert [gap.max(), gap.min()] == pytest.approx([-0.018, -0.021], abs=5e-4)


def test_phosphate_falls_with_temperature_as_its_standards_do(example):
    # The reaction enthalpies and heat capacities in common.phosphate_equilibria(),
    # and the Davies A following the permittivity of common.water, move the model's
    # phosphate with temperature by 0.112 of the standards' 0.118. What is left of
    # the difference is the one at 25 °C, to within 0.004.
    module, results = example("ph_standards")
    for label, change, at_5, at_50 in (("phosphate 1:1", -0.1123, 0.0107, 0.0167),
                                       ("phosphate 1:3.5", -0.1125, 0.0035, 0.0088)):
        case = results[label]
        assert case["certified"][-1] - case["certified"][0] == pytest.approx(-0.118, abs=1e-3)
        assert case["model"][-1] - case["model"][0] == pytest.approx(change, abs=1e-4)
        gap = case["model"] - case["certified"]
        assert [gap[0], gap[-1]] == pytest.approx([at_5, at_50], abs=1e-4)
        assert np.max(np.abs(gap - gap[case["t"] == 25.0])) < 0.004
    gap = results["phosphate 1:3.5"]["model"] - results["phosphate 1:3.5"]["certified"]
    assert np.max(np.abs(gap)) < module.UNCERTAINTY


def test_reading_mol_per_kg_as_mol_per_l_moves_the_ph_little(example):
    # Water is lightest at 50 °C, 988.04 kg/m3, where concentrations fall 1.2 %
    # short of the molalities.
    module, _ = example("ph_standards")
    for system, recipe, _ in module.STANDARDS.values():
        model = module.build_model(system)
        diluted = {name: 0.98804 * m for name, m in recipe.items()}
        assert abs(module.ph(model, diluted, 323.15) - module.ph(model, recipe, 323.15)) < 0.002


# --- column_salt_gradient ------------------------------------------------------
# Running it needs the solver binary, so test_simulator_integration runs it; here
# only the input it writes is checked.

def test_column_example_writes_either_discretisation():
    column = load("column_salt_gradient")
    model = column.build_model(rx.ActivityCoefficientIdeal())
    c_feed = column.feed(model)

    def discretisation(*method):
        return column.column_config(model, c_feed, *method)["model"]["unit_001"]["discretization"]

    fv, dg = discretisation("FV"), discretisation("DG")
    assert {key: fv[key] for key in ("SPATIAL_METHOD", "FV_ARROW_HEAD_OPTIMIZATION", "NCOL")} == {
        "SPATIAL_METHOD": "FV", "FV_ARROW_HEAD_OPTIMIZATION": 0, "NCOL": 100}
    assert dg == {"SPATIAL_METHOD": "DG", "POLYDEG": 4, "NELEM": 20, "USE_ANALYTIC_JACOBIAN": 1}
    assert discretisation() == fv
    with pytest.raises(ValueError, match="FV or DG"):
        discretisation("WENO")


# --- every example --------------------------------------------------------------

REPORTED = {
    "phosphate_ph_sweep": "H2PO4- / HPO4-2        7.198        6.834  -0.364",
    "enzyme_in_a_buffer": "    200 mM     7.50   6.50   6.50",
    "temperature_cycle": "50 s at 310 K",
    "reactor_scale_up": "Adiabatic temperature rise: 35.9 K",
    "ph_standards": "KH2 citrate           3.776    3.769      -0.007   3.947",
}


@pytest.mark.parametrize("name", NAMES)
def test_report(example, name, capsys):
    module, results = example(name)
    module.report(results)
    assert REPORTED[name] in capsys.readouterr().out


@pytest.mark.parametrize("name", NAMES)
def test_plot_saves_a_png(example, name, tmp_path):
    pytest.importorskip("matplotlib")
    module, results = example(name)
    path = tmp_path / f"{name}.png"
    module.plot(results, path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize("name", NAMES)
def test_main_without_matplotlib(example, name, tmp_path, monkeypatch, capsys):
    module, results = example(name)
    monkeypatch.setattr(module, "run", lambda: results)
    monkeypatch.setitem(sys.modules, "matplotlib", None)     # import matplotlib now fails
    path = tmp_path / "figure.png"
    assert module.main(path) == 0
    out = capsys.readouterr().out
    assert REPORTED[name] in out
    assert "matplotlib is not installed, so no figure was saved." in out
    assert not path.exists()
