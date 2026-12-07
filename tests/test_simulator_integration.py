"""Integration tests for the THERMODYNAMIC_REACTION model.

These run the compiled simulator binary, so they are skipped unless it is
available. Point SIMULATOR_CLI at the binary to run them elsewhere.

They cover what the Python unit tests cannot: that the C++ reaction model
computes the same physics, that its hand-derived analytic Jacobian matches the
one automatic differentiation produces, and that it holds up inside a column.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import reactions as rx
from reactions import common
from reactions.activity import water_relative_permittivity

h5py = pytest.importorskip("h5py")

# The build fixes the binary's filename, so that is what PATH is searched for.
SIMULATOR_CLI = os.environ.get("SIMULATOR_CLI") or shutil.which("cadet-cli")

pytestmark = pytest.mark.skipif(
    not (SIMULATOR_CLI and Path(SIMULATOR_CLI).exists()),
    reason="simulator binary not found; put it on PATH or set SIMULATOR_CLI",
)

T_END = 20.0
N_TIMES = 201
GROUP_KEYS = {"model", "solver", "return", "connections", "sections", "time_integrator",
              "discretization", "weno"}


def _batch_cstr(ncomp, init_c, reaction, analytic_jacobian=1):
    """A batch CSTR (no inlet, no outlet) with one liquid-phase reaction."""
    return {
        "model": {
            "NUNITS": 1,
            "connections": {"NSWITCHES": 1, "switch_000": {"CONNECTIONS": [], "SECTION": 0}},
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8},
            "unit_000": {
                "UNIT_TYPE": "CSTR",
                "NCOMP": ncomp,
                "INIT_C": init_c,
                "INIT_LIQUID_VOLUME": 1.0,
                "CONST_SOLID_VOLUME": 0.0,
                "USE_ANALYTIC_JACOBIAN": analytic_jacobian,
                "NREAC_LIQUID": 1,
                "liquid_reaction_000": reaction,
            },
        },
        "return": {
            "SPLIT_COMPONENTS_DATA": 0,
            "SPLIT_PORTS_DATA": 0,
            "unit_000": {"WRITE_SOLUTION_BULK": 1, "WRITE_SOLUTION_OUTLET": 1},
        },
        "solver": {
            "CONSISTENT_INIT_MODE": 1,
            "USER_SOLUTION_TIMES": np.linspace(0.0, T_END, N_TIMES).tolist(),
            "sections": {"NSEC": 1, "SECTION_TIMES": [0.0, T_END], "SECTION_CONTINUITY": []},
            "time_integrator": {
                "ABSTOL": 1e-10, "RELTOL": 1e-10, "ALGTOL": 1e-10,
                "INIT_STEP_SIZE": 1e-8, "MAX_STEPS": 1000000,
            },
            "NTHREADS": 1,
        },
    }


def _is_group(key):
    return (key in GROUP_KEYS or key.startswith("unit_") or key.startswith("sec_")
            or key.startswith("switch_") or "reaction_" in key)


def _write(f, prefix, obj):
    for key, value in obj.items():
        full = f"{prefix}/{key if _is_group(key) else key.upper()}"
        if isinstance(value, dict):
            _write(f, full, value)
        elif isinstance(value, str):
            f[full] = np.bytes_(value)
        elif isinstance(value, bool):
            f[full] = np.array([int(value)], dtype=np.int32)
        elif isinstance(value, int):
            f[full] = np.array([value], dtype=np.int32)
        elif isinstance(value, float):
            f[full] = np.array([value], dtype=np.float64)
        elif isinstance(value, list):
            arr = np.array(value)
            if arr.size == 0:
                f[full] = np.zeros(0, dtype=np.int32)
            elif arr.dtype.kind in "iu":
                f[full] = arr.astype(np.int32)
            else:
                f[full] = arr.astype(np.float64)
        else:
            raise TypeError(f"{full}: {type(value)}")


def run_simulation(model, output="unit_000/SOLUTION_BULK"):
    """Runs a model through the simulator binary and returns one solution array,
    or one per name for a tuple of names."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sim.h5"
        with h5py.File(path, "w") as f:
            _write(f, "/input", model)

        result = subprocess.run([SIMULATOR_CLI, str(path)], capture_output=True, text=True)
        assert result.returncode == 0, (
            f"simulator failed (exit {result.returncode})\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
        )

        with h5py.File(path, "r") as f:
            if isinstance(output, tuple):
                return tuple(np.array(f[f"/output/solution/{name}"]) for name in output)
            return np.array(f[f"/output/solution/{output}"])


KF, KEQ = 1.0, 2.0


def _thermo(**overrides):
    reaction = {
        "TYPE": "THERMODYNAMIC_REACTION",
        "THERMO_KFWD": [KF],
        "THERMO_KEQ": [KEQ],
        "THERMO_STOICHIOMETRY": [-1.0, 1.0],
        "THERMO_CREF": [1.0, 1.0],
        "THERMO_ACTIVITY_MODEL": "IDEAL",
    }
    reaction.update(overrides)
    return reaction


def _davies_charged(**overrides):
    return _thermo(
        THERMO_CHARGE=[0.0, -1.0],
        THERMO_ACTIVITY_MODEL="DAVIES",
        THERMO_IONIC_STRENGTH_BG=150.0,
        **overrides,
    )


def test_reproduces_mass_action_law_exactly():
    # With unit activity and c0 = 1 the model reduces to mass action kinetics,
    # which is the documented special case.
    mal = run_simulation(_batch_cstr(2, [1.0, 0.0], {
        "TYPE": "MASS_ACTION_LAW",
        "MAL_KFWD": [KF],
        "MAL_KBWD": [KF / KEQ],
        "MAL_STOICHIOMETRY": [-1.0, 1.0],
    }))
    thermo = run_simulation(_batch_cstr(2, [1.0, 0.0], _thermo()))
    assert np.max(np.abs(mal - thermo)) < 1e-12


def test_steady_state_satisfies_detailed_balance():
    out = run_simulation(_batch_cstr(2, [1.0, 0.0], _thermo()))
    c_a, c_b = out[-1]
    assert c_b / c_a == pytest.approx(KEQ, rel=1e-6)
    assert c_a + c_b == pytest.approx(1.0, abs=1e-8)


def test_equal_charges_cancel_the_activity_correction():
    # For a 1:1 reaction between equally charged species the activity
    # coefficients cancel, so the ratio stays at K even at high ionic strength.
    out = run_simulation(_batch_cstr(2, [1.0, 0.0], _thermo(
        THERMO_CHARGE=[-1.0, -1.0],
        THERMO_ACTIVITY_MODEL="DAVIES",
        THERMO_IONIC_STRENGTH_BG=150.0,
    )))
    c_a, c_b = out[-1]
    assert c_b / c_a == pytest.approx(KEQ, rel=1e-6)


def test_unequal_charges_shift_the_apparent_equilibrium():
    # Only the product is charged, so the ratio becomes K/gamma. The product
    # also raises the ionic strength it is corrected by, making the expected
    # ratio a fixed point.
    out = run_simulation(_batch_cstr(2, [1.0, 0.0], _davies_charged()))

    ratio = KEQ
    for _ in range(200):
        c_b = ratio / (1.0 + ratio)
        i_molar = (150.0 + 0.5 * c_b) / 1000.0
        sq = np.sqrt(i_molar)
        gamma = 10.0 ** (-0.509 * (sq / (1.0 + sq) - 0.3 * i_molar))
        ratio = KEQ / gamma

    assert out[-1, 1] / out[-1, 0] == pytest.approx(ratio, rel=1e-6)


def test_analytic_jacobian_matches_automatic_differentiation():
    # The activity coupling term d(ln gamma)/dI * dI/dc is derived by hand, so
    # it is checked against the AD Jacobian on the same problem.
    analytic = run_simulation(_batch_cstr(2, [1.0, 0.0], _davies_charged(), analytic_jacobian=1))
    autodiff = run_simulation(_batch_cstr(2, [1.0, 0.0], _davies_charged(), analytic_jacobian=0))
    assert np.max(np.abs(analytic - autodiff)) < 1e-10


def test_analytic_jacobian_for_higher_order_multivalent_reaction():
    # 2 A- <-> B(-2) exercises exponents above one and z^2 = 4 in the coupling.
    reaction = _thermo(
        THERMO_STOICHIOMETRY=[-2.0, 1.0],
        THERMO_CHARGE=[-1.0, -2.0],
        THERMO_ACTIVITY_MODEL="DAVIES",
        THERMO_IONIC_STRENGTH_BG=150.0,
    )
    analytic = run_simulation(_batch_cstr(2, [1.0, 0.0], reaction, analytic_jacobian=1))
    autodiff = run_simulation(_batch_cstr(2, [1.0, 0.0], reaction, analytic_jacobian=0))

    assert np.max(np.abs(analytic - autodiff)) < 1e-10
    c_a, c_b = analytic[-1]
    assert c_a + 2.0 * c_b == pytest.approx(1.0, abs=1e-8)


def test_rapid_equilibrium_is_imposed_from_the_start():
    # IS_KINETIC = 0 turns the reaction into an algebraic constraint, so the
    # very first output already sits at equilibrium instead of relaxing to it.
    out = run_simulation(_batch_cstr(2, [1.0, 0.0], _thermo(IS_KINETIC=[0])))
    assert out[0, 1] / out[0, 0] == pytest.approx(KEQ, rel=1e-6)
    assert out[0, 0] + out[0, 1] == pytest.approx(1.0, abs=1e-8)


def test_matches_the_python_solver_through_the_exported_configuration():
    # The whole bridge: build the model in Python with van't Hoff and Arrhenius
    # temperature dependence and the Davies A of water at T, export it, and check the
    # solver's steady state against the Python equilibrium solver.
    T = 320.0
    K_model = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)

    def build(mode, **kw):
        model = rx.ReactionModel(
            [rx.Component("A", charge=0), rx.Component("B-", charge=-1)],
            [rx.ThermodynamicReaction("A <-> B-", mode=mode,
                                      equilibrium_constant=K_model, **kw)],
            ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
            activity_coefficient=rx.ActivityCoefficientDavies(epsilon_r=water_relative_permittivity),
            T=T,
        )
        model.c_refs = np.array([1.0, 1.0])
        return model

    exported = rx.to_simulator_reaction(
        build("kinetic", rate_constant=rx.RateConstantArrhenius(A=1e6, Ea=20e3)), T=T
    )
    out = run_simulation(_batch_cstr(2, [1.0, 0.0], exported))

    expected = rx.solve_equilibrium(build("equil"), c0={"A": 1.0, "B-": 0.0}, T=T)

    assert out[-1, 0] == pytest.approx(expected["A"], rel=1e-6)
    assert out[-1, 1] == pytest.approx(expected["B-"], rel=1e-6)


# ── SIT, for salt beyond the range of Davies ──────────────────

def _sit_acetate(mode):
    """Acetate in NaCl with SIT, its proton transfer kinetic or at equilibrium."""
    kw = {"rate_constant": rx.RateConstantFixed(1.0)} if mode == "kinetic" else {}
    return rx.ReactionModel(
        [common.acetic_acid, common.H_plus,
         rx.Component("Na+", charge=+1), rx.Component("Cl-", charge=-1)],
        [rx.ThermodynamicReaction("HAc <-> Ac- + H+", mode=mode,
                                  equilibrium_constant=rx.pKa(4.756), **kw)],
        activity_coefficient=rx.ActivityCoefficientSIT(common.SIT_EPSILON),
    )


def test_sit_source_terms_match_the_python_model_in_2_molar_salt():
    # A batch's time derivatives at its start are the reaction source terms
    # themselves, so in 2 mol/L NaCl the solver's must be the Python model's. The
    # batch then comes to rest at the Python solver's equilibrium.
    model = _sit_acetate("kinetic")
    start = {"HAc": 50.0, "Ac-": 50.0, "H+": 0.01, "Na+": 2050.0, "Cl-": 2000.0}
    c0 = np.array([start[name] for name in model.species_names])
    config = _batch_cstr(c0.size, c0.tolist(), rx.to_simulator_reaction(model))
    config["return"]["unit_000"]["WRITE_SOLDOT_BULK"] = 1
    rates, out = run_simulation(config, output=("unit_000/SOLDOT_BULK", "unit_000/SOLUTION_BULK"))

    np.testing.assert_allclose(rates[0], -model.residual(c0, np.zeros(c0.size), 298.15),
                               rtol=1e-12, atol=0.0)
    expected = rx.solve_equilibrium(_sit_acetate("equil"), c0=start)
    np.testing.assert_allclose(out[-1], [expected[name] for name in model.species_names], rtol=1e-6)


def test_sit_analytic_jacobian_matches_automatic_differentiation():
    # A <-> B+ + C-, with B+ and C- interacting as the ions of a concentrated salt
    # do. Leaving the interaction term out of the analytic Jacobian makes the two
    # runs differ by about 1e-10; with it they agree to round-off.
    reaction = _thermo(
        THERMO_STOICHIOMETRY=[-1.0, 1.0, 1.0],
        THERMO_CREF=[1000.0, 1000.0, 1000.0],
        THERMO_CHARGE=[0.0, 1.0, -1.0],
        THERMO_ACTIVITY_MODEL="SIT",
        THERMO_SIT_EPSILON=[0.0, 0.0, 0.0,
                            0.0, 0.0, 0.15,
                            0.0, 0.15, 0.0],
    )
    init = [2000.0, 500.0, 500.0]
    analytic = run_simulation(_batch_cstr(3, init, reaction, analytic_jacobian=1))
    autodiff = run_simulation(_batch_cstr(3, init, reaction, analytic_jacobian=0))
    assert np.max(np.abs(analytic - autodiff)) < 1e-12


# ── inside a column ───────────────────────────────────────────

COLUMN_T_END = 3000.0
RAMP_START = 500.0


def _acetate_model(activity):
    return rx.ReactionModel(
        [common.acetic_acid, common.H_plus,
         rx.Component("Na+", charge=+1), rx.Component("Cl-", charge=-1)],
        common.acetic_acid_equilibria(),
        activity_coefficient=activity,
    )


def _acetate_column(model, salt_max=500.0):
    """Acetate buffer fed through a column while the NaCl in the feed ramps up.

    Of the column models only COLUMN_MODEL_1D solves rapid-equilibrium bulk
    reactions, and with FV only when the arrow-head optimisation is off.
    """
    names = model.species_names
    feed = rx.solve_equilibrium(
        model, c0={"HAc": 50.0, "Ac-": 50.0, "H+": 0.0, "Na+": 50.0, "Cl-": 0.0})
    feed["Cl-"] = 0.0
    c_feed = [feed[name] for name in names]
    n = len(names)

    ramp = [0.0] * n
    for ion in ("Na+", "Cl-"):
        ramp[names.index(ion)] = salt_max / (COLUMN_T_END - RAMP_START)

    def section(slope):
        return {"CONST_COEFF": c_feed, "LIN_COEFF": slope,
                "QUAD_COEFF": [0.0] * n, "CUBE_COEFF": [0.0] * n}

    config = {
        "model": {
            "NUNITS": 3,
            "connections": {"NSWITCHES": 1, "switch_000": {
                "SECTION": 0,
                "CONNECTIONS": [0, 1, -1, -1, 4e-8, 1, 2, -1, -1, 4e-8],
            }},
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10,
                       "SCHUR_SAFETY": 1e-8},
            "unit_000": {"UNIT_TYPE": "INLET", "NCOMP": n,
                         "INLET_TYPE": "PIECEWISE_CUBIC_POLY",
                         "sec_000": section([0.0] * n), "sec_001": section(ramp)},
            "unit_001": {
                "UNIT_TYPE": "COLUMN_MODEL_1D", "NCOMP": n,
                "GEOMETRY": "AXIAL_FLOW_CYLINDER", "FORWARD_FLOW": 1,
                "BED_LENGTH": 0.1, "CROSS_SECTION_AREA": 1e-4, "COL_POROSITY": 0.4,
                "COL_DISPERSION": 1e-7, "INIT_C": c_feed, "NPARTYPE": 0,
                "USE_ANALYTIC_JACOBIAN": 1, "NREAC_LIQUID": 1,
                "liquid_reaction_000": rx.to_simulator_reaction(model),
                "discretization": {
                    "SPATIAL_METHOD": "FV", "FV_ARROW_HEAD_OPTIMIZATION": 0,
                    "NCOL": 100, "RECONSTRUCTION": "WENO", "USE_ANALYTIC_JACOBIAN": 1,
                    "GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10,
                    "SCHUR_SAFETY": 1e-8,
                    "weno": {"BOUNDARY_MODEL": 0, "WENO_EPS": 1e-10, "WENO_ORDER": 3},
                },
            },
            "unit_002": {"UNIT_TYPE": "OUTLET", "NCOMP": n},
        },
        "return": {"SPLIT_COMPONENTS_DATA": 0, "SPLIT_PORTS_DATA": 0,
                   "unit_001": {"WRITE_SOLUTION_OUTLET": 1}},
        "solver": {
            "NTHREADS": 1,
            "CONSISTENT_INIT_MODE": 1,
            "USER_SOLUTION_TIMES": np.linspace(0.0, COLUMN_T_END, 301).tolist(),
            "sections": {"NSEC": 2, "SECTION_TIMES": [0.0, RAMP_START, COLUMN_T_END],
                         "SECTION_CONTINUITY": [0]},
            "time_integrator": {"ABSTOL": 1e-12, "RELTOL": 1e-8, "ALGTOL": 1e-12,
                                "INIT_STEP_SIZE": 1e-8, "MAX_STEPS": 1000000},
        },
    }
    return config, c_feed


def test_rapid_equilibrium_holds_throughout_a_column_salt_gradient():
    # The proton transfer sits at equilibrium everywhere in a column while the
    # feed salt ramps to 500 mol/m^3. Every outlet state must then already be an
    # equilibrium of the Python solver at its own ionic strength, which checks
    # the compiled activity correction against the independent implementation
    # across the whole range of compositions the gradient sweeps through.
    model = _acetate_model(rx.ActivityCoefficientDavies())
    config, c_feed = _acetate_column(model)
    out = run_simulation(config, output="unit_001/SOLUTION_OUTLET")
    names = model.species_names

    acetate = out[:, names.index("HAc")] + out[:, names.index("Ac-")]
    assert np.max(np.abs(acetate - (c_feed[0] + c_feed[1]))) < 1e-8

    for row in out[::25]:
        state = {name: max(float(c), 0.0) for name, c in zip(names, row)}
        expected = rx.solve_equilibrium(model, c0=state)
        assert expected["H+"] == pytest.approx(state["H+"], rel=1e-6)

    # The buffer holds its acid/base ratio, so p[H] moves by 2 * dlog10(gamma):
    # about -0.10 between the feed and the Davies minimum near I = 0.4 M.
    p_h = -np.log10(out[:, names.index("H+")] / rx.C_STANDARD)
    assert p_h.min() < p_h[0] - 0.09


def test_rapid_equilibrium_with_sit_holds_through_a_salt_ramp_to_2_molar():
    # Four times the range of Davies. Every outlet state is again an equilibrium of
    # the Python solver. p[H] = pKa + log10(gamma(H+) gamma(Ac-)) at a 1:1 ratio, so
    # it first falls with the Debye-Hückel term and then rises, from about 1 M, as
    # the interactions of H+ with Cl- and of Ac- with Na+ take over.
    model = _acetate_model(rx.ActivityCoefficientSIT(common.SIT_EPSILON))
    config, c_feed = _acetate_column(model, salt_max=2000.0)
    out = run_simulation(config, output="unit_001/SOLUTION_OUTLET")
    names = model.species_names

    # Held to the relative tolerance of 1e-8 on salt that reaches 2000 mol/m^3
    acetate = out[:, names.index("HAc")] + out[:, names.index("Ac-")]
    assert np.max(np.abs(acetate - (c_feed[0] + c_feed[1]))) < 1e-5

    for row in out[::25]:
        state = {name: max(float(c), 0.0) for name, c in zip(names, row)}
        expected = rx.solve_equilibrium(model, c0=state)
        assert expected["H+"] == pytest.approx(state["H+"], rel=1e-6)

    p_h = -np.log10(out[:, names.index("H+")] / rx.C_STANDARD)
    assert p_h.min() == pytest.approx(p_h[0] - 0.090, abs=0.005)
    assert p_h[-1] == pytest.approx(p_h[0] + 0.094, abs=0.005)


def test_the_column_example_agrees_between_finite_volumes_and_dg():
    # examples/column_salt_gradient.py runs with either discretisation. Both hold
    # the acetate total and differ by about 2e-5 in p[H]. Doubling the DG elements
    # moves p[H] by less than 1e-7, so the difference is the error of the 100
    # finite-volume cells.
    path = Path(__file__).resolve().parent.parent / "examples" / "column_salt_gradient.py"
    spec = importlib.util.spec_from_file_location("example_column_salt_gradient", path)
    column = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(column)

    model = column.build_model(rx.ActivityCoefficientDavies())
    c_feed = column.feed(model)
    names = model.species_names
    p_h = {}
    for label, method, refine in (("FV", "FV", {}), ("DG", "DG", {}),
                                  ("DG, 40 elements", "DG", {"NELEM": 40})):
        config = column.column_config(model, c_feed, method)
        config["model"]["unit_001"]["discretization"].update(refine)
        out = column.run(config)
        acetate = out[:, names.index("HAc")] + out[:, names.index("Ac-")]
        assert np.max(np.abs(acetate - (c_feed[0] + c_feed[1]))) < 1e-8
        p_h[label] = column.p_h(model, out)

    assert np.max(np.abs(p_h["FV"] - p_h["DG"])) == pytest.approx(2e-5, rel=0.25)
    assert np.max(np.abs(p_h["DG, 40 elements"] - p_h["DG"])) < 1e-7
    assert p_h["DG"][0] - p_h["DG"].min() == pytest.approx(0.10, abs=0.01)


def test_ideal_column_shows_no_salt_effect():
    # Without activity corrections the same gradient leaves the free proton
    # untouched, so the shift above comes from the activity model alone.
    model = _acetate_model(rx.ActivityCoefficientIdeal())
    config, _ = _acetate_column(model)
    out = run_simulation(config, output="unit_001/SOLUTION_OUTLET")

    h = out[:, model.species_names.index("H+")]
    assert np.ptp(h) / h[0] < 1e-9
