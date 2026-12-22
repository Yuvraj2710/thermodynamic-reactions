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
              "discretization", "weno", "sensitivity", "external"}


def _batch_cstr(ncomp, init_c, reaction, analytic_jacobian=1):
    """A batch stirred tank (no inlet, no outlet) with one liquid-phase reaction."""
    return {
        "model": {
            "NUNITS": 1,
            "connections": {"NSWITCHES": 1, "switch_000": {"CONNECTIONS": [], "SECTION": 0}},
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8},
            "unit_000": {
                "UNIT_TYPE": "STIRRED_TANK",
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
            or key.startswith("switch_") or key.startswith("particle_type_")
            or key.startswith("param_") or key.startswith("source_") or "reaction_" in key)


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
    or one per name for a tuple of names. A name is in /output/solution unless it
    starts with /."""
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
            def read(name):
                return np.array(f[name if name.startswith("/") else f"/output/solution/{name}"])

            if isinstance(output, tuple):
                return tuple(read(name) for name in output)
            return read(output)


def simulator_error(model):
    """Runs a model the simulator has to refuse and returns what it printed."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sim.h5"
        with h5py.File(path, "w") as f:
            _write(f, "/input", model)
        result = subprocess.run([SIMULATOR_CLI, str(path)], capture_output=True, text=True)

    assert result.returncode != 0, "the simulator ran a model it should have refused"
    return result.stdout + result.stderr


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
    # which is the documented special case, and comes to rest at K.
    mal = run_simulation(_batch_cstr(2, [1.0, 0.0], {
        "TYPE": "MASS_ACTION_LAW",
        "MAL_KFWD": [KF],
        "MAL_KBWD": [KF / KEQ],
        "MAL_STOICHIOMETRY": [-1.0, 1.0],
    }))
    thermo = run_simulation(_batch_cstr(2, [1.0, 0.0], _thermo()))
    assert np.max(np.abs(mal - thermo)) < 1e-12

    c_a, c_b = thermo[-1]
    assert c_b / c_a == pytest.approx(KEQ, rel=1e-6)
    assert c_a + c_b == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("stoichiometry, kf, kr, names", [
    ("A <-> B", 2.0, 0.5, ["A", "B"]),
    ("A <-> B + C", 0.5, 0.01, ["A", "B", "C"]),
], ids=["first order both ways", "second order backward"])
def test_an_exported_mass_action_reaction_runs_as_the_python_one(stoichiometry, kf, kr, names):
    # The solver takes the rate in activities c / c°, the Python mass action in
    # concentrations. Exported with k_f and k_r unscaled, A <-> B went 1000 times too
    # slowly, ending at A = 9.61 instead of 2 from 10, and A <-> B + C came to rest
    # elsewhere, at A = 9.90 instead of 1.46.
    model = rx.ReactionModel([rx.Component(name) for name in names],
                             [rx.MassActionReaction(stoichiometry, kf=kf, kr=kr)])
    start = {name: (10.0 if name == "A" else 0.0) for name in names}
    out = run_simulation(_batch_cstr(len(names), list(start.values()),
                                     rx.to_simulator_reaction(model)))

    expected = rx.simulate(model, start, (0.0, T_END), n_points=N_TIMES, rtol=1e-12, atol=1e-14)
    assert np.ptp(out[:, 0]) > 5.0
    np.testing.assert_allclose(out, expected.y.T, rtol=0.0, atol=1e-8)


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

def _column_example():
    """examples/column_salt_gradient.py, loaded as a module."""
    path = Path(__file__).resolve().parent.parent / "examples" / "column_salt_gradient.py"
    spec = importlib.util.spec_from_file_location("example_column_salt_gradient", path)
    column = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(column)
    return column


def _column_example_run(column, label, method="DG", refine=None):
    """The example's column under one of its activity models: the model, the
    outlet and the outlet p[H].

    The acetate total is held to the relative tolerance of 1e-8 on salt that
    reaches 2000 mol/m^3. Every outlet state is already an equilibrium of the
    Python solver at its own ionic strength, which checks the compiled activity
    model against the Python one across the compositions the ramp sweeps through.
    """
    model = column.build_model(column.ACTIVITY[label])
    c_feed = column.feed(model)
    config = column.column_config(model, c_feed, method)
    config["model"]["unit_001"]["discretization"].update(refine or {})
    out = column.run(config)
    names = model.species_names
    acetate = out[:, names.index("HAc")] + out[:, names.index("Ac-")]
    assert np.max(np.abs(acetate - (c_feed[0] + c_feed[1]))) < 1e-5

    for row in out[::25]:
        state = {name: max(float(c), 0.0) for name, c in zip(names, row)}
        expected = rx.solve_equilibrium(model, c0=state)
        assert expected["H+"] == pytest.approx(state["H+"], rel=1e-8)
    return model, out, column.p_h(model, out)


def test_the_column_example_agrees_between_finite_volumes_and_dg():
    # examples/column_salt_gradient.py runs with either discretisation. With SIT
    # both differ by about 7e-5 in p[H]. Doubling the DG elements moves p[H] by
    # less than 1e-7, so the difference is the error of the 100 finite-volume
    # cells. p[H] falls by 0.090 and ends 0.094 above where it started.
    column = _column_example()
    p_h = {label: _column_example_run(column, "SIT", method, refine)[2]
           for label, method, refine in (("FV", "FV", {}), ("DG", "DG", {}),
                                         ("DG, 40 elements", "DG", {"NELEM": 40}))}

    assert np.max(np.abs(p_h["FV"] - p_h["DG"])) == pytest.approx(7e-5, rel=0.25)
    assert np.max(np.abs(p_h["DG, 40 elements"] - p_h["DG"])) < 1e-7
    assert p_h["DG"][0] - p_h["DG"].min() == pytest.approx(0.090, abs=0.0005)
    assert p_h["DG"][-1] - p_h["DG"][0] == pytest.approx(0.094, abs=0.0005)


def test_davies_follows_sit_in_the_column_example_only_within_its_range():
    # Davies stays within 0.017 of SIT up to its limit of about 0.5 M. Above it the
    # -0.3*I term carries p[H] 0.079 above SIT by the end, past the ideal value.
    column = _column_example()
    model, out, sit = _column_example_run(column, "SIT")
    davies = _column_example_run(column, "Davies")[2]
    ideal = _column_example_run(column, "Ideal")[2]

    within = column.ionic_strength(model, out) <= column.DAVIES_LIMIT
    assert np.max(np.abs(davies - sit)[within]) == pytest.approx(0.017, abs=0.0005)
    assert davies[-1] - sit[-1] == pytest.approx(0.079, abs=0.0005)
    assert davies[-1] > ideal[-1]
    assert np.ptp(ideal) < 1e-12


@pytest.mark.parametrize("law", ["IDEAL", "DAVIES", "MASS_ACTION_LAW"])
def test_the_analytic_jacobian_keeps_a_reactant_that_dips_below_zero(law):
    # A + B <-> C with A fed into a bed of B. DG overshoots at the front of A and takes
    # it to about -1 % of the feed. The rate keeps A as it is there, but the analytic
    # Jacobian took it as zero and lost the derivative of the forward rate by B, which
    # moved its run 2.5e-10 away from the run with AD. The solver's own MASS_ACTION_LAW
    # did the same, 3.2e-10 away, until the eighth patch. Now the two agree to 1e-13.
    if law == "MASS_ACTION_LAW":
        reaction = {"TYPE": "MASS_ACTION_LAW", "MAL_KFWD": [1.0], "MAL_KBWD": [0.25],
                    "MAL_STOICHIOMETRY": [-1.0, -1.0, 1.0]}
    else:
        reaction = _thermo(THERMO_KFWD=[1.0], THERMO_KEQ=[4.0],
                           THERMO_STOICHIOMETRY=[-1.0, -1.0, 1.0], THERMO_CREF=[1.0, 1.0, 1.0],
                           THERMO_ACTIVITY_MODEL=law)
    if law == "DAVIES":
        reaction.update(THERMO_CHARGE=[1.0, -1.0, 0.0], THERMO_IONIC_STRENGTH_BG=150.0)

    def column(analytic_jacobian):
        config = _column_with_pores(reaction, "DG", ncomp=3)
        unit = config["model"]["unit_001"]
        unit["INIT_C"] = unit["particle_type_000"]["INIT_CP"] = [0.0, 1.0, 0.0]
        unit["USE_ANALYTIC_JACOBIAN"] = analytic_jacobian
        unit["discretization"]["USE_ANALYTIC_JACOBIAN"] = analytic_jacobian
        return config

    analytic, autodiff = (run_simulation(column(analytic_jacobian), output=(
        "unit_001/SOLUTION_OUTLET", "unit_001/SOLUTION_PARTICLE"))
        for analytic_jacobian in (1, 0))

    assert np.min(autodiff[1][..., 0]) < -1e-3
    for a, b in zip(analytic, autodiff):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=2e-12)


# ── rapid equilibrium from an empty or a dilute start ─────────

def _buffer_equilibrium(column, model, start):
    """The equilibrium of the start's totals by the Python solver, zero in each species
    the start holds none of."""
    if not np.any(start):
        return np.zeros_like(start)
    names = model.species_names
    c = rx.solve_equilibrium(model, c0=dict(zip(names, start)), T=column.T)
    return np.array([c[name] if value > 0.0 else 0.0 for name, value in zip(names, start)])


@pytest.mark.parametrize("analytic_jacobian", [1, 0], ids=["analytic", "AD"])
@pytest.mark.parametrize("dilution", [1e-3, 1e-6])
def test_the_tank_equilibrates_a_dilute_start(dilution, analytic_jacobian):
    # The buffer of the column example, diluted, is off its equilibrium, since the acid
    # dissociates further on dilution. A rapid equilibrium is a constraint on
    # activities, which the dilution makes small beside the conservation rows of
    # consistent initialisation, in mol/m^3. Until the constraint was scaled by the
    # reference concentration the initialisation could not meet it, and the
    # integrator failed at t = 0.
    column = _column_example()
    model = column.build_model(column.ACTIVITY["Davies"])
    start = dilution * column.feed(model)
    out = run_simulation(_batch_cstr(len(start), start.tolist(),
                                     rx.to_simulator_reaction(model, T=column.T), analytic_jacobian))

    np.testing.assert_allclose(out[0], _buffer_equilibrium(column, model, start), rtol=1e-8, atol=1e-20)
    np.testing.assert_allclose(out[-1], out[0], rtol=1e-8, atol=1e-20)


@pytest.mark.parametrize("analytic_jacobian", [1, 0], ids=["analytic", "AD"])
@pytest.mark.parametrize("start", ["empty", "1e-10 of each", "a millionth of the feed",
                                   "a thousandth of the feed"])
@pytest.mark.parametrize("discretization", [("FV", {}), ("DG", {"POLYDEG": 1, "NELEM": 50})],
                         ids=["FV", "DG of degree 1"])
def test_the_column_equilibrates_an_empty_or_a_dilute_start(discretization, start, analytic_jacobian):
    # From an empty bed a Newton step took the ionic strength below zero, where the
    # square root of Davies has no value, and from a dilute one consistent
    # initialisation could not meet the equilibrium. Either way the integrator failed
    # at t = 0. Now the first outlet is the start at equilibrium, and the buffer
    # flushes the column in its five residence times. DG of a higher degree overshoots
    # around the front of the feed, which takes the totals the reaction conserves below
    # zero ahead of it. Past a margin set by Ka the equilibrium has no solution there,
    # and the integrator fails within 0.1 s, with the solver's own MASS_ACTION_LAW too.
    method, settings = discretization
    column = _column_example()
    model = column.build_model(column.ACTIVITY["Davies"])
    c_feed = column.feed(model)
    init = {"empty": 0.0 * c_feed, "1e-10 of each": np.full(len(c_feed), 1e-10),
            "a millionth of the feed": 1e-6 * c_feed, "a thousandth of the feed": 1e-3 * c_feed}[start]
    config = column.column_config(model, c_feed, method)
    config["model"]["unit_001"]["INIT_C"] = init.tolist()
    config["model"]["unit_001"]["discretization"].update(settings)
    config["model"]["unit_001"]["discretization"]["USE_ANALYTIC_JACOBIAN"] = analytic_jacobian
    config["solver"]["sections"] = {"NSEC": 1, "SECTION_TIMES": [0.0, 500.0], "SECTION_CONTINUITY": []}
    config["solver"]["USER_SOLUTION_TIMES"] = np.linspace(0.0, 500.0, 51).tolist()
    out = column.run(config)

    np.testing.assert_allclose(out[0], _buffer_equilibrium(column, model, init), rtol=1e-8, atol=1e-20)
    np.testing.assert_allclose(out[-1], c_feed, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("method", ["FV", "DG"])
def test_the_column_example_runs_the_same_with_the_ad_jacobian(method):
    # The conserved moiety rows of the rapid equilibrium widen the band of the column's
    # Jacobian. The column counted the AD directions that seed it before it configured
    # the reaction, so with too few the integrator failed at t = 0, from the feed at
    # equilibrium too. The seventh patch counts them again afterwards.
    column = _column_example()
    model = column.build_model(column.ACTIVITY["Davies"])
    c_feed = column.feed(model)
    outlets = []
    for analytic_jacobian in (1, 0):
        config = column.column_config(model, c_feed, method)
        config["model"]["unit_001"]["discretization"]["USE_ANALYTIC_JACOBIAN"] = analytic_jacobian
        outlets.append(column.run(config))

    assert np.ptp(outlets[1][:, model.species_names.index("Na+")]) > 100.0
    np.testing.assert_allclose(outlets[1], outlets[0], rtol=1e-6, atol=1e-9)


# ── on the bound phase ────────────────────────────────────────

V_LIQUID, V_SOLID = 1e-3, 1.7e-3
TANK_PHASE_RATIO = V_LIQUID / V_SOLID
TANK_OUTPUT = ("unit_000/SOLUTION_BULK", "unit_000/SOLUTION_SOLID",
               "unit_000/SOLDOT_BULK", "unit_000/SOLDOT_SOLID")


def _tank_with_resin(init_c, nbound, init_q, phase, reaction, analytic_jacobian=1):
    """A closed tank whose particles are in rapid equilibrium with its liquid. The
    reaction runs among their bound states (phase "solid") or between those and the
    liquid ("cross_phase")."""
    config = _batch_cstr(len(init_c), init_c, reaction, analytic_jacobian)
    unit = config["model"]["unit_000"]
    del unit["NREAC_LIQUID"], unit["liquid_reaction_000"]
    unit.update({
        "INIT_LIQUID_VOLUME": V_LIQUID, "CONST_SOLID_VOLUME": V_SOLID, "NPARTYPE": 1,
        "particle_type_000": {
            "NBOUND": nbound, "HAS_FILM_DIFFUSION": False, "INIT_CS": init_q,
            f"NREAC_{phase.upper()}": 1, f"{phase}_reaction_000": reaction,
        },
    })
    config["return"]["unit_000"].update(
        {"WRITE_SOLUTION_SOLID": 1, "WRITE_SOLDOT_BULK": 1, "WRITE_SOLDOT_SOLID": 1})
    return config


def test_a_reaction_among_bound_states_relaxes_at_its_first_order_rate():
    # B1 <-> B2 on the resin, exported from a model of the two alone. With a = q/1000
    # the rate is (kf/1000)(q1 - q2/K), so q1 relaxes at (kf/1000)(1 + 1/K) onto the
    # share 1/(1 + K) of the total, and the liquid is left as it was.
    model = rx.ReactionModel([rx.Component("B1"), rx.Component("B2")], [rx.ThermodynamicReaction(
        "B1 <-> B2", mode="kinetic", equilibrium_constant=rx.EquilibriumConstant(3.0),
        rate_constant=rx.RateConstantFixed(500.0))])
    config = _tank_with_resin([2.0, 0.5], [1, 1], [1.5, 0.25], "solid",
                              rx.to_simulator_reaction(model, bound=["B1", "B2"]))
    c, q, _, _ = run_simulation(config, output=TANK_OUTPUT)

    t = np.linspace(0.0, T_END, N_TIMES)
    q1_end = 1.75 / (1.0 + 3.0)
    expected = q1_end + (1.5 - q1_end) * np.exp(-0.5 * (1.0 + 1.0 / 3.0) * t)
    assert np.max(np.abs(q[:, 0] - expected)) < 1e-8
    assert np.max(np.abs(q.sum(axis=1) - 1.75)) < 1e-12
    assert np.max(np.abs(c - c[0])) < 1e-12


# A reaction of the solver's own between two bound states, a and b, on a particle type with
# fewer bound states than components and on one with more. In a solid reaction group the
# rows of its matrices are the bound states.
SOLID_GROUP_CASES = pytest.mark.parametrize("nbound, init_q, a, b", [
    ([1, 1, 0], [1.5, 0.25], 0, 1),
    ([2, 1], [0.4, 1.5, 0.25], 1, 2),
], ids=["fewer bound states than components", "more bound states than components"])


def _between(nbound, a, b, value_a=-1.0, value_b=1.0):
    """A row for each bound state, value_a in that of a and value_b in that of b."""
    row = [0.0] * sum(nbound)
    row[a], row[b] = value_a, value_b
    return row


@SOLID_GROUP_CASES
@pytest.mark.parametrize("analytic_jacobian", [1, 0], ids=["analytic Jacobian", "AD Jacobian"])
def test_the_solvers_mass_action_law_takes_a_row_per_bound_state_in_a_solid_group(
        nbound, init_q, a, b, analytic_jacobian):
    # q_a relaxes at kf + kb onto the share kb / (kf + kb) of q_a + q_b, and nothing
    # else moves.
    kf, kb = 0.5, 0.2
    reaction = {"TYPE": "MASS_ACTION_LAW", "MAL_KFWD": [kf], "MAL_KBWD": [kb],
                "MAL_STOICHIOMETRY": _between(nbound, a, b)}
    config = _tank_with_resin([2.0, 0.5, 1.0][:len(nbound)], nbound, init_q, "solid", reaction,
                              analytic_jacobian)
    c, q, _, _ = run_simulation(config, output=TANK_OUTPUT)

    t = np.linspace(0.0, T_END, N_TIMES)
    total = init_q[a] + init_q[b]
    end = kb / (kf + kb) * total
    assert np.max(np.abs(q[:, a] - (end + (init_q[a] - end) * np.exp(-(kf + kb) * t)))) < 1e-8
    assert np.max(np.abs(q[:, a] + q[:, b] - total)) < 1e-12
    others = [k for k in range(len(init_q)) if k not in (a, b)]
    assert np.max(np.abs(q[:, others] - q[0, others]), initial=0.0) < 1e-12
    assert np.max(np.abs(c - c[0])) < 1e-12


@SOLID_GROUP_CASES
@pytest.mark.parametrize("analytic_jacobian", [1, 0], ids=["analytic Jacobian", "AD Jacobian"])
def test_the_solvers_michaelis_menten_takes_a_row_per_bound_state_in_a_solid_group(
        nbound, init_q, a, b, analytic_jacobian):
    # The substrate q_a turns into q_b at vmax q_a / (Km + q_a), whose exact integral is
    # Km ln(q_a(0) / q_a) + q_a(0) - q_a = vmax t, and nothing else moves.
    vmax, km = 0.1, 0.8
    reaction = {"TYPE": "MICHAELIS_MENTEN", "MM_VMAX": [vmax],
                "MM_KMM": _between(nbound, a, b, km, 0.0),
                "MM_STOICHIOMETRY": _between(nbound, a, b)}
    config = _tank_with_resin([2.0, 0.5, 1.0][:len(nbound)], nbound, init_q, "solid", reaction,
                              analytic_jacobian)
    c, q, _, _ = run_simulation(config, output=TANK_OUTPUT)

    t = np.linspace(0.0, T_END, N_TIMES)
    substrate = q[:, a]
    assert substrate[-1] < 0.5 * init_q[a]
    integral = km * np.log(init_q[a] / substrate) + init_q[a] - substrate
    assert np.max(np.abs(integral - vmax * t)) < 1e-7
    assert np.max(np.abs(q[:, a] + q[:, b] - init_q[a] - init_q[b])) < 1e-12
    others = [k for k in range(len(init_q)) if k not in (a, b)]
    assert np.max(np.abs(q[:, others] - q[0, others]), initial=0.0) < 1e-12
    assert np.max(np.abs(c - c[0])) < 1e-12


EXCHANGE_BOUND = ["RNa", "R2Ca"]
EXCHANGE_CASES = pytest.mark.parametrize("activity, start", [
    (rx.ActivityCoefficientDavies(),
     {"Na+": 10.0, "Ca2+": 20.0, "Cl-": 50.0, "RNa": 100.0, "R2Ca": 0.0}),
    (rx.ActivityCoefficientSIT({("Na+", "Cl-"): 0.03, ("Ca2+", "Cl-"): 0.14}),
     {"Na+": 1000.0, "Ca2+": 20.0, "Cl-": 1040.0, "RNa": 100.0, "R2Ca": 0.0}),
], ids=["Davies", "SIT in 1 M salt"])


def _exchange(mode, activity):
    """Ca2+ + 2 RNa <-> R2Ca + 2 Na+ between a solution and the sites of an ion exchanger.

    Davies and SIT give Ca2+ another activity coefficient than Na+ squared, so unlike
    an exchange of two monovalent ions this one depends on the activity model.
    """
    rate = {"rate_constant": rx.RateConstantFixed(1e6)} if mode == "kinetic" else {}
    return rx.ReactionModel(
        [rx.Component("Na+", charge=+1), rx.Component("Ca2+", charge=+2),
         rx.Component("Cl-", charge=-1), rx.Component("RNa"), rx.Component("R2Ca")],
        [rx.ThermodynamicReaction("Ca2+ + 2 RNa <-> R2Ca + 2 Na+", mode=mode,
                                  equilibrium_constant=rx.EquilibriumConstant(4.0), **rate)],
        activity_coefficient=activity,
    )


def _exchange_tank(model, start, analytic_jacobian=1):
    """The model's batch in a tank. Python holds the sites per liquid volume, c, and
    the tank per solid volume, q = beta c."""
    c0 = np.array([start[name] for name in model.species_names])
    reaction = rx.to_simulator_reaction(model, bound=EXCHANGE_BOUND, phase_ratio=TANK_PHASE_RATIO)
    config = _tank_with_resin(c0[:3].tolist(), [1, 1, 0], (TANK_PHASE_RATIO * c0[3:]).tolist(),
                              "cross_phase", reaction, analytic_jacobian)
    return c0, config


@EXCHANGE_CASES
def test_ion_exchange_across_the_phases_matches_the_python_model(activity, start):
    # The tank's rates at the start are the Python model's, those of the bound states
    # scaled by beta = V_l / V_s, and it comes to rest at the Python equilibrium with
    # sodium, calcium and the sites all conserved.
    model = _exchange("kinetic", activity)
    c0, config = _exchange_tank(model, start)
    c, q, c_dot, q_dot = run_simulation(config, output=TANK_OUTPUT)

    rates = -model.residual(c0, np.zeros(c0.size), 298.15)
    np.testing.assert_allclose(c_dot[0], rates[:3], rtol=1e-12, atol=1e-12 * np.abs(rates).max())
    np.testing.assert_allclose(q_dot[0], TANK_PHASE_RATIO * rates[3:], rtol=1e-12)

    expected = rx.solve_equilibrium(_exchange("equil", activity), c0=start)
    np.testing.assert_allclose(c[-1], [expected[name] for name in ("Na+", "Ca2+", "Cl-")], rtol=1e-10)
    np.testing.assert_allclose(q[-1] / TANK_PHASE_RATIO, [expected[name] for name in EXCHANGE_BOUND],
                               rtol=1e-10)

    for liquid, bound in ((c[:, 0], q[:, 0]), (c[:, 1], q[:, 1])):
        moles = liquid * V_LIQUID + bound * V_SOLID
        assert np.ptp(moles) < 1e-12 * moles[0]
    sites = q[:, 0] + 2.0 * q[:, 1]
    assert np.ptp(sites) < 1e-12 * sites[0]


@EXCHANGE_CASES
def test_analytic_jacobian_across_the_phases_matches_automatic_differentiation(activity, start):
    # Leaving beta out of the bound rows of the analytic Jacobian moves the two runs
    # apart by 3e-9 with Davies and by 1.5e-8 with SIT. With it they agree to 1e-12.
    model = _exchange("kinetic", activity)
    output = ("unit_000/SOLUTION_BULK", "unit_000/SOLUTION_SOLID")
    analytic = run_simulation(_exchange_tank(model, start, analytic_jacobian=1)[1], output=output)
    autodiff = run_simulation(_exchange_tank(model, start, analytic_jacobian=0)[1], output=output)
    for a, b in zip(analytic, autodiff):
        assert np.max(np.abs(a - b)) < 1e-11


def test_ion_exchange_in_a_column_loads_the_resin_to_equilibrium_and_closes_the_balances():
    # Resin in its sodium form takes up calcium from a feed in NaCl until the outlet is
    # the feed. Every cell's resin then holds the Python equilibrium with the feed,
    # with beta = eps_p / (1 - eps_p) for the pores, and what went in less what came
    # out is what the column gained, in its bulk liquid, pores and resin.
    eps_c, eps_p, flow, area, length = 0.4, 0.75, 4e-8, 1e-4, 0.1
    beta, sites = eps_p / (1.0 - eps_p), 200.0
    t_end, n_times = 3000.0, 1001
    feed, init_c = [50.0, 5.0, 60.0], [50.0, 0.0, 50.0]
    activity = rx.ActivityCoefficientDavies()

    def section():
        return {"CONST_COEFF": feed, "LIN_COEFF": [0.0] * 3,
                "QUAD_COEFF": [0.0] * 3, "CUBE_COEFF": [0.0] * 3}

    config = {
        "model": {
            "NUNITS": 3,
            "connections": {"NSWITCHES": 1, "switch_000": {
                "SECTION": 0, "CONNECTIONS": [0, 1, -1, -1, flow, 1, 2, -1, -1, flow]}},
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8},
            "unit_000": {"UNIT_TYPE": "INLET", "NCOMP": 3,
                         "INLET_TYPE": "PIECEWISE_CUBIC_POLY", "sec_000": section()},
            "unit_001": {
                "UNIT_TYPE": "COLUMN", "NCOMP": 3,
                "GEOMETRY": "CYLINDER", "FLOW_DIRECTION": 1,
                "BED_LENGTH": length, "CROSS_SECTION_AREA": area, "COL_POROSITY": eps_c,
                "COL_DISPERSION": 1e-7, "INIT_C": init_c, "NPARTYPE": 1,
                "USE_ANALYTIC_JACOBIAN": 1,
                "particle_type_000": {
                    "HAS_FILM_DIFFUSION": True, "HAS_PORE_DIFFUSION": False,
                    "PAR_POROSITY": eps_p, "PAR_RADIUS": 4.5e-5, "FILM_DIFFUSION": [1e-5] * 3,
                    "NBOUND": [1, 1, 0], "INIT_CP": init_c, "INIT_CS": [sites, 0.0],
                    "NREAC_CROSS_PHASE": 1,
                    "cross_phase_reaction_000": rx.to_simulator_reaction(
                        _exchange("kinetic", activity), bound=EXCHANGE_BOUND, phase_ratio=beta),
                },
                "discretization": {
                    "SPATIAL_METHOD": "FV", "NCOL": 20, "RECONSTRUCTION": "WENO",
                    "USE_ANALYTIC_JACOBIAN": 1, "GS_TYPE": 1, "MAX_KRYLOV": 0,
                    "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8,
                    "weno": {"BOUNDARY_MODEL": 0, "WENO_EPS": 1e-10, "WENO_ORDER": 3},
                },
            },
            "unit_002": {"UNIT_TYPE": "OUTLET", "NCOMP": 3},
        },
        "return": {"SPLIT_COMPONENTS_DATA": 0, "SPLIT_PORTS_DATA": 0,
                   "unit_001": {"WRITE_SOLUTION_OUTLET": 1, "WRITE_SOLUTION_BULK": 1,
                                "WRITE_SOLUTION_PARTICLE": 1, "WRITE_SOLUTION_SOLID": 1}},
        "solver": {
            "NTHREADS": 1, "CONSISTENT_INIT_MODE": 1,
            "USER_SOLUTION_TIMES": np.linspace(0.0, t_end, n_times).tolist(),
            "sections": {"NSEC": 1, "SECTION_TIMES": [0.0, t_end], "SECTION_CONTINUITY": []},
            "time_integrator": {"ABSTOL": 1e-10, "RELTOL": 1e-10, "ALGTOL": 1e-10,
                                "INIT_STEP_SIZE": 1e-8, "MAX_STEPS": 1000000},
        },
    }
    outlet, bulk, pores, resin = run_simulation(config, output=tuple(
        f"unit_001/SOLUTION_{name}" for name in ("OUTLET", "BULK", "PARTICLE", "SOLID")))

    np.testing.assert_allclose(outlet[-1], feed, rtol=1e-7)
    expected = rx.solve_equilibrium(
        _exchange("equil", activity), c0={"RNa": sites / beta, "R2Ca": 0.0},
        prescribed=dict(zip(("Na+", "Ca2+", "Cl-"), feed)))
    np.testing.assert_allclose(resin[-1] / beta,
                               np.broadcast_to([expected[name] for name in EXCHANGE_BOUND], (20, 2)),
                               rtol=1e-7)

    t = np.linspace(0.0, t_end, n_times)
    for comp, bound in ((0, 0), (1, 1), (2, None)):
        def held(k):
            liquid = eps_c * bulk[k, :, comp].mean() + (1.0 - eps_c) * eps_p * pores[k, :, comp].mean()
            on_resin = 0.0 if bound is None else (1.0 - eps_c) * (1.0 - eps_p) * resin[k, :, bound].mean()
            return area * length * (liquid + on_resin)

        gained = held(-1) - held(0)
        net_inflow = np.trapezoid(flow * (feed[comp] - outlet[:, comp]), t)
        assert net_inflow == pytest.approx(gained, rel=1e-6)


# ── in the wrong group ────────────────────────────────────────

def _one_reaction_per_group():
    """A reaction for each group: in the liquid, among the bound states, across both."""
    kinetic = {"mode": "kinetic", "equilibrium_constant": rx.EquilibriumConstant(4.0),
               "rate_constant": rx.RateConstantFixed(1.0)}
    liquid = rx.ReactionModel(
        [rx.Component("Na+", charge=+1), rx.Component("Ca2+", charge=+2), rx.Component("Cl-", charge=-1)],
        [rx.ThermodynamicReaction("2 Na+ <-> Ca2+", **kinetic)])
    bound = rx.ReactionModel([rx.Component("RNa"), rx.Component("R2Ca")],
                             [rx.ThermodynamicReaction("2 RNa <-> R2Ca", **kinetic)])
    return {
        "liquid": rx.to_simulator_reaction(liquid),
        "solid": rx.to_simulator_reaction(bound, bound=EXCHANGE_BOUND),
        "cross_phase": rx.to_simulator_reaction(_exchange("kinetic", rx.ActivityCoefficientDavies()),
                                                bound=EXCHANGE_BOUND, phase_ratio=TANK_PHASE_RATIO),
    }


def _tank_with_reaction_in(group, reaction, nbound=(1, 1, 0)):
    """The exchange tank, three components and by default two bound states, with the
    reaction in the tank's own liquid or in the solid or cross_phase group of its particles."""
    init_q = [100.0] + [0.0] * (sum(nbound) - 1)
    config = _tank_with_resin([10.0, 20.0, 50.0], list(nbound), init_q, "solid", reaction)
    unit = config["model"]["unit_000"]
    particle = unit["particle_type_000"]
    del particle["NREAC_SOLID"], particle["solid_reaction_000"]
    host = unit if group == "liquid" else particle
    host[f"NREAC_{group.upper()}"] = 1
    host[f"{group}_reaction_000"] = reaction
    return config


def test_a_liquid_reaction_runs_beside_particles_with_bound_states():
    # The tank hands its liquid group the bound-state counts of its particles too,
    # which the group check must not mistake for a solid group. The other groups run
    # their reactions in the bound-phase tests above.
    run_simulation(_tank_with_reaction_in("liquid", _one_reaction_per_group()["liquid"]))


@pytest.mark.parametrize("fits, group", [
    ("liquid", "solid"), ("liquid", "cross_phase"),
    ("solid", "liquid"), ("solid", "cross_phase"),
    ("cross_phase", "liquid"), ("cross_phase", "solid"),
])
def test_a_reaction_in_a_group_that_does_not_fit_is_refused(fits, group):
    # Each group hands a reaction its states in its own way, and with three components
    # against two bound states every misplacement shows before time integration starts.
    message = simulator_error(_tank_with_reaction_in(group, _one_reaction_per_group()[fits]))
    assert f"belongs in a {fits}_reaction group, but sits in a {group}_reaction group" in message


@pytest.mark.parametrize("group", ["liquid", "solid"])
def test_a_reaction_across_the_phases_is_refused_with_a_bound_state_per_component(group):
    # With a bound state for each component, the liquid and the solid groups hand a
    # reaction as many states as each other, so the message cannot say which of the two
    # it sits in. Neither calls the combined methods, though, so a reaction across the
    # phases is still refused in both.
    exchange = rx.ReactionModel(
        [rx.Component("Na+", charge=+1), rx.Component("Ca2+", charge=+2), rx.Component("Cl-", charge=-1),
         rx.Component("RNa"), rx.Component("R2Ca"), rx.Component("RCl")],
        [rx.ThermodynamicReaction("Ca2+ + 2 RNa <-> R2Ca + 2 Na+", mode="kinetic",
                                  equilibrium_constant=rx.EquilibriumConstant(4.0),
                                  rate_constant=rx.RateConstantFixed(1.0))])
    reaction = rx.to_simulator_reaction(exchange, bound=["RNa", "R2Ca", "RCl"],
                                        phase_ratio=TANK_PHASE_RATIO)
    message = simulator_error(_tank_with_reaction_in(group, reaction, nbound=(1, 1, 1)))
    assert ("belongs in a cross_phase_reaction group, but sits in a liquid_reaction or "
            "solid_reaction group") in message


# ── a temperature for each section ────────────────────────────

T_BEFORE, T_AFTER = 298.15, 330.0


def _sections(config, n):
    """Divides the run into n sections of equal length."""
    config["solver"]["sections"] = {"NSEC": n, "SECTION_TIMES": np.linspace(0.0, T_END, n + 1).tolist(),
                                    "SECTION_CONTINUITY": [0] * (n - 1)}
    return config


def _warming(mode, **kw):
    """A <-> B- with a van't Hoff K, in salt, with the Davies A of water at the temperature."""
    K = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)
    model = rx.ReactionModel(
        [rx.Component("A", charge=0), rx.Component("B-", charge=-1)],
        [rx.ThermodynamicReaction("A <-> B-", mode=mode, equilibrium_constant=K, **kw)],
        ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
        activity_coefficient=rx.ActivityCoefficientDavies(epsilon_r=water_relative_permittivity),
    )
    model.c_refs = np.array([1.0, 1.0])
    return model


def _warming_tank(analytic_jacobian=1):
    """The batch, kinetic, with the temperature stepped up half way."""
    model = _warming("kinetic", rate_constant=rx.RateConstantArrhenius(A=1e3, Ea=20e3))
    reaction = rx.to_simulator_reaction(model, T=[T_BEFORE, T_AFTER])
    return model, _sections(_batch_cstr(2, [1.0, 0.0], reaction, analytic_jacobian), 2)


SENSITIVITY = "/output/sensitivity/param_000/unit_000/SENS_BULK"


def _keq_sensitivity(config, section):
    """Asks a tank for the sensitivity to THERMO_KEQ of reaction 0 in a section. The
    solver puts the reactions of a unit's own liquid under particle type 0."""
    config["sensitivity"] = {"NSENS": 1, "SENS_METHOD": "ad1", "param_000": {
        "SENS_UNIT": [0], "SENS_NAME": "THERMO_KEQ", "SENS_COMP": [-1], "SENS_PARTYPE": [0],
        "SENS_BOUNDPHASE": [-1], "SENS_REACTION": [0], "SENS_SECTION": [section],
        "SENS_ABSTOL": [1e-10], "SENS_FACTOR": [1.0]}}
    config["return"]["unit_000"]["WRITE_SENS_BULK"] = 1
    return config


def test_a_temperature_step_follows_the_python_model_section_by_section():
    # K, k_f and the Davies A all change at the step. The Python model, run one section
    # at a time from where the last one ended, follows the same path to within 1e-9.
    model, config = _warming_tank()
    out = run_simulation(config)

    start, path = {"A": 1.0, "B-": 0.0}, []
    for span, T in (((0.0, T_END / 2), T_BEFORE), ((T_END / 2, T_END), T_AFTER)):
        section = rx.simulate(model, start, span, T=T, n_points=N_TIMES // 2 + 1,
                              rtol=1e-12, atol=1e-14)
        path.append(section.y.T[1:] if path else section.y.T)
        start = dict(zip(model.species_names, section.y[:, -1]))

    assert np.max(np.abs(out - np.concatenate(path))) < 1e-8


def test_analytic_jacobian_matches_automatic_differentiation_across_a_temperature_step():
    # The Davies A enters the activity coupling of the analytic Jacobian. Newton's method
    # makes up for a Jacobian that is a little off, so the solution hardly shows one, but
    # the forward sensitivities are solved with it. Taking the first section's A in the
    # second moves them by 8e-8; with the section's own they agree to round-off.
    runs = [run_simulation(_keq_sensitivity(_warming_tank(analytic_jacobian)[1], 1),
                           output=("unit_000/SOLUTION_BULK", SENSITIVITY))
            for analytic_jacobian in (1, 0)]
    for analytic, autodiff in zip(*runs):
        assert np.max(np.abs(analytic - autodiff)) < 1e-12


def test_rapid_equilibrium_is_at_the_new_temperature_from_the_step():
    # At the step the tank's consistent initialisation moves the state onto the new
    # equilibrium, so the last output before it is at one temperature's equilibrium
    # and the first after it at the other's.
    reaction = rx.to_simulator_reaction(_warming("equil"), T=[T_BEFORE, T_AFTER])
    out = run_simulation(_sections(_batch_cstr(2, [1.0, 0.0], reaction), 2))

    for T, row in ((T_BEFORE, out[N_TIMES // 2]), (T_AFTER, out[N_TIMES // 2 + 1])):
        expected = rx.solve_equilibrium(_warming("equil"), c0={"A": 1.0, "B-": 0.0}, T=T)
        np.testing.assert_allclose(row, [expected["A"], expected["B-"]], rtol=1e-8)


@pytest.mark.parametrize("kinetics", [{"mode": "kinetic", "rate_constant": rx.RateConstantFixed(1e6)},
                                      {"mode": "equil"}], ids=["fast kinetics", "rapid equilibrium"])
def test_a_column_follows_a_temperature_step(kinetics):
    # Fast kinetics hold every cell at the equilibrium of the section's temperature, and so
    # does rapid equilibrium, whose state the column's consistent initialisation moves onto
    # the new equilibrium at the step. The feed, made up at the first temperature, leaves at
    # the second's equilibrium.
    t_end, n_times, flow = 600.0, 121, 4e-8
    total = {"A": 10.0, "B-": 0.0}
    before, after = (rx.solve_equilibrium(_warming("equil"), c0=total, T=T)
                     for T in (T_BEFORE, T_AFTER))
    feed = [before["A"], before["B-"]]

    def inlet():
        return {"CONST_COEFF": feed, "LIN_COEFF": [0.0, 0.0], "QUAD_COEFF": [0.0, 0.0],
                "CUBE_COEFF": [0.0, 0.0]}

    model = _warming(**kinetics)
    config = {
        "model": {
            "NUNITS": 3,
            "connections": {"NSWITCHES": 1, "switch_000": {
                "SECTION": 0, "CONNECTIONS": [0, 1, -1, -1, flow, 1, 2, -1, -1, flow]}},
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8},
            "unit_000": {"UNIT_TYPE": "INLET", "NCOMP": 2, "INLET_TYPE": "PIECEWISE_CUBIC_POLY",
                         "sec_000": inlet(), "sec_001": inlet()},
            "unit_001": {
                "UNIT_TYPE": "COLUMN", "NCOMP": 2,
                "GEOMETRY": "CYLINDER", "FLOW_DIRECTION": 1,
                "BED_LENGTH": 0.1, "CROSS_SECTION_AREA": 0.4e-4, "COL_POROSITY": 1.0,
                "COL_DISPERSION": 1e-7, "INIT_C": feed, "NPARTYPE": 0, "USE_ANALYTIC_JACOBIAN": 1,
                "NREAC_LIQUID": 1,
                "liquid_reaction_000": rx.to_simulator_reaction(model, T=[T_BEFORE, T_AFTER]),
                "discretization": {"SPATIAL_METHOD": "DG", "POLYDEG": 4, "NELEM": 10,
                                   "USE_ANALYTIC_JACOBIAN": 1},
            },
            "unit_002": {"UNIT_TYPE": "OUTLET", "NCOMP": 2},
        },
        "return": {"SPLIT_COMPONENTS_DATA": 0, "SPLIT_PORTS_DATA": 0,
                   "unit_001": {"WRITE_SOLUTION_OUTLET": 1}},
        "solver": {
            "NTHREADS": 1, "CONSISTENT_INIT_MODE": 1,
            "USER_SOLUTION_TIMES": np.linspace(0.0, t_end, n_times).tolist(),
            "sections": {"NSEC": 2, "SECTION_TIMES": [0.0, 100.0, t_end], "SECTION_CONTINUITY": [0]},
            "time_integrator": {"ABSTOL": 1e-12, "RELTOL": 1e-8, "ALGTOL": 1e-12,
                                "INIT_STEP_SIZE": 1e-8, "MAX_STEPS": 1000000},
        },
    }
    outlet = run_simulation(config, output="unit_001/SOLUTION_OUTLET")

    t = np.linspace(0.0, t_end, n_times)
    np.testing.assert_allclose(outlet[t < 100.0], np.broadcast_to(feed, (20, 2)), rtol=1e-9)
    np.testing.assert_allclose(outlet[-1], [after["A"], after["B-"]], rtol=1e-9)


def test_a_sensitivity_names_a_value_of_one_section_by_reaction_and_section():
    # THERMO_KEQ of the second section is reaction 0 in section 1. Its sensitivity stays
    # zero until the step and then agrees with a central difference.
    keq = [2.0, 5.0]

    def tank(keq):
        return _sections(_batch_cstr(2, [1.0, 0.0], _davies_charged(THERMO_KEQ=list(keq))), 2)

    sensitivity = run_simulation(_keq_sensitivity(tank(keq), 1), output=SENSITIVITY)
    h = 1e-6 * keq[1]
    up, down = (run_simulation(tank([keq[0], keq[1] + step])) for step in (h, -h))

    assert np.all(sensitivity[:N_TIMES // 2 + 1] == 0.0)
    assert np.max(np.abs(sensitivity[N_TIMES // 2 + 1:])) > 0.01
    np.testing.assert_allclose(sensitivity, (up - down) / (2.0 * h), rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("fields, n_sections, message", [
    ({"THERMO_KEQ": [2.0, 3.0]}, 3,
     "has values for 2 sections, but the simulation reaches section 2"),
    ({"THERMO_KEQ": [2.0, 3.0], "THERMO_DH_A": [0.509, 0.52, 0.53]}, 3,
     "THERMO_DH_A has values for 3 sections, but THERMO_KEQ for 2"),
], ids=["too few", "disagreeing"])
def test_values_for_another_number_of_sections_are_refused(fields, n_sections, message):
    # The solver does not tell a reaction how many sections there are, so values for
    # too few are refused on reaching the first section they lack
    config = _sections(_batch_cstr(2, [1.0, 0.0], _davies_charged(**fields)), n_sections)
    assert message in simulator_error(config)


def test_constants_that_are_not_one_per_reaction_in_each_section_are_refused():
    reaction = _thermo(THERMO_STOICHIOMETRY=[-1.0, 0.0, 1.0, -1.0, 0.0, 1.0], THERMO_CREF=[1.0] * 3,
                       THERMO_KFWD=[1.0, 1.0], THERMO_KEQ=[2.0, 2.0, 2.0])
    message = simulator_error(_batch_cstr(3, [1.0, 0.0, 0.0], reaction))
    assert ("THERMO_KEQ has to have one element per reaction (2), or one per reaction in each "
            "section, but has 3") in message


def test_the_external_variant_refuses_values_per_section():
    # Its external function varies the constants over time already, and the solver
    # evaluates them into a cache with room for one per reaction
    reaction = {"TYPE": "EXT_THERMODYNAMIC_REACTION", "THERMO_STOICHIOMETRY": [-1.0, 1.0]}
    for name, value in (("KFWD", 1.0), ("KEQ", 2.0)):
        reaction[f"EXT_THERMO_{name}"] = [value, value]
        for order in ("T", "TT", "TTT"):
            reaction[f"EXT_THERMO_{name}_{order}"] = [0.0, 0.0]
    message = simulator_error(_sections(_batch_cstr(2, [1.0, 0.0], reaction), 2))
    assert "have to have one element per reaction (1)" in message


# ── external functions ────────────────────────────────────────

EXTERNAL_VELOCITY = 1e3
POLYNOMIAL = ("", "_T", "_TT", "_TTT")


def _with_external_function(config, time, data):
    """Adds external function 0, linear between the points (TIME, DATA). The solver
    reads it at t + (1 - z) / VELOCITY, so a tank, at z = 0, sees it 1 / VELOCITY early."""
    config["model"]["external"] = {"source_000": {
        "EXTFUN_TYPE": "LINEAR_INTERP_DATA", "TIME": time, "DATA": data,
        "VELOCITY": EXTERNAL_VELOCITY}}
    return config


def _in_proportion_to_external_function(reaction, value):
    """The EXT_ variant of a THERMODYNAMIC_REACTION group, whose constants take their
    plain values while external function 0 holds `value`."""
    external = {key: field for key, field in reaction.items()
                if key not in ("TYPE", "THERMO_KFWD", "THERMO_KEQ")}
    external.update(TYPE="EXT_THERMODYNAMIC_REACTION", EXTFUN=[0])
    for name in ("KFWD", "KEQ"):
        plain = np.asarray(reaction[f"THERMO_{name}"], dtype=float)
        for suffix, terms in zip(POLYNOMIAL, (0.0, plain / value, 0.0, 0.0)):
            external[f"EXT_THERMO_{name}{suffix}"] = np.broadcast_to(terms, plain.shape).tolist()
    return external


def _column_with_pores(reaction, method, ncomp=2):
    """A column fed its first component, whose bulk liquid and pore liquid each run the
    reaction. With FV the solver builds its lumped rate model with pores for this, with DG
    its general column model, and the two keep the reactions of the particles in
    different places."""
    flow, t_end = 4e-8, 300.0
    zeros = [0.0] * ncomp
    discretization = {
        "FV": {"SPATIAL_METHOD": "FV", "NCOL": 20, "RECONSTRUCTION": "WENO", "GS_TYPE": 1,
               "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8,
               "weno": {"BOUNDARY_MODEL": 0, "WENO_EPS": 1e-10, "WENO_ORDER": 3}},
        "DG": {"SPATIAL_METHOD": "DG", "POLYDEG": 4, "NELEM": 10},
    }[method]
    return {
        "model": {
            "NUNITS": 3,
            "connections": {"NSWITCHES": 1, "switch_000": {
                "SECTION": 0, "CONNECTIONS": [0, 1, -1, -1, flow, 1, 2, -1, -1, flow]}},
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8},
            "unit_000": {"UNIT_TYPE": "INLET", "NCOMP": ncomp, "INLET_TYPE": "PIECEWISE_CUBIC_POLY",
                         "sec_000": {"CONST_COEFF": [1.0] + zeros[1:], "LIN_COEFF": zeros,
                                     "QUAD_COEFF": zeros, "CUBE_COEFF": zeros}},
            "unit_001": {
                "UNIT_TYPE": "COLUMN", "NCOMP": ncomp,
                "GEOMETRY": "CYLINDER", "FLOW_DIRECTION": 1,
                "BED_LENGTH": 0.1, "CROSS_SECTION_AREA": 1e-4, "COL_POROSITY": 0.4,
                "COL_DISPERSION": 1e-7, "INIT_C": zeros, "NPARTYPE": 1,
                "USE_ANALYTIC_JACOBIAN": 1, "NREAC_LIQUID": 1, "liquid_reaction_000": reaction,
                "particle_type_000": {
                    "HAS_FILM_DIFFUSION": True, "HAS_PORE_DIFFUSION": False,
                    "PAR_POROSITY": 0.5, "PAR_RADIUS": 4.5e-5, "FILM_DIFFUSION": [1e-5] * ncomp,
                    "NBOUND": [0] * ncomp, "INIT_CP": zeros,
                    "NREAC_LIQUID": 1, "liquid_reaction_000": reaction,
                },
                "discretization": {**discretization, "USE_ANALYTIC_JACOBIAN": 1},
            },
            "unit_002": {"UNIT_TYPE": "OUTLET", "NCOMP": ncomp},
        },
        "return": {"SPLIT_COMPONENTS_DATA": 0, "SPLIT_PORTS_DATA": 0,
                   "unit_001": {"WRITE_SOLUTION_OUTLET": 1, "WRITE_SOLUTION_PARTICLE": 1}},
        "solver": {
            "NTHREADS": 1, "CONSISTENT_INIT_MODE": 1,
            "USER_SOLUTION_TIMES": np.linspace(0.0, t_end, 61).tolist(),
            "sections": {"NSEC": 1, "SECTION_TIMES": [0.0, t_end], "SECTION_CONTINUITY": []},
            "time_integrator": {"ABSTOL": 1e-10, "RELTOL": 1e-8, "ALGTOL": 1e-10,
                                "INIT_STEP_SIZE": 1e-8, "MAX_STEPS": 1000000},
        },
    }


@pytest.mark.parametrize("model", ["THERMODYNAMIC_REACTION", "MASS_ACTION_LAW"])
def test_an_external_function_drives_the_rate_constant_in_a_tank(model):
    # k_f = 0.01 v and k_r = k_f / K for the value v of an external function that
    # follows the time, which the tank sees as v = t + 1 / VELOCITY. A then relaxes as
    # exp(-(1 + 1/K) * integral of k_f). The solver's own mass action law reads its
    # external functions the same way.
    slope, K = 0.01, 2.0
    terms = {"KFWD": (0.0, slope, 0.0, 0.0)}
    if model == "THERMODYNAMIC_REACTION":
        reaction = {"TYPE": "EXT_THERMODYNAMIC_REACTION", "THERMO_STOICHIOMETRY": [-1.0, 1.0],
                    "THERMO_CREF": [1.0, 1.0], "THERMO_ACTIVITY_MODEL": "IDEAL"}
        prefix, terms["KEQ"] = "THERMO", (K, 0.0, 0.0, 0.0)
    else:
        reaction = {"TYPE": "EXT_MASS_ACTION_LAW", "MAL_STOICHIOMETRY": [-1.0, 1.0]}
        prefix, terms["KBWD"] = "MAL", (0.0, slope / K, 0.0, 0.0)
    reaction["EXTFUN"] = [0]
    for name, coefficients in terms.items():
        for suffix, value in zip(POLYNOMIAL, coefficients):
            reaction[f"EXT_{prefix}_{name}{suffix}"] = [value]
    config = _with_external_function(_batch_cstr(2, [1.0, 0.0], reaction),
                                     time=[0.0, 2.0 * T_END], data=[0.0, 2.0 * T_END])
    out = run_simulation(config)

    t = np.linspace(0.0, T_END, N_TIMES)
    a_end = 1.0 / (1.0 + K)
    integral = slope * (t**2 / 2.0 + t / EXTERNAL_VELOCITY)
    expected = a_end + (1.0 - a_end) * np.exp(-(1.0 + 1.0 / K) * integral)
    assert np.max(np.abs(out[:, 0] - expected)) < 1e-8
    assert np.max(np.abs(out.sum(axis=1) - 1.0)) < 1e-12


@pytest.mark.parametrize("where", ["tank resin", "column FV", "column DG"])
def test_the_external_variant_at_a_constant_value_runs_as_the_plain_model(where):
    # Every unit keeps the reactions of its particles apart from those of its own
    # liquid, so each place has to hand the external functions on. Here k_f and K are
    # in proportion to an external function that stays at 2.
    if where == "tank resin":
        model = rx.ReactionModel([rx.Component("B1"), rx.Component("B2")], [rx.ThermodynamicReaction(
            "B1 <-> B2", mode="kinetic", equilibrium_constant=rx.EquilibriumConstant(3.0),
            rate_constant=rx.RateConstantFixed(500.0))])
        reaction = rx.to_simulator_reaction(model, bound=["B1", "B2"])

        def build(reaction):
            return _tank_with_resin([2.0, 0.5], [1, 1], [1.5, 0.25], "solid", reaction)
        output = ("unit_000/SOLUTION_SOLID",)
    else:
        reaction = _davies_charged(THERMO_KFWD=[0.05])

        def build(reaction):
            return _column_with_pores(reaction, where.split()[1])
        output = ("unit_001/SOLUTION_OUTLET", "unit_001/SOLUTION_PARTICLE")

    plain = run_simulation(build(reaction), output=output)
    external = run_simulation(_with_external_function(
        build(_in_proportion_to_external_function(reaction, 2.0)), time=[0.0, 1.0], data=[2.0, 2.0]),
        output=output)

    for p, e in zip(plain, external):
        assert np.max(np.abs(p)) > 0.1
        np.testing.assert_allclose(e, p, rtol=0.0, atol=1e-12)


# ── sensitivities of reactions among bound states ─────────────

def _column_with_resin(reaction, analytic_jacobian=1, nbound=(1, 1), init_q=(2.0, 0.5),
                       group="solid", method="FV"):
    """The column with pores, whose particles hold the bound states nbound counts and no
    binding model, so that the reaction alone moves them. It runs among the bound states
    (group "solid") or between those and the pore liquid ("cross_phase"). The column is
    discretised with method, FV or DG."""
    config = _column_with_pores(None, method, len(nbound))
    unit = config["model"]["unit_001"]
    del unit["NREAC_LIQUID"], unit["liquid_reaction_000"]
    unit["USE_ANALYTIC_JACOBIAN"] = analytic_jacobian
    unit["discretization"]["USE_ANALYTIC_JACOBIAN"] = analytic_jacobian
    particle = unit["particle_type_000"]
    del particle["NREAC_LIQUID"], particle["liquid_reaction_000"]
    particle.update({"NBOUND": list(nbound), "INIT_CS": list(init_q),
                     f"NREAC_{group.upper()}": 1, f"{group}_reaction_000": reaction})
    config["return"]["unit_001"].update(WRITE_SOLUTION_SOLID=1, WRITE_SENS_SOLID=1)
    return config


RESIN_SENSITIVITY = "/output/sensitivity/param_000/unit_001/SENS_SOLID"


def _resin_sensitivity(config, name, comp=-1, bound=-1, unit=1):
    """Asks the column, or the unit operation with the index unit, for the sensitivity of
    its bound states to the parameter name of the reaction of its particles, at a
    component and bound state or at none."""
    config["sensitivity"] = {"NSENS": 1, "SENS_METHOD": "ad1", "param_000": {
        "SENS_UNIT": [unit], "SENS_NAME": name, "SENS_COMP": [comp], "SENS_PARTYPE": [0],
        "SENS_BOUNDPHASE": [bound], "SENS_REACTION": [0], "SENS_SECTION": [-1],
        "SENS_ABSTOL": [1e-10], "SENS_FACTOR": [1.0]}}
    return config


def _b1_to_b2(name, kfwd):
    """B1 <-> B2 between the two bound states, with the forward rate constant kfwd under
    name: THERMO_KFWD of this model or MAL_KFWD of the solver's mass action law."""
    if name == "MAL_KFWD":
        return {"TYPE": "MASS_ACTION_LAW", "MAL_KFWD": [kfwd], "MAL_KBWD": [0.02],
                "MAL_STOICHIOMETRY": [-1.0, 1.0]}
    model = rx.ReactionModel([rx.Component("B1"), rx.Component("B2")], [rx.ThermodynamicReaction(
        "B1 <-> B2", mode="kinetic", equilibrium_constant=rx.EquilibriumConstant(2.5),
        rate_constant=rx.RateConstantFixed(kfwd))])
    return rx.to_simulator_reaction(model, bound=["B1", "B2"])


@pytest.mark.parametrize("name, kfwd", [("THERMO_KFWD", 50.0), ("MAL_KFWD", 0.05)],
                         ids=["this model", "the solver's mass action law"])
@pytest.mark.parametrize("analytic_jacobian", [1, 0], ids=["analytic Jacobian", "AD Jacobian"])
def test_a_sensitivity_of_a_reaction_among_bound_states_agrees_with_a_central_difference(
        name, kfwd, analytic_jacobian):
    # Without a binding model nothing set the residual of the bound states before the
    # reaction added to it, so its derivative by the parameter kept what the previous
    # evaluation had left: twice the true sensitivity with the AD Jacobian, orders of
    # magnitude off with the analytic one.
    def column(kfwd):
        return _column_with_resin(_b1_to_b2(name, kfwd), analytic_jacobian)

    sensitivity = run_simulation(_resin_sensitivity(column(kfwd), name), output=RESIN_SENSITIVITY)
    h = 1e-4 * kfwd
    up, down = (run_simulation(column(kfwd + step), output="unit_001/SOLUTION_SOLID")
                for step in (h, -h))
    reference = (up - down) / (2.0 * h)

    scale = np.max(np.abs(reference))
    assert scale > 1e-3
    np.testing.assert_allclose(sensitivity, reference, rtol=0.0, atol=1e-6 * scale)


@pytest.mark.parametrize("name, kfwd", [("THERMO_KFWD", 50.0), ("MAL_KFWD", 0.05)],
                         ids=["this model", "the solver's mass action law"])
def test_a_reaction_among_bound_states_runs_the_same_with_either_jacobian(name, kfwd):
    # The residual the previous evaluation left in the bound states also made the column,
    # with FV and the arrow-head optimisation, several times slower with the analytic
    # Jacobian, and moved its run 8e-11 away from the run with AD. Here both Jacobians
    # are exact, so the two runs agree to rounding.
    analytic, autodiff = (
        run_simulation(_column_with_resin(_b1_to_b2(name, kfwd), analytic_jacobian),
                       output="unit_001/SOLUTION_SOLID")
        for analytic_jacobian in (1, 0))

    assert np.max(np.abs(autodiff - autodiff[0])) > 0.1
    np.testing.assert_allclose(analytic, autodiff, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("nbound, solid, sensitive", [
    ([2, 1], [0.0, -1.0, 1.0], ("MAL_EXPONENTS_SOLID_FWD", 0, 1)),
    ([1, 0, 1], [-1.0, 1.0], ("MAL_EXPONENTS_SOLID_BWD", 2, 0)),
], ids=["second bound state of a component", "after a component without any"])
def test_the_solvers_cross_phase_law_names_a_bound_state_by_its_component(nbound, solid, sensitive):
    # A reaction among the bound states in the solver's MASS_ACTION_LAW_CROSS_PHASE. The
    # sensitivity to the exponent of one of them is asked for by component and bound
    # state, and agrees with a central difference. The column is the lumped rate model
    # with pores, which looks for the parameters of the reactions of its particles.
    name, comp, bound = sensitive
    row = sum(nbound[:comp]) + bound
    ncomp = len(nbound)

    def column(exponent):
        exponents = {"FWD": [max(0.0, -s) for s in solid], "BWD": [max(0.0, s) for s in solid]}
        exponents[name.rsplit("_", 1)[1]][row] = exponent
        return _column_with_resin({
            "TYPE": "MASS_ACTION_LAW_CROSS_PHASE",
            "MAL_KFWD_LIQUID": [0.0], "MAL_KBWD_LIQUID": [0.0],
            "MAL_KFWD_SOLID": [0.05], "MAL_KBWD_SOLID": [0.02],
            "MAL_STOICHIOMETRY_LIQUID": [0.0] * ncomp, "MAL_STOICHIOMETRY_SOLID": solid,
            "MAL_EXPONENTS_SOLID_FWD": exponents["FWD"], "MAL_EXPONENTS_SOLID_BWD": exponents["BWD"],
        }, nbound=nbound, init_q=[2.0 if s < 0 else 0.5 for s in solid], group="cross_phase")

    sensitivity = run_simulation(_resin_sensitivity(column(1.0), name, comp, bound),
                                 output=RESIN_SENSITIVITY)
    h = 1e-6
    up, down = (run_simulation(column(1.0 + step), output="unit_001/SOLUTION_SOLID")
                for step in (h, -h))

    assert np.max(np.abs(sensitivity)) > 0.05
    np.testing.assert_allclose(sensitivity, (up - down) / (2.0 * h), rtol=0.0, atol=1e-8)


@pytest.mark.parametrize("name, reaction, comp, bound", [
    ("MAL_EXPONENTS_FWD", {"TYPE": "MASS_ACTION_LAW", "MAL_KFWD": [0.05], "MAL_KBWD": [0.02],
                           "MAL_STOICHIOMETRY": [0.0, -1.0, 1.0],
                           "MAL_EXPONENTS_FWD": [0.0, 1.0, 0.0]}, 0, 1),
    ("MM_KMM", {"TYPE": "MICHAELIS_MENTEN", "MM_VMAX": [0.01], "MM_KMM": [0.0, 0.8, 0.0],
                "MM_STOICHIOMETRY": [0.0, -1.0, 1.0]}, 1, -1),
], ids=["mass action law, by component and bound state", "Michaelis-Menten, by its row"])
def test_a_sensitivity_names_a_row_of_the_solvers_laws_in_a_solid_group(name, reaction, comp, bound):
    # The reaction runs in a solid group from the second bound state of component 0 to the
    # bound state of component 1. MASS_ACTION_LAW names that row by its component and bound
    # state, as MASS_ACTION_LAW_CROSS_PHASE does, and MICHAELIS_MENTEN, whose parameters
    # per state know no bound states, by its index among them. Either way the sensitivity
    # agrees with a central difference.
    def column(value):
        changed = dict(reaction)
        changed[name] = [value if row == 1 else x for row, x in enumerate(reaction[name])]
        return _column_with_resin(changed, nbound=[2, 1], init_q=[0.4, 1.5, 0.25])

    start = reaction[name][1]
    sensitivity = run_simulation(_resin_sensitivity(column(start), name, comp, bound),
                                 output=RESIN_SENSITIVITY)
    h = 1e-6
    up, down = (run_simulation(column(start + step), output="unit_001/SOLUTION_SOLID")
                for step in (h, -h))

    assert np.max(np.abs(sensitivity)) > 0.05
    np.testing.assert_allclose(sensitivity, (up - down) / (2.0 * h), rtol=0.0, atol=1e-8)


# ── sensitivities of the reactions of a particle type in any unit ─────────

def _resin_in(where, reaction, analytic_jacobian=1):
    """B1 <-> B2 among the bound states of the particle type of the tank, of the column
    with DG or with FV and FV_ARROW_HEAD_OPTIMIZATION = 0, or of the column in two
    dimensions. Returns the configuration and the index of the unit operation."""
    if where == "tank":
        config = _tank_with_resin([2.0, 0.5], [1, 1], [1.5, 0.25], "solid", reaction,
                                  analytic_jacobian)
        config["return"]["unit_000"]["WRITE_SENS_SOLID"] = 1
        return config, 0

    method = "FV" if where == "column FV without the arrow head" else "DG"
    config = _column_with_resin(reaction, analytic_jacobian, method=method)
    unit = config["model"]["unit_001"]
    if where == "column FV without the arrow head":
        unit["discretization"]["FV_ARROW_HEAD_OPTIMIZATION"] = 0
    elif where == "column 2D":
        # Closed, since the flow into each of its radial ports, one for each of its two
        # radial nodes, has to match the cross-section of the node.
        del unit["COL_DISPERSION"]
        unit.update(SPATIAL_RESOLUTION_BULK="2D", COL_DISPERSION_AXIAL=1e-7,
                    COL_DISPERSION_RADIAL=1e-7, PORTS=2)
        unit["discretization"] = {
            "SPATIAL_METHOD": "DG", "AXIAL_NELEM": 4, "AXIAL_POLYDEG": 3,
            "RADIAL_DISC_TYPE": "EQUIDISTANT", "RADIAL_NELEM": 1, "RADIAL_POLYDEG": 1,
            "USE_ANALYTIC_JACOBIAN": analytic_jacobian}
        config["model"]["connections"]["switch_000"]["CONNECTIONS"] = []
        config["solver"]["time_integrator"]["RELTOL"] = 1e-10
    return config, 1


@pytest.mark.parametrize("name, kfwd", [("THERMO_KFWD", 50.0), ("MAL_KFWD", 0.05)],
                         ids=["this model", "the solver's mass action law"])
@pytest.mark.parametrize("analytic_jacobian", [1, 0], ids=["analytic Jacobian", "AD Jacobian"])
@pytest.mark.parametrize("where", ["tank", "column DG", "column FV without the arrow head",
                                   "column 2D"])
def test_a_sensitivity_finds_the_reaction_of_a_particle_type_in_any_unit(
        where, analytic_jacobian, name, kfwd):
    # These units keep the reactions of a particle type in its particle model, where no
    # parameter lookup searched, so the sensitivity was refused as an unknown parameter.
    # The column with FV and the arrow-head optimisation keeps them where the solver's
    # base class looks, and the test above runs it.
    def resin(kfwd):
        return _resin_in(where, _b1_to_b2(name, kfwd), analytic_jacobian)

    config, unit = resin(kfwd)
    sensitivity = run_simulation(_resin_sensitivity(config, name, unit=unit),
                                 output=f"/output/sensitivity/param_000/unit_{unit:03d}/SENS_SOLID")
    h = 1e-4 * kfwd
    up, down = (run_simulation(resin(kfwd + step)[0], output=f"unit_{unit:03d}/SOLUTION_SOLID")
                for step in (h, -h))
    reference = (up - down) / (2.0 * h)

    scale = np.max(np.abs(reference))
    assert scale > 1e-3
    np.testing.assert_allclose(sensitivity, reference, rtol=0.0, atol=1e-6 * scale)
