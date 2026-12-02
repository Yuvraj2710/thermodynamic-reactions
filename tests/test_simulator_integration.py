"""Integration tests for the THERMODYNAMIC_REACTION model.

These run the compiled simulator binary, so they are skipped unless it is
available. Point SIMULATOR_CLI at the binary to run them elsewhere.

They cover what the Python unit tests cannot: that the C++ reaction model
computes the same physics, and that its hand-derived analytic Jacobian matches
the one automatic differentiation produces.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

# The build fixes the binary's filename, so that is what PATH is searched for.
SIMULATOR_CLI = os.environ.get("SIMULATOR_CLI") or shutil.which("cadet-cli")

pytestmark = pytest.mark.skipif(
    not (SIMULATOR_CLI and Path(SIMULATOR_CLI).exists()),
    reason="simulator binary not found; put it on PATH or set SIMULATOR_CLI",
)

T_END = 20.0
N_TIMES = 201
GROUP_KEYS = {"model", "solver", "return", "connections", "sections", "time_integrator"}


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


def run_simulation(model):
    """Runs a model through the simulator binary and returns the bulk solution."""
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
            return np.array(f["/output/solution/unit_000/SOLUTION_BULK"])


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
    # temperature dependence, export it, and check the solver's steady state against
    # the Python equilibrium solver.
    import reactions as rx

    T = 320.0
    K_model = rx.EquilibriumConstantVantHoff(dH=-20e3, dS=-50.0)

    def build(mode, **kw):
        model = rx.ReactionModel(
            [rx.Component("A", charge=0), rx.Component("B-", charge=-1)],
            [rx.ThermodynamicReaction("A <-> B-", mode=mode,
                                      equilibrium_constant=K_model, **kw)],
            ionic_strength=rx.IonicStrengthBackground(I_bg=150.0),
            activity_coefficient=rx.ActivityCoefficientDavies(),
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
