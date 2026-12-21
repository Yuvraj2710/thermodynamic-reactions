"""Acetate buffer in a chromatography column under a rising salt gradient.

A half-neutralised acetate buffer (50 mM acetic acid with 50 mM sodium acetate)
flows through a column while the NaCl in the feed ramps from 0 to 2000 mol/m^3.
The proton transfer HAc <-> Ac- + H+ is a rapid-equilibrium reaction, so the
solver holds it at equilibrium at every point of the column.

The buffer keeps its acid/base ratio, so p[H] follows the activity coefficients
of its two ions: p[H] = pKa + log10(gamma(H+) gamma(Ac-)). With SIT activity
coefficients p[H] falls by 0.090, to a minimum at I = 426 mol/m^3, as the ionic
atmosphere of the salt stabilises both ions. Above that the specific
interactions of H+ with Cl- and of Ac- with Na+ take over, and by the end of the
run, at I = 1970 mol/m^3 at the outlet, p[H] stands 0.094 above where it
started. With ideal activities the same column shows no salt effect at all.

Davies has no specific interactions, only a -0.3*I term that is the same for
every salt. It stays within 0.017 of SIT up to its limit of about 0.5 M. Above
that the term takes over and carries p[H] to 0.079 above SIT by the end, past
even the ideal value: the equation outside its range, not the chemistry.

p[H] = -log10(c(H+) / c0) is the concentration the column transports. A glass
electrode reads the activity pH instead, which at this 1:1 ratio is
pKa + log10(gamma(Ac-)) and leaves gamma(H+) out.

The column is discretised with 100 finite-volume cells, or with --method DG by
discontinuous Galerkin: polynomials of degree 4 on 20 elements. Both take about
a second for each activity model and differ by about 7e-5 in p[H]. Doubling the
DG elements moves p[H] by less than 1e-7, so on this smooth gradient the 7e-5
is the error of the finite volumes.

Run from the repository root:

    python examples/column_salt_gradient.py
    python examples/column_salt_gradient.py --method DG

Needs h5py and the solver binary, on PATH or named by SIMULATOR_CLI. With
matplotlib installed it also saves column_salt_gradient.png next to this file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import reactions as rx
from reactions import common

T = 298.15                  # K
SALT_MAX = 2000.0           # mol/m^3 NaCl in the feed at the end of the ramp
EQUILIBRATE_END = 500.0     # s of buffer alone before the ramp starts
T_END = 3000.0              # s
FLOW = 4e-8                 # m^3/s, a 100 s residence time in the column below
DAVIES_LIMIT = 500.0        # mol/m^3, where the Davies equation stops being trusted

# The activity models compared. SIT takes its interaction coefficients from
# reactions.common, which has them for every pair of ions of opposite charge
# here: H+ with Cl-, and Na+ with Ac- and with Cl-.
ACTIVITY = {
    "SIT": rx.ActivityCoefficientSIT(common.SIT_EPSILON),
    "Davies": rx.ActivityCoefficientDavies(),
    "Ideal": rx.ActivityCoefficientIdeal(),
}

# The build fixes the binary's filename, so that is what PATH is searched for.
BINARY = os.environ.get("SIMULATOR_CLI") or shutil.which("cadet-cli")

# The column's spatial discretisation, finite volumes or discontinuous Galerkin.
# A column takes rapid-equilibrium reactions in its bulk liquid with either. Once
# it has particles, FV with the arrow-head optimisation on selects a specialised
# unit that rejects them, so the switch is off.
DISCRETISATIONS = {
    "FV": {"SPATIAL_METHOD": "FV", "FV_ARROW_HEAD_OPTIMIZATION": 0, "NCOL": 100,
           "RECONSTRUCTION": "WENO",
           "GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10, "SCHUR_SAFETY": 1e-8,
           "weno": {"BOUNDARY_MODEL": 0, "WENO_EPS": 1e-10, "WENO_ORDER": 3}},
    "DG": {"SPATIAL_METHOD": "DG", "POLYDEG": 4, "NELEM": 20},
}
DESCRIPTIONS = {"FV": "100 finite-volume cells",
                "DG": "discontinuous Galerkin, polynomials of degree 4 on 20 elements"}


# ── chemistry ────────────────────────────────────────────────

def build_model(activity) -> rx.ReactionModel:
    """The acetate equilibrium plus the two salt ions, which only carry charge."""
    return rx.ReactionModel(
        components=[
            common.acetic_acid,                 # HAc, Ac-
            common.H_plus,
            rx.Component("Na+", charge=+1),
            rx.Component("Cl-", charge=-1),
        ],
        reactions=common.acetic_acid_equilibria(),
        activity_coefficient=activity,
        T=T,
    )


def feed(model: rx.ReactionModel) -> np.ndarray:
    """The buffer as it is made up: the two salts dissolved, then equilibrated."""
    c = rx.solve_equilibrium(
        model,
        c0={"HAc": 50.0, "Ac-": 50.0, "H+": 0.0, "Na+": 50.0, "Cl-": 0.0},
        T=T,
    )
    c["Cl-"] = 0.0      # the solver floors an absent species at a tiny positive value
    return np.array([c[name] for name in model.species_names])


def ionic_strength(model: rx.ReactionModel, c: np.ndarray) -> np.ndarray:
    return 0.5 * c @ (np.asarray(model.charges) ** 2)


def p_h(model: rx.ReactionModel, c: np.ndarray) -> np.ndarray:
    return -np.log10(c[:, model.species_names.index("H+")] / rx.C_STANDARD)


# ── the column ───────────────────────────────────────────────

def column_config(model: rx.ReactionModel, c_feed: np.ndarray, method: str = "FV") -> dict:
    """The solver input for the column, discretised by method, FV or DG."""
    if method not in DISCRETISATIONS:
        raise ValueError(f"method is FV or DG, not {method!r}")
    n = len(model.species_names)
    ramp = np.zeros(n)
    for ion in ("Na+", "Cl-"):
        ramp[model.species_names.index(ion)] = SALT_MAX / (T_END - EQUILIBRATE_END)

    def inlet_section(slope: np.ndarray) -> dict:
        return {"CONST_COEFF": c_feed.tolist(), "LIN_COEFF": slope.tolist(),
                "QUAD_COEFF": [0.0] * n, "CUBE_COEFF": [0.0] * n}

    return {
        "model": {
            "NUNITS": 3,
            "connections": {
                "NSWITCHES": 1,
                "switch_000": {"SECTION": 0, "CONNECTIONS": [
                    0, 1, -1, -1, FLOW,
                    1, 2, -1, -1, FLOW,
                ]},
            },
            "solver": {"GS_TYPE": 1, "MAX_KRYLOV": 0, "MAX_RESTARTS": 10,
                       "SCHUR_SAFETY": 1e-8},
            "unit_000": {
                "UNIT_TYPE": "INLET",
                "NCOMP": n,
                "INLET_TYPE": "PIECEWISE_CUBIC_POLY",
                "sec_000": inlet_section(np.zeros(n)),
                "sec_001": inlet_section(ramp),
            },
            "unit_001": {
                "UNIT_TYPE": "COLUMN",
                "NCOMP": n,
                "GEOMETRY": "CYLINDER",
                "FLOW_DIRECTION": 1,
                "BED_LENGTH": 0.1,
                # Without particles the column holds liquid alone, so its porosity
                # is 1 and its whole cross-section is open to the flow.
                "CROSS_SECTION_AREA": 0.4e-4,
                "COL_POROSITY": 1.0,
                "COL_DISPERSION": 1e-7,
                "INIT_C": c_feed.tolist(),
                "NPARTYPE": 0,
                "USE_ANALYTIC_JACOBIAN": 1,
                "NREAC_LIQUID": 1,
                "liquid_reaction_000": rx.to_simulator_reaction(model, T=T),
                "discretization": {**DISCRETISATIONS[method], "USE_ANALYTIC_JACOBIAN": 1},
            },
            "unit_002": {"UNIT_TYPE": "OUTLET", "NCOMP": n},
        },
        "return": {
            "SPLIT_COMPONENTS_DATA": 0,
            "SPLIT_PORTS_DATA": 0,
            "unit_001": {"WRITE_SOLUTION_OUTLET": 1},
        },
        "solver": {
            "NTHREADS": 1,
            "CONSISTENT_INIT_MODE": 1,
            "USER_SOLUTION_TIMES": np.linspace(0.0, T_END, 301).tolist(),
            "sections": {"NSEC": 2, "SECTION_TIMES": [0.0, EQUILIBRATE_END, T_END],
                         "SECTION_CONTINUITY": [0]},
            "time_integrator": {"ABSTOL": 1e-12, "RELTOL": 1e-8, "ALGTOL": 1e-12,
                                "INIT_STEP_SIZE": 1e-8, "MAX_STEPS": 1000000},
        },
    }


# ── running the solver ───────────────────────────────────────

GROUPS = {"model", "solver", "return", "connections", "sections",
          "time_integrator", "discretization", "weno"}


def _is_group(key: str) -> bool:
    return (key in GROUPS or key.startswith(("unit_", "sec_", "switch_"))
            or "reaction_" in key)


def _write(f, prefix: str, obj: dict) -> None:
    """Writes a nested dict as an input file: groups lower case, fields upper."""
    for key, value in obj.items():
        path = f"{prefix}/{key if _is_group(key) else key.upper()}"
        if isinstance(value, dict):
            _write(f, path, value)
        elif isinstance(value, str):
            f[path] = np.bytes_(value)
        elif isinstance(value, (bool, int)):
            f[path] = np.array([int(value)], dtype=np.int32)
        elif isinstance(value, float):
            f[path] = np.array([value], dtype=np.float64)
        else:
            array = np.asarray(value)
            f[path] = array.astype(np.int32 if array.dtype.kind in "iub" else np.float64)


def run(config: dict) -> np.ndarray:
    """Runs the solver on a config and returns the column outlet over time."""
    import h5py

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "column.h5"
        with h5py.File(path, "w") as f:
            _write(f, "/input", config)

        done = subprocess.run([BINARY, str(path)], capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"simulator failed (exit {done.returncode}): "
                               f"{(done.stderr or done.stdout).strip()}")

        with h5py.File(path, "r") as f:
            return np.array(f["/output/solution/unit_001/SOLUTION_OUTLET"])


# ── report ───────────────────────────────────────────────────

def plot(results: dict, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, so no figure was saved.")
        return

    from reactions.plots import COLORS, GRID as grid, MUTED as text_muted, TEXT as text

    style = {"Davies": (COLORS[0], "-"), "Ideal": (COLORS[1], "--"), "SIT": (COLORS[2], "-")}

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    for label, (strength, ph) in results.items():
        color, dash = style[label]
        ax.plot(strength, ph, color=color, linestyle=dash, linewidth=1.6, label=label)
        # Each line is labelled at its end, except the flat ideal one: Davies
        # ends next to it, so it is labelled above its start instead.
        if label == "Ideal":
            ax.annotate(label, (strength[0], ph[0]), xytext=(0, 4), textcoords="offset points",
                        ha="left", va="bottom", fontsize=9, color=text)
        else:
            ax.annotate(label, (strength[-1], ph[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9, color=text)

    ax.axvline(DAVIES_LIMIT, color=text_muted, linewidth=0.8, linestyle=":")
    ax.annotate("Davies trusted to ~0.5 M", (DAVIES_LIMIT, 0.78),
                xycoords=("data", "axes fraction"), xytext=(5, 0),
                textcoords="offset points", ha="left", va="center",
                fontsize=8, color=text_muted)

    right = max(s[-1] for s, _ in results.values())
    ax.set_xlim(0.0, right * 1.16)
    ax.set_xlabel("Ionic strength at the column outlet  [mol/m³]", color=text)
    ax.set_ylabel("p[H]  =  −log₁₀( c(H⁺) / c° )", color=text)
    ax.set_title("Acetate buffer under a rising salt gradient",
                 loc="left", color=text, fontsize=11)
    ax.grid(True, color=grid, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(text_muted)
    ax.tick_params(colors=text_muted, labelcolor=text)
    ax.legend(frameon=False, labelcolor=text, loc="lower right")

    fig.tight_layout()
    fig.savefig(path)
    print(f"Saved the figure to {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Acetate buffer in a column under a salt gradient.")
    parser.add_argument("--method", choices=sorted(DISCRETISATIONS), default="FV",
                        help="spatial discretisation of the column (default: FV)")
    method = parser.parse_args(argv).method
    if not BINARY:
        print("Solver binary not found: put it on PATH or set SIMULATOR_CLI.")
        return 1

    print(f"Column discretised with {DESCRIPTIONS[method]}.\n")
    results, outlets = {}, {}
    for label, activity in ACTIVITY.items():
        model = build_model(activity)
        c_feed = feed(model)
        out = run(column_config(model, c_feed, method))

        total = out[:, 0] + out[:, 1]
        drift = np.max(np.abs(total - (c_feed[0] + c_feed[1])))
        print(f"{label:6s}  total acetate drifts at most {drift:.1e} mol/m^3 "
              f"from the feed")

        results[label] = (ionic_strength(model, out), p_h(model, out))
        outlets[label] = out

    times = np.linspace(0.0, T_END, 301)
    salt = outlets["SIT"][:, model.species_names.index("Cl-")]
    strength, sit = results["SIT"]
    davies, ideal = results["Davies"][1], results["Ideal"][1]

    print(f"\n{'t [s]':>7} {'Cl- [mol/m3]':>13} {'I [mol/m3]':>11} "
          f"{'p[H] SIT':>9} {'p[H] Davies':>12} {'p[H] ideal':>11}")
    for i in range(0, len(times), 30):
        print(f"{times[i]:7.0f} {max(salt[i], 0.0):13.1f} {strength[i]:11.1f} "
              f"{sit[i]:9.4f} {davies[i]:12.4f} {ideal[i]:11.4f}")

    lowest = int(np.argmin(sit))
    print(f"\nSIT p[H] falls from {sit[0]:.4f} to a minimum of {sit[lowest]:.4f} "
          f"at I = {strength[lowest]:.0f} mol/m^3, a shift of {sit[lowest] - sit[0]:+.4f},")
    print(f"then rises to {sit[-1]:.4f} at I = {strength[-1]:.0f} mol/m^3, "
          f"{sit[-1] - sit[0]:+.4f} from the start.")
    within = strength <= DAVIES_LIMIT
    print(f"Davies stays within {np.max(np.abs(davies - sit)[within]):.3f} of SIT up to "
          f"I = {DAVIES_LIMIT:.0f} mol/m^3 and ends {davies[-1] - sit[-1]:+.3f} from it.")
    print(f"Ideal p[H] stays within {np.ptp(ideal):.1e} of {ideal[0]:.4f}.")

    plot(results, Path(__file__).with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
