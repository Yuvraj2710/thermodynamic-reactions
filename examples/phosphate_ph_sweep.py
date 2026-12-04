"""A pH sweep through a phosphate buffer, in ideal solution and in 150 mM salt.

Phosphate has three protonation steps, with pKa 2.148, 7.198 and 12.35 at
infinite dilution. solve_equilibrium_sweep holds the proton activity at
10^-pH, which is what a glass electrode reads, and buffer_capacity
differentiates the base taken up along the sweep.

In ideal solution two neighbouring forms are equally abundant exactly at their
pKa. In 150 mM salt (Davies activities over a 150 mol/m^3 background) the
more highly charged form of each pair gains more from the ionic atmosphere, so
every crossing moves to lower pH: by 0.12, 0.36 and 0.62 units, growing with
the charge of the step. The peaks of the buffer capacity move with them, so at
physiological salt phosphate buffers best near pH 6.8 rather than 7.2.

Run from the repository root:

    python examples/phosphate_ph_sweep.py

With matplotlib installed it also saves phosphate_ph_sweep.png next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import reactions as rx
from reactions import common

TOTAL = 10.0          # mol/m^3 phosphate, a 10 mM buffer
SALT = 150.0          # mol/m^3 background ionic strength
FORMS = ["H3PO4", "H2PO4-", "HPO4-2", "PO4-3"]
PKAS = [2.148, 7.198, 12.35]
CASES = {"ideal": False, "150 mM salt": True}


def build_model(salt: bool) -> rx.ReactionModel:
    """Phosphate and water autoionization, ideal or over a salt background."""
    nonideal = {}
    if salt:
        nonideal = {"ionic_strength": rx.IonicStrengthBackground(I_bg=SALT),
                    "activity_coefficient": rx.ActivityCoefficientDavies()}
    return rx.ReactionModel(
        components=[common.phosphate, common.H_plus, common.OH_minus, common.water],
        reactions=[*common.phosphate_equilibria(), common.autoionization()],
        **nonideal,
    )


def crossings(pH: np.ndarray, fractions: np.ndarray) -> np.ndarray:
    """The pH at which each pair of neighbouring forms is equally abundant."""
    points = []
    for k in range(fractions.shape[1] - 1):
        gap = fractions[:, k] - fractions[:, k + 1]
        i = np.flatnonzero(np.diff(np.sign(gap)))[0]
        points.append(pH[i] - gap[i] * (pH[i + 1] - pH[i]) / (gap[i + 1] - gap[i]))
    return np.array(points)


def run(pH: np.ndarray | None = None) -> dict:
    """Speciation and buffer capacity across the sweep, for each case."""
    pH = np.linspace(1.0, 13.5, 251) if pH is None else np.asarray(pH, dtype=float)
    cases = {}
    for label, salt in CASES.items():
        model = build_model(salt)
        sweep = rx.solve_equilibrium_sweep(model, pH, {form: TOTAL / 4 for form in FORMS})
        c = np.column_stack([sweep[form] for form in FORMS])
        fractions = c / c.sum(axis=1, keepdims=True)
        capacity = rx.buffer_capacity(model, {"phosphate": TOTAL}, pH)
        cases[label] = {"fractions": fractions, "crossings": crossings(pH, fractions),
                        "capacity": capacity["phosphate"]}
    return {"pH": pH, "cases": cases}


def report(results: dict) -> None:
    ideal, salt = (results["cases"][label]["crossings"] for label in CASES)
    print(f"{'equal amounts of':20s} {'ideal':>7s} {'150 mM salt':>12s} {'shift':>7s}")
    for k in range(len(PKAS)):
        pair = f"{FORMS[k]} / {FORMS[k + 1]}"
        print(f"{pair:20s} {ideal[k]:7.3f} {salt[k]:12.3f} {salt[k] - ideal[k]:+7.3f}")

    pH = results["pH"]
    middle = (pH > 5.0) & (pH < 9.5)
    for label in CASES:
        capacity = results["cases"][label]["capacity"]
        peak = pH[middle][np.argmax(capacity[middle])]
        print(f"Buffer capacity peaks near pH {peak:.2f} ({label})")


def plot(results: dict, path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed, so no figure was saved.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from reactions.plots import COLORS, MUTED, setup_figure

    pH = results["pH"]
    dashes = {"ideal": "--", "150 mM salt": "-"}
    figure, (left, right) = setup_figure(1, 2, width=5.2, height=3.8)

    for label, case in results["cases"].items():
        for k in range(len(FORMS)):
            left.plot(pH, case["fractions"][:, k], color=COLORS[k], linestyle=dashes[label],
                      linewidth=1.6)
        right.plot(pH, case["capacity"], color=COLORS[0], linestyle=dashes[label],
                   linewidth=1.6, label=label)
    for pka in PKAS:
        right.axvline(pka, color=MUTED, linewidth=0.6, linestyle=":")

    # Each form named above the pH range where it dominates.
    for k, (form, x) in enumerate(zip(FORMS, (1.2, 4.6, 9.4, 13.2))):
        left.text(x, 1.04, form, color=COLORS[k], ha="center", va="bottom", fontsize=8)
    left.set_ylim(-0.03, 1.13)
    left.set_xlabel("pH")
    left.set_ylabel("Fraction of the phosphate")
    left.set_title("Speciation of 10 mM phosphate", loc="left")
    left.legend([Line2D([], [], color=MUTED, linestyle=style) for style in dashes.values()],
                list(dashes), frameon=False, fontsize=8, loc="center", bbox_to_anchor=(0.33, 0.45))

    right.set_xlabel("pH")
    right.set_ylabel("β  [mol/m³ per pH unit]")
    right.set_title("Buffer capacity of 10 mM phosphate", loc="left")
    right.legend(frameon=False, fontsize=8)

    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Saved the figure to {path}")


def main(figure: Path | None = None) -> int:
    results = run()
    report(results)
    plot(results, figure or Path(__file__).with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
