"""An enzyme that acidifies its own buffer.

An esterase hydrolyses 100 mM ethyl acetate to acetic acid and ethanol in a
sodium phosphate buffer made up at pH 7.5. Each acetic acid gives its proton to
the buffer, and the proton transfers are held at equilibrium throughout. The
hydrolysis runs at a Michaelis-Menten rate scaled by a bell-shaped activity
profile: the enzyme works only in its intermediate protonation state, between
pKa 6 and 9, judged on the proton activity.

In 200 mM phosphate the buffer takes up all 100 mM of acid, the pH falls only
to 6.5 and the ester is gone within the hour. In 20 mM phosphate the buffer
runs out early: the pH falls to 4.4, below acetate's own pKa, the enzyme loses
almost all of its activity, and after four hours less than half of the ester
has been hydrolysed.

The kinetic reaction and the five equilibria (three phosphate steps, acetic
acid and water) share one model. simulate integrates the hydrolysis and holds
every equilibrium as a constraint, so the proton transfers need no rate
constants and add no stiffness.

Run from the repository root:

    python examples/enzyme_in_a_buffer.py

With matplotlib installed it also saves enzyme_in_a_buffer.png next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import reactions as rx
from reactions import common

ESTER = 100.0               # mol/m^3 ethyl acetate when the enzyme is added
PH_START = 7.5
PHOSPHATE = (20.0, 200.0)   # mol/m^3 total phosphate in the two buffers
T_END = 4 * 3600.0          # s
WATER = common.water.species[0].c_ref
ACTIVITY = rx.BellModulator(pKa1=6.0, pKa2=9.0)


def build_model(enzyme: bool = True) -> rx.ReactionModel:
    """The buffer equilibria, Na+ to balance the charge, and the esterase."""
    reactions = [*common.phosphate_equilibria(), *common.acetic_acid_equilibria(),
                 common.autoionization()]
    if enzyme:
        reactions.append(rx.EnzymaticReaction(
            "EtOAc + H2O -> HAc + EtOH",
            rate=rx.ModulatedRate(rx.MichaelisMenten(Vmax=0.05, Km=5.0, substrate="EtOAc"),
                                  ACTIVITY),
        ))
    return rx.ReactionModel(
        components=[common.phosphate, common.acetic_acid, common.H_plus, common.OH_minus,
                    common.water, rx.Component("Na+", charge=+1),
                    rx.Component("EtOAc"), rx.Component("EtOH")],
        reactions=reactions,
        activity_coefficient=rx.ActivityCoefficientDavies(),
    )


def make_up_buffer(phosphate: float) -> dict[str, float]:
    """Sodium phosphate at PH_START, before any ester goes in.

    The pH fixes the proton activity and Na+ balances the charge. The sodium
    changes the ionic strength and with it the activities, so the two are
    settled together. The model has no enzyme here: solve_equilibrium needs a
    state of rest, and the hydrolysis has none.
    """
    model = build_model(enzyme=False)
    others = model.charges.copy()
    others[model.species_index["Na+"]] = 0.0
    sodium = 0.0
    for _ in range(50):
        sweep = rx.solve_equilibrium_sweep(
            model, [PH_START], {"H2PO4-": phosphate / 2, "HPO4-2": phosphate / 2, "Na+": sodium})
        c = sweep.c[0]
        balance = -float(others @ c)
        if abs(balance - sodium) <= 1e-12 * phosphate:
            break
        sodium = balance
    buffer = {name: c[i] for i, name in enumerate(model.species_names)
              if name not in ("HAc", "Ac-", "EtOAc", "EtOH")}
    buffer["Na+"] = sodium
    return buffer


def run() -> dict:
    """The hydrolysis in each buffer: pH, enzyme activity and conversion over time."""
    model = build_model()
    proton = model.species_index["H+"]
    ester = model.species_index["EtOAc"]
    cases = {}
    for phosphate in PHOSPHATE:
        start = make_up_buffer(phosphate)
        start["EtOAc"] = ESTER
        # rtol = 1e-6 is plenty for a figure: the default 1e-8 takes twice as
        # long and gives the same conversions to six digits.
        result = rx.simulate(model, start, t_span=(0.0, T_END), n_points=241,
                             prescribed={"H2O": WATER}, rtol=1e-6, atol=1e-8)
        ph, activity = [], []
        for c in result.y.T:
            state = model.make_state(c)
            aux = model.make_aux(state)
            ph.append(-np.log10(aux.gamma[proton] * c[proton] / aux.c_ref[proton]))
            activity.append(ACTIVITY.factor(state, aux, model.species_index))
        cases[phosphate] = {"t": result.t, "pH": np.array(ph), "activity": np.array(activity),
                            "conversion": 1.0 - result.y[ester] / ESTER}
    return cases


def report(cases: dict) -> None:
    print(f"{'phosphate':>10s} {'pH at 0':>8s} {'1 h':>6s} {'4 h':>6s} "
          f"{'hydrolysed at 1 h':>18s} {'4 h':>6s}")
    for phosphate, case in cases.items():
        hour = np.argmin(np.abs(case["t"] - 3600.0))
        print(f"{phosphate:7.0f} mM {case['pH'][0]:8.2f} {case['pH'][hour]:6.2f} "
              f"{case['pH'][-1]:6.2f} {case['conversion'][hour]:17.0%} "
              f"{case['conversion'][-1]:6.0%}")


def plot(cases: dict, path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed, so no figure was saved.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from reactions.plots import COLORS, setup_figure

    figure, axes = setup_figure(1, 3, width=4.0, height=3.4)
    panels = (("pH", "pH"), ("activity", "Fraction of the enzyme active"),
              ("conversion", "Ester hydrolysed"))
    for ax, (key, title) in zip(axes, panels):
        for color, (phosphate, case) in zip(COLORS, cases.items()):
            ax.plot(case["t"] / 3600.0, case[key], color=color, linewidth=1.6,
                    label=f"{phosphate:.0f} mM phosphate")
        ax.set_xlabel("Time  [h]")
        ax.set_title(title, loc="left")
    axes[1].set_ylim(0.0, 1.05)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].legend(frameon=False, fontsize=8)

    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Saved the figure to {path}")


def main(figure: Path | None = None) -> int:
    cases = run()
    report(cases)
    plot(cases, figure or Path(__file__).with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
