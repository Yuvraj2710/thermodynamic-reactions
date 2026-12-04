"""A reaction that cannot keep up with its temperature programme.

A <-> B is exothermic (ΔH = -40 kJ/mol), so B is favoured cold: 84 % of the
mixture at 280 K, 50 % at 310 K and 20 % at 340 K. The batch is heated from
280 K to 340 K and cooled back along a cosine, either once a day, once every
two hours or once every 15 minutes, for two cycles.

The forward rate constant follows Arrhenius with Ea = 80 kJ/mol, and the
backward one is k_f / K at every temperature, so the reaction always relaxes
towards the equilibrium of the moment. How fast it does so depends strongly
on temperature: the relaxation time 1/(k_f + k_r) is about a second at 340 K
and forty minutes at 280 K.

On the daily cycle the composition follows the equilibrium all the way round.
On the faster ones it keeps up while hot but falls behind as it cools, and on
the 15-minute cycle it freezes at 54 % B instead of returning to 84 %: the
mixture keeps the composition it had when it became too cold to react. That
lag is the physics of a finite rate, not a solver artefact. The same reaction
in mode="equil" would follow the equilibrium curve exactly.

Run from the repository root:

    python examples/temperature_cycle.py

With matplotlib installed it also saves temperature_cycle.png next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import reactions as rx

R = 8.314462618
T_MID, SWING = 310.0, 30.0    # K: the programme runs between 280 K and 340 K
TOTAL = 1000.0                # mol/m^3 of A and B together
EQUILIBRIUM = rx.EquilibriumConstantVantHoff(dH=-40e3, dS=-40e3 / T_MID)   # K = 1 at 310 K
EA = 80e3                     # J/mol
# The rate law multiplies activities a = c / (1000 mol/m^3), so k_f = 10 mol/(m^3 s)
# at 310 K is a first-order rate constant of 0.01 1/s.
FORWARD = rx.RateConstantArrhenius(A=10.0 * np.exp(EA / (R * T_MID)), Ea=EA)
PERIODS = {"one day": 86400.0, "two hours": 7200.0, "15 minutes": 900.0}   # s per cycle


def build_model() -> rx.ReactionModel:
    return rx.ReactionModel(
        components=[rx.Component("A"), rx.Component("B")],
        reactions=[rx.ThermodynamicReaction("A <-> B", mode="kinetic",
                                            equilibrium_constant=EQUILIBRIUM,
                                            rate_constant=FORWARD)],
    )


def equilibrium_fraction(T: float) -> float:
    """c_B / (c_A + c_B) at equilibrium."""
    K = EQUILIBRIUM.K(T)
    return K / (1.0 + K)


def programme(period: float):
    """Temperature against time: from 280 K up to 340 K and back once a period."""
    def T(t: float) -> float:
        return T_MID - SWING * np.cos(2.0 * np.pi * t / period)
    return T


def run() -> dict:
    """Two cycles of each programme, starting at equilibrium at 280 K."""
    model = build_model()
    cases = {}
    for label, period in PERIODS.items():
        T = programme(period)
        x0 = equilibrium_fraction(T(0.0))
        result = rx.simulate(model, {"A": TOTAL * (1.0 - x0), "B": TOTAL * x0},
                             t_span=(0.0, 2.0 * period), T=T, n_points=801)
        x = result.y[1] / TOTAL
        cases[label] = {"t": result.t / period, "T": result["T"], "x": x,
                        "equilibrium": np.array([equilibrium_fraction(T) for T in result["T"]])}
    return cases


def report(cases: dict) -> None:
    print("Relaxation time 1/(k_f + k_r): "
          + ", ".join(f"{TOTAL / (FORWARD.kf(T) * (1.0 + 1.0 / EQUILIBRIUM.K(T))):.0f} s at {T:.0f} K"
                      for T in (280.0, 310.0, 340.0)))
    print(f"\n{'cycle':>12s} {'largest lag':>12s} {'B back at 280 K':>16s} {'equilibrium':>12s}")
    for label, case in cases.items():
        second = case["t"] >= 1.0
        lag = np.max(np.abs(case["x"] - case["equilibrium"])[second])
        print(f"{label:>12s} {lag:12.3f} {case['x'][-1]:16.3f} {case['equilibrium'][-1]:12.3f}")


def plot(cases: dict, path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed, so no figure was saved.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from reactions.plots import COLORS, TEXT, setup_figure

    figure, (left, right) = setup_figure(1, 2, width=5.0, height=3.8)
    T_curve = np.linspace(T_MID - SWING, T_MID + SWING, 200)
    left.plot(T_curve, [equilibrium_fraction(T) for T in T_curve], color=TEXT,
              linestyle="--", linewidth=1.2, label="equilibrium")

    for color, (label, case) in zip(COLORS, cases.items()):
        second = case["t"] >= 1.0
        left.plot(case["T"][second], case["x"][second], color=color, linewidth=1.6,
                  label=f"cycle of {label}")
        right.plot(case["t"], case["x"], color=color, linewidth=1.6, label=f"cycle of {label}")
    right.plot(cases["one day"]["t"], cases["one day"]["equilibrium"], color=TEXT,
               linestyle="--", linewidth=1.2, label="equilibrium")

    # Arrowheads along the 15-minute loop show which way round it runs.
    fast = cases["15 minutes"]
    for label, (start, end), below in (("heating", (1.0, 1.5), False),
                                       ("cooling", (1.5, 2.0), True)):
        branch = np.flatnonzero((fast["t"] >= start) & (fast["t"] <= end))
        i = branch[np.argmin(np.abs(fast["T"][branch] - 292.0))]
        tail, head = (fast["T"][i], fast["x"][i]), (fast["T"][i + 6], fast["x"][i + 6])
        left.annotate("", xy=head, xytext=tail,
                      arrowprops={"arrowstyle": "-|>", "color": COLORS[2], "linewidth": 1.2})
        left.annotate(label, tail, xytext=(0, -12 if below else 6), textcoords="offset points",
                      ha="center", fontsize=8, color=COLORS[2])
    left.set_xlabel("Temperature  [K]")
    left.set_ylabel("Fraction B")
    left.set_title("Second cycle against temperature", loc="left")
    left.legend(frameon=False, fontsize=8, loc="upper right")

    right.set_xlabel("Time  [cycles]")
    right.set_ylabel("Fraction B")
    right.set_title("Against time", loc="left")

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
