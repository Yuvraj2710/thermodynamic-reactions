"""Scaling up an exothermic batch: the same reaction in three vessels.

A -> B releases 150 kJ/mol and follows Arrhenius with Ea = 100 kJ/mol, so near
room temperature it runs about 3.7 times faster for every 10 K. With 1 M of A
in water, the heat it releases would warm an insulated batch by 35.9 K.

Each vessel is cooled through a jacket held at 25 °C, the starting
temperature, with U = 300 W/(m²·K). A vessel scaled up at the same shape has
less jacket area for its volume, A/V falling as V^(-1/3): from 50 m²/m³ at 1 L
to 10.8 at 100 L and 2.3 at 10 m³. The cooling per kelvin, UA/V, falls with it
from 15000 to about 3200 and 700 W/(m³·K), while the heat released per volume
stays what it was.

The lab vessel stays within about 1 K of its jacket, and the reaction takes
hours. The pilot vessel warms by about 6 K. The plant vessel runs away: the
warming speeds up the reaction, which releases heat faster than the jacket
can take it out, and the batch peaks 26.5 K above the jacket, most of the way
to the adiabatic limit.

simulate turns the energy balance on with solvent_composition; heat_transfer
gives UA/V, and the surroundings default to the starting temperature.

Run from the repository root:

    python examples/reactor_scale_up.py

With matplotlib installed it also saves reactor_scale_up.png next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import reactions as rx

R = 8.314462618
T0 = 298.15               # K, the start and the jacket
C_A0 = 1000.0             # mol/m^3 of A, 1 M
DH = -150e3               # J/mol
EA = 100e3                # J/mol
K_25C = 1e-4              # 1/s at 25 °C
U = 300.0                 # W/(m^2 K), jacket to batch
LAB_AREA = 50.0           # m^2 of jacket per m^3 of batch in the 1 L vessel
VESSELS = {"1 L lab": 1e-3, "100 L pilot": 0.1, "10 m³ plant": 10.0}   # m^3
T_END = 4 * 3600.0        # s

WATER = rx.Component("water", species=[
    rx.Solvent("water", molar_mass=0.018, density=1000.0, heat_capacity=75.3)])


def build_model() -> rx.ReactionModel:
    kf = rx.RateConstantArrhenius(A=K_25C * np.exp(EA / (R * T0)), Ea=EA)
    return rx.ReactionModel(
        components=[rx.Component("A"), rx.Component("B"), WATER],
        reactions=[rx.MassActionReaction("A -> B", kf=kf, enthalpy=DH)],
    )


def cooling(volume: float) -> float:
    """UA/V [W/(m^3 K)] of a vessel of this volume [m^3], shaped like the 1 L one."""
    return U * LAB_AREA * (1e-3 / volume) ** (1.0 / 3.0)


def run() -> dict:
    """Temperature and conversion over time: insulated, then in each vessel."""
    model = build_model()
    cases = {}
    for label, volume in {"insulated": None, **VESSELS}.items():
        exchange = {} if volume is None else {"heat_transfer": cooling(volume)}
        result = rx.simulate(model, {"A": C_A0}, t_span=(0.0, T_END), T=T0, n_points=961,
                             solvent_composition={"water": 1.0}, **exchange)
        cases[label] = {"t": result.t, "T": result["T"], "conversion": 1.0 - result.y[0] / C_A0,
                        "UA/V": exchange.get("heat_transfer", 0.0)}
    return cases


def report(cases: dict) -> None:
    rho_cp = WATER.species[0].density / WATER.species[0].molar_mass * WATER.species[0].heat_capacity
    print(f"Adiabatic temperature rise: {-DH * C_A0 / rho_cp:.1f} K\n")
    print(f"{'vessel':>12s} {'UA/V [W/(m3 K)]':>16s} {'peak':>8s} {'at [min]':>9s} "
          f"{'converted at 1 h':>17s} {'4 h':>6s}")
    for label, case in cases.items():
        # When the batch first comes within 0.01 K of its highest temperature: the
        # peak of a cooled vessel, and the start of the insulated batch's plateau.
        highest = case["T"].max()
        peak = int(np.flatnonzero(case["T"] >= highest - 0.01)[0])
        hour = int(np.argmin(np.abs(case["t"] - 3600.0)))
        print(f"{label:>12s} {case['UA/V']:16.0f} {highest - T0:+7.1f}K "
              f"{case['t'][peak] / 60.0:9.0f} {case['conversion'][hour]:17.0%} "
              f"{case['conversion'][-1]:6.0%}")


def plot(cases: dict, path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed, so no figure was saved.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from reactions.plots import COLORS, MUTED, setup_figure

    figure, (left, right) = setup_figure(1, 2, width=5.0, height=3.8)
    styles = {"insulated": {"color": MUTED, "linestyle": "--"}}
    for color, label in zip(COLORS, VESSELS):
        styles[label] = {"color": color, "linestyle": "-"}

    for label, case in cases.items():
        name = label if label == "insulated" else f"{label} vessel"
        left.plot(case["t"] / 3600.0, case["T"] - 273.15, linewidth=1.6, label=name,
                  **styles[label])
        right.plot(case["t"] / 3600.0, case["conversion"], linewidth=1.6, label=name,
                   **styles[label])

    left.set_xlabel("Time  [h]")
    left.set_ylabel("Temperature  [°C]")
    left.set_title("Batch temperature, jacket at 25 °C", loc="left")
    left.legend(frameon=False, fontsize=8, loc="center right")

    right.set_xlabel("Time  [h]")
    right.set_ylabel("A converted")
    right.set_ylim(0.0, 1.05)
    right.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    right.set_title("Conversion", loc="left")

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
