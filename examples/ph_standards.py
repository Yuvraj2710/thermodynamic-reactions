"""The model against the standard buffers that define the pH scale.

National standards are certified from cells without liquid junction, as
pH = -log10(γ_H m_H / m°) on the molality scale:

- phosphate 1:1, 0.025 mol/kg KH2PO4 + 0.025 mol/kg Na2HPO4, and phosphate
  1:3.5, 0.008695 mol/kg KH2PO4 + 0.03043 mol/kg Na2HPO4, from 5 to 50 °C
  within ±0.010 (NIST SRM 186g certificate, 2018);
- Tris 1:3, 0.01667 mol/kg Tris + 0.05 mol/kg Tris hydrochloride, from 0 to
  50 °C within ±0.005 (NBS SRM 922/923 certificate, 1971, revised 1973);
- potassium dihydrogen citrate, 0.05 mol/kg, pH 3.776 at 25 °C (Table 1 of
  NBS Special Publication 260-53, 1975, which also reprints the Tris
  certificate).

Each recipe is made up from reactions.common with Davies activities and the
ionic strength the solution makes for itself, brought to equilibrium, and its
pH read as -log10(γ c / c°) of the proton. The molalities are used as mol/L,
which moves the pH by less than 0.002 at these dilutions.

At 25 °C the model is within 0.02 of all four: 6.877 for 6.864, 7.421 for
7.416, 7.680 for 7.699 and 3.769 for 3.776. With ideal activities the phosphate
standards come out 0.33 high.

Away from 25 °C every buffer follows its reaction enthalpy and heat capacity,
and the Davies A the permittivity of water. Tris falls by 1.399 from 0 to 50 °C
where its standard falls by 1.401, staying 0.018 to 0.021 low throughout. Both
phosphate standards fall by 0.112 from 5 to 50 °C against a certified 0.118, so
each stays within 0.004 of its difference at 25 °C: 0.011 to 0.017 high for
1:1, and 0.004 to 0.009 for 1:3.5, inside the certificate's ±0.010.

Run from the repository root:

    python examples/ph_standards.py

With matplotlib installed it also saves ph_standards.png next to this file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import reactions as rx
from reactions import common

SYSTEMS = {
    "phosphate": (common.phosphate, common.phosphate_equilibria),
    "Tris": (common.tris, common.tris_equilibria),
    "citrate": (common.citric_acid, common.citric_acid_equilibria),
}
COUNTER_IONS = [rx.Component("Na+", charge=+1), rx.Component("K+", charge=+1),
                rx.Component("Cl-", charge=-1)]

# Each standard: its acid system, what is dissolved [mol/kg], and its certified
# pH against temperature [°C].
STANDARDS = {
    "phosphate 1:1": (
        "phosphate", {"H2PO4-": 0.025, "K+": 0.025, "HPO4-2": 0.025, "Na+": 0.050},
        {5: 6.9515, 10: 6.9229, 15: 6.8989, 20: 6.8796, 25: 6.8640, 30: 6.8526,
         35: 6.8435, 37: 6.8408, 40: 6.8372, 45: 6.8346, 50: 6.8331}),
    "phosphate 1:3.5": (
        "phosphate", {"H2PO4-": 0.008695, "K+": 0.008695, "HPO4-2": 0.03043, "Na+": 0.06086},
        {5: 7.5026, 10: 7.4747, 15: 7.4511, 20: 7.4323, 25: 7.4157, 30: 7.4044,
         35: 7.3956, 37: 7.3940, 40: 7.3897, 45: 7.3870, 50: 7.3848}),
    "Tris 1:3": (
        "Tris", {"Tris": 0.01667, "TrisH+": 0.0500, "Cl-": 0.0500},
        {0: 8.471, 5: 8.303, 10: 8.142, 15: 7.988, 20: 7.840, 25: 7.699, 30: 7.563,
         35: 7.433, 37: 7.382, 40: 7.307, 45: 7.186, 50: 7.070}),
    "KH2 citrate": (
        "citrate", {"H2Cit-": 0.05, "K+": 0.05},
        {25: 3.776}),
}
UNCERTAINTY = 0.010   # the phosphate certificate's, at 95 % confidence


def build_model(system: str, ideal: bool = False) -> rx.ReactionModel:
    """An acid system with water and the counter-ions of the standards' salts."""
    component, equilibria = SYSTEMS[system]
    return rx.ReactionModel(
        components=[component, common.H_plus, common.OH_minus, common.water, *COUNTER_IONS],
        reactions=[*equilibria(), common.autoionization()],
        activity_coefficient=None if ideal else rx.ActivityCoefficientDavies(),
    )


def ph(model: rx.ReactionModel, recipe: dict[str, float], T: float) -> float:
    """pH = -log10(γ c / c°) of the proton once the recipe has settled at T [K]."""
    solution = rx.Solution(common.water, {name: 1000.0 * m for name, m in recipe.items()})
    c = rx.solve_equilibrium(model, solution.c0, T=T, prescribed=solution.prescribed)
    aux = model.make_aux(model.make_state(c, T))
    proton = model.species_index["H+"]
    return float(-np.log10(aux.gamma[proton] * c["H+"] / aux.c_ref[proton]))


def run() -> dict:
    """Model and certified pH of every standard at its temperatures, and ideal at 25 °C."""
    results = {}
    for label, (system, recipe, certified) in STANDARDS.items():
        model = build_model(system)
        t = np.array(list(certified), dtype=float)
        results[label] = {
            "t": t,
            "certified": np.array(list(certified.values())),
            "model": np.array([ph(model, recipe, 273.15 + ti) for ti in t]),
            "ideal at 25 °C": ph(build_model(system, ideal=True), recipe, 298.15),
        }
    return results


def report(results: dict) -> None:
    print(f"{'pH at 25 °C':16s} {'certified':>10s} {'Davies':>8s} {'difference':>11s} {'ideal':>7s}")
    for label, case in results.items():
        at = int(np.flatnonzero(case["t"] == 25.0)[0])
        certified, model = case["certified"][at], case["model"][at]
        print(f"{label:16s} {certified:10.3f} {model:8.3f} {model - certified:+11.3f} "
              f"{case['ideal at 25 °C']:7.3f}")

    print(f"\n{'temperature':16s} {'range [°C]':>11s} {'certified':>10s} {'model':>7s} "
          f"{'largest difference':>20s}")
    for label, case in results.items():
        if case["t"].size < 2:
            continue
        t, certified, model = case["t"], case["certified"], case["model"]
        gap = model - certified
        worst = int(np.argmax(np.abs(gap)))
        change = round(model[-1] - model[0], 3) + 0.0     # + 0.0 turns -0.0 into 0.0
        print(f"{label:16s} {t[0]:5.0f} to {t[-1]:2.0f} {certified[-1] - certified[0]:+10.3f} "
              f"{change:+7.3f} {gap[worst]:+12.3f} at {t[worst]:.0f} °C")


def plot(results: dict, path: Path) -> None:
    try:
        import matplotlib
    except ImportError:
        print("matplotlib is not installed, so no figure was saved.")
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from reactions.plots import COLORS, GRID, MUTED, setup_figure

    figure, (phosphate, tris, gaps) = setup_figure(1, 3, width=3.9, height=3.6)
    colors = dict(zip(results, COLORS))
    for axes, labels in ((phosphate, ["phosphate 1:1", "phosphate 1:3.5"]), (tris, ["Tris 1:3"])):
        for label in labels:
            case = results[label]
            axes.plot(case["t"], case["model"], color=colors[label], linewidth=1.6)
            axes.plot(case["t"], case["certified"], color=colors[label], linestyle="none",
                      marker="o", markersize=4, label=label)
        axes.set_xlabel("Temperature  [°C]")
        axes.set_ylabel("pH")
        axes.legend(frameon=False, fontsize=8, loc="upper right")
    phosphate.set_title("Phosphate standards", loc="left")
    tris.set_title("Tris standard", loc="left")
    tris.legend([Line2D([], [], color=MUTED, linestyle="none", marker="o", markersize=4),
                 Line2D([], [], color=MUTED, linewidth=1.6)],
                ["certified", "model, Davies"], frameon=False, fontsize=8, loc="upper right")

    gaps.axhspan(-UNCERTAINTY, UNCERTAINTY, color=GRID, zorder=0)
    gaps.axhline(0.0, color=MUTED, linewidth=0.8)
    for label, case in results.items():
        style = ({"linestyle": "none", "marker": "o", "markersize": 4} if case["t"].size == 1
                 else {"linewidth": 1.6})
        gaps.plot(case["t"], case["model"] - case["certified"], color=colors[label],
                  label=label, **style)
    gaps.set_xlabel("Temperature  [°C]")
    gaps.set_ylabel("Model − certified pH")
    gaps.set_title("Difference, ±0.010 shaded", loc="left")
    gaps.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.14))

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
