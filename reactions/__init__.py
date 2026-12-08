"""Thermodynamically consistent reaction source terms for chromatography and reactor models.

A reversible reaction is described by its equilibrium constant K(T) and its forward
rate constant k_f(T). The backward constant k_r = k_f / K is always derived, so the
kinetics cannot drift away from the equilibrium, and the rate law is written in
activities a = γ c / c_ref.

Install the package with `pip install thermodynamic-reactions` and import it as
`reactions`:

```python
import reactions as rx

model = rx.ReactionModel(
    components=[rx.Component("A"), rx.Component("B")],
    reactions=[rx.ThermodynamicReaction(
        "A <-> B", mode="equil", equilibrium_constant=rx.EquilibriumConstant(4.0),
    )],
)
c = rx.solve_equilibrium(model, c0={"A": 1000.0, "B": 0.0})
print(f"A = {c['A']:.1f}, B = {c['B']:.1f}")   # A = 200.0, B = 800.0
```

Everything documented on this page imports from `reactions` itself. Buffer systems with
published thermodynamic data are in `reactions.common`, and figure helpers in
`reactions.plots`. Concentrations are in mol/m³ throughout.

The [README](https://github.com/Yuvraj2710/thermodynamic-reactions#readme) explains the
model and walks through worked examples.
"""

from .core import (
    AuxiliaryState,
    Component,
    Solute,
    Solvent,
    Species,
    State,
    C_STANDARD,
)
from .stoichiometry import build_stoichiometry_matrix, parse_reaction
from .ionic_strength import (
    IonicStrengthBackground,
    IonicStrengthFixed,
    IonicStrengthIdeal,
)
from .equilibrium import (
    EquilibriumConstant,
    EquilibriumConstantCustom,
    EquilibriumConstantPolynomial,
    EquilibriumConstantTabulated,
    EquilibriumConstantVantHoff,
    EquilibriumConstantVantHoffCp,
    pKa,
)
from .rate_constants import (
    RateConstantArrhenius,
    RateConstantFixed,
    RateConstantPolynomial,
    RateConstantTabulated,
)
from .activity import (
    ActivityCoefficientCustom,
    ActivityCoefficientDavies,
    ActivityCoefficientDebyeHuckel,
    ActivityCoefficientIdeal,
    ActivityCoefficientSIT,
)
from .rate_laws import BellModulator, CustomRate, HillRate, MichaelisMenten, ModulatedRate
from .reactions import (
    CustomReaction,
    EnzymaticReaction,
    MassActionReaction,
    ReactionModel,
    ThermodynamicReaction,
)
from .solver import ConvergenceError, simulate, solve_equilibrium
from .analysis import (
    SweepResult,
    buffer_capacity,
    equilibrium_pH,
    solve_equilibrium_sweep,
    speciation_fractions,
    titration_curve,
)
from .fitting import FitResult, fit
from .formulation import Solution
from .simulator import to_simulator_reaction

__version__ = "0.1.1"

__all__ = [
    # core
    "Species", "Solute", "Solvent", "Component", "State", "AuxiliaryState", "C_STANDARD",
    # stoichiometry
    "parse_reaction", "build_stoichiometry_matrix",
    # ionic strength
    "IonicStrengthIdeal", "IonicStrengthBackground", "IonicStrengthFixed",
    # equilibrium
    "EquilibriumConstant", "EquilibriumConstantVantHoff", "EquilibriumConstantVantHoffCp",
    "EquilibriumConstantCustom", "EquilibriumConstantTabulated",
    "EquilibriumConstantPolynomial", "pKa",
    # rate constants
    "RateConstantFixed", "RateConstantArrhenius", "RateConstantPolynomial",
    "RateConstantTabulated",
    # activity
    "ActivityCoefficientIdeal", "ActivityCoefficientDebyeHuckel",
    "ActivityCoefficientDavies", "ActivityCoefficientSIT", "ActivityCoefficientCustom",
    # rate laws
    "MichaelisMenten", "HillRate", "CustomRate", "ModulatedRate", "BellModulator",
    # reactions
    "MassActionReaction", "ThermodynamicReaction", "EnzymaticReaction", "CustomReaction",
    "ReactionModel",
    # solver
    "solve_equilibrium", "simulate", "ConvergenceError",
    # pH sweeps and titrations
    "speciation_fractions", "solve_equilibrium_sweep", "buffer_capacity", "SweepResult",
    "equilibrium_pH", "titration_curve",
    # fitting
    "fit", "FitResult",
    # formulation
    "Solution",
    # solver bridge
    "to_simulator_reaction",
]
