"""Thermodynamically consistent reaction source terms for transport solvers."""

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
    solve_equilibrium_sweep,
    speciation_fractions,
)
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
    "ActivityCoefficientDavies", "ActivityCoefficientCustom",
    # rate laws
    "MichaelisMenten", "HillRate", "CustomRate", "ModulatedRate", "BellModulator",
    # reactions
    "MassActionReaction", "ThermodynamicReaction", "EnzymaticReaction", "CustomReaction",
    "ReactionModel",
    # solver
    "solve_equilibrium", "simulate", "ConvergenceError",
    # pH sweeps
    "speciation_fractions", "solve_equilibrium_sweep", "buffer_capacity", "SweepResult",
    # formulation
    "Solution",
    # solver bridge
    "to_simulator_reaction",
]
