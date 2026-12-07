"""Bridge from a ReactionModel to a THERMODYNAMIC_REACTION configuration.

The transport solver solves no energy balance, so temperature is a configuration value
rather than a state variable. All temperature dependence therefore lives here:
K(T) and k_f(T) are evaluated once at the operating temperature and handed to
the C++ model as plain numbers, which keeps a single tested implementation of
the thermodynamics instead of a second one in C++.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .activity import (
    ActivityCoefficientBase,
    ActivityCoefficientDavies,
    ActivityCoefficientDebyeHuckel,
    ActivityCoefficientIdeal,
    ActivityCoefficientSIT,
)
from .ionic_strength import (
    IonicStrengthBackground,
    IonicStrengthFixed,
    IonicStrengthIdeal,
)
from .reactions import (
    CustomReaction,
    EnzymaticReaction,
    MassActionReaction,
    ReactionModel,
    ThermodynamicReaction,
)


def to_simulator_reaction(model: ReactionModel, T: Optional[float] = None) -> dict:
    """Build the configuration group for a reaction model.

    The result is the contents of a ``liquid_reaction_XXX`` group, ready to be
    written into a solver input file:

        config["model"]["unit_001"]["NREAC_LIQUID"] = 1
        config["model"]["unit_001"]["liquid_reaction_000"] = to_simulator_reaction(model)

    Component ordering in the solver's unit operation must match
    ``model.species_names``, since the stoichiometry and the per-component
    arrays are emitted in that order.

    Parameters:
        model: assembled ReactionModel
        T: operating temperature [K] (defaults to model.default_T)

    Returns:
        dict of field names to values
    """
    T = T if T is not None else model.default_T

    if not model.reactions:
        raise ValueError("Cannot export a reaction model with no reactions")

    k_fwd, k_eq, is_kinetic = [], [], []
    for rxn in model.reactions:
        kf, keq = _rate_and_equilibrium(rxn, T)
        k_fwd.append(float(kf))
        k_eq.append(float(keq))
        is_kinetic.append(0 if rxn.mode == "equil" else 1)

    config = {
        "TYPE": "THERMODYNAMIC_REACTION",
        "THERMO_STOICHIOMETRY": _floats(model.S.flatten()),
        "THERMO_EXPONENTS_FWD": _exponent_matrix(model, "exponents_fwd"),
        "THERMO_EXPONENTS_BWD": _exponent_matrix(model, "exponents_bwd"),
        "THERMO_KFWD": k_fwd,
        "THERMO_KEQ": k_eq,
        "THERMO_CHARGE": _floats(model.charges),
        "THERMO_CREF": _floats(model.c_refs),
        "THERMO_TEMPERATURE": float(T),
        "IS_KINETIC": is_kinetic,
    }
    config.update(_activity_fields(model.activity_model, T, model.species_names))
    config["THERMO_IONIC_STRENGTH_BG"] = float(
        _background_ionic_strength(model.ionic_strength_model)
    )

    return config


def _floats(values) -> list[float]:
    """Plain Python floats, so writers that reject numpy scalars still work."""
    return [float(v) for v in np.asarray(values).ravel()]


def _rate_and_equilibrium(rxn, T: float) -> tuple[float, float]:
    """Resolve a reaction to the (k_f, K) pair the C++ model expects."""
    if isinstance(rxn, ThermodynamicReaction):
        K = rxn._K.K(T)
        if rxn.mode == "equil":
            # A rapid reaction contributes only the algebraic constraint, in which
            # k_f cancels; any positive value leaves the constraint unchanged.
            return 1.0, K
        return rxn._kf.kf(T), K

    if isinstance(rxn, MassActionReaction):
        kf = rxn._kf.kf(T)
        kr = rxn._kr.kf(T)
        if kr <= 0.0:
            raise ValueError(
                f"Reaction {rxn.stoichiometry_str!r} is irreversible (kr = {kr}). "
                "THERMODYNAMIC_REACTION derives the backward rate from K = kf/kr, "
                "which an irreversible reaction does not define. Use the solver's "
                "MASS_ACTION_LAW reaction model for it instead."
            )
        return kf, kf / kr

    if isinstance(rxn, EnzymaticReaction):
        raise NotImplementedError(
            f"Reaction {rxn.stoichiometry_str!r} uses a saturation rate law, which "
            "THERMODYNAMIC_REACTION does not represent. Use the solver's MICHAELIS_MENTEN "
            "reaction model for it."
        )

    if isinstance(rxn, CustomReaction):
        raise NotImplementedError(
            f"Reaction {rxn.stoichiometry_str!r} uses a custom rate law, which the "
            "compiled model cannot evaluate. Keep it in Python and use simulate()."
        )

    raise TypeError(f"Cannot export reaction of type {type(rxn).__name__} to the solver")


def _exponent_matrix(model: ReactionModel, attribute: str) -> list[float]:
    columns = [getattr(rxn, attribute) for rxn in model.reactions]
    return _floats(np.column_stack(columns).flatten())


def _activity_fields(activity_model: ActivityCoefficientBase, T: float,
                     species_names: list[str]) -> dict:
    if isinstance(activity_model, ActivityCoefficientIdeal):
        return {"THERMO_ACTIVITY_MODEL": "IDEAL"}

    if isinstance(activity_model, ActivityCoefficientDavies):
        return {
            "THERMO_ACTIVITY_MODEL": "DAVIES",
            "THERMO_DH_A": float(activity_model.A_at(T)),
        }

    if isinstance(activity_model, ActivityCoefficientDebyeHuckel):
        A, B = activity_model._get_A_B(T)
        return {
            "THERMO_ACTIVITY_MODEL": "DEBYE_HUECKEL",
            "THERMO_DH_A": float(A),
            "THERMO_DH_B": float(B),
            "THERMO_DH_A_ION": float(activity_model.a_ion),
        }

    if isinstance(activity_model, ActivityCoefficientSIT):
        # ε as an NCOMP x NCOMP matrix in component order, row by row.
        return {
            "THERMO_ACTIVITY_MODEL": "SIT",
            "THERMO_DH_A": float(activity_model.A_at(T)),
            "THERMO_SIT_BA": float(activity_model.Ba),
            "THERMO_SIT_EPSILON": _floats(activity_model.epsilon_matrix(species_names)),
        }

    raise NotImplementedError(
        f"{type(activity_model).__name__} has no equivalent in the solver. The solver supports "
        "IDEAL, DEBYE_HUECKEL, DAVIES and SIT; a custom activity model would have to be "
        "added to the C++ reaction model."
    )


def _background_ionic_strength(ionic_strength_model) -> float:
    if isinstance(ionic_strength_model, IonicStrengthBackground):
        return ionic_strength_model.I_bg

    if isinstance(ionic_strength_model, IonicStrengthIdeal):
        return 0.0

    if isinstance(ionic_strength_model, IonicStrengthFixed):
        raise NotImplementedError(
            "IonicStrengthFixed holds the ionic strength constant, but the compiled model "
            "always adds the local composition on top of THERMO_IONIC_STRENGTH_BG. Use "
            "IonicStrengthBackground to export, or keep the calculation in Python."
        )

    raise TypeError(
        f"Cannot export ionic strength model {type(ionic_strength_model).__name__} to the solver"
    )
