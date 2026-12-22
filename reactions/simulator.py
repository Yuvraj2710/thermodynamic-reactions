"""Bridge from a ReactionModel to a THERMODYNAMIC_REACTION configuration.

The transport solver solves no energy balance, so temperature is a configuration value
rather than a state variable. All temperature dependence therefore lives here:
K(T) and k_f(T) are evaluated at the operating temperature, or at that of each
section of the simulation, and handed to the C++ model as plain numbers, which
keeps a single tested implementation of the thermodynamics instead of a second
one in C++.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Optional, Union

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


def to_simulator_reaction(model: ReactionModel,
                          T: Optional[Union[float, Sequence[float]]] = None, *,
                          bound: Iterable[str] = (), phase_ratio: Optional[float] = None) -> dict:
    """Build the configuration group for a reaction model.

    The result is the contents of a ``liquid_reaction_XXX`` group, ready to be
    written into a solver input file:

        config["model"]["unit_001"]["NREAC_LIQUID"] = 1
        config["model"]["unit_001"]["liquid_reaction_000"] = to_simulator_reaction(model)

    Component ordering in the solver's unit operation must match
    ``model.species_names``, since the stoichiometry and the per-component
    arrays are emitted in that order.

    Species named in ``bound`` are instead bound states of a particle type,
    such as the sites of an ion exchanger. They keep the order of
    ``model.species_names`` too, which has to be the particle type's order of
    bound states, component by component as NBOUND counts them. A bound species
    has no charge and an ideal activity, q/q°.

    - With every species bound, the result is a reaction among the bound
      states, for a ``solid_reaction_XXX`` group of the particle type. The
      model's concentrations are then the bound ones, per solid volume.
    - With some bound, it is a reaction across the phases, for a
      ``cross_phase_reaction_XXX`` group. The model then holds the bound
      species per liquid volume, as a batch of both phases has to for its
      balances to close, and phase_ratio, the liquid volume per solid volume,
      converts them to the solid volume the solver holds them in.

    For a temperature that changes from one section of the simulation to the
    next, give T one temperature per section. THERMO_KFWD and THERMO_KEQ then
    hold one value per reaction in each section, section by section, and
    THERMO_TEMPERATURE and the Debye-Hückel coefficients one per section. The
    simulation has to have as many sections as T has temperatures.

    Parameters:
        model: assembled ReactionModel
        T: operating temperature [K] (defaults to model.default_T), or a
            sequence of one temperature per section
        bound: names of the species that are bound states
        phase_ratio: liquid volume per solid volume, required across the
            phases: ε_p / (1 − ε_p) in the pores of a particle with porosity
            ε_p, or V^l / (V^s d_j) in a stirred tank whose particles are in
            rapid equilibrium with its liquid, as long as V^l stays constant

    Returns:
        dict of field names to values
    """
    temperatures = _section_temperatures(T if T is not None else model.default_T)

    if not model.reactions:
        raise ValueError("Cannot export a reaction model with no reactions")

    liquid, solid = _phases(model, bound)
    across = bool(liquid and solid)
    if across:
        if phase_ratio is None:
            raise ValueError(
                f"The model has bound species {solid} and liquid species {liquid}, so its "
                "reactions run across the phases, which needs phase_ratio, the liquid "
                "volume per solid volume."
            )
        if not phase_ratio > 0.0:
            raise ValueError(f"phase_ratio has to be positive, but is {phase_ratio}")
    elif phase_ratio is not None:
        raise ValueError(
            "phase_ratio applies to a reaction across the phases, but "
            + ("every species of the model is bound." if solid else "no species of the model is bound.")
        )
    if solid:
        _check_bound_species(model, solid)

    k_fwd, k_eq, is_kinetic = [], [], []
    liquid_rows = [model.species_index[name] for name in liquid]
    for rxn in model.reactions:
        kf, keq = zip(*(_rate_and_equilibrium(rxn, T_section) for T_section in temperatures))
        if isinstance(rxn, MassActionReaction):
            # The solver takes the rate in activities, k_f prod (c / c°)^e, and the
            # Python mass action in concentrations, k_f prod c^e. Both agree with
            # k_f prod c°^e_f in place of k_f and k_r prod c°^e_b in place of k_r.
            participates = (rxn.exponents_fwd + rxn.exponents_bwd)[liquid_rows] != 0.0
            if np.any(participates) and not isinstance(model.activity_model, ActivityCoefficientIdeal):
                raise ValueError(
                    f"Reaction {rxn.stoichiometry_str!r} is a MassActionReaction, whose rate "
                    "takes concentrations, but the solver corrects every rate by the activity "
                    f"coefficients of {type(model.activity_model).__name__}. Give the model "
                    "ActivityCoefficientIdeal, or make the reaction a ThermodynamicReaction."
                )
            scale_fwd = float(np.prod(model.c_refs ** rxn.exponents_fwd))
            scale_bwd = float(np.prod(model.c_refs ** rxn.exponents_bwd))
            kf = tuple(k * scale_fwd for k in kf)
            keq = tuple(k * scale_fwd / scale_bwd for k in keq)
        if solid and rxn.mode == "equil":
            raise ValueError(
                f"Reaction {rxn.stoichiometry_str!r} has mode='equil', but the solver imposes "
                "rapid equilibrium in the liquid only, and a model with bound species goes to "
                "it whole, as a reaction of the particle type. Make the reaction kinetic with a "
                "large rate constant, which relaxes onto the same equilibrium, or export the "
                "reactions of the liquid as a model of their own."
            )
        k_fwd.append(kf)
        k_eq.append(keq)
        is_kinetic.append(0 if rxn.mode == "equil" else 1)

    exponents_fwd = _exponent_matrix(model, "exponents_fwd")
    exponents_bwd = _exponent_matrix(model, "exponents_bwd")
    config = {"TYPE": "THERMODYNAMIC_REACTION"}
    for names, suffix in ((liquid, ""), (solid, "_SOLID")):
        if names:
            rows = [model.species_index[name] for name in names]
            config[f"THERMO_STOICHIOMETRY{suffix}"] = _floats(model.S[rows])
            config[f"THERMO_EXPONENTS_FWD{suffix}"] = _floats(exponents_fwd[rows])
            config[f"THERMO_EXPONENTS_BWD{suffix}"] = _floats(exponents_bwd[rows])
    # By reaction and section, which the solver reads section by section
    config["THERMO_KFWD"] = _floats(np.transpose(k_fwd))
    config["THERMO_KEQ"] = _floats(np.transpose(k_eq))

    if liquid:
        rows = [model.species_index[name] for name in liquid]
        config["THERMO_CHARGE"] = _floats(model.charges[rows])
        config["THERMO_CREF"] = _floats(model.c_refs[rows])
    if solid:
        # Across the phases the model holds a bound species per liquid volume, c, and the
        # solver per solid volume, q = β c, so the same activity takes q° = β c°
        rows = [model.species_index[name] for name in solid]
        scale = float(phase_ratio) if across else 1.0
        config["THERMO_CREF_SOLID"] = _floats(scale * model.c_refs[rows])
    if across:
        config["THERMO_PHASE_RATIO"] = float(phase_ratio)
    config["THERMO_TEMPERATURE"] = _per_section(temperatures)
    config["IS_KINETIC"] = is_kinetic

    if liquid:
        config.update(_activity_fields(model.activity_model, temperatures, liquid))
        config["THERMO_IONIC_STRENGTH_BG"] = float(
            _background_ionic_strength(model.ionic_strength_model)
        )
    else:
        # Uncharged and without interaction coefficients, as checked, bound species have
        # unit activity coefficients in every activity model the solver has
        if not isinstance(model.activity_model, _SOLVER_ACTIVITY_MODELS):
            raise _no_solver_equivalent(model.activity_model)
        config["THERMO_ACTIVITY_MODEL"] = "IDEAL"

    return config


def _phases(model: ReactionModel, bound: Iterable[str]) -> tuple[list[str], list[str]]:
    """The liquid species and the bound ones, each in the model's order."""
    names = [bound] if isinstance(bound, str) else list(bound)
    unknown = [name for name in names if name not in model.species_index]
    if unknown:
        raise ValueError(
            f"bound lists {unknown}, which are not species of the model {model.species_names}"
        )
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"bound lists {repeated} more than once")

    chosen = set(names)
    liquid = [name for name in model.species_names if name not in chosen]
    solid = [name for name in model.species_names if name in chosen]
    return liquid, solid


def _check_bound_species(model: ReactionModel, solid: list[str]) -> None:
    """Refuse what the model would give a bound species but the solver cannot."""
    charged = [name for name in solid if model.charges[model.species_index[name]] != 0.0]
    if charged:
        raise ValueError(
            f"Bound species {charged} carry a charge, but in the solver a bound state has an "
            "ideal activity and no part in the ionic strength of the liquid. Give them "
            "charge 0, so that the model and the solver agree."
        )

    activity = model.activity_model
    if isinstance(activity, ActivityCoefficientSIT):
        on_resin = set(solid)
        pairs = [pair for pair, value in activity.epsilon.items()
                 if value != 0.0 and all(name in model.species_index for name in pair)
                 and on_resin.intersection(pair)]
        if pairs:
            raise ValueError(
                f"SIT has interaction coefficients {pairs} for bound species, but in the "
                "solver a bound state has an ideal activity. Leave them out of epsilon, so "
                "that the model and the solver agree."
            )


def _floats(values) -> list[float]:
    """Plain Python floats, so writers that reject numpy scalars still work."""
    return [float(v) for v in np.asarray(values).ravel()]


def _section_temperatures(T) -> list[float]:
    """T as a list: one temperature for all sections, or one for each."""
    if np.ndim(T) == 0:
        return [float(T)]
    if np.ndim(T) != 1 or len(T) == 0:
        raise ValueError(
            f"T has to be a temperature, or a sequence of one per section, but is {T!r}")
    return _floats(T)


def _per_section(values) -> Union[float, list[float]]:
    """A value for every section, or a list of one per section."""
    values = _floats(values)
    return values[0] if len(values) == 1 else values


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


def _exponent_matrix(model: ReactionModel, attribute: str) -> np.ndarray:
    """Exponents by species (rows) and reaction (columns), as model.S holds stoichiometry."""
    return np.column_stack([getattr(rxn, attribute) for rxn in model.reactions])


_SOLVER_ACTIVITY_MODELS = (ActivityCoefficientIdeal, ActivityCoefficientDavies,
                           ActivityCoefficientDebyeHuckel, ActivityCoefficientSIT)


def _no_solver_equivalent(activity_model: ActivityCoefficientBase) -> NotImplementedError:
    return NotImplementedError(
        f"{type(activity_model).__name__} has no equivalent in the solver. The solver supports "
        "IDEAL, DEBYE_HUECKEL, DAVIES and SIT; a custom activity model would have to be "
        "added to the C++ reaction model."
    )


def _activity_fields(activity_model: ActivityCoefficientBase, temperatures: list[float],
                     species_names: list[str]) -> dict:
    if isinstance(activity_model, ActivityCoefficientIdeal):
        return {"THERMO_ACTIVITY_MODEL": "IDEAL"}

    if isinstance(activity_model, ActivityCoefficientDavies):
        return {
            "THERMO_ACTIVITY_MODEL": "DAVIES",
            "THERMO_DH_A": _per_section([activity_model.A_at(T) for T in temperatures]),
        }

    if isinstance(activity_model, ActivityCoefficientDebyeHuckel):
        A, B = zip(*(activity_model._get_A_B(T) for T in temperatures))
        return {
            "THERMO_ACTIVITY_MODEL": "DEBYE_HUECKEL",
            "THERMO_DH_A": _per_section(A),
            "THERMO_DH_B": _per_section(B),
            "THERMO_DH_A_ION": float(activity_model.a_ion),
        }

    if isinstance(activity_model, ActivityCoefficientSIT):
        # ε as an NCOMP x NCOMP matrix in component order, row by row.
        return {
            "THERMO_ACTIVITY_MODEL": "SIT",
            "THERMO_DH_A": _per_section([activity_model.A_at(T) for T in temperatures]),
            "THERMO_SIT_BA": float(activity_model.Ba),
            "THERMO_SIT_EPSILON": _floats(activity_model.epsilon_matrix(species_names)),
        }

    raise _no_solver_equivalent(activity_model)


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
