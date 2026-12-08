"""pH sweeps, titrations, analytic speciation and buffer capacity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np

from .core import Solvent
from .reactions import ReactionModel
from .solver import _equilibrate, _equilibrium_system, solve_equilibrium

LN10 = np.log(10.0)


def speciation_fractions(pH: Union[float, Sequence[float]], pKas: Sequence[float]) -> np.ndarray:
    """Fraction of a polyprotic acid in each protonation state, in ideal solution.

    Form j carries weight h^(n-j) Ka_1 ... Ka_j with h = 10^-pH, so the columns
    run from the fully protonated form to the fully deprotonated one: for
    phosphate, [H3PO4, H2PO4-, HPO4-2, PO4-3]. Each row sums to one.

    Returns:
        array of shape (number of pH values, len(pKas) + 1)
    """
    pH = np.atleast_1d(np.asarray(pH, dtype=float))
    pKas = np.asarray(pKas, dtype=float)
    n = pKas.size
    forms = np.arange(n + 1)
    cumulative = np.concatenate([[0.0], np.cumsum(pKas)])
    # log10 of each weight, shifted so the largest is one before exponentiating
    log_weights = -(n - forms)[None, :] * pH[:, None] - cumulative[None, :]
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = 10.0**log_weights
    return weights / weights.sum(axis=1, keepdims=True)


class _Labelled:
    """Enough of a labelled array for sweep["c"].sel(species=...).values."""

    def __init__(self, values: np.ndarray, species_names: list[str]):
        self.values = values
        self.species_names = species_names

    def sel(self, species: str) -> "_Labelled":
        return _Labelled(self.values[:, self.species_names.index(species)], [species])


@dataclass
class SweepResult:
    """Equilibrium compositions across a pH sweep.

    sweep.c holds one row per pH; sweep["HPO4-2"] is one species across the
    sweep, and sweep["c"].sel(species="HPO4-2").values reads the same.
    """

    pH: np.ndarray
    c: np.ndarray                  # (number of pH values, number of species) [mol/m³]
    species_names: list[str]

    def __getitem__(self, key: str):
        if key == "pH":
            return self.pH
        if key == "c":
            return _Labelled(self.c, self.species_names)
        if key in self.species_names:
            return self.c[:, self.species_names.index(key)]
        raise KeyError(key)


def _held(model: ReactionModel, prescribed: Optional[dict[str, float]]) -> dict[str, float]:
    """The prescribed species, with every solvent held at its pure concentration."""
    held = dict(prescribed or {})
    for species in model.species:
        if isinstance(species, Solvent) and species.name not in held:
            held[species.name] = species.c_ref
    return held


def solve_equilibrium_sweep(
    model: ReactionModel,
    pH_values: Sequence[float],
    c0: dict[str, float],
    prescribed: Optional[dict[str, float]] = None,
    T: Optional[float] = None,
    proton_species: str = "H+",
    max_iter: int = 200,
    tol: float = 1e-10,
) -> SweepResult:
    """Solve the equilibrium at each pH, with the proton activity held at 10^-pH.

    Holding the activity rather than the concentration is what pH means. With
    an activity model γ(H+) depends on the ionic strength, and so on the
    composition being solved for, so the activity is held by one more equation
    of the solve and settles with it: each pH takes a single solve. Each point
    starts from the one before, which keeps every solve close to its answer, and
    the totals present in c0 are conserved throughout. Solvent species are held
    at their pure concentration unless prescribed says otherwise.

    Raises:
        ValueError: if the model has no proton species.
        ConvergenceError: if a solve does not converge.
    """
    T = T if T is not None else model.default_T
    if proton_species not in model.species_index:
        raise ValueError(f"The model has no {proton_species!r} species to hold the pH with.")
    h = model.species_index[proton_species]
    held = _held(model, prescribed)
    held.pop(proton_species, None)   # the sweep holds its activity instead

    pH_values = np.atleast_1d(np.asarray(pH_values, dtype=float))
    # The sub-system, its conserved moieties and their totals are the same at every pH.
    c, free, reactions, moieties = _equilibrium_system(model, c0, T, held, activities=(h,))
    targets = moieties.T @ c[free]
    rows = []
    for pH in pH_values:
        # Start the proton where γ(H+) of the composition so far puts this pH.
        gamma_h = model.make_aux(model.make_state(c, T)).gamma[h]
        c[h] = 10.0 ** (-pH) * model.c_refs[h] / gamma_h
        c = _equilibrate(model, c, free, reactions, moieties, targets, T, max_iter, tol,
                         activities={h: -pH * LN10})
        rows.append(c.copy())

    return SweepResult(pH=pH_values, c=np.vstack(rows), species_names=list(model.species_names))


def buffer_capacity(
    model: ReactionModel,
    totals: dict[str, float],
    pH_values: Sequence[float],
    prescribed: Optional[dict[str, float]] = None,
    T: Optional[float] = None,
    proton_species: str = "H+",
    step: float = 1e-3,
) -> dict[str, np.ndarray]:
    """Buffer capacity β = dC_b/dpH for each buffer component and for water.

    Adding base lowers the mean charge of a buffer component's species, so for
    a component of total c_tot, β = -c_tot dz̄/dpH = -d(Σ z_j c_j)/dpH. Free
    protons and hydroxide take up base too: their share, d(c_OH - c_H)/dpH, is
    reported under "water", and in general it is the charge carried by every
    species outside the listed components. By electroneutrality the parts add
    up to the total. Each component's species start with an equal share of its
    total, and solvents are held at their pure concentration.

    The derivatives are central differences in pH between separately solved
    sweeps, so activity corrections are included.

    Parameters:
        totals: total concentration [mol/m³] of each buffer component, by name

    Returns:
        dict mapping each component in totals, and "water", to β [mol/m³ per pH unit]
    """
    by_name = {component.name: component for component in model.components}
    c0, members = {}, {}
    for name, total in totals.items():
        if name not in by_name:
            raise ValueError(f"{name!r} is not a component of this model.")
        species = [sp.name for sp in by_name[name].species]
        c0.update({sp: total / len(species) for sp in species})
        members[name] = [model.species_index[sp] for sp in species]
    listed = {i for indices in members.values() for i in indices}
    rest = [i for i in range(model.n_species) if i not in listed]

    pH_values = np.atleast_1d(np.asarray(pH_values, dtype=float))
    up = solve_equilibrium_sweep(model, pH_values + step, c0, prescribed, T, proton_species).c
    down = solve_equilibrium_sweep(model, pH_values - step, c0, prescribed, T, proton_species).c
    z = model.charges

    def base_taken_up(indices: list[int]) -> np.ndarray:
        return -(up[:, indices] @ z[indices] - down[:, indices] @ z[indices]) / (2.0 * step)

    capacity = {name: base_taken_up(indices) for name, indices in members.items()}
    capacity["water"] = base_taken_up(rest)
    return capacity


def equilibrium_pH(
    model: ReactionModel,
    c0: dict[str, float],
    T: Optional[float] = None,
    prescribed: Optional[dict[str, float]] = None,
    proton_species: str = "H+",
) -> float:
    """pH = -log10(γ c / c°) of the proton once c0 has come to equilibrium.

    The totals present in c0 are conserved, as in solve_equilibrium, and solvent
    species are held at their pure concentration unless prescribed says otherwise.

    Raises:
        ValueError: if the model has no proton species.
        ConvergenceError: if the solve does not converge.
    """
    T = T if T is not None else model.default_T
    if proton_species not in model.species_index:
        raise ValueError(f"The model has no {proton_species!r} species to read the pH of.")
    h = model.species_index[proton_species]
    c = solve_equilibrium(model, c0, T=T, prescribed=_held(model, prescribed))
    aux = model.make_aux(model.make_state(c, T))
    return float(-np.log10(aux.gamma[h] * c[proton_species] / aux.c_ref[h]))


def titration_curve(
    model: ReactionModel,
    sample: dict[str, float],
    titrant: dict[str, float],
    volumes: Union[float, Sequence[float]],
    sample_volume: float,
    T: Optional[float] = None,
    prescribed: Optional[dict[str, float]] = None,
    proton_species: str = "H+",
) -> np.ndarray:
    """pH of a sample after each addition of titrant.

    A volume v of titrant added to a sample of volume V0 makes each
    concentration (c_sample·V0 + c_titrant·v) / (V0 + v), so the sample is
    diluted as the titrant comes in. Each mixture is brought to equilibrium on
    its own and its pH read as equilibrium_pH reads it, so a point does not
    depend on the ones before it.

    Parameters:
        model: assembled ReactionModel
        sample: concentrations in the sample [mol/m³], by species name
        titrant: concentrations in the titrant [mol/m³], by species name; for
            0.1 M sodium hydroxide, {"Na+": 100.0, "OH-": 100.0}
        volumes: titrant added at each point, in the unit of sample_volume
        sample_volume: volume of the sample before any titrant is added

    Returns:
        the pH after each addition, one per volume

    Raises:
        ValueError: for a species the model does not have, a volume that is
            negative or not finite, or a sample volume that is not positive.
        ConvergenceError: if a solve does not converge.
    """
    names = list(dict.fromkeys([*sample, *titrant]))
    unknown = [name for name in names if name not in model.species_index]
    if unknown:
        raise ValueError(f"The model has no species {', '.join(map(repr, unknown))}.")
    if not (np.isfinite(sample_volume) and sample_volume > 0.0):
        raise ValueError(f"sample_volume has to be positive, got {sample_volume}.")
    volumes = np.atleast_1d(np.asarray(volumes, dtype=float))
    if not np.all(np.isfinite(volumes) & (volumes >= 0.0)):
        raise ValueError("The volumes of titrant have to be finite and not negative.")

    pH = []
    for v in volumes:
        mixture = {name: (sample.get(name, 0.0) * sample_volume + titrant.get(name, 0.0) * v)
                   / (sample_volume + v) for name in names}
        pH.append(equilibrium_pH(model, mixture, T, prescribed, proton_species))
    return np.array(pH)
