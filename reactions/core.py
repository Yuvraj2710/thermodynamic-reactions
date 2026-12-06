"""Core data model: Species, Solute, Solvent, Component, State, AuxiliaryState."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import numpy as np


C_STANDARD = 1000.0  # 1 mol/L in mol/m³


class Species(ABC):
    """A specific chemical form of a component."""

    name: str
    charge: int
    molar_mass: Optional[float]
    heat_capacity: Optional[float]

    @property
    @abstractmethod
    def c_ref(self) -> float:
        """Reference concentration for activity calculation [mol/m³]."""


@dataclass
class Solute(Species):
    """Henry convention: a_i = γ_i * c_i / c°, with c° = 1000 mol/m³."""

    name: str
    charge: int = 0
    molar_mass: Optional[float] = None
    heat_capacity: Optional[float] = None

    @property
    def c_ref(self) -> float:
        return C_STANDARD


@dataclass
class Solvent(Species):
    """Raoult convention: a_i = γ_i * x_i, with c° = ρ / M.

    heat_capacity is molar, in J/(mol·K). relative_permittivity, a number or a
    callable T [K] → ε_r, is what the Davies and Debye-Hückel models of a
    ReactionModel scale their coefficients with when this is its only solvent.
    """

    name: str
    charge: int = 0
    molar_mass: float = 0.018015
    density: float = 1000.0
    heat_capacity: Optional[float] = None
    relative_permittivity: Optional[Union[float, Callable[[float], float]]] = None

    @property
    def c_ref(self) -> float:
        return self.density / self.molar_mass


@dataclass(eq=False)
class Component:
    """A conserved chemical entity that may exist as one or more species.

    Compared and hashed by identity, so a component stays usable as a dict key
    (e.g. solvent volume fractions) and two separately declared components with
    the same name remain distinct entities.

    One species:
        ```python
        Component("H+", charge=+1)   # creates its single Solute itself
        Component("water", species=[Solvent("H2O", ...)])
        ```

    Several species:
        ```python
        Component("phosphate", species=[
            Solute("H3PO4", charge=0),
            Solute("H2PO4-", charge=-1),
            ...
        ])
        ```
    """

    name: str
    species: list[Species] = field(default_factory=list)
    charge: int = 0

    def __post_init__(self):
        if not self.species:
            self.species = [Solute(self.name, charge=self.charge)]

    @property
    def n_species(self) -> int:
        return len(self.species)

    @property
    def charges(self) -> list[int]:
        return [s.charge for s in self.species]

    @property
    def c_refs(self) -> np.ndarray:
        return np.array([s.c_ref for s in self.species])


@dataclass
class State:
    """Concentration state for a reaction system at a point in space/time."""

    c: np.ndarray
    T: float
    species_names: list[str] = field(default_factory=list)

    def copy(self) -> State:
        return State(c=self.c.copy(), T=self.T, species_names=list(self.species_names))


@dataclass
class AuxiliaryState:
    """Derived quantities computed once per residual evaluation."""

    I: float = 0.0
    c_ref: np.ndarray = field(default_factory=lambda: np.array([]))
    gamma: np.ndarray = field(default_factory=lambda: np.array([]))

    @staticmethod
    def from_state(state: State, charges: np.ndarray, c_ref: np.ndarray) -> AuxiliaryState:
        I = 0.5 * np.sum(state.c * charges**2)
        return AuxiliaryState(
            I=I,
            c_ref=c_ref,
            gamma=np.ones(len(state.c)),
        )
