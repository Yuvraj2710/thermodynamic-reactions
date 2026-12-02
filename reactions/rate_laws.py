"""Saturation rate laws for enzyme kinetics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np

from .core import AuxiliaryState, State


class RateBase(ABC):
    @abstractmethod
    def rate(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        """Compute the reaction rate [mol/(m³·s)]."""

    def gradient(
        self, state: State, aux: AuxiliaryState, species_index: dict[str, int]
    ) -> Optional[np.ndarray]:
        """d(rate)/dc_k for every species, or None to have it differenced numerically."""
        return None


class MichaelisMenten(RateBase):
    """Michaelis-Menten kinetics: v = Vmax * [S] / (Km + [S])

    Parameters:
        Vmax: maximum rate [mol/(m³·s)]
        Km: Michaelis constant [mol/m³]
        substrate: name of the substrate species
    """

    def __init__(self, Vmax: float, Km: float, substrate: str):
        self.Vmax = Vmax
        self.Km = Km
        self.substrate = substrate

    def rate(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        idx = species_index[self.substrate]
        S = state.c[idx]
        return self.Vmax * S / (self.Km + S)

    def gradient(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> np.ndarray:
        idx = species_index[self.substrate]
        grad = np.zeros(len(state.c))
        grad[idx] = self.Vmax * self.Km / (self.Km + state.c[idx]) ** 2
        return grad


class HillRate(RateBase):
    """Hill kinetics: v = Vmax * [S]^n / (Km^n + [S]^n)

    Parameters:
        Vmax: maximum rate [mol/(m³·s)]
        Km: half-saturation constant [mol/m³]
        n: Hill coefficient
        substrate: name of the substrate species
    """

    def __init__(self, Vmax: float, Km: float, n: float, substrate: str):
        self.Vmax = Vmax
        self.Km = Km
        self.n = n
        self.substrate = substrate

    def rate(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        idx = species_index[self.substrate]
        S = state.c[idx]
        S_n = S**self.n
        return self.Vmax * S_n / (self.Km**self.n + S_n)

    def gradient(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> np.ndarray:
        idx = species_index[self.substrate]
        S, n, Km_n = state.c[idx], self.n, self.Km**self.n
        grad = np.zeros(len(state.c))
        grad[idx] = self.Vmax * n * S ** (n - 1.0) * Km_n / (Km_n + S**n) ** 2
        return grad


class CustomRate(RateBase):
    """User-supplied rate function.

    fn signature: (state, aux, species_index) -> float
    """

    def __init__(self, fn: Callable):
        self._fn = fn

    def rate(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        return self._fn(state, aux, species_index)


class ModulatorBase(ABC):
    """A dimensionless factor that scales a rate law, such as an enzyme's active fraction."""

    @abstractmethod
    def factor(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        """The factor at this state, typically between 0 and 1."""


class BellModulator(ModulatorBase):
    """Active fraction of an enzyme with two ionisable groups.

    f = 1 / (1 + 10^(pKa1 - pH) + 10^(pH - pKa2))

    The enzyme is active only in its intermediate protonation state, so f peaks
    between pKa1 and pKa2 and falls off on both sides. pH is -log10 of the
    proton activity a = γ c / c°, so an activity model's correction carries
    through to the enzyme.

    Parameters:
        pKa1: the lower pKa, below which the enzyme is protonated and inactive
        pKa2: the upper pKa, above which it is deprotonated and inactive
        proton_species: name of the proton species
    """

    def __init__(self, pKa1: float, pKa2: float, proton_species: str = "H+"):
        self.pKa1 = pKa1
        self.pKa2 = pKa2
        self.proton_species = proton_species

    def factor(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        i = species_index[self.proton_species]
        a_h = aux.gamma[i] * state.c[i] / aux.c_ref[i]
        if a_h <= 0.0:
            return 0.0          # no protons at all: fully deprotonated and inactive
        # 10^(pKa1 - pH) = a_h 10^pKa1 and 10^(pH - pKa2) = 10^-pKa2 / a_h
        return 1.0 / (1.0 + a_h * 10.0**self.pKa1 + 10.0**(-self.pKa2) / a_h)


class ModulatedRate(RateBase):
    """A rate law scaled by a modulator: v = f(state) · v_base(state).

    The usual case is an enzyme whose maximum rate depends on pH:
    ModulatedRate(MichaelisMenten(...), BellModulator(pKa1, pKa2)).
    """

    def __init__(self, base_rate: RateBase, modulator: ModulatorBase):
        self.base_rate = base_rate
        self.modulator = modulator

    def rate(self, state: State, aux: AuxiliaryState, species_index: dict[str, int]) -> float:
        return (self.modulator.factor(state, aux, species_index)
                * self.base_rate.rate(state, aux, species_index))

    # gradient() stays None: the modulator depends on the proton activity,
    # which also moves with the ionic strength, so the model differences the
    # whole rate and captures that coupling.
