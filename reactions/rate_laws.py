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
