"""Activity coefficient models: ideal, Debye-Hückel, Davies, custom."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Callable, Optional, Union

import numpy as np

from .core import AuxiliaryState, State


# Debye-Hückel constant A at 25°C for water
A_DH_25C = 0.509  # (mol/L)^(-1/2) — note: I must be in mol/L for DH/Davies


class ActivityCoefficientBase(ABC):
    @abstractmethod
    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        """Compute activity coefficients γ_i for all species."""


class ActivityCoefficientIdeal(ActivityCoefficientBase):
    """γ_i = 1 for all species."""

    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        return np.ones(len(state.c))


class ActivityCoefficientDebyeHuckel(ActivityCoefficientBase):
    """Extended Debye-Hückel: log₁₀(γ_i) = -A * z_i² * √I / (1 + B * a_ion * √I)

    Valid to roughly I ≈ 100 mol/m³ (0.1 mol/L).

    Parameters:
        A: Debye-Hückel A parameter (default 0.509 at 25°C)
        B: Debye-Hückel B parameter [1/m] (default 3.28e9 at 25°C)
        a_ion: effective ion diameter [m] (typical ~3e-10)
        epsilon_r: relative permittivity — float for constant, callable T→ε_r
                   for temperature-dependent A. When given, A and B are
                   recomputed at each evaluation temperature.
    """

    def __init__(
        self,
        A: float = A_DH_25C,
        B: float = 3.28e9,
        a_ion: float = 3.0e-10,
        epsilon_r: Optional[Union[float, Callable[[float], float]]] = None,
    ):
        self._A_default = A
        self._B_default = B
        self.a_ion = a_ion
        self.epsilon_r = epsilon_r

    def A_at(self, T: float) -> float:
        """Debye-Hückel A parameter at temperature T, after any ε_r(T) correction."""
        return self._get_A_B(T)[0]

    def _get_A_B(self, T: float) -> tuple[float, float]:
        if self.epsilon_r is None:
            if abs(T - 298.15) > 5.0:
                warnings.warn(
                    f"Debye-Hückel A,B were set for 298.15 K but T={T:.1f} K. "
                    "Consider providing epsilon_r for temperature correction.",
                    stacklevel=3,
                )
            return self._A_default, self._B_default

        eps = self.epsilon_r(T) if callable(self.epsilon_r) else self.epsilon_r
        ratio = (78.4 * 298.15) / (eps * T)
        A = self._A_default * ratio**1.5
        B = self._B_default * ratio**0.5
        return A, B

    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        A, B = self._get_A_B(state.T)
        I_M = aux.I / 1000.0  # convert mol/m³ to mol/L
        sqrt_I = np.sqrt(max(I_M, 0.0))

        log10_gamma = -A * charges**2 * sqrt_I / (1.0 + B * self.a_ion * sqrt_I)
        return 10.0**log10_gamma


class ActivityCoefficientDavies(ActivityCoefficientBase):
    """Davies equation: log₁₀(γ_i) = -A * z_i² * [√I/(1+√I) - 0.3*I]

    Valid to roughly I ≈ 500 mol/m³ (0.5 mol/L).

    Parameters:
        A: Debye-Hückel A parameter (default 0.509 at 25°C)
        epsilon_r: relative permittivity — float or callable T→ε_r
                   for temperature-dependent A. When given, A is recomputed.
    """

    def __init__(
        self,
        A: float = A_DH_25C,
        epsilon_r: Optional[Union[float, Callable[[float], float]]] = None,
    ):
        self._A_default = A
        self.epsilon_r = epsilon_r

    def A_at(self, T: float) -> float:
        """Debye-Hückel A parameter at temperature T, after any ε_r(T) correction."""
        return self._get_A(T)

    def _get_A(self, T: float) -> float:
        if self.epsilon_r is None:
            return self._A_default
        eps = self.epsilon_r(T) if callable(self.epsilon_r) else self.epsilon_r
        ratio = (78.4 * 298.15) / (eps * T)
        return self._A_default * ratio**1.5

    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        A = self._get_A(state.T)
        I_M = aux.I / 1000.0  # convert mol/m³ to mol/L
        sqrt_I = np.sqrt(max(I_M, 0.0))

        f_I = sqrt_I / (1.0 + sqrt_I) - 0.3 * I_M
        log10_gamma = -A * charges**2 * f_I
        return 10.0**log10_gamma


class ActivityCoefficientCustom(ActivityCoefficientBase):
    """User-supplied activity coefficient function.

    fn signature: (state: State, aux: AuxiliaryState, charges: ndarray) -> ndarray of γ_i
    """

    def __init__(self, fn: Callable):
        self._fn = fn

    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        return self._fn(state, aux, charges)
