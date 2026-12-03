"""Activity coefficient models: ideal, Debye-Hückel, Davies, custom."""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from typing import Callable, Optional, Union

import numpy as np

from .core import AuxiliaryState, State


# Debye-Hückel constant A at 25°C for water
A_DH_25C = 0.509  # (mol/L)^(-1/2) — note: I must be in mol/L for DH/Davies

LN10 = np.log(10.0)
# The slope of ln(gamma) in I grows like 1/sqrt(I) and is unbounded at I = 0.
# Below this ionic strength [mol/L] it is evaluated here instead, giving a large
# but finite derivative at a state with no charged species present.
MIN_SLOPE_I_M = 1e-12
TEMPERATURE_STEP = 1e-5  # relative temperature step for dε_r/dT by differences


def _dln_ratio_dT(epsilon_r: Union[float, Callable[[float], float]], T: float) -> float:
    """d/dT of ln[(78.4 · 298.15) / (ε_r(T) T)], the ratio A and B are scaled by."""
    if not callable(epsilon_r):
        return -1.0 / T
    h = TEMPERATURE_STEP * T
    deps_dT = (epsilon_r(T + h) - epsilon_r(T - h)) / (2.0 * h)
    return -(1.0 / T + deps_dT / epsilon_r(T))


class ActivityCoefficientBase(ABC):
    @abstractmethod
    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        """Compute activity coefficients γ_i for all species."""

    def dlngamma_dI(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> Optional[np.ndarray]:
        """d ln(γ_i)/dI [m³/mol] for every species, or None to have it differenced."""
        return None

    def dlngamma_dT(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> Optional[np.ndarray]:
        """∂ln(γ_i)/∂T [1/K] at fixed composition, or None to have it differenced."""
        return None


class ActivityCoefficientIdeal(ActivityCoefficientBase):
    """γ_i = 1 for all species."""

    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        return np.ones(len(state.c))

    def dlngamma_dI(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        return np.zeros(len(state.c))

    def dlngamma_dT(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        return np.zeros(len(state.c))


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

    def _get_A_B(self, T: float, warn: bool = True) -> tuple[float, float]:
        if self.epsilon_r is None:
            if warn and abs(T - 298.15) > 5.0:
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

    def dlngamma_dI(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # d/dI_M [s / (1 + b s)] with s = sqrt(I_M) is 1 / (2 s (1 + b s)^2).
        A, B = self._get_A_B(state.T, warn=False)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, MIN_SLOPE_I_M))
        shape = 1.0 / (2.0 * sqrt_I * (1.0 + B * self.a_ion * sqrt_I) ** 2)
        return -LN10 * A * charges**2 * shape / 1000.0

    def dlngamma_dT(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # Without ε_r, A and B are fixed. With it A ∝ ratio^1.5 and B ∝ ratio^0.5,
        # so with x = B a √I:  ∂ln γ/∂T = ln γ · d ln(ratio)/dT · (1.5 - 0.5 x / (1 + x)).
        if self.epsilon_r is None:
            return np.zeros(len(state.c))
        A, B = self._get_A_B(state.T, warn=False)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, 0.0))
        x = B * self.a_ion * sqrt_I
        ln_gamma = -LN10 * A * charges**2 * sqrt_I / (1.0 + x)
        return ln_gamma * _dln_ratio_dT(self.epsilon_r, state.T) * (1.5 - 0.5 * x / (1.0 + x))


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

    def dlngamma_dI(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # d/dI_M [s / (1 + s) - 0.3 I_M] with s = sqrt(I_M).
        A = self._get_A(state.T)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, MIN_SLOPE_I_M))
        shape = 1.0 / (2.0 * sqrt_I * (1.0 + sqrt_I) ** 2) - 0.3
        return -LN10 * A * charges**2 * shape / 1000.0

    def dlngamma_dT(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # Only A depends on temperature, as ratio^1.5 when ε_r is given, so
        # ∂ln γ/∂T = 1.5 · d ln(ratio)/dT · ln γ.
        if self.epsilon_r is None:
            return np.zeros(len(state.c))
        A = self._get_A(state.T)
        I_M = aux.I / 1000.0
        sqrt_I = np.sqrt(max(I_M, 0.0))
        ln_gamma = -LN10 * A * charges**2 * (sqrt_I / (1.0 + sqrt_I) - 0.3 * I_M)
        return 1.5 * _dln_ratio_dT(self.epsilon_r, state.T) * ln_gamma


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
