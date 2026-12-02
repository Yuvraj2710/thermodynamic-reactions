"""Equilibrium constant models: K(T) with various temperature dependences."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np

R = 8.314462618  # J/(mol·K)


class EquilibriumConstantBase(ABC):
    @abstractmethod
    def K(self, T: float) -> float:
        """Dimensionless equilibrium constant at temperature T [K]."""


class EquilibriumConstant(EquilibriumConstantBase):
    """Temperature-independent equilibrium constant."""

    def __init__(self, K_eq: float):
        self._K = K_eq

    def K(self, T: float) -> float:
        return self._K


class EquilibriumConstantVantHoff(EquilibriumConstantBase):
    """Van't Hoff: ln K(T) = -ΔH°/(RT) + ΔS°/R

    Parameters:
        dH: standard enthalpy of reaction [J/mol]
        dS: standard entropy of reaction [J/(mol·K)]
        T_ref: reference temperature [K] (documentation only)
    """

    def __init__(self, dH: float, dS: float, T_ref: float = 298.15):
        self.dH = dH
        self.dS = dS
        self.T_ref = T_ref

    def K(self, T: float) -> float:
        return np.exp(-self.dH / (R * T) + self.dS / R)


class EquilibriumConstantVantHoffCp(EquilibriumConstantBase):
    """Van't Hoff with Kirchhoff heat-capacity correction.

    ΔH°(T) = ΔH°_ref + ΔCp * (T - T_ref)
    ΔS°(T) = ΔS°_ref + ΔCp * ln(T / T_ref)

    Parameters:
        dH: ΔH° at T_ref [J/mol]
        dS: ΔS° at T_ref [J/(mol·K)]
        dCp: ΔCp of reaction [J/(mol·K)]
        T_ref: reference temperature [K]
    """

    def __init__(self, dH: float, dS: float, dCp: float, T_ref: float = 298.15):
        self.dH_ref = dH
        self.dS_ref = dS
        self.dCp = dCp
        self.T_ref = T_ref

    def K(self, T: float) -> float:
        dH_T = self.dH_ref + self.dCp * (T - self.T_ref)
        dS_T = self.dS_ref + self.dCp * np.log(T / self.T_ref)
        return np.exp(-dH_T / (R * T) + dS_T / R)


class EquilibriumConstantCustom(EquilibriumConstantBase):
    """K(T) from any user-supplied callable."""

    def __init__(self, func: Callable[[float], float]):
        self._func = func

    def K(self, T: float) -> float:
        return self._func(T)


class EquilibriumConstantTabulated(EquilibriumConstantBase):
    """K(T) by linear interpolation of tabulated data.

    Parameters:
        T_data: monotonically increasing temperature array [K]
        K_data: corresponding K values
    """

    def __init__(self, T_data: list | np.ndarray, K_data: list | np.ndarray):
        self.T_data = np.asarray(T_data, dtype=float)
        self.K_data = np.asarray(K_data, dtype=float)
        if len(self.T_data) != len(self.K_data):
            raise ValueError("T_data and K_data must have the same length")

    def K(self, T: float) -> float:
        return float(np.interp(T, self.T_data, self.K_data))


class EquilibriumConstantPolynomial(EquilibriumConstantBase):
    """K(T) = exp(a0 + a1*T + a2*T² + ...), ascending power order.

    Analytic derivative: ΔrH°(T) = R*T² * d(ln K)/dT = R*T² * Σ k*a_k*T^(k-1)
    """

    def __init__(self, coeffs: list | np.ndarray):
        self.coeffs = np.asarray(coeffs, dtype=float)

    def K(self, T: float) -> float:
        ln_K = np.polyval(self.coeffs[::-1], T)
        return np.exp(ln_K)


def pKa(
    value: float,
    dH: Optional[float] = None,
    T_ref: float = 298.15,
) -> EquilibriumConstantBase:
    """Build an equilibrium constant from a pKa value.

    K(T_ref) = 10^(-pKa)

    Without dH: returns a fixed EquilibriumConstant.
    With dH [J/mol]: returns EquilibriumConstantVantHoff with dS back-calculated
    so that K(T_ref) matches 10^(-pKa).
    """
    K_val = 10.0 ** (-value)
    if dH is None:
        return EquilibriumConstant(K_val)

    dS = (dH / T_ref) + R * np.log(K_val)
    return EquilibriumConstantVantHoff(dH=dH, dS=dS, T_ref=T_ref)
