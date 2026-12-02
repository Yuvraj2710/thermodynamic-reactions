"""Rate constant models: k_f(T) with various temperature dependences."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

R = 8.314462618  # J/(mol·K)


class RateConstantBase(ABC):
    @abstractmethod
    def kf(self, T: float) -> float:
        """Forward rate constant at temperature T [K]."""


class RateConstantFixed(RateConstantBase):
    """Temperature-independent forward rate constant."""

    def __init__(self, kf_value: float):
        self._kf = kf_value

    def kf(self, T: float) -> float:
        return self._kf


class RateConstantArrhenius(RateConstantBase):
    """Arrhenius: k(T) = A * exp(-Ea / (R*T))

    Parameters:
        A: pre-exponential factor [same units as k]
        Ea: activation energy [J/mol]
    """

    def __init__(self, A: float, Ea: float):
        self.A = A
        self.Ea = Ea

    def kf(self, T: float) -> float:
        return self.A * np.exp(-self.Ea / (R * T))


class RateConstantPolynomial(RateConstantBase):
    """k(T) = exp(b0 + b1*T + b2*T² + ...), ascending power order."""

    def __init__(self, coeffs: list | np.ndarray):
        self.coeffs = np.asarray(coeffs, dtype=float)

    def kf(self, T: float) -> float:
        ln_k = np.polyval(self.coeffs[::-1], T)
        return np.exp(ln_k)


class RateConstantTabulated(RateConstantBase):
    """k(T) by linear interpolation of tabulated data.

    Parameters:
        T_data: monotonically increasing temperature array [K]
        kf_data: corresponding k_f values
    """

    def __init__(self, T_data: list | np.ndarray, kf_data: list | np.ndarray):
        self.T_data = np.asarray(T_data, dtype=float)
        self.kf_data = np.asarray(kf_data, dtype=float)
        if len(self.T_data) != len(self.kf_data):
            raise ValueError("T_data and kf_data must have the same length")

    def kf(self, T: float) -> float:
        return float(np.interp(T, self.T_data, self.kf_data))
