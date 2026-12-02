"""Ionic strength models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class IonicStrengthBase(ABC):
    @abstractmethod
    def compute(self, c: np.ndarray, charges: np.ndarray) -> float:
        """Compute ionic strength [mol/m³] from concentrations and charges."""

    def gradient(self, c: np.ndarray, charges: np.ndarray) -> Optional[np.ndarray]:
        """dI/dc_k for every species, or None to have it differenced numerically."""
        return None


class IonicStrengthIdeal(IonicStrengthBase):
    """I = 0.5 * Σ c_i * z_i²"""

    def compute(self, c: np.ndarray, charges: np.ndarray) -> float:
        return 0.5 * float(np.sum(c * charges**2))

    def gradient(self, c: np.ndarray, charges: np.ndarray) -> np.ndarray:
        return 0.5 * charges**2


class IonicStrengthBackground(IonicStrengthBase):
    """I = I_bg + 0.5 * Σ c_i * z_i²"""

    def __init__(self, I_bg: float):
        self.I_bg = I_bg

    def compute(self, c: np.ndarray, charges: np.ndarray) -> float:
        return self.I_bg + 0.5 * float(np.sum(c * charges**2))

    def gradient(self, c: np.ndarray, charges: np.ndarray) -> np.ndarray:
        return 0.5 * charges**2


class IonicStrengthFixed(IonicStrengthBase):
    """I held constant at a user-specified value."""

    def __init__(self, I: float):
        self._I = I

    def compute(self, c: np.ndarray, charges: np.ndarray) -> float:
        return self._I

    def gradient(self, c: np.ndarray, charges: np.ndarray) -> np.ndarray:
        return np.zeros(len(c))
