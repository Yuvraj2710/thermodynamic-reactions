"""Activity coefficient models: ideal, Debye-Hückel, Davies, SIT, custom."""

from __future__ import annotations

import copy
import warnings
from abc import ABC, abstractmethod
from types import MappingProxyType
from typing import Callable, Mapping, Optional, Sequence, Union

import numpy as np

from .core import AuxiliaryState, Solvent, State


def water_relative_permittivity(T: float) -> float:
    """Relative permittivity of liquid water at T [K], from 0 to 100 °C.

    Eq. (5) of Malmberg and Maryott, J. Res. Natl. Bur. Stand. 56, 1 (1956):
    ε_r = 87.740 - 0.40008 t + 9.398e-4 t² - 1.410e-6 t³ with t in °C. It fits
    their measurements within 0.01 and gives 78.30 at 25 °C.
    """
    t = T - 273.15
    return 87.740 - 0.40008 * t + 9.398e-4 * t**2 - 1.410e-6 * t**3


# Debye-Hückel constant A at 25°C for water
A_DH_25C = 0.509  # (mol/L)^(-1/2) — note: I must be in mol/L for DH/Davies
# The permittivity of water at 25 °C, which A_DH_25C and the default B belong to.
# In a solvent of permittivity ε_r(T), A scales as (EPSILON_R_25C · 298.15 / (ε_r T))^1.5.
EPSILON_R_25C = water_relative_permittivity(298.15)
# The product B·a of the Debye-Hückel term in SIT [(kg/mol)^½], kept at every temperature.
SIT_BA = 1.5

LN10 = np.log(10.0)
# The slope of ln(gamma) in I grows like 1/sqrt(I) and is unbounded at I = 0.
# Below this ionic strength [mol/L] it is evaluated here instead, giving a large
# but finite derivative at a state with no charged species present.
MIN_SLOPE_I_M = 1e-12
TEMPERATURE_STEP = 1e-5  # relative temperature step for dε_r/dT by differences

Permittivity = Union[float, Callable[[float], float]]
"""A relative permittivity: a number, or a callable T [K] → ε_r."""


def _permittivity_ratio(epsilon_r: Permittivity, T: float) -> float:
    """(EPSILON_R_25C · 298.15) / (ε_r(T) T): A scales as its 1.5 power and B as its root."""
    eps = epsilon_r(T) if callable(epsilon_r) else epsilon_r
    return (EPSILON_R_25C * 298.15) / (eps * T)


def _dln_ratio_dT(epsilon_r: Permittivity, T: float) -> float:
    """d/dT of ln _permittivity_ratio(ε_r, T), the ratio A and B are scaled by."""
    if not callable(epsilon_r):
        return -1.0 / T
    h = TEMPERATURE_STEP * T
    deps_dT = (epsilon_r(T + h) - epsilon_r(T - h)) / (2.0 * h)
    return -(1.0 / T + deps_dT / epsilon_r(T))


def _warn_at_25_c_values(subject: str, T: float) -> None:
    """Warn that a model without a permittivity keeps its 25 °C values away from 25 °C.

    The message leaves T out, so a run through many temperatures warns once.
    """
    if abs(T - 298.15) > 5.0:
        warnings.warn(
            f"{subject} set for 298.15 K and used unchanged at other temperatures. For a "
            "temperature correction, give the model a solvent with a relative_permittivity, "
            "as common.water has, or the activity model an epsilon_r.",
            stacklevel=4,
        )


def _with_solvent_permittivity(model, solvents: Sequence[Solvent]):
    """model with the relative permittivity of its single solvent, unless it has its own."""
    if model.epsilon_r is not None or len(solvents) != 1:
        return model
    epsilon_r = solvents[0].relative_permittivity
    if epsilon_r is None:
        return model
    bound = copy.copy(model)
    bound.epsilon_r = epsilon_r
    return bound


class ActivityCoefficientBase(ABC):
    @abstractmethod
    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        """Compute activity coefficients γ_i for all species."""

    def in_solvent(self, solvents: Sequence[Solvent]) -> ActivityCoefficientBase:
        """The model as a ReactionModel whose solvent species are `solvents` uses it.

        A model that does not depend on the solvent returns itself.
        """
        return self

    def dlngamma_dI(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> Optional[np.ndarray]:
        """d ln(γ_i)/dI [m³/mol] for every species, or None to have it differenced."""
        return None

    def dlngamma_dc_at_fixed_I(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> Optional[np.ndarray]:
        """∂ln(γ_i)/∂c_k [m³/mol] at fixed ionic strength, or None if it is zero.

        This is the part of the composition dependence that does not pass through
        I, which dlngamma_dI covers. Only a model whose coefficients depend on the
        concentrations themselves, such as SIT, has one.
        """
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
        A: Debye-Hückel A parameter (default 0.509, water at 25°C)
        B: Debye-Hückel B parameter [1/m] (default 3.28e9, water at 25°C)
        a_ion: effective ion diameter [m] (typical ~3e-10)
        epsilon_r: relative permittivity of the solvent, a number or a callable
                   T → ε_r. Left as None, a ReactionModel takes its solvent's,
                   which common.water has. With a permittivity, A scales as
                   (78.30 · 298.15 / (ε_r T))^1.5 and B as its square root,
                   78.30 being water's at 25°C; without one they keep their
                   25°C values at every temperature.
    """

    def __init__(
        self,
        A: float = A_DH_25C,
        B: float = 3.28e9,
        a_ion: float = 3.0e-10,
        epsilon_r: Optional[Permittivity] = None,
    ):
        self._A_default = A
        self._B_default = B
        self.a_ion = a_ion
        self.epsilon_r = epsilon_r

    def in_solvent(self, solvents: Sequence[Solvent]) -> ActivityCoefficientDebyeHuckel:
        """A copy with the permittivity of the single solvent, if this model has none.

        A mixture of solvents lends none, since its permittivity is neither of
        theirs: give it as epsilon_r.
        """
        return _with_solvent_permittivity(self, solvents)

    def A_at(self, T: float) -> float:
        """Debye-Hückel A parameter at temperature T, after any ε_r(T) correction."""
        return self._get_A_B(T)[0]

    def _get_A_B(self, T: float, warn: bool = True) -> tuple[float, float]:
        if self.epsilon_r is None:
            if warn:
                _warn_at_25_c_values("Debye-Hückel A and B were", T)
            return self._A_default, self._B_default
        ratio = _permittivity_ratio(self.epsilon_r, T)
        return self._A_default * ratio**1.5, self._B_default * ratio**0.5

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
        A: Debye-Hückel A parameter (default 0.509, water at 25°C)
        epsilon_r: relative permittivity of the solvent, a number or a callable
                   T → ε_r. Left as None, a ReactionModel takes its solvent's,
                   which common.water has. With a permittivity, A scales as
                   (78.30 · 298.15 / (ε_r T))^1.5, 78.30 being water's at 25°C;
                   without one it keeps its 25°C value at every temperature.
    """

    def __init__(
        self,
        A: float = A_DH_25C,
        epsilon_r: Optional[Permittivity] = None,
    ):
        self._A_default = A
        self.epsilon_r = epsilon_r

    def in_solvent(self, solvents: Sequence[Solvent]) -> ActivityCoefficientDavies:
        """A copy with the permittivity of the single solvent, if this model has none.

        A mixture of solvents lends none, since its permittivity is neither of
        theirs: give it as epsilon_r.
        """
        return _with_solvent_permittivity(self, solvents)

    def A_at(self, T: float) -> float:
        """Debye-Hückel A parameter at temperature T, after any ε_r(T) correction."""
        return self._get_A(T)

    def _get_A(self, T: float, warn: bool = True) -> float:
        if self.epsilon_r is None:
            if warn:
                _warn_at_25_c_values("Davies A was", T)
            return self._A_default
        return self._A_default * _permittivity_ratio(self.epsilon_r, T) ** 1.5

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
        A = self._get_A(state.T, warn=False)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, MIN_SLOPE_I_M))
        shape = 1.0 / (2.0 * sqrt_I * (1.0 + sqrt_I) ** 2) - 0.3
        return -LN10 * A * charges**2 * shape / 1000.0

    def dlngamma_dT(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # Only A depends on temperature, as ratio^1.5 when ε_r is given, so
        # ∂ln γ/∂T = 1.5 · d ln(ratio)/dT · ln γ.
        if self.epsilon_r is None:
            return np.zeros(len(state.c))
        A = self._get_A(state.T, warn=False)
        I_M = aux.I / 1000.0
        sqrt_I = np.sqrt(max(I_M, 0.0))
        ln_gamma = -LN10 * A * charges**2 * (sqrt_I / (1.0 + sqrt_I) - 0.3 * I_M)
        return 1.5 * _dln_ratio_dT(self.epsilon_r, state.T) * ln_gamma


class ActivityCoefficientSIT(ActivityCoefficientBase):
    """Specific ion interaction theory (SIT):

        log₁₀(γ_i) = -z_i² D + Σ_k ε(i, k) m_k,   D = A √I / (1 + Ba √I)

    as Eqs. (4) and (5) of the NEA guideline TDB-2 (Grenthe, Mompean, Spahiu
    and Wanner, "Guidelines for the extrapolation to zero ionic strength",
    OECD NEA, 2013). Ba = 1.5 was chosen there to keep ε nearly independent of
    I from 0.5 to 3.5 mol/kg. Valid to roughly I ≈ 3500 mol/m³ (3.5 mol/L):
    for 3 mol/kg NaCl it gives γ± = 0.700 against the measured 0.714 (Hamer
    and Wu, 1972), where Davies gives 1.37.

    The sum runs over the species of the model, so the ions of a salt medium
    count only as species of it; a background ionic strength adds to D alone.
    As elsewhere in this library, concentrations stand in for molalities,
    m_k = c_k / 1000 and I in mol/L. Molality is the higher by 2 % in 1 mol/L
    NaCl and by 6 % in 3 mol/L.

    Parameters:
        epsilon: interaction coefficients ε(i, k) [kg/mol] by pair of species
                 names, such as {("Na+", "Cl-"): 0.03}. A pair holds in either
                 order, a pair whose names are not both species of the model is
                 skipped, and a pair not given counts as zero, as SIT assumes
                 for ions of like charge. common.SIT_EPSILON has the NEA values
                 for the ions of the common buffers with Na+, K+ and Cl-.
        A: Debye-Hückel A parameter (default 0.509, water at 25°C)
        Ba: B·a of the Debye-Hückel term [(kg/mol)^½] (default 1.5, the NEA's)
        epsilon_r: relative permittivity of the solvent, a number or a callable
                   T → ε_r. Left as None, a ReactionModel takes its solvent's,
                   which common.water has. With a permittivity, A scales as
                   (78.30 · 298.15 / (ε_r T))^1.5, as for Davies. Ba stays 1.5
                   at every temperature, as the NEA recommends from 0 to 200 °C,
                   and ε keeps its 25 °C value; the NEA puts its change below
                   0.005 kg/mol per kelvin.
    """

    def __init__(
        self,
        epsilon: Mapping[tuple[str, str], float],
        A: float = A_DH_25C,
        Ba: float = SIT_BA,
        epsilon_r: Optional[Permittivity] = None,
    ):
        pairs: dict[tuple[str, str], float] = {}
        for (name_i, name_k), value in epsilon.items():
            key = tuple(sorted((name_i, name_k)))
            if key in pairs and pairs[key] != float(value):
                raise ValueError(
                    f"ε({name_i}, {name_k}) is given twice, as {pairs[key]} and {value}")
            pairs[key] = float(value)
        self._epsilon = MappingProxyType(pairs)
        self._A_default = A
        self.Ba = Ba
        self.epsilon_r = epsilon_r
        self._matrices: dict[tuple[str, ...], np.ndarray] = {}

    @property
    def epsilon(self) -> Mapping[tuple[str, str], float]:
        """ε(i, k) [kg/mol] by pair of species names, each pair in sorted order.

        Read-only, as the matrices built from it are kept for reuse.
        """
        return self._epsilon

    def in_solvent(self, solvents: Sequence[Solvent]) -> ActivityCoefficientSIT:
        """A copy with the permittivity of the single solvent, if this model has none.

        A solvent is no solute and has no interaction coefficients, so a pair
        that names one is refused.
        """
        named = {name for pair in self.epsilon for name in pair}
        clash = sorted(named.intersection(sp.name for sp in solvents))
        if clash:
            raise ValueError(
                f"SIT interaction coefficients are between solutes, but {', '.join(clash)} "
                "is a solvent of the model")
        return _with_solvent_permittivity(self, solvents)

    def epsilon_matrix(self, species_names: Sequence[str]) -> np.ndarray:
        """ε(i, k) [kg/mol] between the named species in their order, zero where not given."""
        key = tuple(species_names)
        matrix = self._matrices.get(key)
        if matrix is None:
            index = {name: i for i, name in enumerate(key)}
            matrix = np.zeros((len(key), len(key)))
            for (name_i, name_k), value in self.epsilon.items():
                if name_i in index and name_k in index:
                    i, k = index[name_i], index[name_k]
                    matrix[i, k] = matrix[k, i] = value
            matrix.setflags(write=False)
            self._matrices[key] = matrix
        return matrix

    def _interactions(self, state: State) -> np.ndarray:
        if len(state.species_names) != len(state.c):
            raise ValueError(
                "SIT looks up its interaction coefficients by species name, so it needs a "
                "state that names its species, as those of a ReactionModel do")
        return self.epsilon_matrix(state.species_names)

    def A_at(self, T: float) -> float:
        """Debye-Hückel A parameter at temperature T, after any ε_r(T) correction."""
        return self._get_A(T)

    def _get_A(self, T: float, warn: bool = True) -> float:
        if self.epsilon_r is None:
            if warn:
                _warn_at_25_c_values("SIT A was", T)
            return self._A_default
        return self._A_default * _permittivity_ratio(self.epsilon_r, T) ** 1.5

    def activity(
        self,
        state: State,
        aux: AuxiliaryState,
        charges: np.ndarray,
    ) -> np.ndarray:
        A = self._get_A(state.T)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, 0.0))  # I in mol/L

        D = A * sqrt_I / (1.0 + self.Ba * sqrt_I)
        log10_gamma = -charges**2 * D + self._interactions(state) @ (state.c / 1000.0)
        return 10.0**log10_gamma

    def dlngamma_dI(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # d/dI_M [s / (1 + Ba s)] with s = sqrt(I_M) is 1 / (2 s (1 + Ba s)^2). The
        # interaction sum is linear in the concentrations and has no part here.
        A = self._get_A(state.T, warn=False)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, MIN_SLOPE_I_M))
        shape = 1.0 / (2.0 * sqrt_I * (1.0 + self.Ba * sqrt_I) ** 2)
        return -LN10 * A * charges**2 * shape / 1000.0

    def dlngamma_dc_at_fixed_I(
        self, state: State, aux: AuxiliaryState, charges: np.ndarray
    ) -> np.ndarray:
        # ln γ_i holds ln(10) Σ_k ε(i, k) c_k / 1000.
        return LN10 * self._interactions(state) / 1000.0

    def dlngamma_dT(self, state: State, aux: AuxiliaryState, charges: np.ndarray) -> np.ndarray:
        # Only A depends on temperature, as ratio^1.5 when ε_r is given, so only the
        # Debye-Hückel term moves: ∂ln γ/∂T = 1.5 · d ln(ratio)/dT · (that term).
        if self.epsilon_r is None:
            return np.zeros(len(state.c))
        A = self._get_A(state.T, warn=False)
        sqrt_I = np.sqrt(max(aux.I / 1000.0, 0.0))
        ln_gamma_dh = -LN10 * A * charges**2 * sqrt_I / (1.0 + self.Ba * sqrt_I)
        return 1.5 * _dln_ratio_dT(self.epsilon_r, state.T) * ln_gamma_dh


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
