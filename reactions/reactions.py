"""Reaction classes and the ReactionModel assembler."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Optional, Union

import numpy as np
from scipy.linalg import null_space

from .activity import ActivityCoefficientBase, ActivityCoefficientIdeal
from .core import AuxiliaryState, Component, Solvent, State
from .equilibrium import ENTHALPY_STEP, EquilibriumConstantBase, R
from .ionic_strength import IonicStrengthBase, IonicStrengthIdeal
from .rate_constants import RateConstantBase
from .rate_laws import RateBase
from .stoichiometry import parse_reaction

# Floor applied before taking a logarithm. It only has to turn an exact zero
# into something finite: a species that takes no part in a reaction may be
# absent, and its zero stoichiometric coefficient must not meet log(0). A
# larger floor would clamp real trace concentrations and flatten the residual
# below it, leaving the equilibrium solver blind to those species.
_LOG_FLOOR = np.finfo(float).tiny

# Kinetic reactions of one kind are evaluated together from this many on.
# Together they cost a fixed dozen array operations, which one or two reactions
# undercut when evaluated one at a time.
_BATCH_FROM = 3


class ReactionBase(ABC):
    """Base class for all reaction types."""

    stoichiometry_str: str
    species_names: list[str]
    stoichiometry: np.ndarray
    exponents_fwd: np.ndarray
    exponents_bwd: np.ndarray
    mode: str  # "kinetic" or "equil"
    reversible: bool = True  # False for a reaction written with '->'
    # True when equilibrium_residual is a sum of logarithms (ln Q - ln K). A
    # residual built from a rate instead needs differently sized steps when the
    # solver differentiates it.
    logarithmic_residual: bool = True

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.stoichiometry_str!r})"

    def is_inert(self, T: float) -> bool:
        """True when the reaction cannot move at temperature T (every rate constant is zero).

        An inert reaction holds no equilibrium and is left out of solve_equilibrium.
        """
        return False

    @abstractmethod
    def flux(self, state: State, aux: AuxiliaryState, T: float) -> float:
        """Compute the reaction flux φ [mol/(m³·s)]."""

    @abstractmethod
    def equilibrium_residual(self, state: State, aux: AuxiliaryState, T: float) -> float:
        """Compute ln Q(a) - ln K(T) for equilibrium constraint."""

    def flux_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> Optional[np.ndarray]:
        """dφ/dc_k for every species, or None to have flux() differenced numerically.

        dlngamma_dc[i, k] is d ln(γ_i)/dc_k, the activity coupling through the
        ionic strength (and for SIT the interaction sum), which the model works
        out once for all reactions.
        """
        return None

    def equilibrium_residual_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> Optional[np.ndarray]:
        """d(equilibrium_residual)/dc_k for every species, or None to difference it."""
        return None

    def flux_temperature_derivative(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dT: np.ndarray
    ) -> Optional[float]:
        """∂φ/∂T at fixed composition, or None to have flux() differenced in T.

        dlngamma_dT[i] is ∂ln(γ_i)/∂T, the temperature dependence of the activity
        coefficients, which the model works out once for all reactions.
        """
        return None

    def equilibrium_residual_temperature_derivative(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dT: np.ndarray
    ) -> Optional[float]:
        """∂(equilibrium_residual)/∂T at fixed composition, or None to difference it."""
        return None

    def reaction_enthalpy(self, T: float) -> Optional[float]:
        """Standard reaction enthalpy ΔrH°(T) [J/mol] for the energy balance.

        None when the reaction carries no thermodynamic information and was
        given no enthalpy.
        """
        return getattr(self, "_enthalpy", None)

    def reaction_heat_capacity(self, T: float) -> float:
        """ΔrCp°(T) = dΔrH°/dT [J/(mol·K)], which the energy balance Jacobian needs.

        Differenced from reaction_enthalpy here, so a given constant enthalpy has none.
        """
        h = ENTHALPY_STEP * T
        return (self.reaction_enthalpy(T + h) - self.reaction_enthalpy(T - h)) / (2.0 * h)

    def bind_species(self, species_names: list[str]) -> None:
        """Re-express this reaction's vectors on a global species ordering.

        A reaction is parsed in isolation, so its stoichiometry and exponents
        start out indexed by the species it mentions. Binding scatters them
        onto the full species list of the model that owns the reaction, so the
        vectors line up with the concentration arrays passed to flux().
        """
        index = {name: i for i, name in enumerate(species_names)}
        missing = [name for name in self.species_names if name not in index]
        if missing:
            raise ValueError(
                f"Reaction {self.stoichiometry_str!r} references species "
                f"{missing} that are not components of the model"
            )

        n = len(species_names)
        stoich = np.zeros(n)
        e_fwd = np.zeros(n)
        e_bwd = np.zeros(n)

        for k, name in enumerate(self.species_names):
            i = index[name]
            stoich[i] = self.stoichiometry_vec[k]
            e_fwd[i] = self.exponents_fwd[k]
            e_bwd[i] = self.exponents_bwd[k]

        self.species_names = list(species_names)
        self.stoichiometry_vec = stoich
        self.exponents_fwd = e_fwd
        self.exponents_bwd = e_bwd


class MassActionReaction(ReactionBase):
    """Mass-action kinetics with independent k_f and k_r (no thermodynamic consistency).

    φ = k_f * ∏ c_i^e_fwd - k_r * ∏ c_i^e_bwd

    A reaction written with '->' is one-way: it takes no k_r and has no
    backward term. One written with '<->' needs k_r, which may be zero.
    """

    def __init__(
        self,
        stoichiometry: str,
        kf: Union[float, RateConstantBase],
        kr: Union[float, RateConstantBase, None] = None,
        exponent_fwd: Optional[np.ndarray] = None,
        exponent_bwd: Optional[np.ndarray] = None,
        species_order: Optional[list[str]] = None,
        enthalpy: Optional[float] = None,
    ):
        from .rate_constants import RateConstantFixed

        self._enthalpy = enthalpy

        self.stoichiometry_str = stoichiometry
        parsed = parse_reaction(stoichiometry, species_order)
        self.reversible = parsed.reversible
        if not parsed.reversible:
            if kr not in (None, 0):
                raise ValueError(
                    f"Reaction {stoichiometry!r} is one-way ('->') and takes no kr; "
                    "write it with '<->' to give it a backward rate."
                )
            kr = 0.0
        elif kr is None:
            raise ValueError(
                f"Reaction {stoichiometry!r} is reversible ('<->') and needs kr; "
                "write it with '->' for a one-way reaction."
            )
        self.species_names = parsed.species_names
        self.stoichiometry_vec = parsed.stoichiometry
        self.exponents_fwd = exponent_fwd if exponent_fwd is not None else parsed.exponents_fwd
        self.exponents_bwd = exponent_bwd if exponent_bwd is not None else parsed.exponents_bwd
        self.mode = "kinetic"

        self._kf = kf if isinstance(kf, RateConstantBase) else RateConstantFixed(kf)
        self._kr = kr if isinstance(kr, RateConstantBase) else RateConstantFixed(kr)

    def flux(self, state: State, aux: AuxiliaryState, T: float) -> float:
        c = state.c
        kf = self._kf.kf(T)
        kr = self._kr.kf(T)

        fwd = kf * _power_product(c, self.exponents_fwd)
        bwd = kr * _power_product(c, self.exponents_bwd)
        return fwd - bwd

    def is_inert(self, T: float) -> bool:
        return self._kf.kf(T) == 0.0 and self._kr.kf(T) == 0.0

    def reaction_enthalpy(self, T: float) -> Optional[float]:
        """The given enthalpy, or R T² d ln(kf/kr) / dT for a reversible reaction.

        kf/kr plays the part of K, so Arrhenius constants give Ea_f - Ea_r exactly.
        """
        if self._enthalpy is not None:
            return self._enthalpy
        kf, kr = self._kf.kf(T), self._kr.kf(T)
        if kf <= 0.0 or kr <= 0.0:
            return None
        return R * T**2 * (self._kf.dkf_dT(T) / kf - self._kr.dkf_dT(T) / kr)

    def flux_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> np.ndarray:
        # Mass action is written in concentrations, so activities do not enter.
        c = state.c
        return (self._kf.kf(T) * _power_product_gradient(c, self.exponents_fwd)
                - self._kr.kf(T) * _power_product_gradient(c, self.exponents_bwd))

    def flux_temperature_derivative(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dT: np.ndarray
    ) -> float:
        # Only the rate constants move with temperature.
        c = state.c
        return (self._kf.dkf_dT(T) * _power_product(c, self.exponents_fwd)
                - self._kr.dkf_dT(T) * _power_product(c, self.exponents_bwd))

    def equilibrium_residual(self, state: State, aux: AuxiliaryState, T: float) -> float:
        """ln(backward rate) - ln(forward rate), which is zero exactly where the net flux is.

        With elementary exponents e_bwd - e_fwd is the stoichiometry, and this is
        ln Q - ln(kf/kr). Empirical exponents shift the zero-flux state away from
        that, so the exponents are used rather than the stoichiometry.
        """
        c = state.c
        kf = self._kf.kf(T)
        kr = self._kr.kf(T)
        if kf == 0.0 and kr == 0.0:
            raise ValueError(
                f"Reaction {self.stoichiometry_str!r} is inert (kf = kr = 0) "
                "and has no equilibrium to hold."
            )
        if kf == 0.0 or kr == 0.0:
            raise ValueError(
                f"Reaction {self.stoichiometry_str!r} has no equilibrium: with "
                f"kf = {kf} and kr = {kr} it runs one way until a reactant is "
                "exhausted. Use simulate() for it."
            )
        ln_c = np.log(np.maximum(c, _LOG_FLOOR))
        return float(np.sum((self.exponents_bwd - self.exponents_fwd) * ln_c) - np.log(kf / kr))

    def equilibrium_residual_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> np.ndarray:
        # d/dc_k Σ_i (e_bwd - e_fwd)_i ln c_i = (e_bwd - e_fwd)_k / c_k, over the
        # species above the logarithm's floor; below it the residual is flat.
        # Concentrations, not activities, so the activity coupling does not enter.
        c = state.c
        active = c > _LOG_FLOOR
        orders = np.where(active, self.exponents_bwd - self.exponents_fwd, 0.0)
        return np.divide(orders, c, out=np.zeros(c.size), where=active)


class ThermodynamicReaction(ReactionBase):
    """Thermodynamically consistent reaction.

    - `mode="kinetic"`: φ = k_f(T) · ∏ a_i^e_fwd - k_r(T) · ∏ a_i^e_bwd, where
      k_r(T) = k_f(T) / K(T) and a_i = γ_i · c_i / c°
    - `mode="equil"`: an algebraic constraint, ln Q(a) = ln K(T)
    """

    def __init__(
        self,
        stoichiometry: str,
        mode: str,
        equilibrium_constant: EquilibriumConstantBase,
        rate_constant: Optional[RateConstantBase] = None,
        species_order: Optional[list[str]] = None,
    ):
        if mode not in ("kinetic", "equil"):
            raise ValueError(f"mode must be 'kinetic' or 'equil', got {mode!r}")
        if mode == "kinetic" and rate_constant is None:
            raise ValueError("rate_constant is required for mode='kinetic'")

        self.stoichiometry_str = stoichiometry
        self.mode = mode
        self._K = equilibrium_constant
        self._kf = rate_constant

        parsed = parse_reaction(stoichiometry, species_order)
        if not parsed.reversible:
            raise ValueError(
                f"ThermodynamicReaction derives its backward rate from K, so it is "
                f"reversible by construction; write {stoichiometry!r} with '<->'."
            )
        self.species_names = parsed.species_names
        self.stoichiometry_vec = parsed.stoichiometry
        self.exponents_fwd = parsed.exponents_fwd
        self.exponents_bwd = parsed.exponents_bwd

    def flux(self, state: State, aux: AuxiliaryState, T: float) -> float:
        a = _activities(state.c, aux.gamma, aux.c_ref)
        K = self._K.K(T)
        kf = self._kf.kf(T)
        kr = kf / K

        fwd = kf * _power_product(a, self.exponents_fwd)
        bwd = kr * _power_product(a, self.exponents_bwd)
        return fwd - bwd

    def is_inert(self, T: float) -> bool:
        return self.mode == "kinetic" and self._kf.kf(T) == 0.0

    def reaction_enthalpy(self, T: float) -> float:
        return self._K.reaction_enthalpy(T)

    def reaction_heat_capacity(self, T: float) -> float:
        return self._K.reaction_heat_capacity(T)

    def flux_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> np.ndarray:
        # With a_i = γ_i c_i / c°_i, a change in c_k moves a_k directly and moves
        # every activity through the ionic strength:
        #   d∏a^e / dc_k = ∂∏a^e/∂a_k · γ_k / c°_k + ∏a^e · Σ_i e_i d ln γ_i / dc_k
        a = _activities(state.c, aux.gamma, aux.c_ref)
        direct = aux.gamma / aux.c_ref

        def d_product(exponents: np.ndarray) -> np.ndarray:
            return (_power_product_gradient(a, exponents) * direct
                    + _power_product(a, exponents) * (exponents @ dlngamma_dc))

        kf = self._kf.kf(T)
        return kf * d_product(self.exponents_fwd) - kf / self._K.K(T) * d_product(self.exponents_bwd)

    def flux_temperature_derivative(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dT: np.ndarray
    ) -> float:
        # φ = k_f P_f - (k_f/K) P_r with P = ∏ a^e. k_f and K move with temperature,
        # and so do the activities wherever γ depends on it:
        #   ∂φ/∂T = (d ln k_f/dT) φ + k_r (d ln K/dT) P_r
        #           + k_f P_f e_f·∂ln γ/∂T - k_r P_r e_r·∂ln γ/∂T
        a = _activities(state.c, aux.gamma, aux.c_ref)
        K = self._K.K(T)
        kf = self._kf.kf(T)
        kr = kf / K
        p_fwd = _power_product(a, self.exponents_fwd)
        p_bwd = _power_product(a, self.exponents_bwd)
        return (self._kf.dkf_dT(T) * (p_fwd - p_bwd / K)
                + kr * self._K.dlnK_dT(T) * p_bwd
                + kf * p_fwd * (self.exponents_fwd @ dlngamma_dT)
                - kr * p_bwd * (self.exponents_bwd @ dlngamma_dT))

    def equilibrium_residual_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> np.ndarray:
        # d/dc_k Σ_i ν_i ln a_i = ν_k / c_k + Σ_i ν_i d ln γ_i / dc_k, over the
        # species above the logarithm's floor; below it the residual is flat.
        a = _activities(state.c, aux.gamma, aux.c_ref)
        active = a > _LOG_FLOOR
        nu = np.where(active, self.stoichiometry_vec, 0.0)
        direct = np.divide(nu, state.c, out=np.zeros_like(nu), where=active)
        return direct + nu @ dlngamma_dc

    def equilibrium_residual_temperature_derivative(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dT: np.ndarray
    ) -> float:
        # ∂/∂T (Σ_i ν_i ln a_i - ln K) = Σ_i ν_i ∂ln γ_i/∂T - d ln K/dT
        a = _activities(state.c, aux.gamma, aux.c_ref)
        nu = np.where(a > _LOG_FLOOR, self.stoichiometry_vec, 0.0)
        return float(nu @ dlngamma_dT) - self._K.dlnK_dT(T)

    def equilibrium_residual(self, state: State, aux: AuxiliaryState, T: float) -> float:
        a = _activities(state.c, aux.gamma, aux.c_ref)
        K = self._K.K(T)
        ln_Q = float(np.sum(self.stoichiometry_vec * np.log(np.maximum(a, _LOG_FLOOR))))
        return ln_Q - np.log(K)


class EnzymaticReaction(ReactionBase):
    """Enzyme kinetics using a saturation rate law (MichaelisMenten, HillRate, etc.)."""

    def __init__(
        self,
        stoichiometry: str,
        rate: RateBase,
        species_order: Optional[list[str]] = None,
        enthalpy: Optional[float] = None,
    ):
        self.stoichiometry_str = stoichiometry
        self.mode = "kinetic"
        self._rate = rate
        self._enthalpy = enthalpy  # J/mol, used only by the energy balance

        # The rate law sets the flux, so either arrow reads the same: '->' only
        # records that the reaction runs one way.
        parsed = parse_reaction(stoichiometry, species_order)
        self.reversible = parsed.reversible
        self.species_names = parsed.species_names
        self.stoichiometry_vec = parsed.stoichiometry
        self.exponents_fwd = parsed.exponents_fwd
        self.exponents_bwd = parsed.exponents_bwd

    def flux(self, state: State, aux: AuxiliaryState, T: float) -> float:
        species_index = {name: i for i, name in enumerate(state.species_names)}
        return self._rate.rate(state, aux, species_index)

    def flux_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> Optional[np.ndarray]:
        species_index = {name: i for i, name in enumerate(state.species_names)}
        return self._rate.gradient(state, aux, species_index)

    def equilibrium_residual(self, state: State, aux: AuxiliaryState, T: float) -> float:
        raise NotImplementedError(
            f"Reaction {self.stoichiometry_str!r} uses a saturation rate law and has "
            "no equilibrium: it runs until its substrate is exhausted. Use simulate() for it."
        )


class CustomReaction(ReactionBase):
    """A reaction driven by a user rate law, for kinetics that fit no built-in form.

    - `mode="kinetic"`: φ = rate(state, aux, species_index), the net rate the
      rate law returns
    - `mode="equil"`: an algebraic constraint that holds the composition where
      the rate vanishes

    The rate law is any RateBase, typically CustomRate(fn). Unlike
    ThermodynamicReaction nothing enforces consistency with an equilibrium
    constant: the rate law alone decides where the reaction comes to rest.
    """

    # Relative change of a concentration used to gauge the rate's sensitivity.
    SENSITIVITY_STEP = 1e-4
    logarithmic_residual = False

    def __init__(
        self,
        stoichiometry: str,
        rate: RateBase,
        mode: str = "kinetic",
        species_order: Optional[list[str]] = None,
        enthalpy: Optional[float] = None,
    ):
        if mode not in ("kinetic", "equil"):
            raise ValueError(f"mode must be 'kinetic' or 'equil', got {mode!r}")

        self.stoichiometry_str = stoichiometry
        self.mode = mode
        self._rate = rate
        self._enthalpy = enthalpy  # J/mol, used only by the energy balance

        parsed = parse_reaction(stoichiometry, species_order)
        self.reversible = parsed.reversible
        self.species_names = parsed.species_names
        self.stoichiometry_vec = parsed.stoichiometry
        self.exponents_fwd = parsed.exponents_fwd
        self.exponents_bwd = parsed.exponents_bwd

    def flux(self, state: State, aux: AuxiliaryState, T: float) -> float:
        species_index = {name: i for i, name in enumerate(state.species_names)}
        return self._rate.rate(state, aux, species_index)

    def flux_gradient(
        self, state: State, aux: AuxiliaryState, T: float, dlngamma_dc: np.ndarray
    ) -> Optional[np.ndarray]:
        species_index = {name: i for i, name in enumerate(state.species_names)}
        return self._rate.gradient(state, aux, species_index)

    def equilibrium_residual(self, state: State, aux: AuxiliaryState, T: float) -> float:
        """The rate divided by its sensitivity to the reaction's own species.

        It is zero exactly where the rate is, and dimensionless: near that point
        it says how far, in relative concentration, the species sit from it. A
        raw rate would carry its own units into the solver's tolerance, so a rate
        scaled by 1e-15 would look converged anywhere and one scaled by 1e9
        could never converge.
        """
        species_index = {name: i for i, name in enumerate(state.species_names)}
        rate = self._rate.rate(state, aux, species_index)

        step = self.SENSITIVITY_STEP
        sensitivity = []
        for k in np.flatnonzero(self.stoichiometry_vec):
            if state.c[k] <= 0.0:
                continue
            up, down = state.c.copy(), state.c.copy()
            up[k] *= 1.0 + step
            down[k] *= 1.0 - step
            rate_up = self._rate.rate(replace(state, c=up), aux, species_index)
            rate_down = self._rate.rate(replace(state, c=down), aux, species_index)
            sensitivity.append((rate_up - rate_down) / (2.0 * step))   # d rate / d ln c_k

        scale = float(np.linalg.norm(sensitivity))
        return rate / scale if scale > 0.0 else rate


@dataclass
class ConservationReport:
    """Result of conservation analysis for one conserved moiety."""

    components: list[str]
    coefficients: np.ndarray
    conserved_quantity: float
    residual: float


class ReactionModel:
    """Assembles components, reactions, activity models, and ionic strength
    into a self-contained reaction system.

    A Davies, Debye-Hückel or SIT model without an epsilon_r of its own takes
    the relative permittivity of the model's solvent, when there is one solvent
    and it has one, as common.water does. model.activity_model is then a copy
    that carries it, and the model passed in is left as it was.

    A thermodynamic reaction that combines earlier ones, as the one closing a
    cycle does, has its equilibrium constant, enthalpy and heat capacity fixed
    by theirs, and the model raises ValueError if they don't follow at T. For
    fixed and van 't Hoff constants, with or without a heat capacity, that
    makes them follow at every temperature. Mass-action reactions are left out.
    """

    def __init__(
        self,
        components: list[Component],
        reactions: list[ReactionBase],
        ionic_strength: IonicStrengthBase = None,
        activity_coefficient: ActivityCoefficientBase = None,
        T: float = 298.15,
    ):
        self.components = components
        self.reactions = reactions
        self.ionic_strength_model = ionic_strength or IonicStrengthIdeal()
        self.default_T = T

        self._build_species_map()
        solvents = [sp for sp in self.species if isinstance(sp, Solvent)]
        self.activity_model = (activity_coefficient or ActivityCoefficientIdeal()).in_solvent(solvents)
        for rxn in self.reactions:
            rxn.bind_species(self.species_names)
        self._build_stoichiometry_matrix()
        self._check_cycles()
        self._kinetic = _KineticFluxes(self)

    def __repr__(self) -> str:
        def count(n: int, noun: str) -> str:
            return f"{n} {noun}" + ("" if n == 1 else "s")

        return (f"ReactionModel({count(len(self.components), 'component')}, "
                f"{count(len(self.reactions), 'reaction')}, {self.n_species} dynamic species)")

    def _build_species_map(self):
        """Build the flat species list and index map from components."""
        self.species_names: list[str] = []
        self.species: list = []
        self.charges: np.ndarray
        self.c_refs: np.ndarray

        charges_list = []
        c_refs_list = []

        for comp in self.components:
            for sp in comp.species:
                self.species.append(sp)
                self.species_names.append(sp.name)
                charges_list.append(sp.charge)
                c_refs_list.append(sp.c_ref)

        self.charges = np.array(charges_list, dtype=float)
        self.c_refs = np.array(c_refs_list, dtype=float)
        self.n_species = len(self.species_names)
        self.species_index = {name: i for i, name in enumerate(self.species_names)}

    def _build_stoichiometry_matrix(self):
        """Build the global stoichiometric matrix from the bound reactions."""
        if self.reactions:
            self.S = np.column_stack([rxn.stoichiometry_vec for rxn in self.reactions])
        else:
            self.S = np.zeros((self.n_species, 0), dtype=float)

    def _check_cycles(self):
        """Refuse thermodynamic reactions that disagree around a cycle.

        A reaction that combines earlier ones, ν = Σ x_k ν_k, as the one that
        closes a cycle does, has its equilibrium constant fixed by theirs,
        K = ∏ K_k^x_k (Wegscheider's condition). Any other value leaves no free
        energy behind the reactions, and the kinetic ones turn around the cycle
        for ever. Its enthalpy and heat capacity are the same combination of
        theirs (Hess's law), which keeps K in step as the temperature moves.
        Mass-action reactions, whose k_f and k_r are independent, are not held
        to it.
        """
        T = self.default_T
        # Each quantity made dimensionless, with how closely it has to agree.
        # The closed forms of K(T) give all three exactly, but the base class
        # differences ln K for the enthalpy and the enthalpy for the heat
        # capacity, which leaves about 1e-10 and 1e-5 of noise in those.
        checks = (("equilibrium constant", "K", "", 1.0, 1e-9),
                  ("reaction enthalpy", "ΔrH", " J/mol", R * T, 1e-6),
                  ("reaction heat capacity", "ΔrCp", " J/(mol·K)", R, 1e-3))

        def quantities(rxn: ThermodynamicReaction) -> np.ndarray:
            with np.errstate(divide="ignore", invalid="ignore"):
                ln_K = np.log(rxn._K.K(T))
            return np.array([ln_K, rxn.reaction_enthalpy(T), rxn.reaction_heat_capacity(T)])

        chosen: list[int] = []
        for j, rxn in enumerate(self.reactions):
            if not isinstance(rxn, ThermodynamicReaction):
                continue
            if np.linalg.matrix_rank(self.S[:, chosen + [j]]) > len(chosen):
                chosen.append(j)
                continue
            x = (np.linalg.lstsq(self.S[:, chosen], self.S[:, j], rcond=None)[0]
                 if chosen else np.zeros(0))
            parts = [(coefficient, self.reactions[k]) for coefficient, k in zip(x, chosen)
                     if abs(coefficient) > 1e-12]
            own = quantities(rxn)
            terms = np.array([coefficient * quantities(other) for coefficient, other in parts])
            terms = np.reshape(terms, (len(parts), 3))
            if not (np.all(np.isfinite(own)) and np.all(np.isfinite(terms))):
                continue
            scales = np.array([check[3] for check in checks])
            expected = terms.sum(axis=0)
            size = 1.0 + np.sum(np.abs(own) / scales) + np.sum(np.abs(terms) / scales)
            for q, (what, symbol, unit, scale, tolerance) in enumerate(checks):
                if abs(own[q] - expected[q]) / scale <= tolerance * size:
                    continue
                if q == 0:
                    want, have = np.exp(expected[q]), rxn._K.K(T)
                else:
                    want, have = expected[q], own[q]
                raise ValueError(
                    f"{rxn.stoichiometry_str!r} {_combination(parts)}, so its {what} follows: "
                    f"{symbol} = {want:.12g}{unit} at {T} K, but it is {have:.12g}{unit}. "
                    f"Around a cycle of reactions the equilibrium constants have to multiply "
                    f"to one, and the enthalpies and heat capacities add up to zero, or no "
                    f"free energy lies behind the reactions."
                )

    def volumetric_heat_capacity(self, c: np.ndarray) -> float:
        """ρC_p = Σ_k c_k C_p,k [J/(m³·K)] over the species with a heat capacity.

        A species counts when its molar mass, density and heat capacity are all
        set, which in practice means the solvents: dilute solutes are neglected.
        """
        c = np.asarray(c, dtype=float)
        counted = [k for k, sp in enumerate(self.species)
                   if all(getattr(sp, attr, None) is not None
                          for attr in ("molar_mass", "density", "heat_capacity"))]
        if not counted:
            raise ValueError(
                "No species has a molar mass, density and heat capacity, so there is "
                "no heat capacity to compute. Give a solvent a heat_capacity [J/(mol K)]."
            )
        return float(sum(c[k] * self.species[k].heat_capacity for k in counted))

    def make_state(self, c: Union[dict[str, float], np.ndarray], T: Optional[float] = None) -> State:
        """Create a State from a concentration dict or array."""
        if isinstance(c, dict):
            c_arr = np.zeros(self.n_species)
            for name, val in c.items():
                if name in self.species_index:
                    c_arr[self.species_index[name]] = val
        else:
            c_arr = np.asarray(c, dtype=float)

        return State(c=c_arr, T=T or self.default_T, species_names=list(self.species_names))

    def make_aux(self, state: State) -> AuxiliaryState:
        """Compute auxiliary state (ionic strength, activity coefficients) from a State."""
        I = self.ionic_strength_model.compute(state.c, self.charges)
        aux = AuxiliaryState(I=I, c_ref=self.c_refs, gamma=np.ones(self.n_species))
        aux.gamma = self.activity_model.activity(state, aux, self.charges)
        return aux

    def residual(
        self,
        c: np.ndarray,
        c_dot: Optional[np.ndarray],
        T: float,
        prescribed: Optional[set[int]] = None,
    ) -> np.ndarray:
        """Compute the DAE residual F(c, ċ, T).

        For kinetic reactions: F_i = ċ_i - Σ_j ν_ij φ_j
        For equilibrium reactions: F_eq = ln Q - ln K
        """
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)

        f_react = self._kinetic_source(state, aux, T)
        res = (c_dot - f_react) if c_dot is not None else -f_react

        for j, row in self.equilibrium_rows():
            res[row] = self.reactions[j].equilibrium_residual(state, aux, T)

        if prescribed:
            for i in prescribed:
                res[i] = 0.0

        return res

    def jacobian(
        self,
        c: np.ndarray,
        c_dot: Optional[np.ndarray],
        T: float,
        prescribed: Optional[set[int]] = None,
    ) -> np.ndarray:
        """The Jacobian dF/dc of residual(c, ċ, T), analytic wherever the model is.

        Kinetic rows are -Σ_j ν_ij dφ_j/dc and each equilibrium row is the
        gradient of its ln Q - ln K, both including the activity coupling: a
        change in one concentration shifts the ionic strength and with it every
        activity coefficient. Only user-supplied functions, a custom rate law or
        activity model, are differenced numerically.

        F depends on ċ only through the identity on the kinetic rows, so c_dot
        does not enter the result; it is accepted to match residual().
        temperature_derivative() gives the remaining column, dF/dT.
        """
        c = np.asarray(c, dtype=float)
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)
        dlngamma_dc = self._dlngamma_dc(state, aux)

        jac = -self._kinetic.S @ self._flux_gradients(state, aux, T, dlngamma_dc)

        rows = self.equilibrium_rows()
        gradients = self._equilibrium_gradients(state, aux, T, dlngamma_dc, [j for j, _ in rows])
        for (_, row), grad in zip(rows, gradients):
            jac[row, :] = grad

        if prescribed:
            for i in prescribed:
                jac[i, :] = 0.0

        return jac

    def _dlngamma_dc(self, state: State, aux: AuxiliaryState) -> np.ndarray:
        """d ln(γ_i)/dc_k: the activity coupling through the ionic strength, and
        for SIT also through the interaction sum."""
        dI_dc = self.ionic_strength_model.gradient(state.c, self.charges)
        dlngamma_dI = self.activity_model.dlngamma_dI(state, aux, self.charges)
        if dI_dc is not None and dlngamma_dI is not None:
            coupling = np.outer(dlngamma_dI, dI_dc)
            direct = self.activity_model.dlngamma_dc_at_fixed_I(state, aux, self.charges)
            return coupling if direct is None else coupling + direct
        # A user-supplied model offers no derivative, so ln γ is differenced whole.
        return self._difference(lambda s, a: np.log(a.gamma), state.c, state.T)

    def _difference(self, fn, c: np.ndarray, T: float) -> np.ndarray:
        """Finite-difference d fn(state, aux) / dc, for functions with no derivative.

        The step is relative to each concentration but no smaller than a millionth
        of the largest, so a trace species is still resolved; where stepping down
        would go negative a forward difference is used instead.
        """
        def evaluate(values: np.ndarray):
            s = State(c=values, T=T, species_names=list(self.species_names))
            return np.asarray(fn(s, self.make_aux(s)), dtype=float)

        floor = 1e-6 * max(float(np.max(np.abs(c))), 1e-12)
        base = None
        columns = []
        for k in range(c.size):
            step = 1e-6 * max(abs(c[k]), floor)
            up = c.copy()
            up[k] += step
            if c[k] - step >= 0.0:
                down = c.copy()
                down[k] -= step
                columns.append((evaluate(up) - evaluate(down)) / (2.0 * step))
            else:
                base = evaluate(c) if base is None else base
                columns.append((evaluate(up) - base) / step)
        return np.stack(columns, axis=-1)

    def temperature_derivative(
        self,
        c: np.ndarray,
        c_dot: Optional[np.ndarray],
        T: float,
        prescribed: Optional[set[int]] = None,
    ) -> np.ndarray:
        """dF/dT of residual(c, ċ, T) at fixed composition: the column jacobian() leaves out.

        Kinetic rows are -Σ_j ν_ij ∂φ_j/∂T. Rate and equilibrium constants move
        with temperature, analytically for Arrhenius, van't Hoff, Kirchhoff and
        polynomial forms and by differences for custom and tabulated ones, and
        activities move with it where the activity model's A depends on T through
        ε_r(T). Each equilibrium row is ∂(ln Q - ln K)/∂T. As in jacobian(),
        c_dot does not enter.
        """
        c = np.asarray(c, dtype=float)
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)
        dlngamma_dT = self._dlngamma_dT(state, aux)

        kinetic = self._kinetic_reactions()
        derivative = -self.S[:, kinetic] @ self._flux_temperature_derivatives(
            state, aux, T, dlngamma_dT, kinetic)

        rows = self.equilibrium_rows()
        values = self._equilibrium_temperature_derivatives(state, aux, T, dlngamma_dT,
                                                           [j for j, _ in rows])
        for (_, row), value in zip(rows, values):
            derivative[row] = value

        if prescribed:
            derivative[list(prescribed)] = 0.0
        return derivative

    def energy_balance_residual(
        self,
        c: np.ndarray,
        c_dot: Optional[np.ndarray],
        T: float,
        T_dot: Optional[float],
        rho_cp: float,
        prescribed: Optional[set[int]] = None,
        heat_flow: float = 0.0,
    ) -> np.ndarray:
        """Residual of the species and energy balances together, for y = [c, T]:

            F_c = ċ - Σ_j ν_j φ_j(c, T)
            F_T = Ṫ + (Σ_j ΔrH_j(T) φ_j(c, T) - q) / ρC_p

        rho_cp is the volumetric heat capacity ρC_p [J/(m³·K)] at that moment,
        taken as independent of c and T, and heat_flow is q, the heat flowing in
        from outside [W/m³]. With q = 0, F = 0 is an adiabatic batch. Prescribed
        species have zero rows, as in residual().

        Raises:
            NotImplementedError: if the model has equilibrium-mode reactions;
                energy_balance_rates includes those.
            ValueError: if a kinetic reaction's enthalpy is unknown.
        """
        kinetic = self._energy_balance_reactions(T)
        c = np.asarray(c, dtype=float)
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)
        flux = self._kinetic.fluxes(state, aux, T)
        enthalpy = np.array([self.reactions[j].reaction_enthalpy(T) for j in kinetic])

        res = np.empty(self.n_species + 1)
        res[:-1] = -(self.S[:, kinetic] @ flux)
        if c_dot is not None:
            res[:-1] += c_dot
        if prescribed:
            res[list(prescribed)] = 0.0
        res[-1] = (T_dot or 0.0) + (enthalpy @ flux - heat_flow) / rho_cp
        return res

    def energy_balance_jacobian(
        self,
        c: np.ndarray,
        T: float,
        rho_cp: float,
        prescribed: Optional[set[int]] = None,
    ) -> np.ndarray:
        """dF/dy of energy_balance_residual for y = [c, T], in block form:

            [[ -S ∂φ/∂c,              -S ∂φ/∂T                        ],
             [ ΔrH · ∂φ/∂c / ρC_p,    (ΔrCp · φ + ΔrH · ∂φ/∂T) / ρC_p ]]

        ∂φ/∂c is as in jacobian(), ∂φ/∂T as in temperature_derivative(), and
        ΔrCp = dΔrH/dT. F depends on ċ and Ṫ only through the identity. A heat
        flow given to the residual is taken as fixed, so it does not enter; one
        that moves with T, as an exchange with the surroundings does, adds
        -(dq/dT)/ρC_p to the corner.

        Raises:
            NotImplementedError: if the model has equilibrium-mode reactions;
                energy_balance_rates includes those.
            ValueError: if a kinetic reaction's enthalpy is unknown.
        """
        kinetic = self._energy_balance_reactions(T)
        c = np.asarray(c, dtype=float)
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)
        gradients = self._flux_gradients(state, aux, T, self._dlngamma_dc(state, aux))
        dflux_dT = self._flux_temperature_derivatives(
            state, aux, T, self._dlngamma_dT(state, aux), kinetic)
        flux = self._kinetic.fluxes(state, aux, T)
        enthalpy = np.array([self.reactions[j].reaction_enthalpy(T) for j in kinetic])
        delta_cp = np.array([self.reactions[j].reaction_heat_capacity(T) for j in kinetic])

        n = self.n_species
        S = self.S[:, kinetic]
        jac = np.zeros((n + 1, n + 1))
        jac[:n, :n] = -S @ gradients
        jac[:n, n] = -S @ dflux_dT
        if prescribed:
            jac[list(prescribed), :] = 0.0
        jac[n, :n] = enthalpy @ gradients / rho_cp
        jac[n, n] = (delta_cp @ flux + enthalpy @ dflux_dT) / rho_cp
        return jac

    def energy_balance_rates(
        self,
        c: np.ndarray,
        T: float,
        rho_cp: float,
        prescribed: Optional[Union[set[int], dict[int, float]]] = None,
        heat_flow: float = 0.0,
    ) -> tuple[np.ndarray, float]:
        """dc/dt and dT/dt of a batch whose composition is at every equilibrium.

        Kinetic reactions run at their fluxes φ. An equilibrium reaction has no
        rate of its own: it shifts at whatever rate r keeps its constraint
        g(c, T) = 0 satisfied while the kinetic reactions, the prescribed species
        and the temperature move the composition. Differentiating the constraints
        in time and adding the energy balance gives a linear system in r and Ṫ:

            ∂g/∂c · ċ + ∂g/∂T · Ṫ = 0,    ċ = S_kin φ + S_eq r
            ρC_p Ṫ = -ΔrH_kin · φ - ΔrH_eq · r + q

        The heat an equilibrium takes up as the temperature shifts it acts as a
        heat capacity of its own, on top of ρC_p. Only an independent set of
        equilibrium reactions takes part: one that combines others, as around a
        cycle, shifts with them and its heat is theirs.

        Parameters:
            c: concentrations [mol/m³], at equilibrium for every equilibrium reaction
            T: temperature [K]
            rho_cp: volumetric heat capacity ρC_p [J/(m³·K)] at that moment
            prescribed: species held from outside, by index: a set, or a dict of
                the rate dc/dt [mol/(m³·s)] at which each is driven; a set means
                they are constant. No reaction moves them, but a driven one shifts
                every equilibrium it takes part in.
            heat_flow: q, the heat flowing in from outside [W/m³]; zero for an
                adiabatic batch

        Returns:
            (c_dot, T_dot): dc/dt [mol/(m³·s)] of every species, a prescribed one
            at its given rate, and dT/dt [K/s].

        Raises:
            ValueError: if the enthalpy of a reaction is unknown.
        """
        rates = (dict(prescribed) if isinstance(prescribed, dict)
                 else dict.fromkeys(prescribed or (), 0.0))
        held = list(rates)
        kinetic, equilibrium = self._heat_sources(T, rates)

        c = np.asarray(c, dtype=float)
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)
        flux = self._kinetic.fluxes(state, aux, T)
        enthalpy = np.array([self.reactions[j].reaction_enthalpy(T) for j in kinetic])

        c_dot = self.S[:, kinetic] @ flux
        c_dot[held] = [rates[i] for i in held]
        T_dot = (heat_flow - float(enthalpy @ flux)) / rho_cp
        if not equilibrium:
            return c_dot, T_dot

        # Reactions move only the free species; the prescribed ones follow their programme.
        S_eq = self.S[:, equilibrium].copy()
        S_eq[held, :] = 0.0
        G = self._equilibrium_gradients(state, aux, T, self._dlngamma_dc(state, aux), equilibrium)
        g_T = self._equilibrium_temperature_derivatives(
            state, aux, T, self._dlngamma_dT(state, aux), equilibrium)
        heat = np.array([self.reactions[j].reaction_enthalpy(T) for j in equilibrium])

        m = len(equilibrium)
        system = np.zeros((m + 1, m + 1))
        rhs = np.empty(m + 1)
        system[:m, :m] = G @ S_eq
        system[:m, m] = g_T
        rhs[:m] = -G @ c_dot
        system[m, :m] = heat / rho_cp
        system[m, m] = 1.0
        rhs[m] = T_dot
        # A constraint row scales like 1/c of its species, which for a trace
        # species is many decades larger than the rest, so each comes to unit size.
        size = np.max(np.abs(system[:m]), axis=1)
        size = np.where(size > 0.0, size, 1.0)
        system[:m] /= size[:, None]
        rhs[:m] /= size
        solution = np.linalg.solve(system, rhs)
        return c_dot + S_eq @ solution[:m], float(solution[m])

    def _kinetic_reactions(self) -> list[int]:
        return list(self._kinetic.reactions)

    def _independent_equilibria(self, prescribed=()) -> list[int]:
        """The equilibrium reactions that are not combinations of earlier ones.

        Judged on the free species, since a prescribed one is held from outside.
        A combination, as around a cycle, adds no constraint of its own: it holds
        whenever the others do.
        """
        free = [i for i in range(self.n_species) if i not in prescribed]
        chosen: list[int] = []
        for j, _ in self.equilibrium_rows():
            if np.linalg.matrix_rank(self.S[np.ix_(free, chosen + [j])]) > len(chosen):
                chosen.append(j)
        return chosen

    def _heat_sources(self, T: float, prescribed=()) -> tuple[list[int], list[int]]:
        """The reactions whose heat the energy balance counts, as (kinetic, equilibrium).

        Raises ValueError if the enthalpy of any of them is unknown.
        """
        kinetic = self._kinetic_reactions()
        equilibrium = self._independent_equilibria(prescribed)
        unknown = [self.reactions[j].stoichiometry_str for j in kinetic + equilibrium
                   if self.reactions[j].reaction_enthalpy(T) is None]
        if unknown:
            raise ValueError(
                f"The energy balance needs every reaction's enthalpy, but none is known "
                f"for {unknown}. Give such a reaction enthalpy=... [J/mol]."
            )
        return kinetic, equilibrium

    def _energy_balance_reactions(self, T: float) -> list[int]:
        """The kinetic reactions, once it is clear the residual form can take the model."""
        if self.equilibrium_rows():
            raise NotImplementedError(
                "energy_balance_residual and energy_balance_jacobian cover kinetic "
                "reactions only: the heat of an equilibrium-mode reaction depends on how "
                "fast it shifts, which its constraint does not give in this form. "
                "energy_balance_rates and simulate include equilibrium-mode reactions."
            )
        return self._heat_sources(T)[0]

    def _equilibrium_gradients(self, state: State, aux: AuxiliaryState, T: float,
                               dlngamma_dc: np.ndarray, reactions: list[int]) -> np.ndarray:
        """d(equilibrium_residual_j)/dc for each listed reaction, one row per reaction."""
        rows = []
        for j in reactions:
            rxn = self.reactions[j]
            grad = rxn.equilibrium_residual_gradient(state, aux, T, dlngamma_dc)
            if grad is None:
                grad = self._difference(
                    lambda s, a, r=rxn: r.equilibrium_residual(s, a, T), state.c, T)
            rows.append(grad)
        return np.reshape(rows, (len(reactions), self.n_species))

    def _equilibrium_temperature_derivatives(self, state: State, aux: AuxiliaryState, T: float,
                                             dlngamma_dT: np.ndarray,
                                             reactions: list[int]) -> np.ndarray:
        """∂(equilibrium_residual_j)/∂T at fixed composition for each listed reaction."""
        values = np.empty(len(reactions))
        for k, j in enumerate(reactions):
            rxn = self.reactions[j]
            value = rxn.equilibrium_residual_temperature_derivative(state, aux, T, dlngamma_dT)
            if value is None:
                value = self._difference_T(
                    lambda s, a, r=rxn: r.equilibrium_residual(s, a, s.T), state.c, T)
            values[k] = value
        return values

    def _flux_gradients(self, state: State, aux: AuxiliaryState, T: float,
                        dlngamma_dc: np.ndarray) -> np.ndarray:
        """dφ_j/dc for each kinetic reaction, one row per reaction, in order."""
        gradients, exact = self._kinetic.gradients(state, aux, T, dlngamma_dc)
        for row in np.flatnonzero(~exact):
            rxn = self.reactions[self._kinetic.reactions[row]]
            gradients[row] = self._difference(lambda s, a, r=rxn: r.flux(s, a, T), state.c, T)
        return gradients

    def _flux_temperature_derivatives(self, state: State, aux: AuxiliaryState, T: float,
                                      dlngamma_dT: np.ndarray, reactions: list[int]) -> np.ndarray:
        """∂φ_j/∂T at fixed composition for each listed reaction."""
        values = np.empty(len(reactions))
        for k, j in enumerate(reactions):
            rxn = self.reactions[j]
            value = rxn.flux_temperature_derivative(state, aux, T, dlngamma_dT)
            if value is None:
                value = self._difference_T(lambda s, a, r=rxn: r.flux(s, a, s.T), state.c, T)
            values[k] = value
        return values

    def _dlngamma_dT(self, state: State, aux: AuxiliaryState) -> np.ndarray:
        """∂ln(γ_i)/∂T at fixed composition."""
        value = self.activity_model.dlngamma_dT(state, aux, self.charges)
        if value is not None:
            return np.asarray(value, dtype=float)
        # A user-supplied model offers no derivative, so ln γ is differenced whole.
        return self._difference_T(lambda s, a: np.log(a.gamma), state.c, state.T)

    def _difference_T(self, fn, c: np.ndarray, T: float) -> np.ndarray:
        """Central difference of fn(state, aux) in temperature at fixed composition."""
        def evaluate(t: float):
            s = State(c=c, T=t, species_names=list(self.species_names))
            return np.asarray(fn(s, self.make_aux(s)), dtype=float)

        h = ENTHALPY_STEP * T
        return (evaluate(T + h) - evaluate(T - h)) / (2.0 * h)

    def equilibrium_rows(self) -> list[tuple[int, int]]:
        """Pair each equilibrium reaction with the state row it replaces.

        An equilibrium reaction contributes an algebraic constraint instead of
        a rate, so it takes over the balance equation of one participating
        species. The first product is used, and the remaining rows are closed
        by the conserved moieties of the equilibrium sub-system.
        """
        rows = []
        for j, rxn in enumerate(self.reactions):
            if rxn.mode != "equil":
                continue
            products = np.flatnonzero(rxn.stoichiometry_vec > 0)
            if products.size == 0:
                raise ValueError(
                    f"Equilibrium reaction {rxn.stoichiometry_str!r} has no product "
                    "to attach its constraint to"
                )
            rows.append((j, int(products[0])))
        return rows

    def _kinetic_source(self, state: State, aux: AuxiliaryState, T: float) -> np.ndarray:
        return self._kinetic.S @ self._kinetic.fluxes(state, aux, T)

    def source_term(self, c: np.ndarray, T: float) -> np.ndarray:
        """Compute kinetic source term f_react(c, T) = S · φ(c, T)."""
        state = State(c=c, T=T, species_names=list(self.species_names))
        aux = self.make_aux(state)
        return self._kinetic_source(state, aux, T)

    def check_conservation(self) -> list[ConservationReport]:
        """Verify conservation laws using the left null space of S."""
        S_kinetic_cols = []
        for j, rxn in enumerate(self.reactions):
            S_kinetic_cols.append(self.S[:, j])

        if not S_kinetic_cols:
            return []

        S_mat = np.column_stack(S_kinetic_cols)
        ns = null_space(S_mat.T)

        reports = []
        for col in range(ns.shape[1]):
            coeffs = ns[:, col]
            max_abs = np.max(np.abs(coeffs))
            if max_abs > 0:
                coeffs = coeffs / max_abs

            involved = [(self.species_names[i], coeffs[i])
                        for i in range(len(coeffs)) if abs(coeffs[i]) > 1e-10]

            reports.append(ConservationReport(
                components=[name for name, _ in involved],
                coefficients=coeffs,
                conserved_quantity=0.0,
                residual=0.0,
            ))

        return reports


def _combination(parts: list[tuple[float, ReactionBase]]) -> str:
    """Say which reactions, by how much, make up one that combines them."""
    if not parts:
        return "changes no amount"
    text = ""
    for coefficient, rxn in parts:
        sign = "-" if coefficient < 0.0 else "+"
        size = "" if np.isclose(abs(coefficient), 1.0) else f"{abs(coefficient):g} × "
        text += (f" {sign} " if text else sign.strip("+")) + f"{size}{rxn.stoichiometry_str!r}"
    return f"is {text}"


def _plain_thermodynamic(rxn: ReactionBase) -> bool:
    """A ThermodynamicReaction whose residual and gradient are the class's own."""
    cls = type(rxn)
    return (isinstance(rxn, ThermodynamicReaction)
            and cls.equilibrium_residual is ThermodynamicReaction.equilibrium_residual
            and cls.equilibrium_residual_gradient
            is ThermodynamicReaction.equilibrium_residual_gradient)


class _EquilibriumRows:
    """The equilibrium residuals of some reactions at one temperature, and their gradients.

    A thermodynamic reaction's residual is ν·ln a - ln K, linear in ln a, so the
    rows of all of them come from one matrix product, with ln K(T) worked out
    once, and their gradients from another. Any other reaction, or a subclass
    that redefines either method, is asked for its own row and gradient.
    """

    def __init__(self, model: ReactionModel, reactions: list[int], T: float):
        chosen = [model.reactions[j] for j in reactions]
        self.T = T
        self.size = len(chosen)
        self.batched = np.array([_plain_thermodynamic(rxn) for rxn in chosen], dtype=bool)
        self.nu = model.S[:, np.asarray(reactions, dtype=int)[self.batched]].T
        self.ln_K = np.array([np.log(rxn._K.K(T))
                              for rxn, batched in zip(chosen, self.batched) if batched])
        self.others = [(row, rxn) for row, rxn in enumerate(chosen) if not self.batched[row]]

    def residuals(self, state: State, aux: AuxiliaryState) -> np.ndarray:
        """equilibrium_residual of every reaction, in order."""
        values = np.empty(self.size)
        if self.ln_K.size:
            a = _activities(state.c, aux.gamma, aux.c_ref)
            values[self.batched] = self.nu @ np.log(np.maximum(a, _LOG_FLOOR)) - self.ln_K
        for row, rxn in self.others:
            values[row] = rxn.equilibrium_residual(state, aux, self.T)
        return values

    def gradients(self, state: State, aux: AuxiliaryState,
                  dlngamma_dc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """d(equilibrium_residual)/dc of every reaction, one row each, and which
        rows have one: a reaction that gives none is False there, its row zero."""
        grads = np.zeros((self.size, state.c.size))
        exact = self.batched.copy()
        if self.ln_K.size:
            # ThermodynamicReaction.equilibrium_residual_gradient, for every row at once.
            a = _activities(state.c, aux.gamma, aux.c_ref)
            active = a > _LOG_FLOOR
            nu = np.where(active, self.nu, 0.0)
            direct = np.divide(nu, state.c, out=np.zeros_like(nu), where=active)
            grads[self.batched] = direct + nu @ dlngamma_dc
        for row, rxn in self.others:
            grad = rxn.equilibrium_residual_gradient(state, aux, self.T, dlngamma_dc)
            if grad is not None:
                grads[row] = grad
                exact[row] = True
        return grads, exact


def _power_law(rxn: ReactionBase, kind: type) -> bool:
    """A kinetic reaction of the given kind whose flux and gradient are the kind's own."""
    cls = type(rxn)
    return (isinstance(rxn, kind) and rxn.mode == "kinetic"
            and cls.flux is kind.flux and cls.flux_gradient is kind.flux_gradient)


class _KineticFluxes:
    """The fluxes of a model's kinetic reactions, and their gradients, in model order.

    Mass-action and thermodynamic reactions run at k_f ∏ x^e_fwd - k_r ∏ x^e_bwd,
    with x the concentrations or the activities, so all the reactions of one kind
    are evaluated together over their stacked exponents. Each flux comes out as
    the reaction's own flux gives it, and each gradient as its flux_gradient. Any
    other reaction, a subclass that redefines either method, or a kind with fewer
    than _BATCH_FROM reactions is asked for its own.
    """

    def __init__(self, model: ReactionModel):
        self.reactions = [j for j, rxn in enumerate(model.reactions) if rxn.mode == "kinetic"]
        self.S = model.S[:, self.reactions]
        chosen = [model.reactions[j] for j in self.reactions]
        self.batches = []
        for kind in (ThermodynamicReaction, MassActionReaction):
            rows = [row for row, rxn in enumerate(chosen) if _power_law(rxn, kind)]
            if len(rows) >= _BATCH_FROM:
                self.batches.append(_PowerLawBatch(rows, [chosen[row] for row in rows]))
        batched = {row for batch in self.batches for row in batch.rows}
        self.others = [(row, rxn) for row, rxn in enumerate(chosen) if row not in batched]

    def fluxes(self, state: State, aux: AuxiliaryState, T: float) -> np.ndarray:
        """flux of every kinetic reaction, in order."""
        values = np.empty(len(self.reactions))
        for batch in self.batches:
            values[batch.rows] = batch.fluxes(state, aux, T)
        for row, rxn in self.others:
            values[row] = rxn.flux(state, aux, T)
        return values

    def gradients(self, state: State, aux: AuxiliaryState, T: float,
                  dlngamma_dc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """flux_gradient of every kinetic reaction, one row each, and which rows
        have one: a reaction that gives none is False there, its row zero."""
        grads = np.zeros((len(self.reactions), state.c.size))
        exact = np.ones(len(self.reactions), dtype=bool)
        for batch in self.batches:
            grads[batch.rows] = batch.gradients(state, aux, T, dlngamma_dc)
        for row, rxn in self.others:
            grad = rxn.flux_gradient(state, aux, T, dlngamma_dc)
            if grad is None:
                exact[row] = False
            else:
                grads[row] = grad
        return grads, exact


class _PowerLawBatch:
    """Kinetic reactions of one kind, mass action or thermodynamic, evaluated together.

    The rate constants are worked out at every call, since the temperature moves
    and their parameters may be changed between calls.
    """

    def __init__(self, rows: list[int], reactions: list[ReactionBase]):
        self.rows = rows
        self.reactions = reactions
        self.size = len(reactions)
        self.in_activities = isinstance(reactions[0], ThermodynamicReaction)
        self.products = _PowerProducts(np.vstack([[rxn.exponents_fwd for rxn in reactions],
                                                  [rxn.exponents_bwd for rxn in reactions]]))

    def _rate_constants(self, T: float) -> tuple[np.ndarray, np.ndarray]:
        """k_f and k_r of each reaction, worked out as its own flux does."""
        kf = np.array([rxn._kf.kf(T) for rxn in self.reactions])
        if self.in_activities:
            return kf, kf / np.array([rxn._K.K(T) for rxn in self.reactions])
        return kf, np.array([rxn._kr.kf(T) for rxn in self.reactions])

    def _base(self, state: State, aux: AuxiliaryState) -> np.ndarray:
        if self.in_activities:
            return _activities(state.c, aux.gamma, aux.c_ref)
        return state.c

    def fluxes(self, state: State, aux: AuxiliaryState, T: float) -> np.ndarray:
        kf, kr = self._rate_constants(T)
        products = self.products(self._base(state, aux))
        return kf * products[:self.size] - kr * products[self.size:]

    def gradients(self, state: State, aux: AuxiliaryState, T: float,
                  dlngamma_dc: np.ndarray) -> np.ndarray:
        kf, kr = self._rate_constants(T)
        products, slopes = self.products.gradients(self._base(state, aux))
        if self.in_activities:
            # As in ThermodynamicReaction.flux_gradient: a change in c_k moves a_k
            # directly and every activity through the ionic strength.
            slopes = (slopes * (aux.gamma / aux.c_ref)
                      + products[:, None] * (self.products.exponents @ dlngamma_dc))
        return kf[:, None] * slopes[:self.size] - kr[:, None] * slopes[self.size:]


class _PowerProducts:
    """∏_i x_i^e_i for each row e of an exponent matrix, and its gradient in x.

    Each row comes out as _power_product and _power_product_gradient give it, with
    zeros treated alike and the factors multiplied in the same order.
    """

    def __init__(self, exponents: np.ndarray):
        self.exponents = exponents
        self.rows, self.cols = np.nonzero(exponents)
        self.values = exponents[self.rows, self.cols]

    def _factors(self, x: np.ndarray) -> np.ndarray:
        """x_i^e_i in place of each exponent e_i, and one where it is zero."""
        base = x[self.cols]
        positive = base > 0.0
        if positive.all():
            powers = np.power(base, self.values)
        else:
            # A zero or negative x counts as itself under a first-order exponent
            # and as zero under any other.
            powers = np.where(positive, np.power(np.where(positive, base, 1.0), self.values),
                              np.where(self.values == 1.0, base, 0.0))
        factors = np.ones(self.exponents.shape)
        factors[self.rows, self.cols] = powers
        return factors

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self._factors(x).prod(axis=1)

    def gradients(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The products, and d(product)/dx_k for each row, one row each."""
        factors = self._factors(x)
        # For each exponent, the product of the other factors in its row.
        rest = factors[self.rows]
        rest[np.arange(self.rows.size), self.cols] = 1.0
        rest = rest.prod(axis=1)
        base, e = x[self.cols], self.values
        slope = np.where(e == 1.0, rest, 0.0)
        positive = (base > 0.0) & (e != 1.0)
        slope[positive] = e[positive] * base[positive] ** (e[positive] - 1.0) * rest[positive]
        # A power below one rises infinitely steeply from zero.
        slope[(base == 0.0) & (e < 1.0)] = np.inf
        slope[rest == 0.0] = 0.0
        gradients = np.zeros(self.exponents.shape)
        gradients[self.rows, self.cols] = slope
        return factors.prod(axis=1), gradients


def _power_product(x: np.ndarray, exponents: np.ndarray) -> float:
    """Compute ∏ x_i^e_i, handling zeros safely."""
    result = 1.0
    for i, e in enumerate(exponents):
        if e != 0.0:
            if x[i] > 0.0:
                result *= x[i] ** e
            elif e == 1.0:
                result *= x[i]
            else:
                return 0.0
    return result


def _power_product_gradient(x: np.ndarray, exponents: np.ndarray) -> np.ndarray:
    """∂/∂x_k of _power_product(x, exponents), with the same treatment of zeros."""
    grad = np.zeros(len(x))
    for k in np.flatnonzero(exponents):
        e = exponents[k]
        others = np.array(exponents, dtype=float)
        others[k] = 0.0
        rest = _power_product(x, others)
        if rest == 0.0:
            continue
        if e == 1.0:
            grad[k] = rest
        elif x[k] > 0.0:
            grad[k] = e * x[k] ** (e - 1.0) * rest
        elif x[k] == 0.0 and e < 1.0:
            grad[k] = np.inf
        # Otherwise _power_product clamps the factor to zero, and its slope with it.
    return grad


def _activities(c: np.ndarray, gamma: np.ndarray, c_ref: np.ndarray) -> np.ndarray:
    """Compute activities: a_i = γ_i * c_i / c°_i"""
    return gamma * c / c_ref
