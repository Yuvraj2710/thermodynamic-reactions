"""Reaction classes and the ReactionModel assembler."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Optional, Union

import numpy as np
from scipy.linalg import null_space

from .activity import ActivityCoefficientBase, ActivityCoefficientIdeal
from .core import AuxiliaryState, Component, State
from .equilibrium import EquilibriumConstantBase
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
    ):
        from .rate_constants import RateConstantFixed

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


class ThermodynamicReaction(ReactionBase):
    """Thermodynamically consistent reaction.

    mode="kinetic":
        φ = k_f(T) * ∏ a_i^e_fwd - k_r(T) * ∏ a_i^e_bwd
        where k_r(T) = k_f(T) / K(T) and a_i = γ_i * c_i / c°

    mode="equil":
        Algebraic constraint: ln Q(a) = ln K(T)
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
    ):
        self.stoichiometry_str = stoichiometry
        self.mode = "kinetic"
        self._rate = rate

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

    def equilibrium_residual(self, state: State, aux: AuxiliaryState, T: float) -> float:
        raise NotImplementedError(
            f"Reaction {self.stoichiometry_str!r} uses a saturation rate law and has "
            "no equilibrium: it runs until its substrate is exhausted. Use simulate() for it."
        )


class CustomReaction(ReactionBase):
    """A reaction driven by a user rate law, for kinetics that fit no built-in form.

    mode="kinetic":
        φ = rate(state, aux, species_index), the net rate the rate law returns
    mode="equil":
        Algebraic constraint: the composition is held where the rate vanishes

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
    ):
        if mode not in ("kinetic", "equil"):
            raise ValueError(f"mode must be 'kinetic' or 'equil', got {mode!r}")

        self.stoichiometry_str = stoichiometry
        self.mode = mode
        self._rate = rate

        parsed = parse_reaction(stoichiometry, species_order)
        self.reversible = parsed.reversible
        self.species_names = parsed.species_names
        self.stoichiometry_vec = parsed.stoichiometry
        self.exponents_fwd = parsed.exponents_fwd
        self.exponents_bwd = parsed.exponents_bwd

    def flux(self, state: State, aux: AuxiliaryState, T: float) -> float:
        species_index = {name: i for i, name in enumerate(state.species_names)}
        return self._rate.rate(state, aux, species_index)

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
        self.activity_model = activity_coefficient or ActivityCoefficientIdeal()
        self.default_T = T

        self._build_species_map()
        for rxn in self.reactions:
            rxn.bind_species(self.species_names)
        self._build_stoichiometry_matrix()

    def _build_species_map(self):
        """Build the flat species list and index map from components."""
        self.species_names: list[str] = []
        self.charges: np.ndarray
        self.c_refs: np.ndarray

        charges_list = []
        c_refs_list = []

        for comp in self.components:
            for sp in comp.species:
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
        f_react = np.zeros(self.n_species)
        for j, rxn in enumerate(self.reactions):
            if rxn.mode == "kinetic":
                f_react += self.S[:, j] * rxn.flux(state, aux, T)
        return f_react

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
            # normalize so largest coefficient is 1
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


def _activities(c: np.ndarray, gamma: np.ndarray, c_ref: np.ndarray) -> np.ndarray:
    """Compute activities: a_i = γ_i * c_i / c°_i"""
    return gamma * c / c_ref
