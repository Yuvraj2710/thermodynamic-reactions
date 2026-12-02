"""Solvers: equilibrium (Newton in log-space) and kinetic (ODE integration)."""

from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from .reactions import ReactionModel

LOG_STEP = 1e-7        # finite-difference step in ln(c): a relative change of 1e-7 in c
MAX_LOG_STEP = 10.0    # largest Newton step in ln(c), i.e. a factor of e^10 per iteration


class ConvergenceError(RuntimeError):
    """Raised when the equilibrium solver cannot meet its tolerance."""


def solve_equilibrium(
    model: ReactionModel,
    c0: dict[str, float],
    T: Optional[float] = None,
    prescribed: Optional[dict[str, float]] = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> dict[str, float]:
    """Solve for equilibrium concentrations by Newton iteration on y = ln(c).

    Each equilibrium reaction contributes ln Q(a) - ln K(T) = 0, and the
    conserved moieties of the equilibrium sub-system hold the totals present in
    c0. Iterating on ln(c) keeps every concentration positive and lets a species
    fall many orders of magnitude within a few steps, as an acid far from its
    pKa requires. The self-consistent loop c -> I -> gamma -> apparent K is
    closed inside every residual evaluation.

    Parameters:
        model: assembled ReactionModel
        c0: initial guess concentrations [mol/m³] (missing species default to 1e-10)
        T: temperature [K] (defaults to model.default_T)
        prescribed: species held at fixed concentrations
        max_iter: maximum Newton iterations
        tol: tolerance on the largest residual component. Equilibrium rows are
            ln Q - ln K and conservation rows are relative to their conserved
            total, so both are dimensionless.

    Returns:
        dict mapping species names to equilibrium concentrations [mol/m³]

    Raises:
        ConvergenceError: if the residual does not fall below tol, either within
            max_iter iterations or because no step reduces it further.
    """
    T = T if T is not None else model.default_T
    prescribed = prescribed or {}

    c = np.full(model.n_species, 1e-10)
    for name, val in c0.items():
        if name in model.species_index:
            c[model.species_index[name]] = max(val, 1e-30)

    prescribed_indices = set()
    for name, val in prescribed.items():
        if name in model.species_index:
            idx = model.species_index[name]
            c[idx] = val
            prescribed_indices.add(idx)

    eq_reactions = [j for j, _ in model.equilibrium_rows()]
    if not eq_reactions:
        return _as_dict(model, c)

    free = [i for i in range(model.n_species) if i not in prescribed_indices]
    # Conserved moieties of the equilibrium sub-system, restricted to the free
    # species: a prescribed species is buffered from outside, so matter flows in
    # and out through it and it takes part in no conservation law.
    moieties = null_space(model.S[np.ix_(free, eq_reactions)].T)
    targets = moieties.T @ c[free]

    c = _equilibrate(model, c, free, eq_reactions, moieties, targets, T, max_iter, tol)
    return _as_dict(model, c)


def _as_dict(model: ReactionModel, c: np.ndarray) -> dict[str, float]:
    return {name: c[i] for i, name in enumerate(model.species_names)}


def _equilibrate(
    model: ReactionModel,
    c: np.ndarray,
    free: list[int],
    eq_reactions: list[int],
    moieties: np.ndarray,
    targets: np.ndarray,
    T: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    """Newton iteration on ln(c[free]) for the equilibrium sub-system.

    The residual stacks one ln Q - ln K row per equilibrium reaction on top of
    one row per conserved moiety. Returns the full concentration vector with the
    free species at equilibrium.
    """
    c = c.copy()

    # Conservation rows are taken relative to the size of their conserved total,
    # which makes them dimensionless like the ln Q - ln K rows and holds a total
    # of 1e-6 mol/m³ as tightly as one of 100.
    scale = np.maximum(np.abs(targets), np.abs(moieties).T @ c[free])
    scale = np.where(scale > 0.0, scale, 1.0)

    def residual(y: np.ndarray) -> np.ndarray:
        c_trial = c.copy()
        c_trial[free] = np.exp(y)
        state = model.make_state(c_trial, T)
        aux = model.make_aux(state)
        equilibrium = [model.reactions[j].equilibrium_residual(state, aux, T)
                       for j in eq_reactions]
        conservation = (moieties.T @ c_trial[free] - targets) / scale
        return np.concatenate([equilibrium, conservation])

    y = np.log(c[free])
    r = residual(y)
    norm = np.linalg.norm(r)

    for iteration in range(max_iter):
        if np.max(np.abs(r)) < tol:
            break

        # A step of LOG_STEP in y changes a concentration by the same relative
        # amount whatever its size, so the derivative of a species at 1e-13 is
        # as accurate as that of one at 100.
        jac = np.empty((r.size, y.size))
        for k in range(y.size):
            y_pert = y.copy()
            y_pert[k] += LOG_STEP
            jac[:, k] = (residual(y_pert) - r) / LOG_STEP

        step = np.linalg.lstsq(jac, -r, rcond=None)[0]
        largest = np.max(np.abs(step))
        if largest > MAX_LOG_STEP:
            step *= MAX_LOG_STEP / largest

        alpha = 1.0
        while alpha > 1e-10:
            y_trial = y + alpha * step
            r_trial = residual(y_trial)
            norm_trial = np.linalg.norm(r_trial)
            if norm_trial < (1.0 - 1e-4 * alpha) * norm:
                break
            alpha *= 0.5
        else:
            raise ConvergenceError(
                f"solve_equilibrium stalled after {iteration} iterations: no step "
                f"reduces the residual (largest component {np.max(np.abs(r)):.2e}, "
                f"tolerance {tol:.0e})"
            )
        y, r, norm = y_trial, r_trial, norm_trial

    if not np.max(np.abs(r)) < tol:
        raise ConvergenceError(
            f"solve_equilibrium did not converge in {max_iter} iterations "
            f"(largest residual component {np.max(np.abs(r)):.2e}, tolerance {tol:.0e})"
        )

    c[free] = np.exp(y)
    return c


def simulate(
    model: ReactionModel,
    c0: dict[str, float],
    t_span: tuple[float, float],
    T: Optional[Union[float, Callable[[float], float]]] = None,
    prescribed: Optional[dict[str, Union[float, Callable[[float], float]]]] = None,
    n_points: int = 200,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    method: str = "Radau",
):
    """Integrate kinetic reactions forward in time.

    Parameters:
        model: assembled ReactionModel
        c0: initial concentrations [mol/m³]
        t_span: (t_start, t_end) in seconds
        T: temperature — float for constant, callable t→T for a programme
        prescribed: species held at fixed or time-varying concentrations
        n_points: number of output time points
        rtol, atol: tolerances for the ODE solver
        method: integration method (default "Radau" for stiff systems)

    Returns:
        scipy OdeResult with .t (times) and .y (concentrations, shape n_species x n_points)
    """
    T_val = T if T is not None else model.default_T
    prescribed = prescribed or {}

    c_init = np.zeros(model.n_species)
    for name, val in c0.items():
        if name in model.species_index:
            c_init[model.species_index[name]] = val

    prescribed_indices = {}
    for name, val in prescribed.items():
        if name in model.species_index:
            prescribed_indices[model.species_index[name]] = val

    def rhs(t, c):
        current_T = T_val(t) if callable(T_val) else T_val

        for idx, val in prescribed_indices.items():
            c[idx] = val(t) if callable(val) else val

        dc_dt = model.source_term(c, current_T)

        for idx in prescribed_indices:
            dc_dt[idx] = 0.0

        return dc_dt

    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    result = solve_ivp(
        rhs,
        t_span,
        c_init,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )

    return result
