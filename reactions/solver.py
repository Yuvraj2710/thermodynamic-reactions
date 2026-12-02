"""Solvers: equilibrium (Newton in log-space) and kinetic (ODE integration)."""

from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from .reactions import ReactionModel


def solve_equilibrium(
    model: ReactionModel,
    c0: dict[str, float],
    T: Optional[float] = None,
    prescribed: Optional[dict[str, float]] = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> dict[str, float]:
    """Solve for equilibrium concentrations using Newton iteration in log-activity space.

    The self-consistent loop: c → I → γ → apparent K → Newton step → repeat.
    Uses backtracking line search for robustness.

    Parameters:
        model: assembled ReactionModel
        c0: initial guess concentrations [mol/m³] (missing species default to 1e-10)
        T: temperature [K] (defaults to model.default_T)
        prescribed: species held at fixed concentrations
        max_iter: maximum Newton iterations
        tol: convergence tolerance on residual norm

    Returns:
        dict mapping species names to equilibrium concentrations [mol/m³]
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

    # Each equilibrium reaction replaces the balance equation of one species
    eq_reactions = model.equilibrium_rows()
    constrained_species = {row for _, row in eq_reactions}

    free_indices = [i for i in range(model.n_species) if i not in prescribed_indices]

    if not eq_reactions:
        return {name: c[i] for i, name in enumerate(model.species_names)}

    free = free_indices
    # Conserved moieties of the equilibrium sub-system, restricted to the free
    # species: a prescribed species is buffered from outside, so matter flows in
    # and out through it and it takes part in no conservation law.
    S_eq = np.column_stack([model.S[:, j] for j, _ in eq_reactions])
    moieties = null_space(S_eq[free, :].T)
    targets = moieties.T @ c[free]

    # Rows left over once each equilibrium has claimed one, in order
    moiety_rows = [i for i in free if i not in constrained_species]

    def residual_at(c_trial: np.ndarray) -> np.ndarray:
        state = model.make_state(c_trial, T)
        aux = model.make_aux(state)

        res = np.zeros(model.n_species)
        for j, row in eq_reactions:
            res[row] = model.reactions[j].equilibrium_residual(state, aux, T)

        c_free = c_trial[free]
        for n, row in enumerate(moiety_rows[: moieties.shape[1]]):
            res[row] = float(moieties[:, n] @ c_free) - targets[n]

        return res

    residual = residual_at(c)
    res_norm = np.linalg.norm(residual[free])

    for _ in range(max_iter):
        if res_norm < tol:
            break

        jac = np.zeros((len(free), len(free)))
        for col, k in enumerate(free):
            step = max(abs(c[k]), 1.0) * 1e-8
            c_pert = c.copy()
            c_pert[k] += step
            jac[:, col] = (residual_at(c_pert)[free] - residual[free]) / step

        try:
            delta = np.linalg.solve(jac, -residual[free])
        except np.linalg.LinAlgError:
            break

        # Backtracking line search, staying in the positive orthant
        alpha = 1.0
        for _ in range(40):
            c_trial = c.copy()
            c_trial[free] = c[free] + alpha * delta
            if np.all(c_trial[free] > 0.0):
                trial_res = residual_at(c_trial)
                trial_norm = np.linalg.norm(trial_res[free])
                if trial_norm < res_norm:
                    c, residual, res_norm = c_trial, trial_res, trial_norm
                    break
            alpha *= 0.5
        else:
            break

    return {name: c[i] for i, name in enumerate(model.species_names)}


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
