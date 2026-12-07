"""Solvers: equilibrium (Newton in log-space) and kinetic (ODE integration)."""

from __future__ import annotations

from typing import Callable, Optional, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import null_space

from .core import Solvent
from .reactions import ReactionModel, _activities, _EquilibriumRows

DIFF_STEP = 1e-5       # central-difference step in ln(c), scaled by max(1, |ln c|)
MAX_LOG_STEP = 10.0    # largest Newton step in ln(c), i.e. a factor of e^10 per iteration
RATE_STEP = 1e-7       # forward-difference step in c for rate rows, relative to the
                       # largest concentration taking part in them

# simulate() with equilibrium reactions
TRACE = 1e-30          # mol/m³ starting level of a species absent from c0
INNER_TOL = 1e-12      # equilibrium solve inside each right-hand side, kept well
INNER_MAX_ITER = 100   # below the integrator's own tolerances
PROGRAMME_STEP = 1e-6  # central-difference step in time for the rate of a prescribed
                       # programme, relative to the length of t_span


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
    """Solve for the state where every reaction's net flux vanishes, by Newton on y = ln(c).

    An equilibrium reaction is held at ln Q(a) = ln K(T). A kinetic reaction in
    a closed system comes to rest at the state where its forward and backward
    rates balance, so it is held there too, and the result is the composition
    simulate() relaxes to. A reaction whose rate constants are all zero cannot
    move and is left out. The conserved moieties of the reaction network hold
    the totals present in c0.

    Iterating on ln(c) keeps every concentration positive and lets a species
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
            ln Q - ln K and a conservation row is the log of the ratio between
            the two sides of its conserved total, so both are dimensionless.

    Returns:
        dict mapping species names to equilibrium concentrations [mol/m³]

    Raises:
        ValueError: if a reaction has no state of rest to solve for, as an
            irreversible reaction (one rate constant zero) runs until a reactant
            is exhausted.
        NotImplementedError: for a saturation rate law, which likewise runs until
            its substrate is exhausted.
        ConvergenceError: if the residual does not fall below tol, either within
            max_iter iterations or because no step reduces it further. A network
            with no consistent equilibrium, such as a cycle whose equilibrium
            constants do not multiply to one, ends here.
    """
    T = T if T is not None else model.default_T
    c, free, held, moieties = _equilibrium_system(model, c0, T, prescribed or {})
    if not held:
        return _as_dict(model, c)

    targets = moieties.T @ c[free]
    c = _equilibrate(model, c, free, held, moieties, targets, T, max_iter, tol)
    return _as_dict(model, c)


def _equilibrium_system(
    model: ReactionModel,
    c0: dict[str, float],
    T: float,
    prescribed: dict[str, float],
    activities: tuple[int, ...] = (),
) -> tuple[np.ndarray, list[int], list[int], np.ndarray]:
    """The starting composition and the sub-system an equilibrium solve iterates on.

    Returns (c, free, held, moieties): the composition from c0, with a missing
    species at 1e-10 and a prescribed one at its value; the free species, which
    the solve moves; the held reactions, every one that is not inert; and the
    conserved moieties of the held reactions over the free species, one per
    column. A prescribed species is buffered from outside, so matter flows in
    and out through it and it takes part in no conservation law. A species in
    activities, held at an activity rather than a concentration, is free but
    buffered from outside all the same: its row of moieties is zero.

    Raises ValueError or NotImplementedError, as solve_equilibrium documents,
    for a reaction with no state of rest.
    """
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

    held = [j for j, rxn in enumerate(model.reactions) if not rxn.is_inert(T)]
    free = [i for i in range(model.n_species) if i not in prescribed_indices]

    # A reaction with no state of rest, irreversible or saturating, raises here
    # with its own explanation rather than being skipped.
    if held:
        probe = model.make_state(c, T)
        probe_aux = model.make_aux(probe)
        for j in held:
            model.reactions[j].equilibrium_residual(probe, probe_aux, T)

    conserved = [k for k, i in enumerate(free) if i not in activities]
    basis = _moiety_basis(model.S[np.ix_([free[k] for k in conserved], held)])
    moieties = np.zeros((len(free), basis.shape[1]))
    moieties[conserved] = basis
    return c, free, held, moieties


def _as_dict(model: ReactionModel, c: np.ndarray) -> dict[str, float]:
    return {name: c[i] for i, name in enumerate(model.species_names)}


def _moiety_basis(stoichiometry: np.ndarray) -> np.ndarray:
    """Conserved moieties of a stoichiometric sub-matrix, one per column.

    The columns span the left null space of `stoichiometry`, brought to reduced
    row-echelon form so that each moiety reads as a physical total such as
    B + C rather than as a rotated blend of every species. A blend would tie
    a trace total to the size of an unrelated large one: it would be held only
    as tightly as the large one, and a small perturbation of the blend could
    ask for a negative amount of the trace species.
    """
    basis = null_space(stoichiometry.T).T
    pivot_row = 0
    for col in range(basis.shape[1]):
        if pivot_row == basis.shape[0]:
            break
        pivot = pivot_row + int(np.argmax(np.abs(basis[pivot_row:, col])))
        if abs(basis[pivot, col]) < 1e-10:
            continue
        basis[[pivot_row, pivot]] = basis[[pivot, pivot_row]]
        basis[pivot_row] /= basis[pivot_row, col]
        for row in range(basis.shape[0]):
            if row != pivot_row:
                basis[row] -= basis[row, col] * basis[pivot_row]
        pivot_row += 1
    basis[np.abs(basis) < 1e-12] = 0.0
    return basis.T


def _direct_solve(a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """The solution of a x = b for a square, non-singular a; None otherwise.

    An LU solve costs a fraction of the SVD behind np.linalg.lstsq on the small
    systems of an equilibrium solve. None leaves the caller to fall back on least
    squares: for a system that is not square, or one so close to singular that
    the solve fails or overflows.
    """
    if a.shape[0] != a.shape[1]:
        return None
    try:
        x = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        return None
    return x if np.isfinite(x).all() else None


def _line_search(
    residual: Callable[[np.ndarray], np.ndarray],
    y: np.ndarray,
    step: np.ndarray,
    norm: float,
) -> Optional[tuple[np.ndarray, np.ndarray, float]]:
    """The first point along step from y that reduces the residual enough.

    The step is cut so that no ln(c) moves by more than MAX_LOG_STEP, then halved
    until the norm of the residual, norm at y, falls by enough. Returns the point,
    its residual and their norm, or None if no step down to 1e-10 of the full one
    reduces it.
    """
    largest = np.max(np.abs(step))
    shrink = 1.0
    if largest > MAX_LOG_STEP:
        shrink = MAX_LOG_STEP / largest
        step = step * shrink

    alpha = 1.0
    while alpha > 1e-10:
        y_trial = y + alpha * step
        r_trial = residual(y_trial)
        norm_trial = np.linalg.norm(r_trial)
        # Sufficient decrease, measured against what this step promises. A
        # step cut down to MAX_LOG_STEP promises only that fraction of the
        # full Newton reduction; asking for the full one would refuse the
        # steady e^10-per-step progress of a species climbing from trace
        # level through a residual that is exponential in ln(c).
        if norm_trial < (1.0 - 1e-4 * alpha * shrink) * norm:
            return y_trial, r_trial, norm_trial
        alpha *= 0.5
    return None


def _equilibrate(
    model: ReactionModel,
    c: np.ndarray,
    free: list[int],
    held: list[int],
    moieties: np.ndarray,
    targets: np.ndarray,
    T: float,
    max_iter: int,
    tol: float,
    activities: Optional[dict[int, float]] = None,
) -> np.ndarray:
    """Newton iteration on ln(c[free]) for the equilibrium sub-system.

    The residual stacks one row per held reaction, zero where its net flux
    vanishes (ln Q - ln K for a thermodynamic reaction), on top of one row per
    conserved moiety. Each reaction row of the Jacobian is the reaction's own
    exact gradient, all taken at one evaluation of the model; a reaction that
    offers none is differenced. The rows of thermodynamic reactions and their
    gradients come from one matrix product each, with ln K worked out once for
    the solve. Independent reactions make the Jacobian square, one row per free
    species, and each Newton step is then a direct solve; dependent ones, as
    around a cycle, add rows, and the step is taken by least squares. Returns
    the full concentration vector with the free species at equilibrium.

    activities maps a free species, by index, to the ln(a) it is held at, as a
    pH holds the proton's. Each adds the row ln(a) - ln(a_held), solved together
    with the rest, so the activity coefficient settles with the composition in
    the one solve. Such a species is buffered from outside and has a zero row in
    moieties, as _equilibrium_system builds it.
    """
    c = c.copy()

    # Start from the guess moved onto the requested totals by the smallest
    # change that reaches them. It is a no-op when the totals were taken from
    # the guess, as in solve_equilibrium, but helps between the time steps of
    # simulate(). A species the move would drive negative is halved instead.
    # The moieties are independent columns, so that change is M x with
    # (MᵀM) x = t - Mᵀc, one equation per total.
    gap = targets - moieties.T @ c[free]
    x = _direct_solve(moieties.T @ moieties, gap)
    shift = moieties @ x if x is not None else np.linalg.lstsq(moieties.T, gap, rcond=None)[0]
    moved = c[free] + shift
    c[free] = np.where(moved > 0.0, moved, 0.5 * c[free])

    # A conserved total M·c = t is held as the balance of its two sides,
    # ln(P + max(-t, 0)) - ln(N + max(t, 0)), where P and N add up the species
    # with positive and with negative coefficients; a total of non-negative
    # amounts reads ln(total) - ln(t). The row is scale-free and nearly linear in
    # ln(c), so a total that has to change by many decades does so in a few
    # steps. A proton balance has both signs and is zero in a solution of a
    # single acid, base or salt, where every species in it starts at trace level:
    # its difference divided by that starting size would grow a billion-fold as
    # they reach real concentrations, while the balance stays of order one. Only
    # a total with nothing on one side, a sum of non-negative amounts that is
    # zero or negative, is held relative to its size instead.
    n_conserved = moieties.shape[1]
    sides = np.hstack([np.maximum(moieties, 0.0), np.maximum(-moieties, 0.0)])
    offsets = np.concatenate([np.maximum(-targets, 0.0), np.maximum(targets, 0.0)])
    present = sides.any(axis=0) | (offsets > 0.0)
    balanced = present[:n_conserved] & present[n_conserved:]
    linear = ~balanced
    all_balanced = not linear.any()   # then every side sum is positive
    scale = np.maximum(np.abs(targets), np.abs(moieties).T @ c[free])
    scale = np.where(scale > 0.0, scale, 1.0)

    def side_sums(c_free: np.ndarray) -> np.ndarray:
        """P + max(-t, 0) for every total, then N + max(t, 0)."""
        return sides.T @ c_free + offsets

    def conservation_rows(c_free: np.ndarray) -> np.ndarray:
        if all_balanced:
            logs = np.log(side_sums(c_free))
            return logs[:n_conserved] - logs[n_conserved:]
        with np.errstate(divide="ignore", invalid="ignore"):
            logs = np.log(side_sums(c_free))
            rows = logs[:n_conserved] - logs[n_conserved:]
        return np.where(balanced, rows, (moieties.T @ c_free - targets) / scale)

    n_held = len(held)
    rate_rows = np.array([not model.reactions[j].logarithmic_residual for j in held],
                         dtype=bool)
    rate_species = np.zeros(model.n_species, dtype=bool)
    for j in np.asarray(held)[rate_rows]:
        rate_species |= model.reactions[j].stoichiometry_vec != 0.0
    rate_species = rate_species[free]

    def evaluate(y: np.ndarray):
        """The state with the free species at exp(y), and its auxiliary state."""
        c_trial = c.copy()
        c_trial[free] = np.exp(y)
        state = model.make_state(c_trial, T)
        return state, model.make_aux(state)

    # The temperature is fixed for the solve, so each ln K is worked out once.
    rows = _EquilibriumRows(model, held, T)

    def equilibrium_rows(y: np.ndarray) -> np.ndarray:
        return rows.residuals(*evaluate(y))

    # Species held at an activity: their indices, their columns in y and the
    # ln(a) each is held at.
    activities = activities or {}
    pinned = list(activities)
    pinned_columns = [free.index(i) for i in pinned]
    ln_pinned = np.array([activities[i] for i in pinned])

    def residual(y: np.ndarray) -> np.ndarray:
        state, aux = evaluate(y)
        parts = [rows.residuals(state, aux), conservation_rows(np.exp(y))]
        if pinned:
            parts.append(np.log(_activities(state.c, aux.gamma, aux.c_ref)[pinned]) - ln_pinned)
        return np.concatenate(parts)

    y = np.log(c[free])
    r = residual(y)
    norm = np.linalg.norm(r)

    for iteration in range(max_iter):
        if np.max(np.abs(r)) < tol:
            break

        jac = np.empty((r.size, y.size))
        c_free = np.exp(y)
        # A reaction row is its reaction's exact gradient in c, chained to ln(c)
        # by scaling column k with c_k. The gradient includes the activity
        # coupling through the ionic strength, and one evaluation of the model
        # serves every row, however many species there are. Only a custom
        # activity model with no derivative has its ln(gamma) differenced here.
        state, aux = evaluate(y)
        dlngamma_dc = model._dlngamma_dc(state, aux)
        gradients, exact = rows.gradients(state, aux, dlngamma_dc)
        exact_rows = np.flatnonzero(exact)
        jac[exact_rows] = gradients[np.ix_(exact_rows, free)] * c_free
        # A held activity's row, ln(γ_i c_i / c°_i), moves with its own ln(c_i)
        # one for one and with every concentration through γ_i.
        if pinned:
            block = dlngamma_dc[np.ix_(pinned, free)] * c_free
            block[np.arange(len(pinned)), pinned_columns] += 1.0
            jac[n_held + n_conserved:] = block
        # A reaction with no gradient of its own is differenced instead. A
        # logarithmic row takes central differences in ln(c). For a trace species
        # ln(a) is large in magnitude (about -64 at 1e-25 mol/m³) and carries a
        # rounding error to match, so the step grows with |ln c| to stay well above it.
        differenced = np.flatnonzero(~exact & ~rate_rows)
        if differenced.size:
            for k in range(y.size):
                h = DIFF_STEP * max(1.0, abs(y[k]))
                up, down = y.copy(), y.copy()
                up[k] += h
                down[k] -= h
                change = equilibrium_rows(up) - equilibrium_rows(down)
                jac[differenced, k] = change[differenced] / (2.0 * h)
        # A rate row is differenced in c, then chained to ln(c). The rate of a
        # reaction far from rest is dominated by its large species, so a relative
        # nudge to a trace one changes it by less than its rounding and reads as
        # zero. A step sized to the largest participating concentration is
        # resolved, and multiplying d(row)/dc_k by c_k loses nothing.
        differenced = np.flatnonzero(~exact & rate_rows)
        if differenced.size:
            typical = np.max(c_free[rate_species]) if rate_species.any() else 1.0
            base = r[differenced]
            for k in range(y.size):
                delta = RATE_STEP * max(c_free[k], typical)
                bumped = y.copy()
                bumped[k] = np.log(c_free[k] + delta)
                change = (equilibrium_rows(bumped)[differenced] - base) / delta
                jac[differenced, k] = change * c_free[k]
        # Conservation rows have an exact derivative in ln(c): c_k times its
        # coefficient over the sum of its side, positive side minus negative,
        # or M[k, n] * c_k over the scale of a total held relative to its size.
        sums = side_sums(c_free)
        if not all_balanced:
            sums[sums == 0.0] = 1.0      # an empty side, of a row replaced below
        weighted = (sides * c_free[:, None]).T / sums[:, None]
        block = weighted[:n_conserved] - weighted[n_conserved:]
        if not all_balanced:
            block[linear] = (moieties[:, linear] * c_free[:, None]).T / scale[linear, None]
        jac[n_held:n_held + n_conserved, :] = block

        # A square Jacobian is solved directly. Least squares takes the step when
        # dependent reactions make the system taller than it is wide, and when a
        # square one is singular to working precision: a direct step is then made
        # of rounding, and the line search refuses it.
        step = _direct_solve(jac, -r)
        accepted = None if step is None else _line_search(residual, y, step, norm)
        if accepted is None:
            accepted = _line_search(residual, y, np.linalg.lstsq(jac, -r, rcond=None)[0], norm)
        if accepted is None:
            raise ConvergenceError(
                f"solve_equilibrium stalled after {iteration} iterations: no step "
                f"reduces the residual (largest component {np.max(np.abs(r)):.2e}, "
                f"tolerance {tol:.0e})"
            )
        y, r, norm = accepted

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
    solvent_composition: Optional[dict[str, Union[float, Callable[[float], float]]]] = None,
    heat_transfer: Optional[Union[float, Callable[[float], float]]] = None,
    T_surroundings: Optional[Union[float, Callable[[float], float]]] = None,
):
    """Integrate the reactions forward in time.

    Kinetic reactions are integrated at their rates. Equilibrium reactions are
    held as algebraic constraints at every time: their composition follows the
    totals they conserve and K(T) at that moment, with no lag.

    Giving solvent_composition turns on the energy balance of a batch:
    temperature becomes a state, starting from T, and follows

        ρC_p(t) dT/dt = -Σ_j ΔrH_j(T) r_j + UA/V · (T_surroundings - T)

    with ρC_p from the solvent mixture. A kinetic reaction runs at its flux; an
    equilibrium reaction shifts as the composition and temperature move it, and
    the heat of that shift counts (see ReactionModel.energy_balance_rates). The
    batch is adiabatic unless heat_transfer gives it UA/V. The start is
    equilibrated at T, so T is the temperature once the equilibria have settled.

    Parameters:
        model: assembled ReactionModel
        c0: initial concentrations [mol/m³]. With equilibrium reactions present
            they need not satisfy them: the start is moved onto the equilibria,
            keeping the conserved totals, and an absent species starts at a
            trace level of 1e-30 mol/m³.
        t_span: (t_start, t_end) in seconds
        T: temperature — float for constant, callable t→T for a programme
        prescribed: species held at fixed or time-varying concentrations
        n_points: number of output time points
        rtol, atol: tolerances for the ODE solver
        method: integration method: "Radau" (default, for stiff systems) or any
            other scipy solve_ivp method, or "ida" for SUNDIALS IDA through
            scikits.odes, which holds the equilibrium constraints as algebraic
            rows of a DAE and returns no dense output (.sol is None)
        solvent_composition: volume fraction of each solvent, by component or
            species name, as a number or a callable t -> fraction. Each solvent
            needs a molar mass, density and heat capacity. Turns on the energy
            balance, which then needs every reaction's enthalpy.
        heat_transfer: UA/V [W/(m³·K)], the heat exchanged with the surroundings
            per volume and per kelvin of difference, as a number or a callable
            t -> value. Needs solvent_composition.
        T_surroundings: temperature of the surroundings, a bath or a jacket [K],
            as a number or a callable t -> T. Defaults to the starting T.

    Returns:
        scipy OdeResult with .t (times), .y (concentrations, shape n_species x
        n_points) and ["T"], the temperature at each time.

    Raises:
        ConvergenceError: if the equilibrium constraints cannot be solved at some
            point of the integration.
        ValueError: for an energy balance with a temperature programme, a reaction
            of unknown enthalpy, or a solvent without a heat capacity; for
            heat_transfer without solvent_composition, a negative one, or
            T_surroundings without heat_transfer.
        ImportError: for method="ida" without scikits.odes.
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

    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    if heat_transfer is not None and solvent_composition is None:
        raise ValueError(
            "heat_transfer is part of the energy balance, which solvent_composition "
            "turns on: give the solvent mixture too."
        )
    if T_surroundings is not None and heat_transfer is None:
        raise ValueError(
            "T_surroundings needs heat_transfer, the UA/V [W/(m³·K)] through which "
            "the batch exchanges heat with them."
        )
    if heat_transfer is not None and not callable(heat_transfer) and heat_transfer < 0.0:
        raise ValueError(f"heat_transfer must not be negative, got {heat_transfer}.")

    if solvent_composition is not None:
        return _simulate_with_energy_balance(
            model, c_init, prescribed_indices, T_val, solvent_composition,
            t_span, t_eval, rtol, atol, method, heat_transfer, T_surroundings,
        )

    if method.lower() == "ida":
        return _simulate_ida(model, c_init, prescribed_indices, T_val, t_eval, rtol, atol)

    eq_reactions = [j for j, _ in model.equilibrium_rows()]
    if eq_reactions:
        return _simulate_with_equilibria(
            model, c_init, prescribed_indices, T_val, eq_reactions,
            t_span, t_eval, rtol, atol, method,
        )

    def rhs(t, c):
        current_T = T_val(t) if callable(T_val) else T_val
        # A prescribed species takes its value from outside, never from the
        # state, which is the integrator's own and is left as it is.
        dc_dt = model.source_term(_with_prescribed(c, prescribed_indices, t), current_T)
        dc_dt[list(prescribed_indices)] = 0.0
        return dc_dt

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
    result["T"] = _temperatures(T_val, result.t)

    # The state of a prescribed species stays where c0 put it; report its value.
    if prescribed_indices:
        result.y = _with_prescribed(result.y, prescribed_indices, result.t)
        if result.sol is not None:
            dense = result.sol

            def sol(t):
                return _with_prescribed(dense(t), prescribed_indices, t)

            result.sol = sol
    return result


IDA_MAX_STEPS = 100000


def _simulate_ida(
    model: ReactionModel,
    c_init: np.ndarray,
    prescribed_indices: dict,
    T_val: Union[float, Callable[[float], float]],
    t_eval: np.ndarray,
    rtol: float,
    atol: float,
    heat_capacity: Optional[Callable[[float], float]] = None,
    heat_flow: Optional[Callable[[float, float], float]] = None,
):
    """Integrates the model as a DAE with SUNDIALS IDA.

    With equilibrium reactions the system is written in semi-explicit form.
    The differential variables are the totals the equilibrium sub-system
    conserves, driven by the kinetic reactions alone. The algebraic variables
    are ln(c) of the free species, held by one row per conserved total and one
    ln Q - ln K row per independent equilibrium reaction; working in ln(c)
    keeps every concentration positive through IDA's Newton steps. Prescribed
    species are known functions of time and not variables at all. Without
    equilibrium reactions the model is an ODE in c and is integrated as one.

    With heat_capacity, a callable t -> ρC_p, the energy balance is on: the
    temperature, starting from T_val, is one more differential variable, and
    its rate is ReactionModel.energy_balance_rates at the current composition.
    That counts the heat of every equilibrium shift and heat_flow(t, T), the
    heat taken up from outside, as the Radau path does.

    The composition is a function of the totals and the temperature, so only
    those take part in IDA's error test: holding ln(c) of a trace species to it
    would chase changes of no consequence. IDA interpolates every variable to
    the output times, but only the differential ones are accurate there, so
    each reported composition is solved again from the interpolated totals and
    temperature, as the Radau path does. A residual that is not finite is
    reported to IDA as a recoverable error, so it retries with a smaller step
    instead of failing.
    """
    try:
        from scikits.odes import dae
    except ImportError as exc:
        raise ImportError(
            "method='ida' needs scikits.odes built against SUNDIALS: install SUNDIALS, "
            "then pip install scikits-odes with SUNDIALS_INST pointing at it."
        ) from exc
    from scipy.optimize import OptimizeResult

    n = model.n_species
    free = [i for i in range(n) if i not in prescribed_indices]
    eq_reactions = [j for j, _ in model.equilibrium_rows()]
    energy_balance = heat_capacity is not None
    t0 = float(t_eval[0])
    driven = _programme_rates(prescribed_indices, (t0, float(t_eval[-1])))

    def temperature(t: float) -> float:
        return T_val(t) if callable(T_val) else T_val

    def full(c_free: np.ndarray, t: float) -> np.ndarray:
        c = np.zeros(n)
        c[free] = c_free
        for idx, val in prescribed_indices.items():
            c[idx] = val(t) if callable(val) else val
        return c

    def heat_rates(c: np.ndarray, T: float, t: float) -> tuple[np.ndarray, float]:
        """dc/dt and dT/dt under the energy balance."""
        q = heat_flow(t, T) if heat_flow is not None else 0.0
        return model.energy_balance_rates(c, T, heat_capacity(t), driven(t), q)

    def result_of(solution, composition: Callable, T_column: int):
        """The concentrations composition(row, t) gives, and the temperatures."""
        values = solution.values
        rows = list(zip(values.t, values.y)) if len(values.t) else []
        y = np.column_stack([composition(row, t) for t, row in rows]) if rows \
            else np.zeros((n, 0))
        result = OptimizeResult(t=np.asarray(values.t, dtype=float), y=y,
                                success=solution.flag >= 0, message=solution.message, sol=None)
        result["T"] = (np.array([row[T_column] for _, row in rows], dtype=float)
                       if energy_balance else _temperatures(T_val, result.t))
        return result

    if not eq_reactions:
        # An ODE in the free concentrations, followed by T under the energy balance.
        width = len(free)

        def rates(y: np.ndarray, t: float) -> np.ndarray:
            c = full(y[:width], t)
            if not energy_balance:
                return model.source_term(c, temperature(t))[free]
            c_dot, T_dot = heat_rates(c, y[width], t)
            return np.append(c_dot[free], T_dot)

        def residual(t, y, ydot, result):
            result[:] = ydot - rates(y, t)
            return 0 if np.all(np.isfinite(result)) else 1

        y0 = c_init[free].astype(float)
        if energy_balance:
            y0 = np.append(y0, T_val)
        solver = dae("ida", residual, atol=atol, rtol=rtol, max_steps=IDA_MAX_STEPS,
                     old_api=False)
        solution = solver.solve(t_eval, y0, rates(y0, t0))
        return result_of(solution, lambda row, t: full(row[:width], t), width)

    S_eq = model.S[np.ix_(free, eq_reactions)]
    moieties = _moiety_basis(S_eq)
    n_totals = moieties.shape[1]
    # As in the Radau path, a total of non-negative amounts is held at the
    # trace level should the integrator overshoot it.
    nonnegative = np.all(moieties >= 0.0, axis=0)
    floor = TRACE * moieties.sum(axis=0)

    # IDA needs a square system, so a reaction that is a combination of the
    # others, as around a cycle, gets no row: its constraint follows from
    # theirs. The start below is still solved against every one of them.
    independent = model._independent_equilibria(prescribed_indices)

    # y = [totals, T, ln c of the free species], T only under the energy balance.
    # Everything before ln c is differential.
    n_diff = n_totals + 1 if energy_balance else n_totals

    def unpack(y: np.ndarray, t: float) -> tuple[np.ndarray, float, np.ndarray]:
        """The totals, the temperature (a state under the energy balance, else T(t)), ln c."""
        T = y[n_totals] if energy_balance else temperature(t)
        return y[:n_totals], T, y[n_diff:]

    # A consistent start: the initial composition moved onto the equilibria.
    T0 = temperature(t0)
    start = np.maximum(c_init, TRACE)
    start = full(start[free], t0)
    totals_0 = moieties.T @ start[free]
    start = _equilibrate(model, start, free, eq_reactions, moieties, totals_0,
                         T0, INNER_MAX_ITER, INNER_TOL)
    scale = np.maximum(np.abs(totals_0), np.abs(moieties).T @ start[free])
    scale = np.where(scale > 0.0, scale, 1.0)

    def residual(t, y, ydot, result):
        totals, T, log_c = unpack(y, t)
        c = full(np.exp(log_c), t)
        state = model.make_state(c, T)
        aux = model.make_aux(state)

        # Differential: the conserved totals move with the kinetic reactions only...
        result[:n_totals] = ydot[:n_totals] - moieties.T @ model._kinetic_source(state, aux, T)[free]
        # ...and the temperature with the heat of every reaction, equilibria included.
        if energy_balance:
            result[n_totals] = ydot[n_totals] - heat_rates(c, T, t)[1]
        # Algebraic: the composition carries those totals...
        held = moieties.T @ c[free]
        with np.errstate(divide="ignore", invalid="ignore"):
            log_rows = np.log(held) - np.log(np.maximum(totals, floor))
        result[n_diff:n_diff + n_totals] = np.where(nonnegative, log_rows,
                                                    (held - totals) / scale)
        # ...and sits at every equilibrium.
        result[n_diff + n_totals:] = [model.reactions[j].equilibrium_residual(state, aux, T)
                                      for j in independent]
        return 0 if np.all(np.isfinite(result)) else 1

    y0 = np.concatenate([totals_0, [T0] if energy_balance else [], np.log(start[free])])
    yp0 = np.zeros_like(y0)
    yp0[:n_totals] = moieties.T @ model.source_term(start, T0)[free]
    if energy_balance:
        yp0[n_totals] = heat_rates(start, T0, t0)[1]
    algebraic = list(range(n_diff, n_diff + len(free)))
    solver = dae("ida", residual, compute_initcond="yp0", algebraic_vars_idx=algebraic,
                 exclude_algvar_from_error=True, atol=atol, rtol=rtol,
                 max_steps=IDA_MAX_STEPS, old_api=False)
    solution = solver.solve(t_eval, y0, yp0)

    def composition(row: np.ndarray, t: float) -> np.ndarray:
        totals, T, log_c = unpack(row, t)
        totals = np.where(nonnegative, np.maximum(totals, floor), totals)
        return _equilibrate(model, full(np.exp(log_c), t), free, eq_reactions, moieties,
                            totals, T, INNER_MAX_ITER, INNER_TOL)

    return result_of(solution, composition, n_totals)


def _programme_rates(prescribed_indices: dict,
                     t_span: tuple[float, float]) -> Callable[[float], dict[int, float]]:
    """t -> dc/dt of each prescribed species: zero for a constant, and a central
    difference in time for a programme, whose rate shifts the equilibria it
    takes part in."""
    step = PROGRAMME_STEP * (t_span[1] - t_span[0])

    def driven(t: float) -> dict[int, float]:
        return {idx: (val(t + step) - val(t - step)) / (2.0 * step) if callable(val) else 0.0
                for idx, val in prescribed_indices.items()}

    return driven


def _temperatures(T_val: Union[float, Callable[[float], float]], times: np.ndarray) -> np.ndarray:
    """The prescribed temperature at each output time."""
    if callable(T_val):
        return np.array([T_val(t) for t in times], dtype=float)
    return np.full(times.size, float(T_val))


def _with_prescribed(c: np.ndarray, prescribed_indices: dict, t) -> np.ndarray:
    """A copy of c with each prescribed species at its value at t. c is one
    state for a single time, or one column per time for an array of them."""
    c = np.array(c, dtype=float)
    for idx, val in prescribed_indices.items():
        if not callable(val):
            c[idx] = val
        elif np.ndim(t) == 0:
            c[idx] = val(t)
        else:
            c[idx] = [val(tk) for tk in t]
    return c


def _solvent_heat_capacities(model: ReactionModel, composition: dict) -> list[tuple]:
    """(volume fraction, ρ/M · C_p) for each solvent named in the composition."""
    by_name = {}
    for comp in model.components:
        solvents = [sp for sp in comp.species if isinstance(sp, Solvent)]
        if solvents:
            by_name[comp.name] = solvents[0]
        for sp in solvents:
            by_name[sp.name] = sp

    entries = []
    for name, fraction in composition.items():
        solvent = by_name.get(name)
        if solvent is None:
            raise ValueError(
                f"{name!r} in solvent_composition is not a solvent of this model; add "
                "it as a component whose species is a Solvent."
            )
        if solvent.heat_capacity is None:
            raise ValueError(
                f"Solvent {name!r} has no heat_capacity, which the energy balance "
                "needs [J/(mol K)]."
            )
        entries.append((fraction, solvent.density / solvent.molar_mass * solvent.heat_capacity))
    return entries


def _simulate_with_energy_balance(
    model: ReactionModel,
    c_init: np.ndarray,
    prescribed_indices: dict,
    T0: Union[float, Callable[[float], float]],
    solvent_composition: dict,
    t_span: tuple[float, float],
    t_eval: np.ndarray,
    rtol: float,
    atol: float,
    method: str,
    heat_transfer: Optional[Union[float, Callable[[float], float]]] = None,
    T_surroundings: Optional[Union[float, Callable[[float], float]]] = None,
):
    """Integrates the reactions together with the energy balance of a batch.

    Temperature is the last state, and ρC_p dT/dt = -Σ_j ΔrH_j(T) r_j + q: the
    heat a reaction releases per mole times how fast it runs, plus the heat
    q = UA/V·(T_surroundings - T) taken up from the surroundings, spread over the
    heat capacity of the solvent mixture at that moment. For a kinetic model the
    right-hand side and its Jacobian are the model's energy_balance_residual and
    energy_balance_jacobian, so an implicit method needs no differencing. With
    equilibrium reactions the temperature joins the conserved totals that
    _simulate_with_equilibria advances. With method="ida" it joins the
    differential variables of _simulate_ida instead.
    """
    if callable(T0):
        raise ValueError(
            "With solvent_composition the temperature is a state of the energy "
            "balance, so T must be its initial value, not a programme."
        )
    # Raises for a reaction of unknown enthalpy.
    model._heat_sources(T0, prescribed_indices)

    solvents = _solvent_heat_capacities(model, solvent_composition)

    def at(value, t):
        return value(t) if callable(value) else value

    total = sum(at(value, t_span[0]) for value in solvent_composition.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Solvent volume fractions must sum to 1, but sum to {total}.")

    def heat_capacity(t: float) -> float:
        return sum(at(value, t) * per_volume for value, per_volume in solvents)

    surroundings = T0 if T_surroundings is None else T_surroundings

    def heat_flow(t: float, T: float) -> float:
        """Heat taken up from the surroundings [W/m³]; none for an adiabatic batch."""
        if heat_transfer is None:
            return 0.0
        return at(heat_transfer, t) * (at(surroundings, t) - T)

    if method.lower() == "ida":
        return _simulate_ida(model, c_init, prescribed_indices, float(T0), t_eval, rtol, atol,
                             heat_capacity=heat_capacity, heat_flow=heat_flow)

    eq_reactions = [j for j, _ in model.equilibrium_rows()]
    if eq_reactions:
        return _simulate_with_equilibria(
            model, c_init, prescribed_indices, float(T0), eq_reactions,
            t_span, t_eval, rtol, atol, method,
            heat_capacity=heat_capacity, heat_flow=heat_flow,
        )

    n = model.n_species
    prescribed = set(prescribed_indices)

    def concentrations(y: np.ndarray, t: float) -> np.ndarray:
        return _with_prescribed(y[:n], prescribed_indices, t)

    def rhs(t, y):
        return -model.energy_balance_residual(concentrations(y, t), None, y[n], None,
                                              heat_capacity(t), prescribed, heat_flow(t, y[n]))

    def jac(t, y):
        rho_cp = heat_capacity(t)
        jacobian = -model.energy_balance_jacobian(concentrations(y, t), y[n], rho_cp, prescribed)
        # A prescribed concentration is set from outside, so its state has no effect.
        jacobian[:, list(prescribed)] = 0.0
        # The exchange UA/V·(T_surroundings - T) falls as the batch warms.
        if heat_transfer is not None:
            jacobian[n, n] -= at(heat_transfer, t) / rho_cp
        return jacobian

    # Only the implicit methods use a Jacobian; the others would warn about it.
    options = {"jac": jac} if method in ("Radau", "BDF", "LSODA") else {}
    result = solve_ivp(
        rhs,
        t_span,
        np.append(c_init, float(T0)),
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=True,
        **options,
    )

    # Concentrations stay in .y, as everywhere else, with each prescribed species
    # at its value rather than its unused state; the temperature moves to ["T"].
    result["T"] = result.y[n].copy()
    result.y = _with_prescribed(result.y[:n], prescribed_indices, result.t)
    if result.sol is not None:
        full = result.sol

        def sol(t):
            return _with_prescribed(full(t)[:n], prescribed_indices, t)

        result.sol = sol
    return result


def _simulate_with_equilibria(
    model: ReactionModel,
    c_init: np.ndarray,
    prescribed_indices: dict,
    T_val: Union[float, Callable[[float], float]],
    eq_reactions: list[int],
    t_span: tuple[float, float],
    t_eval: np.ndarray,
    rtol: float,
    atol: float,
    method: str,
    heat_capacity: Optional[Callable[[float], float]] = None,
    heat_flow: Optional[Callable[[float, float], float]] = None,
):
    """Integrates kinetic reactions while holding equilibrium reactions as constraints.

    The fluxes of the equilibrium reactions are unknown, but they cannot change
    the totals the equilibrium sub-system conserves. Those totals are the state
    the integrator advances, driven by the kinetic reactions alone, and the full
    composition is recovered from them at every evaluation by solving the
    equilibrium constraints, exactly as solve_equilibrium does.

    With heat_capacity, a callable t -> ρC_p, the energy balance is on: the
    temperature joins the totals as the last state, starting from T_val, and
    moves as ReactionModel.energy_balance_rates gives, which counts the heat of
    every equilibrium shift and heat_flow(t, T), the heat taken up from outside.
    The rate of a prescribed programme, which shifts the equilibria it takes part
    in, is differenced in time.
    """
    free = [i for i in range(model.n_species) if i not in prescribed_indices]
    # As in solve_equilibrium, a prescribed species is buffered from outside and
    # takes part in no conservation law.
    moieties = _moiety_basis(model.S[np.ix_(free, eq_reactions)])
    energy_balance = heat_capacity is not None

    # A total made only of non-negative amounts cannot be negative, but the
    # integrator's own iterations can overshoot a total that sits at trace
    # level. Those totals are held at the trace level instead.
    nonnegative = np.all(moieties >= 0.0, axis=0)
    floor = TRACE * moieties.sum(axis=0)

    def temperature(t: float) -> float:
        return T_val(t) if callable(T_val) else T_val

    def with_prescribed(c: np.ndarray, t: float) -> np.ndarray:
        return _with_prescribed(c, prescribed_indices, t)

    driven = _programme_rates(prescribed_indices, t_span)

    # The log-space solve needs positive concentrations, so an absent species
    # starts at a trace level rather than at zero.
    start = with_prescribed(np.maximum(c_init, TRACE), t_span[0])
    totals_0 = moieties.T @ start[free]
    guess = [start]

    def composition(totals: np.ndarray, T: float, t: float) -> np.ndarray:
        totals = np.where(nonnegative, np.maximum(totals, floor), totals)
        # Each solve starts from the previous one, which the integrator keeps close.
        c = _equilibrate(model, with_prescribed(guess[0], t), free, eq_reactions,
                         moieties, totals, T, INNER_MAX_ITER, INNER_TOL)
        guess[0] = c
        return c

    def unpack(y: np.ndarray, t: float) -> tuple[np.ndarray, float]:
        """The totals, and the temperature: the last state under the energy balance, else T(t)."""
        return (y[:-1], y[-1]) if energy_balance else (y, temperature(t))

    def rhs(t, y):
        totals, T = unpack(y, t)
        c = composition(totals, T, t)
        if not energy_balance:
            return moieties.T @ model.source_term(c, T)[free]
        q = heat_flow(t, T) if heat_flow is not None else 0.0
        c_dot, T_dot = model.energy_balance_rates(c, T, heat_capacity(t), driven(t), q)
        return np.append(moieties.T @ c_dot[free], T_dot)

    result = solve_ivp(
        rhs,
        t_span,
        np.append(totals_0, T_val) if energy_balance else totals_0,
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
        dense_output=True,
    )

    # Report concentrations and temperatures, not the states the integrator advanced.
    states = result.y
    result["T"] = states[-1].copy() if energy_balance else _temperatures(T_val, result.t)
    result.y = np.zeros((model.n_species, result.t.size))
    for k, t in enumerate(result.t):
        result.y[:, k] = composition(*unpack(states[:, k], t), t)

    if result.sol is not None:
        dense = result.sol

        def sol(t):
            if np.ndim(t) == 0:
                return composition(*unpack(dense(t), t), t)
            return np.column_stack([composition(*unpack(dense(tk), tk), tk) for tk in t])

        result.sol = sol

    return result
