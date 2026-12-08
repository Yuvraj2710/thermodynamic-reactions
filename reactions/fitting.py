"""Fitting model parameters to measurements by least squares."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares

from .solver import ConvergenceError

# Relative step of the central differences, taken of max(1, |value|). An
# equilibrium solve is converged to about 1e-10 and a time course to its rtol,
# which this step turns into an error of about 1e-5 and rtol·1e5 in a
# derivative; the truncation error of central differences stays far below both.
DIFF_STEP = 1e-5


@dataclass
class FitResult:
    """The values that fit the measurements best, and how well the measurements fix them.

    The covariance comes from the Jacobian of the residuals at the best fit, so
    it describes small changes about it. Standard errors are the square roots of
    its diagonal. A value predict does not depend on has an infinite one, and if
    predict depends on some values only through a combination of them, such as
    their sum, no measurement can tell them apart and every one is infinite.
    """

    names: list[str]
    values: dict[str, float]
    standard_errors: dict[str, float]
    covariance: np.ndarray        # (number of values, number of values), in the order of names
    predicted: np.ndarray         # predict at the best fit, in the shape of the measurements
    residuals: np.ndarray         # predicted - measured

    @property
    def correlation(self) -> np.ndarray:
        """Correlation coefficient of each pair of values, in the order of names."""
        scale = np.sqrt(np.diag(self.covariance))
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.covariance / np.outer(scale, scale)


def fit(
    predict: Callable[..., ArrayLike],
    measured: ArrayLike,
    initial: dict[str, float],
    sigma: Optional[ArrayLike] = None,
    bounds: Optional[dict[str, tuple[float, float]]] = None,
    max_evaluations: Optional[int] = None,
) -> FitResult:
    """Fit named values to measurements by least squares.

    predict takes each name in initial as a keyword argument and returns its
    value of every measurement, in the shape of measured. It builds what it
    needs from the values, usually a ReactionModel, and runs the solvers on it:
    equilibrium_pH or titration_curve for pH readings, solve_equilibrium for a
    composition, simulate for a time course. Anything it takes as a number can
    be fitted: a pKa, a reaction enthalpy, a rate constant, a concentration.

    The fit is scipy's trust-region least squares, with the Jacobian from
    central differences of predict. Their steps are relative to max(1, |value|),
    so give each value in units that make it of order one, such as an enthalpy
    in kJ/mol, and fit a constant spanning decades through its logarithm, such
    as a pKa rather than K. A step that makes a solve fail is taken back, and a
    shorter one tried.

    Parameters:
        predict: function of the values, by name, returning the predicted measurements
        measured: the measurements
        initial: starting value of each value to fit, by name
        sigma: standard uncertainty of the measurements, one for all or one
            each. The residuals are weighted by it and the covariance follows
            from it. Without it all weigh the same, and the scatter of the
            residuals about the fit stands in for the uncertainty.
        bounds: (lower, upper) for any of the values, by name
        max_evaluations: most evaluations of predict at new values, not counting
            those of the derivatives (default: 100 per value)

    Returns:
        FitResult with the best values, their standard errors and covariance,
        and the prediction and residuals at the best fit

    Raises:
        ValueError: if initial is empty, an initial value or a measurement is
            not finite, there are fewer measurements than values, the shapes or
            names do not match, sigma is not positive, an initial value lies
            outside its bounds, or predict is not finite at the initial values.
        ConvergenceError: if the fit does not converge within max_evaluations,
            or a solve fails at the initial values.
    """
    names = list(initial)
    x0 = np.array([initial[name] for name in names], dtype=float)
    measured = np.asarray(measured, dtype=float)
    if not names:
        raise ValueError("initial has to name at least one value to fit.")
    if not np.all(np.isfinite(x0)):
        raise ValueError(f"The initial values have to be finite, got {initial}.")
    if not np.all(np.isfinite(measured)):
        raise ValueError("The measurements have to be finite.")
    if measured.size < len(names):
        raise ValueError(
            f"{len(names)} values cannot be fitted to {measured.size} measurements; "
            f"there have to be at least as many measurements as values."
        )

    if sigma is None:
        weight = np.ones_like(measured)
    else:
        weight = np.broadcast_to(np.asarray(sigma, dtype=float), measured.shape)
        if not np.all(np.isfinite(weight) & (weight > 0.0)):
            raise ValueError("sigma has to be positive and finite.")

    lower = np.full(len(names), -np.inf)
    upper = np.full(len(names), np.inf)
    for name, (low, high) in (bounds or {}).items():
        if name not in initial:
            raise ValueError(f"bounds names {name!r}, which is not in initial.")
        k = names.index(name)
        lower[k], upper[k] = low, high
    outside = [name for k, name in enumerate(names) if not lower[k] <= x0[k] <= upper[k]]
    if outside:
        raise ValueError(
            f"The initial value of {', '.join(map(repr, outside))} lies outside its bounds."
        )

    def residuals(x: np.ndarray) -> np.ndarray:
        predicted = np.asarray(predict(**dict(zip(names, x.tolist()))), dtype=float)
        if predicted.shape != measured.shape:
            raise ValueError(
                f"predict returned shape {predicted.shape} for measurements of shape "
                f"{measured.shape}."
            )
        return ((predicted - measured) / weight).ravel()

    start = residuals(x0)
    if not np.all(np.isfinite(start)):
        raise ValueError("predict is not finite at the initial values.")

    def trial(x: np.ndarray) -> np.ndarray:
        if np.array_equal(x, x0):
            return start
        try:
            return residuals(x)
        except ConvergenceError:
            # Not finite: the trust region shrinks and a shorter step is tried.
            return np.full(measured.size, np.nan)

    result = least_squares(
        trial, x0, jac="3-point", diff_step=DIFF_STEP, x_scale="jac",
        bounds=(lower, upper), method="trf", max_nfev=max_evaluations,
    )
    if result.status == 0:
        limit = max_evaluations if max_evaluations is not None else 100 * len(names)
        raise ConvergenceError(
            f"The fit did not converge before reaching max_evaluations ({limit}). Start "
            f"closer to the best values, or bound them to where the model can be solved."
        )

    covariance = _covariance(result.jac)
    if sigma is None:
        dof = measured.size - len(names)
        covariance = covariance * (2.0 * result.cost / dof if dof > 0 else np.nan)
    errors = np.sqrt(np.diag(covariance))

    predicted = measured + weight * result.fun.reshape(measured.shape)
    return FitResult(
        names=names,
        values=dict(zip(names, result.x.tolist())),
        standard_errors=dict(zip(names, errors.tolist())),
        covariance=covariance,
        predicted=predicted,
        residuals=predicted - measured,
    )


def _covariance(jac: np.ndarray) -> np.ndarray:
    """(JᵀJ)⁻¹, infinite where the columns of J do not tell the values apart.

    A value with a column of zeros is not determined, and gets an infinite row
    and column. The other columns are scaled to unit length, so that the units
    of a value do not decide the rank, and if any two of them are parallel to
    within √eps, every value is reported undetermined: differences of two values
    that predict sees only as a sum give columns that agree to rounding error,
    not to eps.
    """
    norms = np.linalg.norm(jac, axis=0)
    used = norms > 0.0
    covariance = np.full((jac.shape[1], jac.shape[1]), np.inf)
    if not np.any(used):
        return covariance
    _, s, vt = np.linalg.svd(jac[:, used] / norms[used], full_matrices=False)
    if s[-1] <= np.sqrt(np.finfo(float).eps) * s[0]:
        return covariance
    covariance[np.ix_(used, used)] = (vt.T / s**2) @ vt / np.outer(norms[used], norms[used])
    return covariance
