"""Numerical derivatives for likelihoods without analytic derivatives."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..errors import SpecificationError

_EPS = np.finfo(float).eps


def _steps(x: np.ndarray, power: float) -> np.ndarray:
    return _EPS**power * np.maximum(np.abs(x), 0.1)


def hessian(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    """Central-difference Hessian of a scalar function.

    A diagonal entry's two middle points, x + h - h and x - h + h, are evaluated as f(x) once for all of them where
    they are exactly x in floating point (usually, not always): the same values, 2k - 1 fewer evaluations."""
    x = np.asarray(x, dtype=float)
    k = len(x)
    h = _steps(x, 1 / 4)
    H = np.zeros((k, k))
    at_x: list[float] = []  # f(x), evaluated when first needed

    def f_at(point: np.ndarray) -> float:
        if not np.array_equal(point, x):
            return f(point)
        if not at_x:
            at_x.append(f(x))
        return at_x[0]

    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            middle = f_at if i == j else f
            H[i, j] = H[j, i] = (f(x + ei + ej) - middle(x + ei - ej) - middle(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def _second_differences(f: Callable[[np.ndarray], float], x: np.ndarray, h: np.ndarray) -> np.ndarray:
    k = len(x)
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.zeros(k), np.zeros(k)
            ei[i], ej[j] = h[i], h[j]
            H[i, j] = H[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h[i] * h[j])
    return H


def hessian_scaled(f: Callable[[np.ndarray], float], x: np.ndarray, change: float = 0.3) -> np.ndarray:
    """Central-difference Hessian with each step set by the curvature, not by the size of the parameter: h_i is
    chosen so that moving x_i by it changes f by about ``change`` (from a pilot of the diagonal), and two step sizes
    are combined by Richardson extrapolation. ``hessian``'s steps, eps^(1/4) max(|x_i|, 0.1), suit a parameter whose
    size says how fast f curves in it; a coefficient on a regressor in the tens or thousands, or a log likelihood
    summed over many observations, breaks that, and its rounding errors then move standard errors at 1e-6 to 1e-5.
    Against an exact Hessian (a multinomial logit on 27,000 observations) this one is within 1e-8."""
    x = np.asarray(x, dtype=float)
    k = len(x)
    h0 = _steps(x, 1 / 4)
    f0 = f(x)
    curvature = np.empty(k)
    for i in range(k):
        e = np.zeros(k)
        e[i] = h0[i]
        curvature[i] = abs(f(x + e) - 2 * f0 + f(x - e)) / h0[i] ** 2
    if not np.all(np.isfinite(curvature)) or np.any(curvature == 0):
        return hessian(f, x)  # flat or undefined in some direction: the plain steps (the caller reports singularity)
    h = np.sqrt(change / curvature)
    coarse, fine = _second_differences(f, x, h), _second_differences(f, x, h / 2)
    return (4 * fine - coarse) / 3


def jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    """Central-difference Jacobian of a vector function: rows are observations."""
    x = np.asarray(x, dtype=float)
    h = _steps(x, 1 / 3)
    cols = []
    for i in range(len(x)):
        e = np.zeros(len(x))
        e[i] = h[i]
        cols.append((f(x + e) - f(x - e)) / (2 * h[i]))
    return np.column_stack(cols)


def jacobian_scaled(g: Callable[[np.ndarray], np.ndarray], x: np.ndarray, curvature: np.ndarray,
                    change: float = 1e-4) -> np.ndarray:
    """The Hessian of a function from its analytic gradient ``g``: central differences of ``g``, symmetrised, with
    each step set by an estimate of the curvature in that parameter, h_i = sqrt(change / curvature_i) (at a maximum,
    the diagonal of the scores' outer product serves), at h and h/2 combined by Richardson extrapolation.
    ``jacobian``'s steps, eps^(1/3) max(|x_i|, 0.1), suit neither a coefficient on a regressor in the thousands nor a
    large sample (an error near 5e-7 in standard errors); these are accurate to about 1e-10. Falls back to
    ``jacobian`` where a curvature is zero or not finite."""
    x = np.asarray(x, dtype=float)
    curvature = np.asarray(curvature, dtype=float)
    if not np.all(np.isfinite(curvature)) or np.any(curvature <= 0):
        H = jacobian(g, x)
    else:
        def central(h: np.ndarray) -> np.ndarray:
            cols = []
            for i in range(len(x)):
                e = np.zeros(len(x))
                e[i] = h[i]
                cols.append((g(x + e) - g(x - e)) / (2 * h[i]))
            return np.column_stack(cols)

        h = np.sqrt(change / curvature)
        H = (4 * central(h / 2) - central(h)) / 3
    return (H + H.T) / 2


def ml_covariance(kind: str, loglike: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    """``classic``: inverse observed information. ``white``: sandwich (quasi-ML)."""
    H = hessian(lambda p: float(np.sum(loglike(p))), x)
    inv_info = np.linalg.inv(-H)
    if kind == "classic":
        return inv_info
    if kind == "white":
        S = jacobian(loglike, x)
        return inv_info @ (S.T @ S) @ inv_info
    raise SpecificationError(f"cov must be 'classic' or 'white' for this model, not {kind!r}")
