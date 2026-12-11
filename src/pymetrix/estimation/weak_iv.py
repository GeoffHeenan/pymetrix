"""Weak-instrument diagnostics shared by the instrumental-variables estimators: the Cragg-Donald Wald F, the
Kleibergen-Paap rk Wald F, Stock and Yogo's critical values, and the criterion each fit's weak-instrument caution uses.

With the endogenous regressors X (n x m) and the excluded instruments Z (n x k) partialled on the included exogenous
ones W (n x c), and L = k + c (plus any absorbed fixed effects) instruments in all:

- Cragg-Donald (1993) Wald F: (n - L) / k times the smallest eigenvalue of (X'M X)^-1 X'P X, P the projection on Z
  and M = I - P. With one endogenous regressor it is the first-stage F of the excluded instruments. It assumes
  homoskedastic, serially uncorrelated errors and is the statistic Stock and Yogo's critical values are for.
- Kleibergen-Paap (2006) rk Wald F: the rank statistic of the first-stage coefficients with a covariance of the
  scores vec(Z'V) (V the first-stage residuals) of the kind the fit uses: heteroskedasticity-robust, HAC (Bartlett,
  the fit's lags) or clustered (one level). The Wald statistic W gives F = W (n - L) / (n k), clustered
  W (n - L) (G - 1) / ((n - 1) G k) with G clusters: the definitions of Baum, Schaffer and Stillman's ivreg2 and of
  linearmodels' ``kleibergen_paap_f``. Under homoskedasticity it is the Cragg-Donald F.
- Stock and Yogo (2005) critical values, for the Cragg-Donald F at a 5% test: the largest size of a nominal 5% Wald
  test on the coefficients that weak instruments may cause (maximal size 10%, 15%, 20% or 25%; 2SLS and LIML, one or
  two endogenous regressors, 1 to 30 instruments), and the largest bias relative to OLS (5%, 10%, 20% or 30%; 2SLS,
  one to three endogenous regressors, at least m + 2 instruments). They are derived for i.i.d. errors: compared
  with the Kleibergen-Paap F under robust or clustered errors, as is common practice, they are only indicative.
- Montiel Olea and Pflueger's (2013) effective F (``estimation.methods._effective_first_stage``) is the statistic for
  one endogenous regressor under robust, HAC or clustered errors; 23.1 is its conservative critical value.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

STAIGER_STOCK = 10.0  # Staiger and Stock's (1997) rule of thumb for the first-stage F: one endogenous regressor, homoskedastic errors
MONTIEL_OLEA_PFLUEGER = 23.1  # the effective F's critical value: 5% test, worst-case bias 10% of the benchmark, K_eff = 1 (conservative)

SIZE_LEVELS = ("10%", "15%", "20%", "25%")  # maximal size of a nominal 5% Wald test
BIAS_LEVELS = ("5%", "10%", "20%", "30%")  # maximal bias relative to OLS

# Stock and Yogo (2005), Tables 5.1 (2SLS relative bias), 5.2 (2SLS size) and 5.4 (LIML size): by the number of
# endogenous regressors, then of excluded instruments, the critical values of the Cragg-Donald F for each level.
_SIZE_2SLS: dict[int, dict[int, tuple[float, float, float, float]]] = {
    1: {1: (16.38, 8.96, 6.66, 5.53), 2: (19.93, 11.59, 8.75, 7.25), 3: (22.30, 12.83, 9.54, 7.80),
        4: (24.58, 13.96, 10.26, 8.31), 5: (26.87, 15.09, 10.98, 8.84), 6: (29.18, 16.23, 11.72, 9.38),
        7: (31.50, 17.38, 12.48, 9.93), 8: (33.84, 18.54, 13.24, 10.50), 9: (36.19, 19.71, 14.01, 11.07),
        10: (38.54, 20.88, 14.78, 11.65), 11: (40.90, 22.06, 15.56, 12.23), 12: (43.27, 23.24, 16.35, 12.82),
        13: (45.64, 24.42, 17.14, 13.41), 14: (48.01, 25.61, 17.93, 14.00), 15: (50.39, 26.80, 18.72, 14.60),
        16: (52.77, 27.99, 19.51, 15.19), 17: (55.15, 29.19, 20.31, 15.79), 18: (57.53, 30.38, 21.10, 16.39),
        19: (59.92, 31.58, 21.90, 16.99), 20: (62.30, 32.77, 22.70, 17.60), 21: (64.69, 33.97, 23.50, 18.20),
        22: (67.07, 35.17, 24.30, 18.80), 23: (69.46, 36.37, 25.10, 19.41), 24: (71.85, 37.57, 25.90, 20.01),
        25: (74.24, 38.77, 26.71, 20.61), 26: (76.62, 39.97, 27.51, 21.22), 27: (79.01, 41.17, 28.31, 21.83),
        28: (81.40, 42.37, 29.12, 22.43), 29: (83.79, 43.57, 29.92, 23.04), 30: (86.17, 44.78, 30.72, 23.65)},
    2: {2: (7.03, 4.58, 3.95, 3.63), 3: (13.43, 8.18, 6.40, 5.45), 4: (16.87, 9.93, 7.54, 6.28),
        5: (19.45, 11.22, 8.38, 6.89), 6: (21.68, 12.33, 9.10, 7.42), 7: (23.72, 13.34, 9.77, 7.91),
        8: (25.64, 14.31, 10.41, 8.39), 9: (27.51, 15.24, 11.03, 8.85), 10: (29.32, 16.16, 11.65, 9.31),
        11: (31.11, 17.06, 12.25, 9.77), 12: (32.88, 17.95, 12.86, 10.22), 13: (34.62, 18.84, 13.45, 10.68),
        14: (36.36, 19.72, 14.05, 11.13), 15: (38.08, 20.60, 14.65, 11.58), 16: (39.80, 21.48, 15.24, 12.03),
        17: (41.51, 22.35, 15.83, 12.49), 18: (43.22, 23.22, 16.42, 12.94), 19: (44.92, 24.09, 17.02, 13.39),
        20: (46.62, 24.96, 17.61, 13.84), 21: (48.31, 25.82, 18.20, 14.29), 22: (50.01, 26.69, 18.79, 14.74),
        23: (51.70, 27.56, 19.38, 15.19), 24: (53.39, 28.42, 19.97, 15.64), 25: (55.07, 29.29, 20.56, 16.10),
        26: (56.76, 30.15, 21.15, 16.55), 27: (58.45, 31.02, 21.74, 17.00), 28: (60.13, 31.88, 22.33, 17.45),
        29: (61.82, 32.74, 22.92, 17.90), 30: (63.51, 33.61, 23.51, 18.35)},
}
_SIZE_LIML: dict[int, dict[int, tuple[float, float, float, float]]] = {
    1: {1: (16.38, 8.96, 6.66, 5.53), 2: (8.68, 5.33, 4.42, 3.92), 3: (6.46, 4.36, 3.69, 3.32),
        4: (5.44, 3.87, 3.30, 2.98), 5: (4.84, 3.56, 3.05, 2.77), 6: (4.45, 3.34, 2.87, 2.61),
        7: (4.18, 3.18, 2.73, 2.49), 8: (3.97, 3.04, 2.63, 2.39), 9: (3.81, 2.93, 2.54, 2.32),
        10: (3.68, 2.84, 2.46, 2.25), 11: (3.58, 2.76, 2.40, 2.19), 12: (3.50, 2.69, 2.34, 2.14),
        13: (3.42, 2.63, 2.29, 2.10), 14: (3.36, 2.57, 2.25, 2.06), 15: (3.31, 2.52, 2.21, 2.03),
        16: (3.27, 2.48, 2.18, 2.00), 17: (3.24, 2.44, 2.14, 1.97), 18: (3.20, 2.41, 2.11, 1.94),
        19: (3.18, 2.37, 2.09, 1.92), 20: (3.21, 2.34, 2.06, 1.90), 21: (3.39, 2.32, 2.04, 1.88),
        22: (3.57, 2.29, 2.02, 1.86), 23: (3.68, 2.27, 2.00, 1.84), 24: (3.75, 2.25, 1.98, 1.83),
        25: (3.79, 2.24, 1.96, 1.81), 26: (3.82, 2.22, 1.95, 1.80), 27: (3.85, 2.21, 1.93, 1.78),
        28: (3.86, 2.20, 1.92, 1.77), 29: (3.87, 2.19, 1.90, 1.76), 30: (3.88, 2.18, 1.89, 1.75)},
    2: {2: (7.03, 4.58, 3.95, 3.63), 3: (5.44, 3.81, 3.32, 3.09), 4: (4.72, 3.39, 2.99, 2.79),
        5: (4.32, 3.13, 2.78, 2.60), 6: (4.06, 2.95, 2.63, 2.46), 7: (3.90, 2.83, 2.52, 2.35),
        8: (3.78, 2.73, 2.43, 2.27), 9: (3.70, 2.66, 2.36, 2.20), 10: (3.64, 2.60, 2.30, 2.14),
        11: (3.60, 2.55, 2.25, 2.09), 12: (3.58, 2.52, 2.21, 2.05), 13: (3.56, 2.48, 2.17, 2.02),
        14: (3.55, 2.46, 2.14, 1.99), 15: (3.54, 2.44, 2.11, 1.96), 16: (3.55, 2.42, 2.09, 1.93),
        17: (3.55, 2.41, 2.07, 1.91), 18: (3.56, 2.40, 2.05, 1.89), 19: (3.57, 2.39, 2.03, 1.87),
        20: (3.58, 2.38, 2.02, 1.86), 21: (3.59, 2.38, 2.01, 1.84), 22: (3.60, 2.37, 1.99, 1.83),
        23: (3.62, 2.37, 1.98, 1.81), 24: (3.64, 2.37, 1.98, 1.80), 25: (3.65, 2.37, 1.97, 1.79),
        26: (3.67, 2.38, 1.96, 1.78), 27: (3.74, 2.38, 1.96, 1.77), 28: (3.87, 2.38, 1.95, 1.77),
        29: (4.02, 2.39, 1.95, 1.76), 30: (4.12, 2.39, 1.95, 1.75)},
}
_BIAS_2SLS: dict[int, dict[int, tuple[float, float, float, float]]] = {
    1: {3: (13.91, 9.08, 6.46, 5.39), 4: (16.85, 10.27, 6.71, 5.34), 5: (18.37, 10.83, 6.77, 5.25),
        6: (19.28, 11.12, 6.76, 5.15), 7: (19.86, 11.29, 6.73, 5.07), 8: (20.25, 11.39, 6.69, 4.99),
        9: (20.53, 11.46, 6.65, 4.92), 10: (20.74, 11.49, 6.61, 4.86), 11: (20.90, 11.51, 6.56, 4.80),
        12: (21.01, 11.52, 6.53, 4.75), 13: (21.10, 11.52, 6.49, 4.71), 14: (21.18, 11.52, 6.45, 4.67),
        15: (21.23, 11.51, 6.42, 4.63), 16: (21.28, 11.50, 6.39, 4.59), 17: (21.31, 11.49, 6.36, 4.56),
        18: (21.34, 11.48, 6.33, 4.53), 19: (21.36, 11.46, 6.31, 4.51), 20: (21.38, 11.45, 6.28, 4.48),
        21: (21.39, 11.44, 6.26, 4.46), 22: (21.40, 11.42, 6.24, 4.43), 23: (21.41, 11.41, 6.22, 4.41),
        24: (21.41, 11.40, 6.20, 4.39), 25: (21.42, 11.38, 6.18, 4.37), 26: (21.42, 11.37, 6.16, 4.35),
        27: (21.42, 11.36, 6.14, 4.34), 28: (21.42, 11.34, 6.13, 4.32), 29: (21.42, 11.33, 6.11, 4.31),
        30: (21.42, 11.32, 6.09, 4.29)},
    2: {4: (11.04, 7.56, 5.57, 4.73), 5: (13.97, 8.78, 5.91, 4.79), 6: (15.72, 9.48, 6.08, 4.78),
        7: (16.88, 9.92, 6.16, 4.76), 8: (17.70, 10.22, 6.20, 4.73), 9: (18.30, 10.43, 6.22, 4.69),
        10: (18.76, 10.58, 6.23, 4.66), 11: (19.12, 10.69, 6.23, 4.62), 12: (19.40, 10.78, 6.22, 4.59),
        13: (19.64, 10.84, 6.21, 4.56), 14: (19.83, 10.89, 6.20, 4.53), 15: (19.98, 10.93, 6.19, 4.50),
        16: (20.12, 10.96, 6.17, 4.48), 17: (20.23, 10.99, 6.16, 4.45), 18: (20.33, 11.00, 6.14, 4.43),
        19: (20.41, 11.02, 6.13, 4.41), 20: (20.48, 11.03, 6.11, 4.39), 21: (20.54, 11.04, 6.10, 4.37),
        22: (20.60, 11.05, 6.08, 4.35), 23: (20.65, 11.05, 6.07, 4.33), 24: (20.69, 11.05, 6.06, 4.32),
        25: (20.73, 11.06, 6.05, 4.30), 26: (20.76, 11.06, 6.03, 4.29), 27: (20.79, 11.06, 6.02, 4.27),
        28: (20.82, 11.05, 6.01, 4.26), 29: (20.84, 11.05, 6.00, 4.24), 30: (20.86, 11.05, 5.99, 4.23)},
    3: {5: (9.53, 6.61, 4.99, 4.30), 6: (12.20, 7.77, 5.35, 4.40), 7: (13.95, 8.50, 5.56, 4.44),
        8: (15.18, 9.01, 5.69, 4.46), 9: (16.10, 9.37, 5.78, 4.46), 10: (16.80, 9.64, 5.83, 4.45),
        11: (17.35, 9.85, 5.87, 4.44), 12: (17.80, 10.01, 5.90, 4.42), 13: (18.17, 10.14, 5.92, 4.41),
        14: (18.47, 10.25, 5.93, 4.39), 15: (18.73, 10.33, 5.94, 4.37), 16: (18.94, 10.41, 5.94, 4.36),
        17: (19.13, 10.47, 5.94, 4.34), 18: (19.29, 10.52, 5.94, 4.32), 19: (19.44, 10.56, 5.94, 4.31),
        20: (19.56, 10.60, 5.93, 4.29), 21: (19.67, 10.63, 5.93, 4.28), 22: (19.77, 10.65, 5.92, 4.27),
        23: (19.86, 10.68, 5.92, 4.25), 24: (19.94, 10.70, 5.91, 4.24), 25: (20.01, 10.71, 5.90, 4.23),
        26: (20.07, 10.73, 5.90, 4.21), 27: (20.13, 10.74, 5.89, 4.20), 28: (20.18, 10.75, 5.88, 4.19),
        29: (20.23, 10.76, 5.88, 4.18), 30: (20.27, 10.77, 5.87, 4.17)},
}


def stock_yogo(endogenous: int, instruments: int, estimator: str = "2SLS") -> dict[str, Any]:
    """Stock and Yogo's critical values for ``endogenous`` regressors and ``instruments`` excluded instruments:
    ``{"estimator", "size": {"10%": ...} or None, "bias": {"5%": ...} or None}``. ``estimator`` "LIML" takes the LIML
    size table (LIML has no bias table here); anything else the 2SLS ones. None where the tables do not reach."""
    liml = str(estimator).upper() == "LIML"
    size = (_SIZE_LIML if liml else _SIZE_2SLS).get(int(endogenous), {}).get(int(instruments))
    bias = None if liml else _BIAS_2SLS.get(int(endogenous), {}).get(int(instruments))
    return {"estimator": "LIML" if liml else "2SLS",
            "size": dict(zip(SIZE_LEVELS, size)) if size else None,
            "bias": dict(zip(BIAS_LEVELS, bias)) if bias else None}


def _partialled(a: np.ndarray, W: np.ndarray) -> np.ndarray:
    return a - W @ np.linalg.lstsq(W, a, rcond=None)[0] if W.shape[1] else a


def _canonical(x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, ...] | None:
    """Theta = Qzz^-1/2' Qzx Qxx^-1/2 (Cholesky square roots) and its SVD, for partialled x (n x m) and z (n x k);
    None when x or z is collinear or z predicts x exactly."""
    n, k = z.shape
    m = x.shape[1]
    if k < m or np.linalg.matrix_rank(x) < m or np.linalg.matrix_rank(z) < k:
        return None
    qzz, qxx, qzx = z.T @ z / n, x.T @ x / n, z.T @ x / n
    try:
        izz = np.linalg.inv(np.linalg.cholesky(qzz).T)  # upper-triangular R with R'R = Q, inverted
        ixx = np.linalg.inv(np.linalg.cholesky(qxx).T)
    except np.linalg.LinAlgError:
        return None
    theta = izz.T @ qzx @ ixx
    u, s, vt = np.linalg.svd(theta, full_matrices=True)
    if 1.0 - float(s[-1]) ** 2 <= 1e-12:
        return None
    return theta, u, s, vt.T, izz, ixx


def cragg_donald_f(x: np.ndarray, z: np.ndarray, w: np.ndarray, absorbed: int = 0) -> float:
    """The Cragg-Donald Wald F of the endogenous regressors ``x`` (n x m) on the excluded instruments ``z`` (n x k),
    the included exogenous regressors ``w`` (n x c, the constant among them) partialled out; ``absorbed`` fixed
    effects already swept from all three count against the degrees of freedom. NaN when not defined."""
    x, z, w = (np.atleast_2d(np.asarray(a, float).T).T for a in (x, z, w))
    n, k = z.shape
    found = _canonical(_partialled(x, w), _partialled(z, w))
    if found is None:
        return float("nan")
    r2 = float(found[2][-1]) ** 2
    return float((n - k - w.shape[1] - absorbed) * r2 / (1 - r2) / k)


def kleibergen_paap_f(x: np.ndarray, z: np.ndarray, w: np.ndarray, cov: Any, *, groups: Sequence[np.ndarray] = (),
                      hac_lags: int | None = None, positions: np.ndarray | None = None, absorbed: int = 0) -> float | None:
    """The Kleibergen-Paap rk Wald F of ``x`` on ``z`` given ``w`` (as ``cragg_donald_f``) with the scores' covariance
    of the kind ``cov`` names: "white", "hc0" ... "hc5" or "robust" (heteroskedasticity-robust), "hac" (Bartlett,
    ``hac_lags`` lags in calendar periods: ``positions``), or a one-level ``Cluster`` (``groups``). None for a classic
    covariance (it is then the Cragg-Donald F), two-way clustering, or where it is not defined."""
    from .covariance import Cluster, bartlett_meat, hac_lag_choice

    x, z, w = (np.atleast_2d(np.asarray(a, float).T).T for a in (x, z, w))
    n, k = z.shape
    m = x.shape[1]
    if isinstance(cov, Cluster):
        if len(cov.levels) != 1 or len(groups) != 1:
            return None
        family = "cluster"
    elif cov == "classic":
        return None
    else:
        family = "hac" if cov == "hac" else "robust"
    xp, zp = _partialled(x, w), _partialled(z, w)
    found = _canonical(xp, zp)
    if found is None:
        return None
    theta, u, _, v, izz, ixx = found
    resid = xp - zp @ np.linalg.lstsq(zp, xp, rcond=None)[0]
    scores = np.column_stack([resid[:, [j]] * zp for j in range(m)])  # vec(Z'V): by endogenous regressor, then instrument
    codes = None
    if family == "robust":
        meat = scores.T @ scores / n
    elif family == "hac":
        meat = bartlett_meat(scores, hac_lag_choice(hac_lags, n, positions), positions) / n
    else:
        import pandas as pd

        codes = pd.factorize(np.asarray(groups[0], dtype=object))[0]
        if codes.min() < 0 or codes.max() < 1:
            return None
        sums = np.zeros((codes.max() + 1, scores.shape[1]))
        np.add.at(sums, codes, scores)
        meat = sums.T @ sums / n
    transform = np.kron(ixx.T, izz.T)
    var_theta = transform @ meat @ transform.T  # the covariance of vec(Theta), times n
    left, right = u[:, m - 1:], v[:, m - 1:]
    select = np.kron(right.T, left.T)
    lam = select @ theta.ravel(order="F")
    var_lam = select @ var_theta @ select.T
    var_lam = (var_lam + var_lam.T) / 2
    values, vectors = np.linalg.eigh(var_lam)
    positive = values > values.max() * np.finfo(float).eps * len(values)
    if not positive.any():
        return None
    coef = vectors[:, positive].T @ lam
    wald = n * float((coef**2 / values[positive]).sum())
    dof = n - k - w.shape[1] - absorbed
    if codes is not None:
        G = int(codes.max()) + 1
        return float(wald * dof * (G - 1) / (G * (n - 1)) / k)
    return float(wald * dof / n / k)


def diagnostics(x: np.ndarray, z: np.ndarray, w: np.ndarray, cov: Any, *, estimator: str = "2SLS",
                groups: Sequence[np.ndarray] = (), hac_lags: int | None = None, positions: np.ndarray | None = None,
                absorbed: int = 0) -> dict[str, Any]:
    """A fit's weak-instrument diagnostics, for its ``extra``: ``cragg_donald_F``, ``kleibergen_paap_F`` (robust, HAC
    or one-level clustered covariances), and ``stock_yogo`` (``stock_yogo``'s critical values for the design)."""
    x = np.atleast_2d(np.asarray(x, float).T).T
    z = np.atleast_2d(np.asarray(z, float).T).T
    out: dict[str, Any] = {}
    cd = cragg_donald_f(x, z, w, absorbed)
    if np.isfinite(cd):
        out["cragg_donald_F"] = cd
    try:
        kp = kleibergen_paap_f(x, z, w, cov, groups=groups, hac_lags=hac_lags, positions=positions, absorbed=absorbed)
    except (np.linalg.LinAlgError, ValueError):
        kp = None
    if kp is not None and np.isfinite(kp):
        out["kleibergen_paap_F"] = kp
    out["stock_yogo"] = {**stock_yogo(x.shape[1], z.shape[1], estimator), "endogenous": int(x.shape[1]),
                         "instruments": int(z.shape[1])}
    return out


def threshold(stock_yogo_values: dict[str, Any] | None) -> tuple[float, str]:
    """The critical value a weak-instrument caution compares the Cragg-Donald (or Kleibergen-Paap) F with, and how to
    say it: Stock and Yogo's 10% maximal size where tabulated, else their 10% maximal relative bias, else Staiger and
    Stock's rule of thumb of 10."""
    sy = stock_yogo_values or {}
    est = sy.get("estimator", "2SLS")
    if sy.get("size"):
        return float(sy["size"]["10%"]), (f"the Stock-Yogo critical value for 10% maximal {est} size (a nominal 5% "
                                          "test that may reject up to 10% of the time)")
    if sy.get("bias"):
        return float(sy["bias"]["10%"]), "the Stock-Yogo critical value for a 2SLS bias of at most 10% of OLS's"
    return STAIGER_STOCK, "the Staiger-Stock rule of thumb, as Stock-Yogo values are not tabulated for this design"


def stock_yogo_notes(stock_yogo_values: dict[str, Any] | None) -> list[str]:
    """Summary lines giving Stock and Yogo's critical values for a fit, as "Stock-Yogo critical values (...): ..."."""
    sy = stock_yogo_values or {}
    out = []
    if sy.get("size"):
        out.append(f"Stock-Yogo critical values ({sy.get('estimator', '2SLS')} maximal size 10%/15%/20%/25%): "
                   + " / ".join(f"{v:.2f}" for v in sy["size"].values()))
    if sy.get("bias"):
        out.append("Stock-Yogo critical values (2SLS relative bias 5%/10%/20%/30%): "
                   + " / ".join(f"{v:.2f}" for v in sy["bias"].values()))
    return out


def statistics(extra: dict[str, Any]) -> dict[str, float]:
    """The diagnostics that go in a fit's statistics (its Statistics table and ``Results.stats``): ``cragg_donald_f``,
    ``kleibergen_paap_f`` and, with one endogenous regressor, ``effective_f``."""
    out = {}
    if extra.get("cragg_donald_F") is not None:
        out["cragg_donald_f"] = float(extra["cragg_donald_F"])
    if extra.get("kleibergen_paap_F") is not None:
        out["kleibergen_paap_f"] = float(extra["kleibergen_paap_F"])
    effective = dict(extra.get("effective_first_stage_F", None) or {})
    if len(effective) == 1:
        out["effective_f"] = float(next(iter(effective.values())))
    return out


def from_design(d: Any, endog: Sequence[str], method: Any, data: Any, estimator: str = "2SLS") -> dict[str, Any]:
    """``diagnostics`` for a linear design ``d`` (``estimation.design.linear_design``, with instruments) whose
    regressors ``endog`` are instrumented, under ``method``'s covariance (``cov``, ``hac_lags``), plus Montiel Olea and
    Pflueger's effective F (``effective_first_stage_F``) with one endogenous regressor and a robust, HAC or clustered
    covariance. Weighted designs are weighted (each row times the square root of its weight)."""
    from .covariance import hac_positions
    from .design import cov_groups
    from .methods import _effective_first_stage

    n = len(d.y)
    sw = np.sqrt(np.asarray(d.w, float)) if d.w is not None else np.ones(n)
    X, Z = d.X * sw[:, None], d.Z * sw[:, None]
    idx = [list(d.names).index(e) for e in endog]
    W = X[:, [j for j in range(X.shape[1]) if j not in idx]]
    cov = getattr(method, "cov", "classic")
    groups = cov_groups(cov, data, d.index)
    positions = hac_positions(method, d.index)
    hac_lags = getattr(method, "hac_lags", None)
    out = diagnostics(X[:, idx], Z, W, cov, estimator=estimator, groups=groups, hac_lags=hac_lags, positions=positions,
                      absorbed=getattr(d, "absorbed", 0))
    if not (isinstance(cov, str) and cov == "classic") and len(idx) == 1:
        options = {"groups": groups, "hac_lags": hac_lags, "hac_correction": getattr(method, "hac_correction", True),
                   "positions": positions}
        found = _effective_first_stage(cov, X[:, idx[0]], W, Z, n - Z.shape[1] - W.shape[1] - getattr(d, "absorbed", 0), options)
        if found is not None:
            out["effective_first_stage_F"] = {d.names[idx[0]]: found}
    return out


def first_stage_f(x: np.ndarray, z: np.ndarray, w: np.ndarray, absorbed: int = 0) -> np.ndarray:
    """Each column of ``x``'s classic partial F of the excluded instruments ``z`` given ``w``."""
    x = np.atleast_2d(np.asarray(x, float).T).T
    n, k = z.shape
    full = np.column_stack([w, z])
    e_u = x - full @ np.linalg.lstsq(full, x, rcond=None)[0]
    e_r = _partialled(x, w)
    ssr_u, ssr_r = (e_u**2).sum(axis=0), (e_r**2).sum(axis=0)
    return ((ssr_r - ssr_u) / k) / (ssr_u / (n - full.shape[1] - absorbed))


def split_instruments(X: np.ndarray, names: Sequence[str], Z: np.ndarray, z_names: Sequence[str]) -> tuple[list[int], list[int], list[int]] | None:
    """For GMM, which lists every instrument: the regressors (columns of ``X``) that are not instruments (the
    endogenous ones), those that are (the same column in ``Z``), and the instruments that are not regressors (the
    excluded ones), as column positions; None when no regressor is endogenous or there are too few excluded ones."""
    scale = np.maximum(np.abs(X).max(axis=0), 1.0)
    own = []
    for j in range(X.shape[1]):
        hit = [i for i in range(Z.shape[1]) if np.allclose(X[:, j], Z[:, i], rtol=1e-12, atol=1e-12 * scale[j])]
        own.append(hit[0] if hit else None)
    endog = [j for j, i in enumerate(own) if i is None]
    exog = [j for j, i in enumerate(own) if i is not None]
    excluded = [i for i in range(Z.shape[1]) if i not in own]
    if not endog or len(excluded) < len(endog):
        return None
    return endog, exog, excluded
