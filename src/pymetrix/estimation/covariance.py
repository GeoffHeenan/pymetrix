"""Covariance estimators shared by least-squares methods.

``X`` is the regressor matrix (or the Jacobian of the residuals for NLS),
``u`` the residuals, and ``df_resid`` the residual degrees of freedom after
any absorbed fixed effects.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..errors import SpecificationError


@dataclass(frozen=True)
class Cluster:
    """Cluster-robust covariance by one or two grouping variables or axes."""

    levels: tuple[str, ...]

    def __init__(self, *levels: str):
        if not 1 <= len(levels) <= 2:
            raise SpecificationError("Cluster takes one or two grouping names")
        object.__setattr__(self, "levels", tuple(levels))


def default_hac_lags(n: int) -> int:
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def covariance(
    kind: str | Cluster,
    X: np.ndarray,
    u: np.ndarray,
    df_resid: int,
    *,
    groups: Sequence[np.ndarray] = (),
    hac_lags: int | None = None,
    hac_correction: bool = True,
    leverage: np.ndarray | None = None,
) -> np.ndarray:
    n = len(u)
    bread = np.linalg.inv(X.T @ X)
    if isinstance(kind, Cluster):
        return _cluster(X, u, bread, groups, df_resid)
    if kind == "classic":
        return (u @ u / df_resid) * bread
    scores = X * u[:, None]
    if kind == "white":  # HC1
        return n / df_resid * bread @ (scores.T @ scores) @ bread
    if kind == "hc0":
        return bread @ (scores.T @ scores) @ bread
    if kind in LEVERAGE_KINDS:
        h = hat_values(X, bread) if leverage is None else np.asarray(leverage, dtype=float)
        if np.any(h > 1 - 1e-10):
            raise SpecificationError(f"{kind.upper()} divides by 1 - h_ii, and an observation has leverage 1 (it alone "
                                     "determines a coefficient); use 'hc0' or 'white'")
        scaled = scores * leverage_weights(kind, h)[:, None]
        return bread @ (scaled.T @ scaled) @ bread
    if kind == "hac":  # Newey-West, Bartlett kernel; times n / (n - k) unless hac_correction is False (statsmodels' default)
        lags = default_hac_lags(n) if hac_lags is None else hac_lags
        S = scores.T @ scores
        for lag in range(1, lags + 1):
            gamma = scores[lag:].T @ scores[:-lag]
            S += (1 - lag / (lags + 1)) * (gamma + gamma.T)
        return (n / df_resid if hac_correction else 1.0) * bread @ S @ bread
    raise SpecificationError(f"unknown covariance {kind!r}; use {COVARIANCES} or Cluster(...)")


COVARIANCES = "'classic', 'white' (HC1), 'hc0', 'hc2', 'hc3', 'hc4', 'hc5', 'hac'"
LEVERAGE_KINDS = ("hc2", "hc3", "hc4", "hc5")  # need the hat matrix of a linear least-squares fit
HC5_K = 0.7  # Cribari-Neto, Souza and Vasconcellos (2007), as R's sandwich::vcovHC


def leverage_weights(kind: str, h: np.ndarray) -> np.ndarray:
    """The factor each score is multiplied by (the square root of the weight on u_i^2), from the leverages ``h``.

    HC2: u_i^2 / (1 - h_ii); HC3: / (1 - h_ii)^2 (MacKinnon and White 1985); HC4: / (1 - h_ii)^d_i with
    d_i = min(4, h_ii / mean(h)) (Cribari-Neto 2004); HC5: / (1 - h_ii)^(a_i / 2) with
    a_i = min(h_ii / mean(h), max(4, 0.7 max(h) / mean(h))) (Cribari-Neto, Souza and Vasconcellos 2007). h / mean(h)
    is n h_ii / k, k the number of coefficients (fixed effects included), as R's sandwich::vcovHC.
    """
    one = 1 - h
    if kind == "hc2":
        return 1 / np.sqrt(one)
    if kind == "hc3":
        return 1 / one
    ratio = h / h.mean()
    if kind == "hc4":
        power = np.minimum(4.0, ratio)
    else:  # hc5
        power = np.minimum(ratio, max(4.0, HC5_K * ratio.max())) / 2
    return one ** (-power / 2)


def fixed_effect_leverage(codes: Sequence[np.ndarray], limit: int = 5000) -> np.ndarray:
    """The leverages of the fe() dummies alone: the diagonal of D (D'D)^+ D', D the dummies of every fe() term.

    The leverage of the full regression (regressors and dummies) is this plus the hat values of the demeaned
    regressors, since the projection on [D, X] is the projection on D plus that on X with D partialled out. One fe()
    term: 1 / n_g, exactly. Several: from the sparse dummy matrix's cross-product, inverted (pseudo-inverse, so
    disconnected levels are allowed) when it has no more than ``limit`` levels in all; more are refused.
    """
    from scipy import sparse

    codes = [np.asarray(c, dtype=np.int64) for c in codes]
    if len(codes) == 1:
        return 1.0 / np.bincount(codes[0])[codes[0]]
    sizes = [int(c.max()) + 1 for c in codes]
    if sum(sizes) > limit:
        raise SpecificationError(f"HC2 to HC5 with several fe() terms need the leverage of {sum(sizes)} fixed-effect "
                                 f"levels, more than {limit}; use 'hc0', 'white' or clustered errors, or put the "
                                 "smaller effects in as C() dummies")
    offsets = np.cumsum([0, *sizes[:-1]])
    n = len(codes[0])
    cols = np.concatenate([c + o for c, o in zip(codes, offsets)])
    rows = np.tile(np.arange(n), len(codes))
    D = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(n, sum(sizes)))
    A = np.linalg.pinv((D.T @ D).toarray(), hermitian=True)
    h = np.zeros(n)
    for a, oa in zip(codes, offsets):
        for b, ob in zip(codes, offsets):
            h += A[a + oa, b + ob]
    return h


def hat_values(X: np.ndarray, bread: np.ndarray | None = None) -> np.ndarray:
    """The leverages h_ii: the diagonal of X (X'X)^-1 X' (``bread``: (X'X)^-1, or the restricted fit's M (X'X)^-1)."""
    bread = np.linalg.inv(X.T @ X) if bread is None else bread
    return np.einsum("ij,jk,ik->i", X, bread, X)


def check_leverage_kind(kind: object, what: str) -> None:
    """HC2 and HC3 are defined for linear least squares, where the hat matrix exists: refuse them elsewhere."""
    if isinstance(kind, str) and kind in LEVERAGE_KINDS:
        raise SpecificationError(f"{kind.upper()} uses the leverages of a linear least-squares fit and is not available "
                                 f"for {what}; use 'hc0' or 'white'")


def _cluster(X: np.ndarray, u: np.ndarray, bread: np.ndarray, groups: Sequence[np.ndarray], df_resid: int) -> np.ndarray:
    n = len(u)
    k_eff = n - df_resid

    def one(values: np.ndarray) -> np.ndarray:
        codes = pd.factorize(values)[0]
        G = codes.max() + 1
        sums = np.zeros((G, X.shape[1]))
        np.add.at(sums, codes, X * u[:, None])
        c = G / (G - 1) * (n - 1) / (n - k_eff)
        return c * bread @ (sums.T @ sums) @ bread

    if len(groups) == 1:
        return one(groups[0])
    a, b = (pd.Series(g).astype(str).to_numpy() for g in groups)
    both = np.char.add(np.char.add(a.astype(str), "|"), b.astype(str))
    return one(a) + one(b) - one(both)
