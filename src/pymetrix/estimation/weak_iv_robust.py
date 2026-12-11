"""Inference on the coefficient of one endogenous regressor that stays valid however weak the instruments: the
Anderson-Rubin test and confidence set, with any of the fit's covariances, and Moreira's conditional likelihood ratio
(CLR) test and set, under homoskedastic errors. Both sets are found without a grid.

With the outcome y, the endogenous regressor x, the k excluded instruments Z and the included exogenous regressors W
(n x c), regress y - b x on [W, Z]. The instruments' coefficients are g(b) = g_y - b g_x and, as every covariance here
(classic, HC0 to HC5, HAC, clustered) is a quadratic form in the residuals e(b) = e_y - b e_x with weights that do not
depend on b, their covariance is V(b) = A - b B + b^2 C. The Anderson-Rubin statistic is the Wald statistic
AR(b) = g(b)' V(b)^-1 g(b): with the classic covariance AR / k is Anderson and Rubin's (1949) F, exact with normal
errors (F(k, n - c - k)); with the others it is chi-squared with k degrees of freedom in large samples. The set at
level 1 - alpha is {b : AR(b) <= q}, q the critical value, that is {b : q V(b) - g(b) g(b)' is positive
semi-definite}, a quadratic matrix inequality: its boundaries are the real roots of det(Q0 + b Q1 + b^2 Q2) = 0,
found as a quadratic eigenvalue problem, and each stretch between them is in the set or not as a whole. With one
instrument, or the classic covariance, it is one quadratic inequality, so the set is an interval, the union of two
rays, the whole line or empty; with several instruments and a robust covariance it may be a union of more pieces.

The CLR test (Moreira 2003) uses S = (Z'Z)^1/2 Pi b0 / (b0' Omega b0)^1/2 and T = (Z'Z)^1/2 Pi Omega^-1 a0 /
(a0' Omega^-1 a0)^1/2, with Pi the instruments' coefficients for (y, x) given W, Omega the reduced form's error
covariance, b0 = (1, -b) and a0 = (b, 1): LR = (S'S - T'T + ((S'S + T'T)^2 - 4 (S'S T'T - (S'T)^2))^1/2) / 2, its
critical value depending on T'T. The p-value is P(LR > lr | T'T) with S ~ N(0, I_k) independent of T, a
one-dimensional integral (as in Andrews, Moreira and Stock 2006). As S'S + T'T and S'S T'T - (S'T)^2 do not depend on b,
LR = lambda_max - T'T, lambda_max the larger eigenvalue of Omega^-1/2 Pi' Z'Z Pi Omega^-1/2, and since T'T plus its
critical value increases with T'T, the set is {b : T'T(b) >= q*}, q* solving q + c(q) = lambda_max: a quadratic
inequality in b (Mikusheva 2010). It always contains the LIML estimate, so it is never empty. With one instrument CLR
is the Anderson-Rubin test in its chi-squared form.

CLR here is for homoskedastic errors only. Robust versions exist (Kleibergen's 2005 CLR with a robust rank statistic;
Andrews' 2016 conditional linear combination tests), but neither has the closed-form inversion above, Kleibergen's can
lose power badly when the errors are not homoskedastic (Andrews 2016), and with one instrument, the common case in
applied work, the robust Anderson-Rubin test is already the efficient robust test (Moreira 2009; Andrews, Stock and
Sun 2019). With a robust, HAC or clustered covariance the Anderson-Rubin set with that covariance is the one to report.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pymetrix._lazy import stats as sps

from ..errors import SpecificationError
from ..output import Table

_TOL = 1e-9


# -- sufficient statistics ------------------------------------------------------------------------------------------


def statistics(y: np.ndarray, x: np.ndarray, Z: np.ndarray, W: np.ndarray, cov: Any = "classic", *, absorbed: int = 0,
               options: Mapping[str, Any] | None = None, endog: str = "x") -> dict[str, Any]:
    """What the Anderson-Rubin and CLR tests and sets need, for the outcome ``y``, one endogenous regressor ``x``, the
    excluded instruments ``Z`` (n x k) and the included exogenous regressors ``W`` (n x c, the constant among them;
    ``absorbed`` fixed effects already swept out), with the covariance ``cov`` and its ``options`` (``groups``,
    ``hac_lags``, ``hac_correction``, ``positions``, as ``estimation.covariance.covariance`` takes them). A dict of
    plain numbers and lists (it is kept with a fit): the instruments' coefficients in the regressions of y and x on
    [W, Z], the three matrices of V(b), and for the classic covariance the reduced form's Pi, Z'Z and Omega. Units are
    scaled so that y and x, given W, have unit length (``scale`` maps back)."""
    from .covariance import covariance

    y = np.asarray(y, float).ravel()
    x = np.asarray(x, float).ravel()
    Z = np.atleast_2d(np.asarray(Z, float).T).T
    W = np.atleast_2d(np.asarray(W, float).T).T if W is not None and np.size(W) else np.zeros((len(y), 0))
    n, k, c = len(y), Z.shape[1], W.shape[1]
    df = n - c - k - int(absorbed)
    if k < 1 or df < 1:
        raise SpecificationError("too few observations or instruments for the weak-instrument-robust tests")

    def partialled(a: np.ndarray) -> np.ndarray:
        return a - W @ np.linalg.lstsq(W, a, rcond=None)[0] if c else a

    sy, sx = float(np.linalg.norm(partialled(y))), float(np.linalg.norm(partialled(x)))
    if not (sy > 0 and sx > 0):
        raise SpecificationError("the outcome or the endogenous regressor is explained exactly by the exogenous regressors")
    y1, x1 = y / sy, x / sx
    R = np.column_stack([W, Z])
    coef = np.linalg.lstsq(R, np.column_stack([y1, x1]), rcond=None)[0]
    e = np.column_stack([y1, x1]) - R @ coef
    opts = dict(options or {})

    def V(u: np.ndarray) -> np.ndarray:
        return covariance(cov, R, u, df, **opts)[c:, c:]

    Vy, Vx, Vs = V(e[:, 0]), V(e[:, 1]), V(e[:, 0] + e[:, 1])
    out: dict[str, Any] = {"endog": str(endog), "k": int(k), "df": int(df), "n": int(n), "scale": sy / sx,
                           "classic": isinstance(cov, str) and cov == "classic", "covariance": _cov_words(cov),
                           "g_y": coef[c:, 0].tolist(), "g_x": coef[c:, 1].tolist(),
                           "A": Vy.tolist(), "B": (Vs - Vy - Vx).tolist(), "C": Vx.tolist()}
    if out["classic"]:
        Zp = partialled(Z)
        out["ZZ"] = (Zp.T @ Zp).tolist()
        out["Pi"] = coef[c:, :].tolist()
        out["Omega"] = (e.T @ e / df).tolist()
    return out


def _cov_words(cov: Any) -> str:
    from .covariance import Cluster

    if isinstance(cov, Cluster):
        return "clustered by " + " and ".join(map(str, cov.levels))
    return {"classic": "classic", "white": "White (HC1)", "hac": "HAC"}.get(str(cov), f"heteroskedasticity-robust ({str(cov).upper()})")


def _arrays(s: Mapping[str, Any]) -> tuple[np.ndarray, ...]:
    return tuple(np.atleast_2d(np.asarray(s[key], float)) for key in ("A", "B", "C")) + (
        np.asarray(s["g_y"], float), np.asarray(s["g_x"], float))


# -- confidence sets ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceSet:
    """A confidence set for one coefficient: the union of closed ``intervals`` (ends may be -inf or inf), sorted and
    disjoint. ``kind`` says which shape it is: "interval", "two rays" (the line less an open interval), "whole line",
    "empty", or "union" (more pieces, possible with several instruments and a robust covariance). ``value in s``
    tests membership."""

    parameter: str
    intervals: tuple[tuple[float, float], ...]
    level: float
    test: str  # "Anderson-Rubin" or "conditional likelihood ratio"
    covariance: str = "classic"

    @property
    def kind(self) -> str:
        pieces = self.intervals
        if not pieces:
            return "empty"
        if len(pieces) == 1:
            lo, hi = pieces[0]
            return "whole line" if np.isinf(lo) and np.isinf(hi) else "interval"
        if len(pieces) == 2 and np.isinf(pieces[0][0]) and np.isinf(pieces[1][1]):
            return "two rays"
        return "union"

    @property
    def bounded(self) -> bool:
        return all(np.isfinite(lo) and np.isfinite(hi) for lo, hi in self.intervals)

    @property
    def empty(self) -> bool:
        return not self.intervals

    def __contains__(self, value: float) -> bool:
        return any(lo <= value <= hi for lo, hi in self.intervals)

    def text(self, digits: int = 4) -> str:
        """The set written out: "[0.0241, 0.2087]", "(-∞, -1.3] ∪ [0.42, ∞)", "(-∞, ∞), the whole line", "empty"."""
        if not self.intervals:
            return "empty (∅)"

        def end(v: float) -> str:
            return "∞" if v == np.inf else "-∞" if v == -np.inf else f"{v:.{digits}g}"

        parts = [f"{'(' if np.isinf(lo) else '['}{end(lo)}, {end(hi)}{')' if np.isinf(hi) else ']'}" for lo, hi in self.intervals]
        return " ∪ ".join(parts) + (", the whole line" if self.kind == "whole line" else "")

    def describe(self) -> str:
        """What the shape means, in a sentence."""
        return {"interval": "a bounded interval",
                "two rays": ("unbounded, the line less an interval: the instruments cannot rule out large values of "
                             "either sign"),
                "whole line": "the whole line: the instruments carry no information on the coefficient at this level",
                "empty": ("empty: no value is consistent with the instruments at this level, so the over-identifying "
                          "restrictions themselves are rejected"),
                "union": "a union of several pieces"}[self.kind]

    def __str__(self) -> str:
        return self.text()

    def table(self) -> Table:
        rows = [[lo, hi] for lo, hi in self.intervals] or [[float("nan"), float("nan")]]
        notes = [f"{self.level:.0%} {self.test} confidence set for {self.parameter}: {self.text()}",
                 f"Shape: {self.describe()}.", f"Covariance: {self.covariance}."]
        return Table(["lower", "upper"], rows, index=[f"piece {i + 1}" for i in range(len(rows))],
                     title=f"{self.test} confidence set ({self.level:.0%}) for {self.parameter}", notes=notes)

    def summary(self) -> Table:
        return self.table()

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


def _min_eig(M: np.ndarray) -> float:
    return float(np.linalg.eigvalsh((M + M.T) / 2)[0])


def _matrix_set(Q0: np.ndarray, Q1: np.ndarray, Q2: np.ndarray) -> list[tuple[float, float]]:
    """{b : Q0 + b Q1 + b^2 Q2 is positive semi-definite}, as sorted closed intervals (ends may be infinite): the
    boundaries are the real roots of det(Q(b)) = 0 (a quadratic eigenvalue problem, solved by linearisation), and
    each stretch between them is in or out as a whole, judged at its middle (beyond the last root, by Q2)."""
    from scipy.linalg import eig

    k = Q0.shape[0]
    if k == 1:
        a, b, c = float(Q2[0, 0]), float(Q1[0, 0]), float(Q0[0, 0])
        if abs(a) > _TOL * max(1.0, abs(b), abs(c)):
            disc = b * b - 4 * a * c
            roots = [] if disc < 0 else sorted({(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)})
        elif abs(b) > _TOL * max(1.0, abs(c)):
            roots = [-c / b]
        else:
            roots = []
    else:
        I, O = np.eye(k), np.zeros((k, k))
        top = np.block([[O, I], [-Q0, -Q1]])
        bottom = np.block([[I, O], [O, Q2]])
        with np.errstate(all="ignore"):
            values = eig(top, bottom, right=False)
        roots = sorted({float(v.real) for v in values
                        if np.isfinite(v) and abs(v.imag) <= 1e-7 * max(1.0, abs(v.real))})

    def inside(b: float) -> bool:
        Q = Q0 + b * Q1 + b * b * Q2
        return _min_eig(Q) >= -1e-10 * max(1.0, float(np.abs(Q).max()))

    def far(sign: int) -> bool:  # in the set beyond the last root on that side: Q2 positive definite, else check far out
        e2 = _min_eig(Q2)
        if abs(e2) > 1e-10 * max(1.0, float(np.abs(Q2).max())):
            return e2 > 0
        edge = (roots[-1] if sign > 0 else roots[0]) if roots else 0.0
        return inside(edge + sign * 1e6 * max(1.0, abs(edge)))

    if not roots:
        return [(-np.inf, np.inf)] if inside(0.0) else []
    edges = [-np.inf, *roots, np.inf]
    pieces: list[tuple[float, float]] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ok = far(-1) if np.isinf(lo) else far(1) if np.isinf(hi) else inside((lo + hi) / 2)
        if not ok:
            continue
        if pieces and pieces[-1][1] == lo:
            pieces[-1] = (pieces[-1][0], hi)
        else:
            pieces.append((lo, hi))
    single = [r for r in roots if inside(r) and not any(lo <= r <= hi for lo, hi in pieces)]  # a tangent point
    return sorted(pieces + [(r, r) for r in single])


def ar_critical(s: Mapping[str, Any], alpha: float) -> tuple[float, str]:
    """The critical value of AR(b) = g'V^-1 g at level ``alpha``: k times F(k, df)'s for the classic covariance,
    chi-squared(k)'s otherwise; and the distribution's name."""
    k, df = int(s["k"]), int(s["df"])
    if s.get("classic"):
        return k * float(sps.f.isf(alpha, k, df)), f"F({k}, {df})"
    return float(sps.chi2.isf(alpha, k)), f"chi-squared({k})"


def ar_set(s: Mapping[str, Any], alpha: float = 0.05) -> ConfidenceSet:
    """The Anderson-Rubin confidence set at level 1 - ``alpha`` from ``statistics``' output, without a grid."""
    A, B, C, gy, gx = _arrays(s)
    q, _ = ar_critical(s, alpha)
    Q0 = q * A - np.outer(gy, gy)
    Q1 = -q * B + np.outer(gy, gx) + np.outer(gx, gy)
    Q2 = q * C - np.outer(gx, gx)
    pieces = _matrix_set(Q0, Q1, Q2)
    scale = float(s["scale"])
    return ConfidenceSet(str(s["endog"]), tuple((float(lo * scale), float(hi * scale)) for lo, hi in pieces), 1 - alpha, "Anderson-Rubin",
                         str(s.get("covariance", "classic")))


def ar_test(s: Mapping[str, Any], value: float) -> tuple[float, float, str, Any]:
    """The Anderson-Rubin test that the coefficient is ``value``: (statistic, p-value, distribution, df), the
    statistic an F with the classic covariance, else chi-squared."""
    A, B, C, gy, gx = _arrays(s)
    b = float(value) / float(s["scale"])
    g = gy - b * gx
    V = A - b * B + b * b * C
    wald = float(g @ np.linalg.solve(V, g))
    k, df = int(s["k"]), int(s["df"])
    if s.get("classic"):
        F = wald / k
        return F, float(sps.f.sf(F, k, df)), "F", (k, df)
    return wald, float(sps.chi2.sf(wald, k)), "chi2", k


# -- conditional likelihood ratio -----------------------------------------------------------------------------------


def clr_pvalue(lr: float, qt: float, k: int) -> float:
    """P(LR > ``lr`` | T'T = ``qt``) under the null, with k instruments: LR = (Q1 + Qk - qt + ((Q1 + Qk + qt)^2 -
    4 Qk qt)^1/2) / 2, Q1 ~ chi-squared(1) and Qk ~ chi-squared(k - 1) independent. LR > m exactly when
    Q1 > m (m + qt - Qk) / (m + qt), so the p-value is one integral over Qk."""
    from scipy.integrate import quad
    from scipy.special import erfc, gammaln

    m, qt = max(float(lr), 0.0), max(float(qt), 0.0)
    if k == 1:
        return float(sps.chi2.sf(m, 1))
    if m <= 0:
        return 1.0
    top = m + qt
    nu = k - 1
    log_norm = -(nu / 2) * np.log(2.0) - gammaln(nu / 2)

    def integrand(u: float) -> float:  # b = u^2, so the chi-squared(k - 1) density times db is smooth at 0 for every k
        b = u * u
        tail = erfc(np.sqrt(max(m * (top - b) / top, 0.0) / 2))  # chi-squared(1)'s survival function
        return 2.0 * np.exp(log_norm + (nu - 1) * np.log(u) - b / 2) * tail if u > 0 else (
            2.0 * np.exp(log_norm) * tail if nu == 1 else 0.0)

    inner = quad(integrand, 0.0, np.sqrt(top), limit=200, epsabs=1e-12, epsrel=1e-10)[0]
    return float(min(1.0, inner + sps.chi2.sf(top, nu)))


def clr_critical(qt: float, k: int, alpha: float = 0.05) -> float:
    """The CLR test's critical value given T'T = ``qt``: from chi-squared(k)'s at qt = 0 down to chi-squared(1)'s."""
    from scipy.optimize import brentq

    lo, hi = float(sps.chi2.isf(alpha, 1)), float(sps.chi2.isf(alpha, k))
    if k == 1 or hi - lo < 1e-12:
        return lo
    f = lambda m: clr_pvalue(m, qt, k) - alpha
    lo, hi = lo * (1 - 1e-9), hi * (1 + 1e-9)
    if f(lo) <= 0:
        return lo
    if f(hi) >= 0:
        return hi
    return float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-12))


def _clr_parts(s: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(Z'Z)^1/2 Pi (k x 2), Omega and Omega^-1, in the scaled units."""
    ZZ = np.atleast_2d(np.asarray(s["ZZ"], float))
    Pi = np.atleast_2d(np.asarray(s["Pi"], float))
    w, U = np.linalg.eigh((ZZ + ZZ.T) / 2)
    root = U @ np.diag(np.sqrt(np.maximum(w, 0))) @ U.T
    Omega = np.asarray(s["Omega"], float)
    return root @ Pi, Omega, np.linalg.inv(Omega)


def clr_test(s: Mapping[str, Any], value: float) -> dict[str, float]:
    """Moreira's CLR test that the coefficient is ``value`` (classic covariance only): LR, T'T, the p-value, and the
    Anderson-Rubin (S'S/k) and Kleibergen's LM ((S'T)^2/T'T) statistics on the way."""
    G, Omega, Oi = _clr_parts(s)
    b = float(value) / float(s["scale"])
    b0, a0 = np.array([1.0, -b]), np.array([b, 1.0])
    S = G @ b0 / np.sqrt(b0 @ Omega @ b0)
    T = G @ Oi @ a0 / np.sqrt(a0 @ Oi @ a0)
    qs, qt, qst = float(S @ S), float(T @ T), float(S @ T)
    lr = 0.5 * (qs - qt + np.sqrt(max((qs + qt) ** 2 - 4 * (qs * qt - qst**2), 0.0)))
    k = int(s["k"])
    return {"LR": float(lr), "QT": qt, "p-value": clr_pvalue(lr, qt, k), "AR": qs / k,
            "LM": qst**2 / qt if qt > 0 else float("nan")}


def clr_set(s: Mapping[str, Any], alpha: float = 0.05) -> ConfidenceSet:
    """The CLR confidence set at level 1 - ``alpha`` (classic covariance only), without a grid (Mikusheva 2010):
    {b : T'T(b) >= q*}, q* solving q + c(q) = lambda_max."""
    from scipy.optimize import brentq

    G, _, Oi = _clr_parts(s)
    k = int(s["k"])
    R = np.linalg.cholesky(Oi)  # Oi = R R'
    lam = np.linalg.eigvalsh(R.T @ G.T @ G @ R)
    lmax = float(lam[-1])
    h = lambda q: q + clr_critical(q, k, alpha) - lmax
    if h(0.0) >= 0:
        pieces: list[tuple[float, float]] = [(-np.inf, np.inf)]
    else:
        qstar = float(brentq(h, 0.0, lmax, xtol=1e-12, rtol=1e-12))
        # T'T(b) >= q*  <=>  a'(Oi G'G Oi - q* Oi) a >= 0 with a = (b, 1)
        M = Oi @ G.T @ G @ Oi - qstar * Oi
        pieces = _matrix_set(np.array([[M[1, 1]]]), np.array([[2 * M[0, 1]]]), np.array([[M[0, 0]]]))
    scale = float(s["scale"])
    return ConfidenceSet(str(s["endog"]), tuple((float(lo * scale), float(hi * scale)) for lo, hi in pieces), 1 - alpha,
                         "conditional likelihood ratio", "classic")


# -- the result -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class WeakIVRobust:
    """Weak-instrument-robust inference on one endogenous regressor's coefficient (``FittedEquation.weak_iv_robust``):
    the Anderson-Rubin set (``ar``) with the fit's covariance, Moreira's CLR set (``clr``; None unless the covariance
    is classic), and both tests of ``value``."""

    parameter: str
    level: float
    value: float
    ar: ConfidenceSet
    clr: ConfidenceSet | None
    ar_statistic: float
    ar_pvalue: float
    ar_distribution: str
    clr_statistic: float | None
    clr_pvalue: float | None
    covariance: str
    instruments: int
    statistics: Mapping[str, Any] = field(default_factory=dict, repr=False)

    def lines(self) -> list[str]:
        """The summary's "Weak-instrument-robust inference" lines."""
        out = [f"Weak-instrument-robust inference ({self.level:.0%}, {self.covariance} covariance):",
               f"  Anderson-Rubin set for {self.parameter}: {self.ar.text()}"
               + ("" if self.ar.kind == "interval" else f" ({self.ar.kind})"),
               f"  Anderson-Rubin test of {self.parameter} = {self.value:g}: {self.ar_distribution} statistic "
               f"{self.ar_statistic:.4f}, p = {self.ar_pvalue:.4f}"]
        if self.clr is not None:
            out += [f"  Conditional LR set (Moreira) for {self.parameter}: {self.clr.text()}"
                    + ("" if self.clr.kind == "interval" else f" ({self.clr.kind})"),
                    f"  Conditional LR test of {self.parameter} = {self.value:g}: LR {self.clr_statistic:.4f}, "
                    f"p = {self.clr_pvalue:.4f}"]
        else:
            out.append("  Conditional LR (Moreira): homoskedastic errors only, so not given with this covariance; the "
                       "Anderson-Rubin set above uses the fit's covariance")
        return out

    def table(self) -> Table:
        rows = [["Anderson-Rubin", self.ar.text(), self.ar.kind, self.ar_statistic, self.ar_pvalue]]
        if self.clr is not None:
            rows.append(["Conditional LR (Moreira)", self.clr.text(), self.clr.kind, self.clr_statistic, self.clr_pvalue])
        notes = [f"Coefficient on {self.parameter}; {self.instruments} excluded instrument{'s' if self.instruments != 1 else ''}; "
                 f"{self.covariance} covariance.",
                 f"Tests of {self.parameter} = {self.value:g}: Anderson-Rubin {self.ar_distribution}"
                 + ("; conditional LR given T'T (Moreira 2003)" if self.clr is not None else "") + ".",
                 "The sets stay valid however weak the instruments; they may be unbounded (the instruments cannot "
                 "rule out large values) or, for Anderson-Rubin with more instruments than endogenous regressors, empty "
                 "(the over-identifying restrictions are rejected)."]
        if self.clr is None:
            notes.append("Conditional LR is for homoskedastic errors only: refit with cov='classic' for it, or rely "
                         "on the Anderson-Rubin set with this covariance.")
        return Table(["set", "shape", "statistic", "p-value"], [r[1:] for r in rows], index=[r[0] for r in rows],
                     title=f"Weak-instrument-robust inference ({self.level:.0%}) for {self.parameter}", notes=notes)

    def summary(self) -> Table:
        return self.table()

    def __str__(self) -> str:
        return str(self.table())

    def _repr_html_(self) -> str:
        return self.table()._repr_html_()


def inference(s: Mapping[str, Any], alpha: float = 0.05, value: float = 0.0) -> WeakIVRobust:
    """``WeakIVRobust`` from ``statistics``' output: both sets at level 1 - ``alpha`` and both tests of ``value``."""
    ar = ar_set(s, alpha)
    stat, p, dist, df = ar_test(s, value)
    dist_text = f"F({df[0]}, {df[1]})" if dist == "F" else f"chi-squared({df})"
    clr = clr_stat = clr_p = None
    if s.get("classic") and "Pi" in s:
        clr = clr_set(s, alpha)
        t = clr_test(s, value)
        clr_stat, clr_p = t["LR"], t["p-value"]
    return WeakIVRobust(str(s["endog"]), 1 - alpha, float(value), ar, clr, stat, p, dist_text, clr_stat, clr_p,
                        str(s.get("covariance", "classic")), int(s["k"]), dict(s))


def from_design(d: Any, endog: Sequence[str], method: Any, data: Any) -> dict[str, Any] | None:
    """``statistics`` for a linear design ``d`` with one instrumented regressor ``endog`` (a list of one), under
    ``method``'s covariance; weighted designs weighted. None with several endogenous regressors."""
    from .covariance import hac_positions
    from .design import cov_groups

    if len(endog) != 1:
        return None
    n = len(d.y)
    sw = np.sqrt(np.asarray(d.w, float)) if d.w is not None else np.ones(n)
    X, Z, y = d.X * sw[:, None], d.Z * sw[:, None], d.y * sw
    j = list(d.names).index(endog[0])
    W = X[:, [i for i in range(X.shape[1]) if i != j]]
    cov = getattr(method, "cov", "classic")
    options = {"groups": cov_groups(cov, data, d.index), "hac_lags": getattr(method, "hac_lags", None),
               "hac_correction": getattr(method, "hac_correction", True), "positions": hac_positions(method, d.index)}
    return statistics(y, X[:, j], Z, W, cov, absorbed=getattr(d, "absorbed", 0), options=options, endog=d.names[j])


def safely(make: Any) -> dict[str, Any] | None:
    """``make()``, or None if the statistics cannot be computed (they are informative, not essential to a fit)."""
    from ..errors import SpecificationError

    try:
        return make()
    except (SpecificationError, np.linalg.LinAlgError, ValueError, ZeroDivisionError):
        return None
