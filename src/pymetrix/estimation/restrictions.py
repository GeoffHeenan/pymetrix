"""Restrictions on coefficients written as text: ``"a + b = 1, c = 2 * d"``.

``parse_restrictions`` reads each restriction into an expression in the named coefficients; system estimation
(``pymetrix.systems``) uses it for its cross-equation restrictions, the Wald test (``fit.test("wald", ...)``) for its
hypotheses, and ``linear_restrictions`` turns linear ones into ``R b = r`` for restricted least squares
(``OLS(restrictions=...)``, ``IV(restrictions=...)``).

Coefficients are named as the fit names them: ``const``, a linear term's label (``y``, ``x[-1]``, ``dlog(y)``), an
explicit-form parameter, a system's ``equation.coefficient``, or a column name of ``pymetrix.ols(y, X)`` (``log(P)``,
``L(x, 1)``). A name is matched whole, longest first, with any spaces in it optional (``L(x,1)`` is ``L(x, 1)``); a
name in backticks (`` `dlog(y)` ``) is always read as one coefficient.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

from ..errors import SpecificationError
from ..expr import Coef, Expr, ExpressionError, diff, evaluate, parse_equation

__all__ = ["independent_restrictions", "linear_restrictions", "parse_restrictions", "split_restrictions", "wald_form"]


def split_restrictions(restrictions: str | Sequence[str] | None) -> list[str]:
    """The restrictions one by one: text is split at its top-level commas, a list item by item (each split likewise)."""
    from ..stats.equation_tests import _split_top_level

    if restrictions is None:
        return []
    items = [restrictions] if isinstance(restrictions, str) else list(restrictions)
    return [part for item in items for part in _split_top_level(str(item))]


def parse_restrictions(restrictions: str | Sequence[str] | None, names: Sequence[str]) -> list[tuple[str, Expr]]:
    """Each restriction as written, with the expression ``lhs - rhs`` in the coefficients ``names`` (zero when it
    holds). A restriction that cannot be read, or that names something other than a coefficient, raises an error
    naming it."""
    names = list(names)
    internal = {n: f"__coef{j}" for j, n in enumerate(names)}
    external = {v: k for k, v in internal.items()}
    spaced = {_spaced(n): n for n in names}  # one regex per name, its spaces optional
    pattern = (re.compile(r"(?<![\w.])(?:" + "|".join(f"({p})" for p in sorted(spaced, key=len, reverse=True)) + r")(?![\w.])")
               if names else None)
    order = sorted(spaced, key=len, reverse=True)
    out = []
    for part in split_restrictions(restrictions):
        text = _backticked(part, names, internal)
        if pattern is not None:
            text = pattern.sub(lambda m: internal[spaced[order[m.lastindex - 1]]], text)
        try:
            lhs, op, rhs = parse_equation(text, list(internal.values()))
        except ExpressionError:
            raise ExpressionError(f"could not read the restriction {part!r}: write it as an equation in the coefficients, "
                                  f"e.g. {_example(names)}; coefficients are {names}") from None
        if op != "=":
            raise ExpressionError(f"the restriction {part!r} needs '=', not '{op}'")
        expr = (lhs - rhs).map(lambda node: Coef(external.get(node.id, node.id)) if isinstance(node, Coef) else None)
        if expr.variables():
            raise ExpressionError(f"unknown coefficient(s) {sorted(expr.variables())} in restriction {part!r}; "
                                  f"coefficients are {names}")
        out.append((part, expr))
    return out


def linear_restrictions(restrictions: str | Sequence[str] | None, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(R, r, texts)`` with ``R b = r`` the restrictions on the coefficients ``names``, one row each. Each must be linear
    in the coefficients, involve at least one, and add something the others do not say (R has full row rank)."""
    names = list(names)
    parsed = parse_restrictions(restrictions, names)
    R, r = np.zeros((len(parsed), len(names))), np.zeros(len(parsed))
    nowhere = lambda *_: np.nan  # noqa: E731 - restrictions involve no data
    for i, (part, expr) in enumerate(parsed):
        for j, name in enumerate(names):
            d = diff(expr, Coef(name))
            if d.params():
                raise SpecificationError(f"the restriction {part!r} is not linear in the coefficients: write it as a linear "
                                         f"equation, e.g. {_example(names)}")
            R[i, j] = float(evaluate(d, nowhere, {}))
        r[i] = -float(evaluate(expr, nowhere, {n: 0.0 for n in names}))
        if not np.any(R[i]):
            raise SpecificationError(f"the restriction {part!r} involves no coefficient")
    texts = [p for p, _ in parsed]
    if parsed:
        rank, inconsistent = _rank_and_consistency(R, r)
        if inconsistent:
            raise SpecificationError(f"the restrictions {texts} are inconsistent (they contradict one another): no "
                                     "coefficients satisfy them all")
        if rank < len(parsed):
            raise SpecificationError(f"the restrictions {texts} are linearly dependent (one repeats what the others say; "
                                     f"rank {rank} of {len(parsed)}): give each only once")
    return R, r, texts


def _row_scaled_svd(R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """``(norms, U, s, Vt, rank)``: each row of R scaled to unit length (a restriction does not change when multiplied
    by a number), then its singular value decomposition, the rank counted as ``matrix_rank`` does (singular values
    above max(q, k) eps s_max)."""
    norms = np.linalg.norm(R, axis=1)
    norms = np.where(norms > 0, norms, 1.0)
    U, s, Vt = np.linalg.svd(R / norms[:, None])
    rank = int(np.sum(s > max(R.shape) * np.finfo(float).eps * (s[0] if len(s) else 0.0))) if len(s) else 0
    return norms, U, s, Vt, rank


def _rank_and_consistency(R: np.ndarray, r: np.ndarray) -> tuple[int, bool]:
    """The rank of the linear restrictions R b = r, and whether they contradict one another (r has a component in a
    direction where R's rows combine to zero)."""
    norms, U, _, _, rank = _row_scaled_svd(R)
    rn = r / norms
    null = U[:, rank:]
    if not null.shape[1]:
        return rank, False
    tol = np.sqrt(np.finfo(float).eps) * max(1.0, float(np.max(np.abs(rn))))
    return rank, bool(np.any(np.abs(null.T @ rn) > tol))


def independent_restrictions(R: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(A, c)``: restrictions A b = c equivalent to R b = r (full row rank), with A's rows orthonormal: from the
    singular value decomposition of R with its rows scaled to unit length, A = V_r', c = S_r^-1 U_r' r. Nearly
    redundant restrictions (x = 0, x + 1e-8 z = 0) become well scaled (x = 0, z = 0), so the tests and the restricted
    estimate built from them do not lose accuracy to a nearly singular R A R'."""
    norms, U, s, Vt, rank = _row_scaled_svd(R)
    return Vt[:rank], (U[:, :rank].T @ (r / norms)) / s[:rank]


def wald_form(R: np.ndarray, g: np.ndarray, cov: np.ndarray, texts: Sequence[str], *,
              r: np.ndarray | None = None, beta: np.ndarray | None = None) -> tuple[float, int]:
    """The Wald statistic g' (R V R')^-1 g of the restrictions with values ``g`` and Jacobian ``R`` at the estimates
    (covariance ``cov``), and its degrees of freedom: the number of independent restrictions.

    The statistic is computed in the well-scaled basis of ``independent_restrictions``. Linear restrictions (``r`` and
    ``beta`` given: g = R beta - r) that repeat one another (x = 0, 2*x = 0) are reduced to their independent
    directions, the degrees of freedom being their rank (the test of x = 0 alone); restrictions that contradict one
    another (x = 0, x = 1) are refused. Nonlinear restrictions whose Jacobian is rank deficient at the estimates are
    refused (the delta method needs independent restrictions)."""
    texts = list(texts)
    norms, U, s, Vt, rank = _row_scaled_svd(R)
    if rank == 0:
        raise SpecificationError(f"the restrictions {texts} involve no coefficient (their derivatives are zero at the estimates)")
    if r is not None and beta is not None:
        _, inconsistent = _rank_and_consistency(R, r)
        if inconsistent:
            raise SpecificationError(f"the restrictions {texts} are inconsistent (they contradict one another): no "
                                     "coefficients satisfy them all, so there is no null hypothesis to test")
        A, c = Vt[:rank], (U[:, :rank].T @ (r / norms)) / s[:rank]
        gap = A @ beta - c
    else:
        if rank < len(g):
            raise SpecificationError(f"the nonlinear restrictions {texts} are dependent at the estimates (their Jacobian "
                                     f"has rank {rank} of {len(g)}): write them as independent restrictions")
        A = Vt[:rank]
        gap = (U[:, :rank].T @ (g / norms)) / s[:rank]
    middle = A @ cov @ A.T
    cov_rank = _covariance_rank(middle)
    if cov_rank < rank:
        raise SpecificationError(
            f"the covariance of the restrictions {texts} has rank {cov_rank}, not {rank}: the data give only {cov_rank} "
            f"independent direction{'s' if cov_rank != 1 else ''} of variation in them (with a cluster-robust covariance, "
            "at most one fewer than the number of clusters), so a joint test of "
            f"{rank} restrictions cannot be computed. Test fewer restrictions, or use a covariance with more independent "
            "variation (more clusters)")
    try:
        stat = float(gap @ np.linalg.solve(middle, gap))
    except np.linalg.LinAlgError:
        raise SpecificationError(f"the covariance of the restrictions {texts} is singular: the coefficients they involve "
                                 "are not estimated with independent variation") from None
    return stat, rank


def _covariance_rank(middle: np.ndarray) -> int:
    """The rank of a restrictions' covariance, counted in a scale-free basis: it is scaled to unit diagonal (a
    restriction does not change when multiplied by a number), and eigenvalues at rounding level, or negative, count
    as zero. A cluster-robust covariance from G clusters has rank at most G - 1, however many restrictions."""
    middle = (middle + middle.T) / 2
    d = np.diag(middle)
    if not np.all(np.isfinite(middle)) or np.any(d <= 0):
        return int(np.sum(d > 0)) if np.all(np.isfinite(d)) else 0
    scaled = middle / np.sqrt(np.outer(d, d))
    eig = np.linalg.eigvalsh(scaled)
    tol = 100 * len(eig) * np.finfo(float).eps * max(float(eig[-1]), 1.0)
    return int(np.sum(eig > tol))


def restricted(beta: np.ndarray, bread: np.ndarray, R: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The restricted estimate ``b - A R' (R A R')^-1 (R b - r)`` with ``A = bread`` (``(X'X)^-1``, or ``(Xhat'Xhat)^-1``
    for two-stage least squares), and ``M = I - A R' (R A R')^-1 R``, which maps the unrestricted covariance's sandwich
    to the restricted one (``M V M'``)."""
    A, c = independent_restrictions(R, r)  # the same restrictions, well scaled: R A R' can be nearly singular
    AR = bread @ A.T
    K = AR @ np.linalg.inv(A @ AR)
    return beta - K @ (A @ beta - c), np.eye(len(beta)) - K @ A


def normalise(restrictions: Any) -> tuple[str, ...] | None:
    """A method's ``restrictions`` as stored: a tuple of the restrictions one by one, or None for none."""
    parts = split_restrictions(restrictions)
    return tuple(parts) or None


def _spaced(name: str) -> str:
    """A regex for ``name`` with each run of spaces in it optional, and optional spaces after its commas."""
    out = []
    for piece in re.split(r"(\s+)", name):
        out.append(r"\s*" if piece.isspace() else re.escape(piece).replace(",", r",\s*"))
    return "".join(out)


def _backticked(part: str, names: Sequence[str], internal: dict[str, str]) -> str:
    """``part`` with each `` `name` `` replaced by the coefficient's placeholder; an unknown quoted name is an error."""
    def one(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if inner in internal:
            return internal[inner]
        loose = [n for n in names if re.sub(r"\s+", "", n) == re.sub(r"\s+", "", inner)]
        if len(loose) == 1:
            return internal[loose[0]]
        raise ExpressionError(f"unknown coefficient `{inner}` in {part!r}; coefficients are {list(names)}")

    return re.sub(r"`([^`]*)`", one, part)


def _example(names: Sequence[str]) -> str:
    named = [n for n in names if n != "const"][:2]
    return f"{named[0]} + {named[1]} = 1" if len(named) == 2 else (f"{named[0]} = 1" if named else "a + b = 1")
