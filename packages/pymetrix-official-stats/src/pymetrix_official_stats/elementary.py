"""Elementary aggregates: the first stage of a consumer price index.

    ea = ElementaryAggregate("01.1.1.1", formula="jevons", chained=True, imputation="class-mean")
    out = elementary_index(prices, formula="jevons", chained=True)   # prices: a row per product, a column per period

An elementary aggregate's index combines the prices of its products (varieties in outlets) without weights, or with
weights within it where the office has them (ILO et al., Consumer Price Index Manual: Concepts and Methods, 2020,
chapter 8). Between the price reference period 0 and period t, over the products priced in both (the matched sample),
with r_i = p_it / p_i0 and w_i the products' weights (normalised over the matched sample):

    jevons               the geometric mean of the r_i (equivalently, the ratio of geometric mean prices)   (8.1)
    dutot                the ratio of arithmetic mean prices, sum p_t / sum p_0                             (8.3)
    carli                the arithmetic mean of the r_i                                                     (8.5)
    laspeyres            the weighted arithmetic mean of the r_i, sum w_i r_i                               (8.8)
    geometric_laspeyres  the weighted geometric mean of the r_i, prod r_i ** w_i                            (8.9)

Direct (``chained=False``): each period against period 0. Chained (``chained=True``): the same formula between
consecutive periods (the short-term relatives), multiplied together; the Manual's key recommendations prefer the
chained short-term form (p. 198). Jevons and Dutot are transitive, so the two agree on complete prices; Carli is not,
and its chained form drifts upward (Tables 8.1-8.3, p. 178).

**Missing prices** (paragraphs 8.53-8.65, pp. 183-185). ``imputation`` says what to do with a product priced before
but not in period t:

- ``"exclude"``: leave it out; the index uses the products priced in both periods compared (Tables 8.4A, 8.4B);
- ``"class-mean"``: its previous price (observed or imputed) moved by the short-term change of the other products of
  its class (its stratum, or the aggregate without strata), by the aggregate's own formula (Tables 8.5A, 8.5B);
- ``"overall-mean"``: the same with the change of the whole aggregate, across strata;
- ``"carry-forward"``: its last price, which the Manual advises against except for fixed or regulated prices
  (paragraph 8.56, p. 183).

An imputed price is used for at most ``max_imputed`` consecutive periods (``None``: no limit); after that the product
is left out until it is priced again. When a whole aggregate (or stratum) has no matched prices, ``fallback`` moves its
index by the change of the level above it (``"higher-level"``), keeps it (``"carry-forward"``), or refuses
(``"error"``). Every imputed price is counted by period and method; prices themselves never leave the computation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError

__all__ = ["ELEMENTARY_FORMULAS", "FALLBACKS", "IMPUTATIONS", "ElementaryAggregate", "ElementaryResult", "chain_fill", "combine",
           "elementary_index"]

ELEMENTARY_FORMULAS = ("jevons", "dutot", "carli", "laspeyres", "geometric_laspeyres")
IMPUTATIONS = ("class-mean", "overall-mean", "carry-forward", "exclude")
FALLBACKS = ("higher-level", "carry-forward", "error")
GEOMETRIC = ("jevons", "geometric_laspeyres")
WEIGHTED = ("laspeyres", "geometric_laspeyres")

ElementaryFormula = Literal["jevons", "dutot", "carli", "laspeyres", "geometric_laspeyres"]
Imputation = Literal["class-mean", "overall-mean", "carry-forward", "exclude"]
Fallback = Literal["higher-level", "carry-forward", "error"]


@dataclass(frozen=True)
class ElementaryAggregate:
    """How one elementary aggregate's index is computed (``code=None``: the default for every aggregate not named).

    ``formula`` (``ELEMENTARY_FORMULAS``), ``chained`` month to month or direct, ``strata`` (a stratum's name to its
    weight; the products' ``stratum`` column says which they are in; empty for none), ``imputation`` of missing prices
    (``IMPUTATIONS``), ``fallback`` when the whole aggregate is unpriced (``FALLBACKS``), ``max_imputed`` consecutive
    periods an imputed price may be used (``None``: the rule set's limit, or none), ``seasonal`` (an item in the basket
    for part of the year) and ``regulated`` (a fixed or regulated price, where carrying forward is accepted)."""

    code: str | None = None
    formula: ElementaryFormula = "jevons"
    chained: bool = True
    strata: Mapping[str, float] = field(default_factory=dict)
    imputation: Imputation = "class-mean"
    fallback: Fallback = "higher-level"
    max_imputed: int | None = None
    seasonal: bool = False
    regulated: bool = False

    def __post_init__(self) -> None:
        if self.formula not in ELEMENTARY_FORMULAS:
            raise SpecificationError(f"formula is one of {', '.join(ELEMENTARY_FORMULAS)}, not {self.formula!r}")
        if self.imputation not in IMPUTATIONS:
            raise SpecificationError(f"imputation is one of {', '.join(IMPUTATIONS)}, not {self.imputation!r}")
        if self.fallback not in FALLBACKS:
            raise SpecificationError(f"fallback is one of {', '.join(FALLBACKS)}, not {self.fallback!r}")
        if self.max_imputed is not None and (int(self.max_imputed) != self.max_imputed or self.max_imputed < 0):
            raise SpecificationError(f"max_imputed is a number of periods (0 or more), not {self.max_imputed!r}")
        strata = {str(k): float(v) for k, v in dict(self.strata).items()}
        if any(not np.isfinite(v) or v <= 0 for v in strata.values()):
            where = f" (aggregate {self.code})" if self.code else ""
            raise SpecificationError(f"stratum weights are positive numbers{where}")
        object.__setattr__(self, "strata", strata)
        object.__setattr__(self, "chained", bool(self.chained))
        if self.code is not None:
            object.__setattr__(self, "code", str(self.code))

    @property
    def weighted(self) -> bool:
        """Whether the formula weights the products (Laspeyres, geometric Laspeyres)."""
        return self.formula in WEIGHTED

    def describe(self) -> str:
        form = "chained month to month" if self.chained else "direct"
        name = {"geometric_laspeyres": "geometric Laspeyres"}.get(self.formula, self.formula.title())
        return f"{name}, {form}; missing prices: {self.imputation}"


@dataclass
class ElementaryResult:
    """An aggregate's relatives and what was done to compute them. ``relatives`` are the links between consecutive
    periods (chained) or the levels against the first period (direct), 1 in the first period and NaN where the
    aggregate had no matched prices (for the level above to fill); ``levels`` the index, 100 in the first period, with
    such gaps carried; ``bridges``, for a chained aggregate priced again after such a gap, the period priced last and
    the change since (``{period: (last, relative)}``), for the level above to continue from; ``counts`` per period the
    products priced, matched, imputed (by ``method``) and left out after the imputation limit, and strata filled.
    Counts, never prices."""

    relatives: pd.Series
    levels: pd.Series
    counts: pd.DataFrame
    chained: bool
    bridges: dict[Any, tuple[Any, float]] = field(default_factory=dict)

    @property
    def unpriced(self) -> pd.Series:
        return self.relatives.isna()


def _weights(n: int, weights: Any) -> np.ndarray:
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.all(np.isfinite(w)) or np.any(w < 0):
        raise DataError("product weights are one non-negative number per product")
    return w


def _mean(formula: str, now: np.ndarray, then: np.ndarray, w: np.ndarray) -> float:
    """The formula's index between two price vectors over the products priced in both (NaN when there are none)."""
    m = np.isfinite(now) & np.isfinite(then)
    if formula in WEIGHTED:
        m &= w > 0
    if not m.any():
        return np.nan
    now, then, w = now[m], then[m], w[m]
    if np.any(now <= 0) or np.any(then <= 0):
        raise DataError("prices are positive numbers")
    if formula == "dutot":
        return float(now.sum() / then.sum())
    r = now / then
    if formula == "carli":
        return float(r.mean())
    if formula == "jevons":
        return float(np.exp(np.log(r).mean()))
    w = w / w.sum()
    if formula == "laspeyres":
        return float((w * r).sum())
    return float(np.exp((w * np.log(r)).sum()))  # geometric_laspeyres


def _fill(P: np.ndarray, formula: str, imputation: str, w: np.ndarray, classes: np.ndarray,
          max_imputed: int | None) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Prices with the missing ones imputed period by period (short-term), the imputed cells by method, and the cells
    left out because the imputation limit was reached (until the product is priced again)."""
    F = P.copy()
    n, T = P.shape
    imputed = np.zeros((n, T), dtype=bool)
    dropped = np.zeros((n, T), dtype=bool)
    run = np.zeros(n, dtype=int)  # consecutive periods imputed so far
    stale = np.zeros(n, dtype=bool)  # past the limit, until priced again
    if imputation == "exclude":
        return F, {}, dropped
    for t in range(1, T):
        observed = np.isfinite(P[:, t])
        stale &= ~observed
        dropped[stale, t] = True
        missing = ~observed & np.isfinite(F[:, t - 1])
        links: dict[Any, float] = {}
        for i in np.flatnonzero(missing):
            if max_imputed is not None and run[i] >= max_imputed:
                dropped[i, t] = True
                stale[i] = True
                continue
            if imputation == "carry-forward":
                F[i, t] = F[i, t - 1]
            else:
                key = classes[i] if imputation == "class-mean" else None
                if key not in links:
                    same = np.ones(n, dtype=bool) if key is None else classes == key
                    obs = same & np.isfinite(P[:, t])  # the others' observed prices, from their previous (filled) ones
                    links[key] = _mean(formula, np.where(obs, P[:, t], np.nan), np.where(obs, F[:, t - 1], np.nan), w)
                if not np.isfinite(links[key]):
                    continue  # nothing to impute from: the product stays out of this period
                F[i, t] = F[i, t - 1] * links[key]
            imputed[i, t] = True
        run = np.where(imputed[:, t], run + 1, 0)
    return F, {imputation: imputed}, dropped


def _relatives(F: np.ndarray, formula: str, chained: bool, w: np.ndarray) -> tuple[np.ndarray, dict[int, tuple[int, float]]]:
    """Links between consecutive periods (chained) or levels against the first period (direct), NaN when unmatched;
    and, chained, the bridges over a gap: for a period priced again after periods with no prices at all, the formula
    between it and the last period priced (``{t: (s, relative)}``), so that the gap's filled links do not carry on."""
    T = F.shape[1]
    out = np.full(T, np.nan)
    out[0] = 1.0
    bridges: dict[int, tuple[int, float]] = {}
    if chained:
        last = 0
        for t in range(1, T):
            out[t] = _mean(formula, F[:, t], F[:, t - 1], w)
            if not np.isfinite(out[t]) and last < t - 1:
                value = _mean(formula, F[:, t], F[:, last], w)
                if np.isfinite(value):
                    bridges[t] = (last, value)
            if np.isfinite(F[:, t]).any():
                last = t
    else:
        for t in range(1, T):
            out[t] = _mean(formula, F[:, t], F[:, 0], w)
    return out, bridges


def chain_fill(R: np.ndarray, chained: bool, weights: np.ndarray, geometric: bool, how: str = "higher-level",
               bridges: list[dict[int, tuple[int, float]]] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Levels of components (rows) from their relatives ``R``: links between consecutive periods (``chained``) or
    levels against the first period (direct), 1 in the first. A component with no relative in a period moves by the
    weighted change of the others that have one (``"higher-level"``), stays (``"carry-forward"``), or is refused
    (``"error"``); a component priced again after a gap moves by its ``bridges`` from its level before the gap. Returns
    the levels, the cells filled, and the periods where no component had a relative (each then carried)."""
    n, T = R.shape
    L = np.full((n, T), np.nan)
    L[:, 0] = R[:, 0]
    filled = np.zeros((n, T), dtype=bool)
    none = np.zeros(T, dtype=bool)
    for t in range(1, T):
        prev = L[:, t - 1]
        prov = prev * R[:, t] if chained else R[:, t].copy()
        for i, bridge in enumerate(bridges or ()):
            if t in bridge and not np.isfinite(prov[i]) and np.isfinite(L[i, bridge[t][0]]):
                prov[i] = L[i, bridge[t][0]] * bridge[t][1]
        live = np.isfinite(prev)
        ok = np.isfinite(prov) & live & (weights > 0)
        gap = live & ~np.isfinite(prov)
        if gap.any():
            if how == "error":
                raise DataError(f"{int(gap.sum())} of {n} components have no matched prices in period {t + 1} of {T}")
            if how == "carry-forward" or not ok.any():
                link = 1.0
                none[t] = not ok.any()
            else:
                r = prov[ok] / prev[ok]
                w = weights[ok] / weights[ok].sum()
                link = float(np.exp((w * np.log(r)).sum())) if geometric else float((w * r).sum())
            prov[gap] = prev[gap] * link
            filled[gap, t] = True
        L[:, t] = prov
    return L, filled, none


def combine(L: np.ndarray, weights: np.ndarray, geometric: bool) -> np.ndarray:
    """The weighted (arithmetic or geometric) mean of index levels, column by column, over the components present."""
    out = np.full(L.shape[1], np.nan)
    for t in range(L.shape[1]):
        ok = np.isfinite(L[:, t]) & (weights > 0)
        if ok.any():
            w = weights[ok] / weights[ok].sum()
            out[t] = float(np.exp((w * np.log(L[ok, t])).sum())) if geometric else float((w * L[ok, t]).sum())
    return out


def compute(prices: pd.DataFrame, ea: ElementaryAggregate, *, weights: Any = None, strata: Any = None,
            max_imputed: int | None = None, label: str = "the aggregate") -> ElementaryResult:
    """``elementary_index`` with an ``ElementaryAggregate``: ``prices`` a row per product and a column per period (in
    time order; the first is the price reference period), ``weights`` the products' weights for the weighted formulas,
    ``strata`` each product's stratum (with ``ea.strata``); ``max_imputed`` the limit when the aggregate sets none.
    Strata are combined by the weighted mean of their levels, geometric for the geometric formulas."""
    P = prices.to_numpy(dtype=float)
    n, T = P.shape
    periods = prices.columns
    w = _weights(n, weights)
    if ea.weighted and weights is None:
        raise DataError(f"{label}: the {ea.formula} formula weights the products; give their weights")
    if ea.strata:
        if strata is None:
            raise DataError(f"{label} has strata: give each product's stratum")
        classes = np.asarray([str(s) for s in strata], dtype=object)
        unknown = sorted(set(classes) - set(ea.strata))
        if unknown:
            raise DataError(f"{label}: {len(unknown)} strata without a weight in the specification")
    else:
        classes = np.zeros(n, dtype=object)
    limit = ea.max_imputed if ea.max_imputed is not None else max_imputed
    F, imputed, dropped = _fill(P, ea.formula, ea.imputation, w, classes, limit)
    geometric = ea.formula in GEOMETRIC
    names = list(ea.strata) if ea.strata else [0]
    found = [_relatives(np.where((classes == s)[:, None], F, np.nan), ea.formula, ea.chained, w) for s in names]
    R = np.vstack([r for r, _ in found])
    R[:, 0] = [1.0 if np.isfinite(P[classes == s, 0]).any() else np.nan for s in names]
    if not np.isfinite(R[:, 0]).all():
        raise DataError(f"{label}: {int((~np.isfinite(R[:, 0])).sum())} of {len(names)} "
                        f"{'strata have' if ea.strata else 'aggregate has'} no price in the price reference period {periods[0]}")
    sw = np.array([ea.strata[s] for s in names]) if ea.strata else np.ones(1)
    how = "carry-forward" if ea.fallback == "carry-forward" else "higher-level"
    S, filled, none = chain_fill(R, ea.chained, sw, geometric, how, [b for _, b in found])
    level = combine(S, sw, geometric)
    rel = np.r_[1.0, level[1:] / level[:-1]] if ea.chained else level.copy()
    rel[none] = np.nan
    bridges: dict[Any, tuple[Any, float]] = {}
    if ea.chained:  # priced again after a period with no prices: the change since the last priced period
        for t in range(1, T):
            if none[t - 1] and not none[t]:
                s = max(u for u in range(t) if not none[u])
                bridges[periods[t]] = (periods[s], float(level[t] / level[s]))
                rel[t] = np.nan
    priced = np.isfinite(P).sum(axis=0)
    if ea.chained:
        matched = [int(np.isfinite(P[:, 0]).sum())] + [int((np.isfinite(F[:, t]) & np.isfinite(F[:, t - 1])).sum())
                                                         for t in range(1, T)]
    else:
        matched = [int((np.isfinite(F[:, t]) & np.isfinite(F[:, 0])).sum()) for t in range(T)]
    counts = pd.DataFrame({"priced": priced.astype(int), "matched": matched}, index=periods)
    counts["imputed"] = sum((m.sum(axis=0) for m in imputed.values()), np.zeros(T)).astype(int)
    counts["method"] = ea.imputation
    counts["left_out"] = dropped.sum(axis=0).astype(int)
    counts["strata_filled"] = (filled.sum(axis=0) if ea.strata else np.zeros(T)).astype(int)
    return ElementaryResult(pd.Series(rel, index=periods), pd.Series(level * 100.0, index=periods), counts, ea.chained,
                            bridges)


def elementary_index(prices: pd.DataFrame, formula: ElementaryFormula = "jevons", *, chained: bool = True,
                     imputation: Imputation = "exclude", weights: Any = None, max_imputed: int | None = None) -> pd.Series:
    """The index of one elementary aggregate, 100 in the first period: ``prices`` has a row per product and a column
    per period in time order (missing prices as NaN), ``formula`` one of ``ELEMENTARY_FORMULAS``, ``chained`` month
    to month or direct, ``imputation`` of missing prices (``IMPUTATIONS``), ``weights`` the products' weights for
    ``laspeyres`` and ``geometric_laspeyres``. The counts of products priced, matched and imputed are in
    ``attrs["counts"]``."""
    if not isinstance(prices, pd.DataFrame):
        raise SpecificationError("prices is a DataFrame: a row per product, a column per period")
    if formula in WEIGHTED and weights is None:
        raise DataError(f"the {formula} formula weights the products; give their weights")
    if formula not in WEIGHTED and weights is not None:
        raise SpecificationError(f"the {formula} formula is unweighted; weights are for {' and '.join(WEIGHTED)}")
    w = None if weights is None else (pd.Series(weights).reindex(prices.index).to_numpy(dtype=float)
                                      if isinstance(weights, (Mapping, pd.Series)) else weights)
    out = compute(prices, ElementaryAggregate(None, formula, chained, imputation=imputation, fallback="error"),
                  weights=w, max_imputed=max_imputed)
    if out.unpriced.any():
        raise DataError(f"no matched prices in {int(out.unpriced.sum())} period(s): the index cannot be continued there")
    levels = out.levels.rename(f"{formula} index")
    levels.attrs["counts"] = out.counts
    return levels
