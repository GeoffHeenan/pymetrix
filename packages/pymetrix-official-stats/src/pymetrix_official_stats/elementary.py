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

from .quality import EXPLICIT, QUALITY_METHODS, QualityAdjustment

__all__ = ["ELEMENTARY_FORMULAS", "FALLBACKS", "IMPUTATIONS", "ElementaryAggregate", "ElementaryResult", "chain_fill", "combine",
           "elementary_index"]  # replacements and quality adjustment: pymetrix_official_stats.quality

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
    for part of the year), ``regulated`` (a fixed or regulated price, where carrying forward is accepted) and
    ``quality``, how replacements are linked in (a ``QualityAdjustment``, or a method's name; overlap by default)."""

    code: str | None = None
    formula: ElementaryFormula = "jevons"
    chained: bool = True
    strata: Mapping[str, float] = field(default_factory=dict)
    imputation: Imputation = "class-mean"
    fallback: Fallback = "higher-level"
    max_imputed: int | None = None
    seasonal: bool = False
    regulated: bool = False
    quality: QualityAdjustment = field(default_factory=QualityAdjustment)

    def __post_init__(self) -> None:
        if isinstance(self.quality, str):
            object.__setattr__(self, "quality", QualityAdjustment(self.quality))  # type: ignore[arg-type]
        if not isinstance(self.quality, QualityAdjustment):
            raise SpecificationError(f"quality is a QualityAdjustment or a method's name, not {type(self.quality).__name__}")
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
        return f"{name}, {form}; missing prices: {self.imputation}; replacements: {self.quality.describe()}"


@dataclass
class ElementaryResult:
    """An aggregate's relatives and what was done to compute them. ``relatives`` are the links between consecutive
    periods (chained) or the levels against the first period (direct), 1 in the first period and NaN where the
    aggregate had no matched prices (for the level above to fill); ``levels`` the index, 100 in the first period, with
    such gaps carried; ``bridges``, for a chained aggregate priced again after such a gap, the period priced last and
    the change since (``{period: (last, relative)}``), for the level above to continue from; ``counts`` per period the
    products priced, matched, imputed (by ``method``) and left out after the imputation limit, strata filled,
    replacements linked in, those quality-adjusted explicitly, and products that reached the imputation limit and were
    neither priced again nor replaced (``replacement_due``); ``replacements`` the replacements by period and method.
    Counts, never prices."""

    relatives: pd.Series
    levels: pd.Series
    counts: pd.DataFrame
    chained: bool
    bridges: dict[Any, tuple[Any, float]] = field(default_factory=dict)
    replacements: pd.DataFrame = field(default_factory=lambda: pd.DataFrame({"period": [], "method": [], "count": []}))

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
    out = _impute(P, formula, imputation, w, classes, max_imputed)
    return out.F, out.imputed, out.dropped


@dataclass
class _Takeover:
    """A replacement taking over a product's place (its slot) in period ``t``: the replaced and the replacing
    products' rows in the quotes, and the method asked for."""

    slot: int
    t: int
    old: int
    new: int
    method: str


@dataclass
class _Replacing:
    """What the imputation needs to link replacements in: the takeovers by period, the products' own prices (a row
    per product, before they were put in slots), their attributes (sizes, option values, characteristics; a row per
    product) and the quality adjustment."""

    takeovers: dict[int, list[_Takeover]]
    raw: np.ndarray
    attributes: pd.DataFrame | None
    quality: QualityAdjustment


@dataclass
class _Filled:
    F: np.ndarray  # prices, missing ones imputed
    imputed: dict[str, np.ndarray]  # cells imputed, by method
    dropped: np.ndarray  # cells left out after the imputation limit
    G: np.ndarray  # the quality-adjusted price of a replacement in the period before it took over (else NaN)
    H: np.ndarray  # the replaced product's price it was adjusted from (else NaN)
    used: list[tuple[int, int, str]]  # (slot, period, method) for each replacement linked in
    due: np.ndarray  # cells where a product reached the imputation limit and was never priced again


def _impute(P: np.ndarray, formula: str, imputation: str, w: np.ndarray, classes: np.ndarray,
            max_imputed: int | None, replacing: _Replacing | None = None) -> _Filled:
    """``_fill``, with replacements linked in (``pymetrix_official_stats.quality``): in a takeover period, the
    replacement's quality-adjusted price in the period before (``G``) stands for its previous price."""
    F = P.copy()
    n, T = P.shape
    imputed = np.zeros((n, T), dtype=bool)
    dropped = np.zeros((n, T), dtype=bool)
    due = np.zeros((n, T), dtype=bool)
    G = np.full((n, T), np.nan)
    H = np.full((n, T), np.nan)
    used: list[tuple[int, int, str]] = []
    run = np.zeros(n, dtype=int)  # consecutive periods imputed so far
    stale = np.zeros(n, dtype=bool)  # past the limit, until priced again
    for t in range(1, T):
        observed = np.isfinite(P[:, t])
        if replacing is not None and t in replacing.takeovers:
            for k, s, method in _link_in(replacing, replacing.takeovers[t], F, G, H, P, t, formula, w, classes):
                used.append((k, s, method))
        prev = np.where(np.isfinite(G[:, t]), G[:, t], F[:, t - 1])
        stale &= ~observed
        dropped[stale, t] = True
        if imputation == "exclude":
            continue
        missing = ~observed & np.isfinite(F[:, t - 1])
        links: dict[Any, float] = {}
        for i in np.flatnonzero(missing):
            if max_imputed is not None and run[i] >= max_imputed:
                dropped[i, t] = True
                due[i, t] = not stale[i]
                stale[i] = True
                continue
            if imputation == "carry-forward":
                F[i, t] = F[i, t - 1]
            else:
                key = classes[i] if imputation == "class-mean" else None
                if key not in links:
                    same = np.ones(n, dtype=bool) if key is None else classes == key
                    obs = same & np.isfinite(P[:, t])  # the others' observed prices, from their previous (filled) ones
                    links[key] = _mean(formula, np.where(obs, P[:, t], np.nan), np.where(obs, prev, np.nan), w)
                if not np.isfinite(links[key]):
                    continue  # nothing to impute from: the product stays out of this period
                F[i, t] = F[i, t - 1] * links[key]
            imputed[i, t] = True
        run = np.where(imputed[:, t], run + 1, 0)
    for i, t in zip(*np.nonzero(due)):  # priced again later (or replaced): not due
        if np.isfinite(P[i, t:]).any():
            due[i, t] = False
    return _Filled(F, {imputation: imputed} if imputation != "exclude" else {}, dropped, G, H, used, due)


def _class_link(formula: str, P: np.ndarray, prev: np.ndarray, t: int, w: np.ndarray, rows: np.ndarray) -> float:
    """The formula's mean change from ``prev`` to period ``t`` over ``rows`` (NaN when none is priced in both)."""
    return _mean(formula, np.where(rows, P[:, t], np.nan), np.where(rows, prev, np.nan), w)


def _link_in(rep: _Replacing, here: list[_Takeover], F: np.ndarray, G: np.ndarray, H: np.ndarray, P: np.ndarray, t: int,
             formula: str, w: np.ndarray, classes: np.ndarray) -> list[tuple[int, int, str]]:
    """Each replacement taking over in ``t``: its quality-adjusted price in t-1 (into ``G``) and the replaced
    product's price there (into ``H``), by its method; returns (slot, period, method used)."""
    n = len(F)
    qa = rep.quality
    taking = np.zeros(n, dtype=bool)
    taking[[x.slot for x in here]] = True
    prev_now = F[:, t - 1]
    out: list[tuple[int, int, str]] = []
    later: list[tuple[_Takeover, float]] = []

    def others(k: int) -> np.ndarray:
        rows = ~taking & np.isfinite(P[:, t]) & np.isfinite(prev_now)
        rows[k] = False
        if (rows & (classes == classes[k])).any():
            rows &= classes == classes[k]
        return rows

    for x in here:
        k = x.slot
        old, new = rep.raw[x.old], rep.raw[x.new]
        p_prev = F[k, t - 1] if np.isfinite(F[k, t - 1]) else _bridge_gap(F, P, k, t, formula, w)
        method = x.method
        if method == "overlap":
            both = np.flatnonzero(np.isfinite(old[:t]) & np.isfinite(new[:t]))
            if both.size:
                s = int(both[-1])
                G[k, t], H[k, t] = p_prev * new[s] / old[s], p_prev
                out.append((k, t, "overlap"))
                continue
            method = qa.fallback
        if method == "class-mean":
            later.append((x, p_prev))
            continue
        G[k, t], H[k, t] = _explicit(rep, x, method, p_prev, P, F, t, formula, w, others(k)), p_prev
        out.append((k, t, method))
    for x, p_prev in later:  # the mean change of this period's comparable or explicitly adjusted replacements
        k = x.slot
        alike = np.zeros(n, dtype=bool)
        for k2, _, m in out:
            if m in ("comparable",) + EXPLICIT and np.isfinite(G[k2, t]) and classes[k2] == classes[k]:
                alike[k2] = True
        link = _class_link(formula, P, G[:, t], t, w, alike) if alike.any() else np.nan
        if np.isfinite(link):
            G[k, t], H[k, t] = P[k, t] / link, p_prev
            out.append((k, t, "class-mean"))
        else:
            G[k, t], H[k, t] = _explicit(rep, x, "bridged-overlap", p_prev, P, F, t, formula, w, others(k)), p_prev
            out.append((k, t, "bridged-overlap"))
    return out


def _explicit(rep: _Replacing, x: _Takeover, method: str, p_prev: float, P: np.ndarray, F: np.ndarray, t: int,
              formula: str, w: np.ndarray, rows: np.ndarray) -> float:
    """The replacement's quality-adjusted price in t-1 by ``method`` (all but overlap and class mean)."""
    k = x.slot
    if method == "comparable":
        return p_prev
    if method == "link-to-show-no-change":
        return float(P[k, t])
    if method == "bridged-overlap":
        link = _class_link(formula, P, F[:, t - 1], t, w, rows)
        return float(P[k, t] / link) if np.isfinite(link) else np.nan
    qa = rep.quality
    attrs = rep.attributes
    if method == "quantity":
        z_old, z_new = _attribute(attrs, x.old, qa.size), _attribute(attrs, x.new, qa.size)
        if not (z_old > 0 and z_new > 0):
            raise DataError(f"quantity adjustment needs both products' sizes, positive, in the {qa.size!r} column")
        return p_prev * z_new / z_old
    if method == "option-cost":
        v = _attribute(attrs, x.new, qa.option)
        if not np.isfinite(v):
            raise DataError(f"option-cost adjustment needs the option's value on the replacement, in the {qa.option!r} column")
        return p_prev + v
    # hedonic
    from .quality import fit_hedonic

    chars = qa.characteristics
    coef = qa.coefficients
    if coef is None:  # fitted on the aggregate's products priced in t-1
        if attrs is None or any(c not in attrs.columns for c in chars):
            raise DataError(f"hedonic adjustment needs the characteristics as columns of the quotes ({', '.join(chars)})")
        table = attrs[list(chars)].assign(price=rep.raw[:, t - 1])
        coef = fit_hedonic(table, chars, qa.form)
    z_new = {c: _attribute(attrs, x.new, c) for c in chars}
    if not all(np.isfinite(v) for v in z_new.values()):
        raise DataError("hedonic adjustment needs the replacement's characteristics: one is missing")
    predicted_new = qa.predict(z_new, coef)
    if qa.hedonic == "imputation":
        return predicted_new
    z_old = {c: _attribute(attrs, x.old, c) for c in chars}
    if not all(np.isfinite(v) for v in z_old.values()):
        raise DataError("hedonic adjustment needs the replaced product's characteristics: one is missing")
    return p_prev * predicted_new / qa.predict(z_old, coef)


def _attribute(attrs: pd.DataFrame | None, row: int, column: str) -> float:
    if attrs is None or column not in attrs.columns:
        return np.nan
    value = pd.to_numeric(pd.Series([attrs[column].iloc[row]]), errors="coerce").iloc[0]
    return float(value)


def _bridge_gap(F: np.ndarray, P: np.ndarray, k: int, t: int, formula: str, w: np.ndarray) -> float:
    """The replaced product's price in t-1 when it was left out there (past the imputation limit): its last price
    moved on by the aggregate's other products' changes since."""
    known = np.flatnonzero(np.isfinite(F[k, :t]))
    if not known.size:
        return np.nan
    u = int(known[-1])
    value = F[k, u]
    rows = np.ones(len(F), dtype=bool)
    rows[k] = False
    for v in range(u + 1, t):
        link = _mean(formula, np.where(rows, F[:, v], np.nan), np.where(rows, F[:, v - 1], np.nan), w)
        if not np.isfinite(link):
            return np.nan
        value *= link
    return float(value)


def _relatives(F: np.ndarray, formula: str, chained: bool, w: np.ndarray, G: np.ndarray | None = None,
               H: np.ndarray | None = None) -> tuple[np.ndarray, dict[int, tuple[int, float]]]:
    """Links between consecutive periods (chained) or levels against the first period (direct), NaN when unmatched;
    and, chained, the bridges over a gap: for a period priced again after periods with no prices at all, the formula
    between it and the last period priced (``{t: (s, relative)}``), so that the gap's filled links do not carry on.
    A replacement taking over in t is compared, chained, with its quality-adjusted price in t-1 (``G``); direct, its
    base price is set so that the index in t-1 stays as it was (the module docstring of ``quality``)."""
    T = F.shape[1]
    out = np.full(T, np.nan)
    out[0] = 1.0
    bridges: dict[int, tuple[int, float]] = {}
    G = np.full(F.shape, np.nan) if G is None else G
    H = np.full(F.shape, np.nan) if H is None else H
    if chained:
        last = 0
        for t in range(1, T):
            prev = np.where(np.isfinite(G[:, t]), G[:, t], F[:, t - 1])
            out[t] = _mean(formula, F[:, t], prev, w)
            if not np.isfinite(out[t]) and last < t - 1:
                value = _mean(formula, F[:, t], F[:, last], w)
                if np.isfinite(value):
                    bridges[t] = (last, value)
            if np.isfinite(F[:, t]).any():
                last = t
    else:
        base = F[:, 0].copy()
        for t in range(1, T):
            for k in np.flatnonzero(np.isfinite(G[:, t])):
                if formula == "dutot":
                    before = _mean("dutot", np.where(np.isfinite(F[:, t - 1]), F[:, t - 1], np.nan), base, w)
                    if not np.isfinite(F[k, t - 1]):  # the replaced product was left out in t-1: as if it had not been
                        m = np.isfinite(F[:, t - 1]) & np.isfinite(base)
                        before = float((F[m, t - 1].sum() + H[k, t]) / (base[m].sum() + base[k])) if m.any() else np.nan
                    base[k] = base[k] + (G[k, t] - H[k, t]) / before
                else:
                    base[k] = base[k] * G[k, t] / H[k, t]
                if not base[k] > 0:
                    base[k] = np.nan
            out[t] = _mean(formula, F[:, t], base, w)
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


def _slots(labels: list[Any], P: np.ndarray, replacements: Any, quality: QualityAdjustment,
           label: str) -> tuple[np.ndarray, list[int], list[_Takeover]]:
    """Each product's place in the aggregate (its slot), continued by its replacements: the slots' prices (a
    replacement's from its takeover period on), the product each slot began with, and the takeovers. Messages count
    products; they never name one."""
    pos = {str(k): i for i, k in enumerate(labels)}
    new_of: dict[int, int] = {}
    old_of: dict[int, int] = {}
    methods: dict[int, str] = {}
    for item in replacements or ():
        old, new, method = (tuple(item) + (None,))[:3]
        if str(old) not in pos or str(new) not in pos:
            raise DataError(f"{label}: a replacement names a product (or replaced product) not priced in the aggregate")
        i, j = pos[str(old)], pos[str(new)]
        if i == j:
            raise DataError(f"{label}: a product is marked as replacing itself")
        if j in old_of or i in new_of:
            raise DataError(f"{label}: a product is replaced twice, or replaces two products")
        if not isinstance(method, str) or not method.strip():  # None, NaN or blank: the aggregate's method
            method = None
        if method is not None and method not in QUALITY_METHODS:
            raise DataError(f"{label}: a replacement's quality method is one of {', '.join(QUALITY_METHODS)}, "
                            f"not {method!r}")
        new_of[i], old_of[j] = j, i
        methods[j] = method or quality.method
    T = P.shape[1]
    rows, starts, takeovers = [], [], []
    seen: set[int] = set()
    for root in range(len(labels)):
        if root in old_of:
            continue
        chain = [root]
        while chain[-1] in new_of:
            if new_of[chain[-1]] in chain:
                raise DataError(f"{label}: replacements form a loop")
            chain.append(new_of[chain[-1]])
        seen.update(chain)
        k = len(rows)
        row = P[root].copy()
        current = root
        for new in chain[1:]:
            last = np.flatnonzero(np.isfinite(P[current]))
            if not last.size:  # the replaced product was not priced in the span: the replacement starts afresh
                row = P[new].copy()
                current = new
                continue
            after = np.flatnonzero(np.isfinite(P[new]) & (np.arange(T) > last[-1]))
            if not after.size:  # not yet taken over (or not priced after): its prices are overlap prices only
                break
            t = int(after[0])
            row[t:] = P[new, t:]
            if t > 0:
                takeovers.append(_Takeover(k, t, current, new, methods[new]))
            current = new
        rows.append(row)
        starts.append(root)
    if len(seen) < len(labels):
        raise DataError(f"{label}: replacements form a loop")
    return (np.vstack(rows) if rows else np.empty((0, T))), starts, takeovers


def compute(prices: pd.DataFrame, ea: ElementaryAggregate, *, weights: Any = None, strata: Any = None,
            max_imputed: int | None = None, label: str = "the aggregate", replacements: Any = None,
            attributes: pd.DataFrame | None = None) -> ElementaryResult:
    """``elementary_index`` with an ``ElementaryAggregate``: ``prices`` a row per product and a column per period (in
    time order; the first is the price reference period), ``weights`` the products' weights for the weighted formulas,
    ``strata`` each product's stratum (with ``ea.strata``); ``max_imputed`` the limit when the aggregate sets none.
    ``replacements`` are (replaced product, replacement[, method]) by the products' labels, linked in by
    ``ea.quality`` (or the method given), with ``attributes`` (a row per product, as ``prices``: sizes, option values,
    characteristics) for the explicit methods. Strata are combined by the weighted mean of their levels, geometric
    for the geometric formulas."""
    P0 = prices.to_numpy(dtype=float)
    n0, T = P0.shape
    periods = prices.columns
    w0 = _weights(n0, weights)
    if ea.weighted and weights is None:
        raise DataError(f"{label}: the {ea.formula} formula weights the products; give their weights")
    if ea.strata:
        if strata is None:
            raise DataError(f"{label} has strata: give each product's stratum")
        classes0 = np.asarray([str(s) for s in strata], dtype=object)
        unknown = sorted(set(classes0) - set(ea.strata))
        if unknown:
            raise DataError(f"{label}: {len(unknown)} strata without a weight in the specification")
    else:
        classes0 = np.zeros(n0, dtype=object)
    P, starts, takeovers = _slots(list(prices.index), P0, replacements, ea.quality, label)
    n = len(P)
    w, classes = w0[starts], classes0[starts]
    replacing = None
    if takeovers:
        if attributes is not None:
            attributes = attributes.reset_index(drop=True)
        by_t: dict[int, list[_Takeover]] = {}
        for x in takeovers:
            by_t.setdefault(x.t, []).append(x)
        replacing = _Replacing(by_t, P0, attributes, ea.quality)
    limit = ea.max_imputed if ea.max_imputed is not None else max_imputed
    out = _impute(P, ea.formula, ea.imputation, w, classes, limit, replacing)
    F, imputed, dropped = out.F, out.imputed, out.dropped
    geometric = ea.formula in GEOMETRIC
    names = list(ea.strata) if ea.strata else [0]
    found = []
    for s in names:
        mask = (classes == s)[:, None]
        found.append(_relatives(np.where(mask, F, np.nan), ea.formula, ea.chained, w, np.where(mask, out.G, np.nan),
                                np.where(mask, out.H, np.nan)))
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
    prev = np.where(np.isfinite(out.G), out.G, np.c_[np.full(n, np.nan), F[:, :-1]])
    if ea.chained:
        matched = [int(np.isfinite(P[:, 0]).sum())] + [int((np.isfinite(F[:, t]) & np.isfinite(prev[:, t])).sum())
                                                         for t in range(1, T)]
    else:
        matched = [int((np.isfinite(F[:, t]) & np.isfinite(F[:, 0])).sum()) for t in range(T)]
    counts = pd.DataFrame({"priced": priced.astype(int), "matched": matched}, index=periods)
    counts["imputed"] = sum((m.sum(axis=0) for m in imputed.values()), np.zeros(T)).astype(int)
    counts["method"] = ea.imputation
    counts["left_out"] = dropped.sum(axis=0).astype(int)
    counts["strata_filled"] = (filled.sum(axis=0) if ea.strata else np.zeros(T)).astype(int)
    replaced = np.zeros(T, dtype=int)
    adjusted = np.zeros(T, dtype=int)
    rows = []
    for _, t, method in out.used:
        replaced[t] += 1
        adjusted[t] += method in EXPLICIT
        rows.append((periods[t], method))
    counts["replaced"] = replaced
    counts["quality_adjusted"] = adjusted
    counts["replacement_due"] = out.due.sum(axis=0).astype(int)
    linked = (pd.DataFrame(rows, columns=["period", "method"]).value_counts().rename("count").reset_index()
              if rows else pd.DataFrame({"period": [], "method": [], "count": []}))
    return ElementaryResult(pd.Series(rel, index=periods), pd.Series(level * 100.0, index=periods), counts, ea.chained,
                            bridges, linked)


def elementary_index(prices: pd.DataFrame, formula: ElementaryFormula = "jevons", *, chained: bool = True,
                     imputation: Imputation = "exclude", weights: Any = None, max_imputed: int | None = None,
                     replacements: Mapping[Any, Any] | None = None, quality: QualityAdjustment | str = "overlap",
                     attributes: pd.DataFrame | None = None) -> pd.Series:
    """The index of one elementary aggregate, 100 in the first period: ``prices`` has a row per product and a column
    per period in time order (missing prices as NaN), ``formula`` one of ``ELEMENTARY_FORMULAS``, ``chained`` month
    to month or direct, ``imputation`` of missing prices (``IMPUTATIONS``), ``weights`` the products' weights for
    ``laspeyres`` and ``geometric_laspeyres``. ``replacements`` maps each replacement to the product it replaces (or
    to ``(product, method)``), linked in by ``quality`` (a ``QualityAdjustment`` or a method's name), with
    ``attributes`` a row per product for the explicit methods (sizes, option values, characteristics). The counts of
    products priced, matched, imputed and replaced are in ``attrs["counts"]``, the replacements by method in
    ``attrs["replacements"]``."""
    if not isinstance(prices, pd.DataFrame):
        raise SpecificationError("prices is a DataFrame: a row per product, a column per period")
    if formula in WEIGHTED and weights is None:
        raise DataError(f"the {formula} formula weights the products; give their weights")
    if formula not in WEIGHTED and weights is not None:
        raise SpecificationError(f"the {formula} formula is unweighted; weights are for {' and '.join(WEIGHTED)}")
    w = None if weights is None else (pd.Series(weights).reindex(prices.index).to_numpy(dtype=float)
                                      if isinstance(weights, (Mapping, pd.Series)) else weights)
    pairs = []
    for new, old in dict(replacements or {}).items():
        old, method = (old if isinstance(old, tuple) else (old, None))
        pairs.append((old, new, method))
    if attributes is not None:
        attributes = attributes.reindex(prices.index)
    ea = ElementaryAggregate(None, formula, chained, imputation=imputation, fallback="error", quality=quality)  # type: ignore[arg-type]
    out = compute(prices, ea, weights=w, max_imputed=max_imputed, replacements=pairs, attributes=attributes)
    if out.unpriced.any():
        raise DataError(f"no matched prices in {int(out.unpriced.sum())} period(s): the index cannot be continued there")
    levels = out.levels.rename(f"{formula} index")
    levels.attrs["counts"] = out.counts
    levels.attrs["replacements"] = out.replacements
    return levels
