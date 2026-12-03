"""Index numbers: rebasing, splicing, deflating, index formulas, chain-linking and contributions to growth.

    cpi20 = rebase(cpi, 2020)                         # 100 on average in 2020 ("2020Q1", or "2019:2021" averaged)
    long = splice(old_cpi, new_cpi)                   # the old series' growth back-cast onto the new level
    real = deflate(nominal, deflator, base=2020)      # in 2020 prices
    p = price_index(prices, quantities, formula="fisher", chained=True)
    cl = chain_link(values, prices, method="annual-overlap", reference=2020)   # components, total, discrepancy
    pp = contributions_to_growth(values, prices, method="fisher")             # percentage points, adding up

The operations every statistics office, central bank and ministry applies to its series, on pandas objects (a
``Series``, or a ``DataFrame`` with a column per item or component and a row per period). ``rebase``, ``splice`` and
``deflate`` are also formula functions (``rebase(cpi, 2020)`` in a derived series); ``with_index``,
``with_chain_linked`` and ``with_contributions`` add the others' results to a ``Dataset``, as the Index numbers
dialog does.

**Rebasing.** ``rebase(x, base, value=100)`` divides ``x`` by its average over the base and multiplies by ``value``:
the base is a period (``2020``, ``"2020Q1"``, ``"2020-03"``), every period of the data within it averaged (2020's four
quarters for quarterly data), or a span ``"2019:2021"`` (or a pair). Rebasing changes the level, not the growth.

**Splicing.** ``splice(old, new, at=None, method="ratio", backcast=True)`` joins a discontinued series and its
replacement at an overlap: the period ``at`` (or the average over a span), by default the first period both have. With
``method="ratio"`` the link factor is ``k = mean(new[at]) / mean(old[at])`` and the old series, times ``k``, carries
the new one back before the overlap (back-casting: the old series' growth on the new level); with
``backcast=False`` the new series, divided by ``k``, carries the old one forward after it. ``method="difference"``
shifts by ``k = mean(new[at]) - mean(old[at])`` instead (for rates and balances, where ratios mean nothing). The
link factor is ``link_factor(old, new, at, method)``, and the spliced series carries it in ``attrs["link_factor"]``.

**Deflating.** ``deflate(nominal, price, base=None, value=100)`` is ``nominal * value / price``: the price index
(rebased to ``value`` at ``base`` first, when given) taken out of a current-price series, which is then in the
prices of the base. ``implicit_deflator(nominal, real, value=100)`` is ``value * nominal / real``.

**Index formulas.** From prices ``p`` and quantities ``q`` of N items (or values and prices: ``q = v / p``), between
a reference period 0 and period t:

    Laspeyres  P = sum p_t q_0 / sum p_0 q_0         Paasche  P = sum p_t q_t / sum p_0 q_t
    Fisher     P = sqrt(Laspeyres * Paasche)         Törnqvist  log P = sum_i (s_i0 + s_it) / 2 * log(p_it / p_i0)

with s_i the items' value shares; the quantity indices swap the roles of p and q (``quantity_index``). Fixed-base
indices compare every period with the base (a span as reference: each item's unit value, sum v / sum q, and its
average quantity over the span); chained indices multiply the links between consecutive periods. Either is then
normalised to ``value`` on average over ``base`` (the first period by default). Elementary aggregates (Jevons,
Dutot, Carli over prices without weights) are left to the statistics-office plugin.

**Chain-linking** (IMF, Quarterly National Accounts Manual, 2017, chapter 8). Each component i of an aggregate has
quarterly (or monthly, or annual) quantities q_i and prices p_i, or current-price values v_i and a price index (its
deflator: a component's price may be scaled freely). Its annual average price is pbar_i(y) = sum_q v_i / sum_q q_i,
and its volume at the previous year's prices W_i(y, q) = q_i(y, q) pbar_i(y - 1) (the first year at its own prices).
For a set S of components (the aggregate, or one component), with V_S(y) its annual value at current prices:

    annual overlap      CL(y, q) = W_S(y, q) L(y),   L(y) = CL_A(y - 1) / V_S(y - 1),   CL_A(y) = sum_q CL(y, q)
    one-quarter overlap CL(y, q) = W_S(y, q) CL(y - 1, 4) / X_S(y - 1, 4)
    over the year       CL(y, q) = W_S(y, q) CL(y - 1, q) / X_S(y - 1, q)

where X_S(y, q) = sum_i q_i(y, q) pbar_i(y) is a quarter at its own year's average prices (the one-quarter overlap
links at the last period of the year, Q4 or December). The annual overlap keeps the quarters adding up to the annual
chain-linked Laspeyres volume; the other two keep the quarter-to-quarter (or year-on-year) growth across the link.
Every series is then scaled so its annual sum in the ``reference`` year equals the current-price value of that year.
With current-price values and values at previous-year prices (``previous_year_prices``, the form national accounts
are often kept in), W is given; only the annual overlap is then possible, and the first year's quarters follow its
values at previous-year prices pro rata. Chain-linked components do not add up to the chain-linked total (except in
the reference year and, for the annual overlap, the year after it): ``chain_link`` reports the gap as the
``discrepancy`` column, total less the sum of the components, rather than hiding it.

**Contributions to growth.** ``contributions_to_growth`` splits each period's percentage change of the aggregate
into components' contributions, in percentage points, that add up to it exactly. For a chained Fisher index (the
BEA's): with V_i the previous period's values, r_i and p_i the quantity and price relatives, P the Fisher price
index between the two periods and Q the Fisher quantity index,

    C_i = (p_i / P + 1) V_i (r_i - 1) / sum_j (p_j / P + 1) V_j,     sum_i C_i = Q - 1

(Reinsdorf, Diewert and Ehemann 2002; ``fisher_contributions``). For the annual-overlap chain-linked Laspeyres
aggregate: within a year, ``100 L(y) (W_i(y, q) - W_i(y, q - 1)) / CL(y, q - 1)``; across the year boundary, the
change from Q4 to the previous year's average at the prices of the year before, plus the change from that average to
Q1 at the previous year's prices,

    100 [L(y) (W_i(y, 1) - V_i(y - 1) / 4) + L(y - 1) (W_i,A(y - 1) / 4 - W_i(y - 1, 4))] / CL(y - 1, 4)

which add up because L(y) V_S(y - 1) = L(y - 1) W_S,A(y - 1) (the QNA Manual's decomposition, chapter 8). For
annual data this is ``100 (W_i(y) - V_i(y - 1)) / V_S(y - 1)``. ``method="laspeyres"`` gives the contributions to a
Laspeyres index chained period to period, ``100 V_i (r_i - 1) / sum V``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import DataError, SpecificationError

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["CHAIN_METHODS", "CONTRIBUTION_METHODS", "FORMULAS", "SPLICE_METHODS", "base_periods", "chain_link",
           "contributions_to_growth", "deflate", "fisher_contributions", "implicit_deflator", "link_factor",
           "price_index", "quantity_index", "rebase", "splice", "with_chain_linked", "with_contributions", "with_index"]

FORMULAS = ("laspeyres", "paasche", "fisher", "tornqvist")
CHAIN_METHODS = ("annual-overlap", "one-quarter-overlap", "over-the-year")
CONTRIBUTION_METHODS = ("fisher", "annual-overlap", "laspeyres")
SPLICE_METHODS = ("ratio", "difference")

Formula = Literal["laspeyres", "paasche", "fisher", "tornqvist"]
ChainMethod = Literal["annual-overlap", "one-quarter-overlap", "over-the-year"]
ContributionMethod = Literal["fisher", "annual-overlap", "laspeyres"]
SpliceMethod = Literal["ratio", "difference"]


# -- periods ----------------------------------------------------------------------------------------------------------


def _period(text: Any) -> pd.Period:
    if isinstance(text, pd.Period):
        return text
    if isinstance(text, float) and text.is_integer():
        text = int(text)
    try:
        return pd.Period(str(text).strip())
    except (TypeError, ValueError):
        raise SpecificationError(f"{text!r} is not a period: write a year (2020), a quarter (2020Q1), a month (2020-03) "
                                 "or a span (2019:2021)") from None


def _bounds(base: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last instants a base (a period, a ``"start:end"`` span or a pair) covers."""
    if isinstance(base, (tuple, list)):
        if len(base) != 2:
            raise SpecificationError(f"a span is two periods, first and last, not {base!r}")
        first, last = base
    else:
        if isinstance(base, float) and base.is_integer():
            base = int(base)
        first, _, last = str(base).partition(":")
        last = last or first
    a, b = _period(first), _period(last)
    if b.end_time < a.start_time:
        raise SpecificationError(f"the span {base!r} ends before it starts")
    return a.start_time, b.end_time


def base_periods(index: pd.Index, base: Any) -> np.ndarray:
    """A boolean mask of the periods (or dates) of ``index`` that lie within ``base``: a period (``2020``,
    ``"2020Q1"``), a span ``"2019:2021"`` or a pair of periods."""
    start, end = _bounds(base)
    if isinstance(index, pd.PeriodIndex):
        mask = (index.start_time >= start) & (index.end_time <= end)
    elif isinstance(index, pd.DatetimeIndex):
        mask = (index >= start) & (index <= end)
    else:
        raise DataError("index numbers need a time index (periods or dates)")
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise DataError(f"no period of the data lies within {base!r}: a base is a period at least as long as the data's "
                        "(a year or a quarter for quarterly data)")
    return mask


def _years(index: pd.PeriodIndex) -> tuple[np.ndarray, int]:
    """Each period's year and the number of periods in a year (1, 4, 12)."""
    from .filters import periods_per_year

    if not isinstance(index, pd.PeriodIndex):
        raise DataError("chain-linking needs a period index (annual, quarterly or monthly)")
    try:
        n = int(periods_per_year(index.freqstr))
    except SpecificationError:
        raise DataError(f"chain-linking works on annual, quarterly or monthly data, not {index.freqstr}") from None
    if n not in (1, 4, 12):
        raise DataError(f"chain-linking works on annual, quarterly or monthly data, not {index.freqstr}")
    years = np.asarray(index.asfreq("Y", how="end").year if n > 1 else index.year, dtype=int)
    return years, n


# -- rebasing, splicing, deflating -----------------------------------------------------------------------------------


def _float(x: Any, what: str) -> pd.Series:
    if not isinstance(x, pd.Series):
        raise SpecificationError(f"{what} is a pandas Series with a time index")
    return x.astype(float)


def rebase(x: pd.Series | pd.DataFrame, base: Any, value: float = 100.0) -> pd.Series | pd.DataFrame:
    """``x`` (a series, or each column of a frame) scaled to average ``value`` over ``base``: a period (``2020``,
    ``"2020Q1"``) whose periods of the data are averaged, or a span (``"2019:2021"``, or a pair)."""
    if isinstance(x, pd.DataFrame):
        return x.apply(lambda col: rebase(col, base, value))
    s = _float(x, "the series to rebase")
    level = s[base_periods(s.index, base)]
    if level.isna().any():
        raise DataError(f"{s.name or 'the series'} is missing in part of the base {base!r}: rebase on periods it has")
    mean = float(level.mean())
    if mean == 0 or not np.isfinite(mean):
        raise DataError(f"{s.name or 'the series'} averages {mean:g} over the base {base!r}: nothing to rebase on")
    return s / mean * float(value)


def _aligned(old: pd.Series, new: pd.Series) -> tuple[pd.Series, pd.Series]:
    old, new = _float(old, "old"), _float(new, "new")
    index = old.index.union(new.index).sort_values()
    return old.reindex(index), new.reindex(index)


def _overlap(old: pd.Series, new: pd.Series, at: Any) -> np.ndarray:
    both = (old.notna() & new.notna()).to_numpy()
    if at is None or (isinstance(at, str) and not at.strip()):
        if not both.any():
            raise DataError("the old and new series have no period in common: give the overlap (at=) or extend one")
        mask = np.zeros(len(both), dtype=bool)
        mask[np.flatnonzero(both)[0]] = True
        return mask
    mask = base_periods(old.index, at)
    if (mask & ~both).any():
        raise DataError(f"the old and new series do not both have values throughout the overlap {at!r}")
    return mask


def _factor(old: pd.Series, new: pd.Series, mask: np.ndarray, method: str) -> float:
    if method not in SPLICE_METHODS:
        raise SpecificationError(f"method is one of {', '.join(SPLICE_METHODS)}, not {method!r}")
    a, b = float(old[mask].mean()), float(new[mask].mean())
    if method == "difference":
        return b - a
    if a == 0:
        raise DataError("the old series is zero over the overlap: no ratio to link with (use method='difference')")
    return b / a


def link_factor(old: pd.Series, new: pd.Series, at: Any = None, method: SpliceMethod = "ratio") -> float:
    """The factor that links ``old`` to ``new`` at the overlap ``at`` (a period, or a span averaged; the first period
    both have by default): ``mean(new) / mean(old)`` there, or ``mean(new) - mean(old)`` with ``method="difference"``."""
    old, new = _aligned(old, new)
    return _factor(old, new, _overlap(old, new, at), method)


def splice(old: pd.Series, new: pd.Series, at: Any = None, method: SpliceMethod = "ratio", backcast: bool = True) -> pd.Series:
    """One series from a discontinued ``old`` and its replacement ``new``, linked at the overlap ``at`` (a period, or a
    span averaged; the first period both have by default). ``backcast``: the new series as it is, and before the
    overlap the old series times the link factor (plus it, with ``method="difference"``): the old growth on the new
    level. ``backcast=False``: the old series as it is, and after the overlap the new one divided by (less) the factor.
    The factor is in the result's ``attrs["link_factor"]``."""
    old, new = _aligned(old, new)
    mask = _overlap(old, new, at)
    k = _factor(old, new, mask, method)
    pos = np.arange(len(mask))
    hits = np.flatnonzero(mask)
    if backcast:
        out = new.copy()
        early = pos < hits[0]
        moved = old * k if method == "ratio" else old + k
        out[early] = moved[early]
        name = new.name
    else:
        out = old.copy()
        late = pos > hits[-1]
        moved = new / k if method == "ratio" else new - k
        out[late] = moved[late]
        name = old.name
    out = out.rename(name)
    out.attrs["link_factor"] = k
    return out


def deflate(nominal: pd.Series | pd.DataFrame, price: pd.Series, base: Any = None, value: float = 100.0) -> pd.Series | pd.DataFrame:
    """``nominal`` at constant prices: ``nominal * value / price``, the price index (or deflator) equal to ``value`` in
    its reference period; with ``base``, the index is rebased to ``value`` there first, so the result is in the
    prices of ``base``."""
    p = rebase(price, base, value) if base is not None else _float(price, "the price index")
    if isinstance(nominal, pd.DataFrame):
        return nominal.astype(float).mul(float(value) / p.reindex(nominal.index), axis=0)
    n = _float(nominal, "the nominal series")
    return n * float(value) / p.reindex(n.index)


def implicit_deflator(nominal: pd.Series, real: pd.Series, value: float = 100.0) -> pd.Series:
    """The implicit price deflator ``value * nominal / real``: the price index a current-price series and its volume
    imply (``value`` where they are equal, in the volume's reference year)."""
    n, r = _float(nominal, "the nominal series"), _float(real, "the real series")
    return float(value) * n / r.reindex(n.index)


# -- index formulas ---------------------------------------------------------------------------------------------------


def _frame(x: Any, what: str) -> pd.DataFrame:
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if not isinstance(x, pd.DataFrame):
        raise SpecificationError(f"{what} is a DataFrame: a column per item, a row per period")
    return x.astype(float)


def _prices_quantities(prices: Any, quantities: Any, values: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices and quantities on the same periods and items (columns matched by position): quantities given, or values
    over prices."""
    p = _frame(prices, "prices")
    if (quantities is None) == (values is None):
        raise SpecificationError("give quantities or values (with the prices), one of the two")
    other = _frame(quantities if quantities is not None else values, "quantities" if quantities is not None else "values")
    if other.shape[1] != p.shape[1]:
        raise SpecificationError(f"{p.shape[1]} price series but {other.shape[1]} "
                                 f"{'quantity' if quantities is not None else 'value'} series: give one of each per item")
    other = other.set_axis(p.columns, axis=1)
    index = p.index.intersection(other.index).sort_values()
    p, other = p.reindex(index), other.reindex(index)
    q = other if quantities is not None else other / p
    return p, q


def _bilateral(p0: np.ndarray, q0: np.ndarray, p1: np.ndarray, q1: np.ndarray, formula: str) -> np.ndarray:
    """The price index of period 1 on period 0 (rows of the arrays: pairs of periods, columns: items)."""
    with np.errstate(all="ignore"):
        if formula == "tornqvist":
            v0, v1 = p0 * q0, p1 * q1
            s0 = v0 / v0.sum(axis=1, keepdims=True)
            s1 = v1 / v1.sum(axis=1, keepdims=True)
            return np.exp((0.5 * (s0 + s1) * np.log(p1 / p0)).sum(axis=1))
        las = (p1 * q0).sum(axis=1) / (p0 * q0).sum(axis=1)
        if formula == "laspeyres":
            return las
        paa = (p1 * q1).sum(axis=1) / (p0 * q1).sum(axis=1)
        return paa if formula == "paasche" else np.sqrt(las * paa)


def _index(prices: Any, quantities: Any, values: Any, formula: str, chained: bool, base: Any, value: float,
           kind: str) -> pd.Series:
    if formula not in FORMULAS:
        raise SpecificationError(f"formula is one of {', '.join(FORMULAS)}, not {formula!r}")
    p, q = _prices_quantities(prices, quantities, values)
    if kind == "quantity":
        p, q = q, p
    P, Q = p.to_numpy(), q.to_numpy()
    rows = np.isnan(P).any(axis=1) | np.isnan(Q).any(axis=1)
    P, Q = np.where(rows[:, None], np.nan, P), np.where(rows[:, None], np.nan, Q)
    reference = base if base is not None else str(p.index[0]) if len(p.index) else None
    if reference is None:
        raise DataError("no periods to index")
    if chained:
        links = np.ones(len(P))
        links[1:] = _bilateral(P[:-1], Q[:-1], P[1:], Q[1:], formula)
        level = np.cumprod(links)
    else:
        mask = base_periods(p.index, reference)
        v = P[mask] * Q[mask]
        q0 = Q[mask].mean(axis=0)
        with np.errstate(all="ignore"):
            p0 = v.sum(axis=0) / Q[mask].sum(axis=0)  # unit values over the base (the price itself for one period)
        level = _bilateral(np.broadcast_to(p0, P.shape), np.broadcast_to(q0, Q.shape), P, Q, formula)
    out = pd.Series(level, index=p.index, name=f"{formula} {kind} index")
    return rebase(out, reference, value)


def price_index(prices: pd.DataFrame, quantities: pd.DataFrame | None = None, *, values: pd.DataFrame | None = None,
                formula: Formula = "fisher", chained: bool = False, base: Any = None, value: float = 100.0) -> pd.Series:
    """A price index of the items in the columns of ``prices`` (rows: periods), weighted by their ``quantities`` (or
    ``values``; columns matched by position): ``formula`` Laspeyres, Paasche, Fisher or Törnqvist, each period on the
    base (fixed-base) or ``chained`` period to period; ``value`` on average over ``base`` (the first period by
    default; a span as base uses each item's unit value and average quantity over it as the reference)."""
    return _index(prices, quantities, values, formula, chained, base, value, "price")


def quantity_index(prices: pd.DataFrame, quantities: pd.DataFrame | None = None, *, values: pd.DataFrame | None = None,
                   formula: Formula = "fisher", chained: bool = False, base: Any = None, value: float = 100.0) -> pd.Series:
    """A quantity (volume) index of the items, as ``price_index`` with the roles of prices and quantities swapped:
    Laspeyres weights the quantities by the base period's prices, Paasche by the current period's."""
    return _index(prices, quantities, values, formula, chained, base, value, "quantity")


# -- chain-linking ----------------------------------------------------------------------------------------------------


class _Volumes:
    """Each component's current-price values V, volumes at the previous year's average prices W (the first year at its
    own), and, from quantities, volumes at the same year's average prices X; with the years and the periods a year."""

    def __init__(self, values: Any, prices: Any, quantities: Any, previous_year_prices: Any):
        if previous_year_prices is not None:
            if values is None or prices is not None or quantities is not None:
                raise SpecificationError("previous_year_prices go with values (at current prices), without prices or quantities")
            V = _frame(values, "values")
            W = _frame(previous_year_prices, "previous_year_prices")
            if W.shape[1] != V.shape[1]:
                raise SpecificationError(f"{V.shape[1]} value series but {W.shape[1]} at previous-year prices: one of each per component")
            index = V.index.intersection(W.index).sort_values()
            self.names = [str(c) for c in V.columns]
            V, W = V.reindex(index), W.set_axis(V.columns, axis=1).reindex(index)
            self.index = index
            self.years, self.n = _years(index)
            self.V, self.W, self.X = V.to_numpy(), W.to_numpy().copy(), None
            self._complete()
            first = self.complete[0] if self.complete else None
            if first is not None:  # the first year's quarters: its value spread as its values at previous-year prices
                rows = self.years == first
                own = self.W[rows]
                missing = np.isnan(own).all(axis=0)  # none given for the first year (a table starts with the year after)
                own[:, missing] = self.V[rows][:, missing]  # its own values stand in: spread as at current prices
                self.W[rows] = own
                with np.errstate(all="ignore"):
                    self.W[rows] = self.W[rows] * self.V[rows].sum(axis=0) / self.W[rows].sum(axis=0)
            return
        if prices is None:
            raise SpecificationError("give prices (or price indices) with quantities or values, or values with previous_year_prices")
        p, q = _prices_quantities(prices, quantities, values)
        source = quantities if quantities is not None else values
        self.names = [str(c) for c in _frame(source, "values").columns]
        self.index = p.index
        self.years, self.n = _years(p.index)
        P, Q = p.to_numpy(), q.to_numpy()
        self.V = P * Q
        self._complete()
        pbar = {}
        for y in self.complete:
            rows = self.years == y
            with np.errstate(all="ignore"):
                pbar[y] = self.V[rows].sum(axis=0) / Q[rows].sum(axis=0)
        self.W = np.full_like(P, np.nan)
        self.X = np.full_like(P, np.nan)
        for i, y in enumerate(self.years):
            if y in pbar:
                self.X[i] = Q[i] * pbar[y]
            if y - 1 in pbar:
                self.W[i] = Q[i] * pbar[y - 1]
            elif self.complete and y == self.complete[0]:
                self.W[i] = Q[i] * pbar[y]

    def _complete(self) -> None:
        """The years with every period and every value: their annual totals and average prices exist."""
        from .disaggregation import conversion_matrix

        ok = ~np.isnan(self.V).any(axis=1)
        self.complete = []
        for y in np.unique(self.years):
            rows = (self.years == y) & ok
            if rows.sum() == self.n:
                self.complete.append(int(y))
        if not self.complete:
            raise DataError("chain-linking needs at least one complete year of data")
        if self.complete != list(range(self.complete[0], self.complete[-1] + 1)):
            raise DataError("a year in the middle of the data is incomplete: chain-linking needs every year between the first and last")
        full = np.isin(self.years, self.complete)
        annual = pd.PeriodIndex([pd.Period(year=y, freq="Y") for y in self.complete])
        high = self.index[full]
        C = conversion_matrix(annual, high, "sum") if self.n > 1 else np.eye(len(high))
        self._annual_rows = full
        self._C = C

    def annual(self, x: np.ndarray) -> dict[int, np.ndarray]:
        """Annual sums of ``x`` (rows: periods) for the complete years."""
        sums = self._C @ x[self._annual_rows]
        return {y: sums[k] for k, y in enumerate(self.complete)}

    def chained(self, cols: Sequence[int], method: str) -> tuple[np.ndarray, dict[int, float]]:
        """The chain-linked volume of components ``cols`` (not yet scaled to a reference year), and the link factor
        L(y) of each year's periods (annual overlap)."""
        W = self.W[:, cols].sum(axis=1)
        V = self.V[:, cols].sum(axis=1)
        out = np.full(len(W), np.nan)
        y0 = self.complete[0]
        links: dict[int, float] = {}
        if method == "annual-overlap" or self.n == 1:
            WA, VA = self.annual(W[:, None]), self.annual(V[:, None])
            L = 1.0
            for y in range(y0, self.years.max() + 1):
                rows = self.years == y
                links[y] = L
                out[rows] = L * W[rows]
                if y not in WA:
                    break
                L = L * float(WA[y][0]) / float(VA[y][0])
            return out, links
        if self.X is None:
            raise SpecificationError(f"the {method} method needs each quarter at its own year's average prices: give prices "
                                     "with quantities or values, not values at previous-year prices")
        X = self.X[:, cols].sum(axis=1)
        pos = np.arange(len(W))
        for i in pos:
            y = self.years[i]
            if y < y0:
                continue
            if y == y0:
                out[i] = W[i]
                continue
            if method == "one-quarter-overlap":
                prev = np.flatnonzero(self.years == y - 1)
                j = prev[-1] if len(prev) == self.n else None
            else:  # over the year: the same period of the year before
                j = i - self.n if i - self.n >= 0 and self.years[i - self.n] == y - 1 else None
            if j is None:
                continue
            with np.errstate(all="ignore"):
                out[i] = W[i] * out[j] / X[j]
        return out, links


def _reference(vol: _Volumes, reference: Any) -> int:
    if reference is None:
        return vol.complete[0]
    year = _period(reference).year if not isinstance(reference, (int, np.integer)) else int(reference)
    if year not in vol.complete:
        raise DataError(f"the reference year {reference} is not a complete year of the data ({vol.complete[0]} to {vol.complete[-1]})")
    return year


def chain_link(values: pd.DataFrame | None = None, prices: pd.DataFrame | None = None, *, quantities: pd.DataFrame | None = None,
               previous_year_prices: pd.DataFrame | None = None, method: ChainMethod = "annual-overlap",
               reference: Any = None) -> pd.DataFrame:
    """Chain-linked volumes of an aggregate and its components (IMF QNA Manual 2017, chapter 8), from each component's
    current-price ``values`` and ``prices`` (a price index or deflator; or ``quantities`` and ``prices``; or ``values``
    and ``previous_year_prices``, its values at the previous year's average prices, which the first year may lack:
    its quarters are then spread as its current-price values). ``method``: ``annual-overlap``,
    ``one-quarter-overlap`` or ``over-the-year`` (the same for annual data). ``reference``: the year whose annual sum
    equals its current-price value (the first complete year by default). Columns: each component, ``total``, and
    ``discrepancy`` (total less the sum of the components: chain-linked volumes do not add up)."""
    if method not in CHAIN_METHODS:
        raise SpecificationError(f"method is one of {', '.join(CHAIN_METHODS)}, not {method!r}")
    vol = _Volumes(values, prices, quantities, previous_year_prices)
    if {"total", "discrepancy"} & set(vol.names):
        raise SpecificationError("a component is named total or discrepancy: rename it")
    ref = _reference(vol, reference)
    rows = vol.years == ref
    out = {}
    for k, name in enumerate([*vol.names, "total"]):
        cols = [k] if k < len(vol.names) else list(range(len(vol.names)))
        level, _ = vol.chained(cols, method)
        scale = vol.V[rows][:, cols].sum() / level[rows].sum()
        out[name] = level * scale
    frame = pd.DataFrame(out, index=vol.index)
    frame["discrepancy"] = frame["total"] - frame[vol.names].sum(axis=1, min_count=len(vol.names))
    return frame


def fisher_contributions(levels: Any, quantity_relatives: Any, price_relatives: Any = None) -> tuple[float, np.ndarray]:
    """The Fisher quantity index Q between two periods and each component's additive contribution C_i to its change,
    ``sum C_i = Q - 1`` (Reinsdorf, Diewert and Ehemann 2002; the BEA's formula): ``levels``, the components' values
    in the first period; ``quantity_relatives`` q_t / q_{t-1}; ``price_relatives`` p_t / p_{t-1} (1 if None)."""
    v = np.asarray(levels, dtype=float)
    r = np.asarray(quantity_relatives, dtype=float)
    p = np.ones_like(v) if price_relatives is None else np.asarray(price_relatives, dtype=float)
    A, B, C, D = v.sum(), (v * r).sum(), (v * p).sum(), (v * p * r).sum()
    if min(A, B, C, D) <= 0:
        raise DataError("a Fisher index needs a positive total value, before and after (a component may be negative, "
                        "such as imports, but the total must stay positive)")
    Q = float(np.sqrt((B / A) * (D / C)))
    P = float(np.sqrt((C / A) * (D / B)))
    weight = p / P + 1.0
    return Q, weight * v * (r - 1.0) / float((weight * v).sum())


def contributions_to_growth(values: pd.DataFrame | None = None, prices: pd.DataFrame | None = None, *,
                            quantities: pd.DataFrame | None = None, previous_year_prices: pd.DataFrame | None = None,
                            method: ContributionMethod = "fisher") -> pd.DataFrame:
    """Each component's contribution, in percentage points, to the period-on-period percentage change of a chained
    aggregate (``total``), adding up to it exactly: ``fisher`` (a Fisher index chained period to period, the BEA's
    contributions), ``annual-overlap`` (the annual-overlap chain-linked Laspeyres volume of ``chain_link``) or
    ``laspeyres`` (a Laspeyres index chained period to period). Inputs as ``chain_link``'s."""
    if method not in CONTRIBUTION_METHODS:
        raise SpecificationError(f"method is one of {', '.join(CONTRIBUTION_METHODS)}, not {method!r}")
    if method == "annual-overlap":
        vol = _Volumes(values, prices, quantities, previous_year_prices)
        return _annual_overlap_contributions(vol)
    if previous_year_prices is not None:
        raise SpecificationError(f"{method} contributions need prices with values or quantities")
    p, q = _prices_quantities(prices, quantities, values)
    names = [str(c) for c in _frame(quantities if quantities is not None else values, "values").columns]
    P, Q = p.to_numpy(), q.to_numpy()
    out = np.full((len(P), len(names) + 1), np.nan)
    for t in range(1, len(P)):
        v0 = P[t - 1] * Q[t - 1]
        if np.isnan(v0).any() or np.isnan(P[t]).any() or np.isnan(Q[t]).any():
            continue
        with np.errstate(all="ignore"):
            r, pr = Q[t] / Q[t - 1], P[t] / P[t - 1]
        if method == "fisher":
            total, parts = fisher_contributions(v0, r, pr)
            out[t, :-1], out[t, -1] = 100.0 * parts, 100.0 * (total - 1.0)
        else:
            parts = v0 * (r - 1.0) / v0.sum()
            out[t, :-1], out[t, -1] = 100.0 * parts, 100.0 * parts.sum()
    return pd.DataFrame(out, index=p.index, columns=[*names, "total"])


def _annual_overlap_contributions(vol: _Volumes) -> pd.DataFrame:
    everything = list(range(len(vol.names)))
    CL, L = vol.chained(everything, "annual-overlap")
    WA, VA = vol.annual(vol.W), vol.annual(vol.V)
    n = vol.n
    out = np.full((len(CL), len(vol.names) + 1), np.nan)
    for t in range(1, len(CL)):
        y, y_before = int(vol.years[t]), int(vol.years[t - 1])
        if not np.isfinite(CL[t - 1]) or not np.isfinite(CL[t]) or y not in L:
            continue
        if y == y_before:
            change = L[y] * (vol.W[t] - vol.W[t - 1])
        elif y == y_before + 1 and y_before in WA and y_before in L:
            change = L[y] * (vol.W[t] - VA[y_before] / n) + L[y_before] * (WA[y_before] / n - vol.W[t - 1])
        else:
            continue
        out[t, :-1] = 100.0 * change / CL[t - 1]
        out[t, -1] = 100.0 * (CL[t] / CL[t - 1] - 1.0)
    return pd.DataFrame(out, index=vol.index, columns=[*vol.names, "total"])


# -- on a dataset (the Index numbers dialog's steps) ----------------------------------------------------------------


def _names(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.replace(",", " ").split() if v]
    return [str(v) for v in value]


def _columns(data: Dataset, names: str | Sequence[str] | None) -> pd.DataFrame | None:
    from .errors import NotFoundError

    picked = _names(names)
    if not picked:
        return None
    if data.time_axis is None or data.kind != "time_series":
        raise DataError("index numbers work on one time series dataset; for a panel, take one entity first (Slice)")
    for n in picked:
        if n not in data.names:
            raise NotFoundError(f"no series {n!r} in the data")
    return data.frame[picked].astype(float)


def _added(data: Dataset, series: dict[str, pd.Series]) -> Dataset:
    for name in series:
        if not str(name).isidentifier():
            raise SpecificationError(f"{name!r} is not a valid series name")
    return data.with_series(**series)


@api("pymetrix:with_index")
def with_index(data: Dataset, name: str, prices: str | Sequence[str], quantities: str | Sequence[str] = (), *,
               values: str | Sequence[str] = (), kind: Literal["price", "quantity"] = "price", formula: Formula = "fisher",
               chained: bool = False, base: Any = None, value: float = 100.0) -> Dataset:
    """``data`` with a price (or quantity, ``kind``) index ``name`` of the items whose prices and quantities (or
    values) are series of ``data``: ``price_index`` or ``quantity_index`` on those series."""
    p, q, v = _columns(data, prices), _columns(data, quantities), _columns(data, values)
    if p is None:
        raise SpecificationError("give the items' price series")
    fn: Callable[..., pd.Series] = price_index if kind == "price" else quantity_index
    if kind not in ("price", "quantity"):
        raise SpecificationError(f"kind is price or quantity, not {kind!r}")
    index = fn(p, q, values=v, formula=formula, chained=chained, base=base, value=value)
    return _added(data, {name: index.reindex(data.frame.index)})


@api("pymetrix:with_chain_linked")
def with_chain_linked(data: Dataset, name: str, values: str | Sequence[str], prices: str | Sequence[str] = (), *,
                      quantities: str | Sequence[str] = (), previous_year_prices: str | Sequence[str] = (),
                      method: ChainMethod = "annual-overlap", reference: Any = None, components: bool = False) -> Dataset:
    """``data`` with the chain-linked volume ``name`` of the components whose series are named (``chain_link``), its
    ``{name}_discrepancy`` (the total less the sum of the chain-linked components) and, with ``components``, each
    component's chain-linked volume ``{name}_{component}``. ``values`` names the current-price series (or, with
    ``quantities``, is left empty)."""
    v, p, q, w = (_columns(data, x) for x in (values, prices, quantities, previous_year_prices))
    frame = chain_link(v, p, quantities=q, previous_year_prices=w, method=method, reference=reference)
    index = data.frame.index
    out = {name: frame["total"].reindex(index), f"{name}_discrepancy": frame["discrepancy"].reindex(index)}
    if components:
        out.update({f"{name}_{c}": frame[c].reindex(index) for c in frame.columns if c not in ("total", "discrepancy")})
    return _added(data, out)


@api("pymetrix:with_contributions")
def with_contributions(data: Dataset, name: str, values: str | Sequence[str], prices: str | Sequence[str] = (), *,
                       quantities: str | Sequence[str] = (), previous_year_prices: str | Sequence[str] = (),
                       method: ContributionMethod = "fisher") -> Dataset:
    """``data`` with the aggregate's percentage change ``name`` and each component's contribution to it, in
    percentage points, ``{name}_{component}`` (``contributions_to_growth``)."""
    v, p, q, w = (_columns(data, x) for x in (values, prices, quantities, previous_year_prices))
    frame = contributions_to_growth(v, p, quantities=q, previous_year_prices=w, method=method)
    index = data.frame.index
    out = {name: frame["total"].reindex(index)}
    out.update({f"{name}_{c}": frame[c].reindex(index) for c in frame.columns if c != "total"})
    return _added(data, out)


# -- formula functions ------------------------------------------------------------------------------------------------

WORDS = {"ratio": ("method", "ratio"), "difference": ("method", "difference"), "backward": ("backcast", True),
         "forward": ("backcast", False)}


def series_call(fn: str, series: Sequence[pd.Series], constants: Sequence[Any], time: str | None = None) -> pd.Series:
    """The formula functions ``rebase(x, base[, value])``, ``splice(old, new[, at][, "difference"][, "forward"])`` and
    ``deflate(nominal, price[, base[, value]])`` on series (within each entity of a panel, along the time axis
    ``time``); ``constants`` are the arguments after the series (dates as text, numbers)."""

    def one(parts: Sequence[pd.Series]) -> pd.Series:
        if fn == "rebase":
            return rebase(parts[0], constants[0], *(float(c) for c in constants[1:]))
        if fn == "deflate":
            base = constants[0] if constants else None
            return deflate(parts[0], parts[1], base, *(float(c) for c in constants[1:]))
        options: dict[str, Any] = {}
        for c in constants:
            word = WORDS.get(str(c).strip().lower())
            if word:
                options[word[0]] = word[1]
            else:
                options["at"] = c
        return splice(parts[0], parts[1], **options).reindex(parts[0].index)

    first = series[0]
    index = first.index
    series = [s.reindex(index).astype(float) for s in series]
    if not isinstance(index, pd.MultiIndex):
        return one(series).reindex(index)
    names = list(index.names)
    level = names.index(time) if time in names else next(
        (i for i in range(index.nlevels) if isinstance(index.levels[i], (pd.PeriodIndex, pd.DatetimeIndex))), index.nlevels - 1)
    keys = [n for i, n in enumerate(names) if i != level]
    out = pd.Series(np.nan, index=index)
    frame = pd.DataFrame({f"s{k}": s.to_numpy() for k, s in enumerate(series)}, index=index)
    for _, part in frame.groupby(level=keys, sort=False):
        times = part.index.get_level_values(level)
        parts = [pd.Series(part[f"s{k}"].to_numpy(), index=times) for k in range(len(series))]
        out.loc[part.index] = one(parts).reindex(times).to_numpy()
    return out
