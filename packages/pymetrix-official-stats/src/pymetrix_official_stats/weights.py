"""A weight set: expenditure (or output) weights by code, with their weight reference period and source.

    weights = WeightSet.read("hbs2023_weights.csv", weight_period="2023", source="HBS 2023")
    lowe = weights.price_updated(old_cpi, to="2024-12")      # for a Lowe index with price reference period 2024-12

Three periods matter (ILO et al., Consumer Price Index Manual, 2020, chapter 9): the **weight reference period** b
(the year of the household budget survey), the **price reference period** 0 (where the index is linked; often
December), and the **index reference period** (where it equals 100). A Young index uses b's expenditure shares as
they are; a Lowe index keeps b's quantities, which means price-updating b's shares by each item's price change from b
to 0 and normalising them (Table 9.2, p. 204). ``price_updated`` does that with pymetrix's ``price_update_weights``
and records the price reference period it updated to; the ``PriceIndexSpec``'s aggregation decides which set a
compilation accepts.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError

__all__ = ["WeightSet"]


class WeightSet:
    """Weights by code (``weights``: a mapping or Series), the ``weight_period`` they refer to, their ``source``
    (survey and year), and, once price-updated, the ``price_reference_period`` they were updated to and the update
    factors. ``frame`` holds a row per code: ``weight`` (as given or as updated) and, when updated, ``original`` and
    ``factor``."""

    def __init__(self, weights: Mapping[str, float] | pd.Series, weight_period: Any, source: str = "", *,
                 price_reference_period: Any = None, factors: Mapping[str, float] | pd.Series | None = None,
                 original: Mapping[str, float] | pd.Series | None = None, kind: str = "expenditure") -> None:
        w = weights.astype(float) if isinstance(weights, pd.Series) else pd.Series(dict(weights), dtype=float)
        w.index = w.index.map(str)
        if w.empty:
            raise DataError("a weight set needs at least one weight")
        if w.index.duplicated().any():
            raise DataError(f"{int(w.index.duplicated().sum())} codes have two weights")
        bad = ~np.isfinite(w.to_numpy()) | (w.to_numpy() < 0)
        if bad.any():
            raise DataError(f"{int(bad.sum())} weights are missing, negative or not finite")
        if weight_period is None or str(weight_period).strip() == "":
            raise SpecificationError("give the weight reference period (weight_period=): the period the weights describe")
        self.weight_period = str(weight_period)
        self.source = str(source)
        self.kind = str(kind)
        self.price_reference_period = None if price_reference_period is None else str(price_reference_period)
        frame = pd.DataFrame({"weight": w})
        frame.index.name = "code"
        if original is not None:
            frame["original"] = pd.Series(original, dtype=float).reindex(frame.index)
        if factors is not None:
            frame["factor"] = pd.Series(factors, dtype=float).reindex(frame.index)
        self.frame = frame

    @classmethod
    def read(cls, table: Any, *, code: str = "code", weight: str = "weight", weight_period: Any = None,
             source: str = "") -> WeightSet:
        """From a table (a DataFrame, or a CSV or Excel file) with a ``code`` and a ``weight`` column."""
        from .classification import _table

        frame = _table(table)
        for col in (code, weight):
            if col not in frame.columns:
                raise DataError(f"the weights table has no column {col!r} (it has {', '.join(map(str, frame.columns))})")
        values = pd.to_numeric(frame[weight], errors="coerce")
        return cls(pd.Series(values.to_numpy(), index=[str(c).strip() for c in frame[code]]), weight_period, source)

    @property
    def weights(self) -> pd.Series:
        """The weights by code."""
        return self.frame["weight"].copy()

    @property
    def updated(self) -> bool:
        """Whether the weights were price-updated to a price reference period (for a Lowe index)."""
        return self.price_reference_period is not None

    def shares(self, codes: Any = None, total: float = 100.0) -> pd.Series:
        """The weights of ``codes`` (all, by default) normalised to add up to ``total``."""
        w = self.weights if codes is None else self.weights.reindex([str(c) for c in codes])
        missing = w.index[w.isna()]
        if len(missing):
            raise DataError(f"{len(missing)} codes have no weight in the weight set ({self.weight_period})")
        s = float(w.sum())
        if s <= 0:
            raise DataError("the weights add up to zero")
        return w / s * float(total)

    def price_updated(self, prices: Any, to: Any, *, total: float | None = 100.0) -> WeightSet:
        """The weights price-updated from the weight reference period to the price reference period ``to``: each
        code's weight times its price change from ``weight_period`` to ``to`` (``prices``: a DataFrame of prices or
        price indices with a column per code and a row per period, given as periods, not dates, which are refused as
        ``price_index`` refuses them; or a ``PriceIndex``, whose index levels are used),
        normalised to add up to ``total`` (``None``: not normalised). As the CPI Manual's Table 9.2 (p. 204)."""
        from pymetrix import price_update_weights

        if self.updated:
            raise SpecificationError(f"these weights were already price-updated to {self.price_reference_period}")
        frame = prices.levels if hasattr(prices, "levels") and not isinstance(prices, pd.DataFrame) else prices
        if not isinstance(frame, pd.DataFrame):
            raise SpecificationError("prices is a DataFrame (a column per code, a row per period) or a PriceIndex")
        frame = frame.copy()
        frame.columns = frame.columns.map(str)
        frame.index = _period_index(frame.index, "the prices' periods")
        missing = [c for c in self.frame.index if c not in frame.columns]
        if missing:
            raise DataError(f"no prices for {len(missing)} of the {len(self.frame)} codes to price-update "
                            f"(first: {', '.join(missing[:5])})")
        out = price_update_weights(self.weights, frame, self.weight_period, str(to), total=1.0 if total is None else float(total))
        new = out["updated"] if total is None else out["share"]
        return WeightSet(new, self.weight_period, self.source, price_reference_period=to, factors=out["factor"],
                         original=self.weights, kind=self.kind)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """A row per code: its weight and, once price-updated, its original weight and factor; ``view``: one of its
        views by title."""
        if view is not None:
            from pymetrix.extension import views_frame

            return views_frame(self, view)
        return self.frame.copy()

    def summary(self) -> Any:
        from pymetrix.output import Table

        rows = [["codes", str(len(self.frame))], ["weight reference period", self.weight_period],
                ["source", self.source or "(not given)"], ["kind", self.kind],
                ["price-updated to", self.price_reference_period or "(not price-updated)"],
                ["total", f"{float(self.frame['weight'].sum()):.4g}"]]
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="", title="Weight set")

    @property
    def provenance(self) -> Any:
        """What the weights are (``describe``: the periods, the source and the number of codes, not the weights)."""
        from pymetrix.metadata import Provenance

        return Provenance.from_inputs(self.describe(), {"type": "weight set", "plugin": "pymetrix-official-stats",
                                                        "price_updated": self.updated},
                                      wraps="pymetrix_official_stats.WeightSet")

    def describe(self) -> dict[str, Any]:
        """What a result records of the weights: the periods and the source, and how many codes (not the weights)."""
        return {"weight_period": self.weight_period, "price_reference_period": self.price_reference_period,
                "source": self.source, "kind": self.kind, "codes": int(len(self.frame))}

    def __repr__(self) -> str:
        upd = f", price-updated to {self.price_reference_period}" if self.updated else ""
        return f"WeightSet({len(self.frame)} codes, weight period {self.weight_period}{upd})"


def _period_index(index: pd.Index, what: str = "the periods") -> pd.Index:
    """``index`` as periods when it reads as periods; else as it is. Dates are refused (``_refuse_dates``): read as
    periods they would be periods of a second."""
    if isinstance(index, pd.PeriodIndex):
        return index
    _refuse_dates(index, what)
    try:
        return pd.PeriodIndex([pd.Period(str(x)) for x in index])
    except (ValueError, TypeError):  # labels that are not periods, or periods of mixed frequencies
        return index


def _refuse_dates(values: Any, what: str) -> None:
    """Dates (a datetime column or index) say the day, not the period: read as periods they would be periods of a second,
    so a 12-month change, a link month or a price reference period such as 2025-12 would not be found. Refused, asking
    for periods."""
    kind = pd.api.types.infer_dtype(values, skipna=True) if len(values) else ""
    if pd.api.types.is_datetime64_any_dtype(getattr(values, "dtype", None)) or kind in ("datetime", "datetime64", "date"):
        first = pd.Series(values).dropna()
        shown = f" ({first.iloc[0]})" if len(first) else ""
        raise DataError(f"{what} are dates{shown}: give them as periods (2025-01 for a month, 2025Q1 for a quarter; "
                        "for a pandas date column, .dt.to_period('M')), so that the index knows its frequency")
