"""Compiling a price index: ``price_index(spec, prices, weights)`` and its result, ``PriceIndex``.

    cpi = price_index(spec, quotes, weights)        # recorded: officialstats:price_index
    cpi.table(level=1)                              # indices by division
    cpi.contributions("2026-11", over=12)           # contributions to 12-month inflation, by division
    cpi.imputed()                                   # the cells imputed, by aggregate and method (counts, not prices)
    linked = cpi.link(next_year, at="2026-12")      # a re-weighted series linked on

``prices`` are price quotes in long form, a row per product (variety in an outlet) and period, with columns
``period``, ``aggregate`` (the elementary aggregate's code, a leaf of the classification), ``product`` and ``price``,
and optionally ``stratum`` (for aggregates with strata) and ``weight`` (a product's weight, for the weighted
formulas). **Replacements:** a ``replaces`` column on a replacement's quotes names the (permanently missing) product
it replaces, in the same aggregate, and an optional ``quality`` column a quality-adjustment method for that
replacement; the explicit methods read ``size``, ``option_value`` and the hedonic characteristics from columns of
the same name (``pymetrix_official_stats.quality``). Each aggregate links its replacements in by its
``ElementaryAggregate``'s ``quality``, and ``replacements()`` counts them by aggregate and method. A ``Dataset`` with
those columns (and axes) will do. Periods before the price reference period are left
out. Alternatively ``elementary=`` gives the elementary aggregates' indices directly (a column per code, a row per
period, all on the same price reference period), to aggregate them.

Each elementary aggregate's index is computed as its ``ElementaryAggregate`` says (``pymetrix_official_stats.
elementary``). When an aggregate has no matched prices in a period, its ``fallback`` moves it by the change of the
nearest level above it with other priced aggregates (``higher-level``, weighted as the aggregation is), keeps it
(``carry-forward``), or refuses (``error``); when it is priced again, a chained aggregate continues from its level
before the gap by its prices' change since the last period they were priced, as if its prices in the gap had been
imputed by the filled change, so the filling does not carry on. The higher-level indices are then the weighted means
of the elementary indices below them (``PriceIndexSpec``'s ``aggregation``), each computed directly from the
elementary aggregates, which for these formulas is the same as building it up level by level (CPI Manual 2020,
paragraph 8.137, p. 196).

**Contributions** (CPI Manual 2020, paragraph 9.114 and Table 9.11, p. 218): within one weight set, with w_j the weights
of the codes at the level asked and I their indices on the price reference period, the change of the all-items index
I from period s to t splits as

    C_j = 100 w_j (I_j(t) - I_j(s)) / sum_k w_k I_k(s)              (equation 9.26)

which add up to 100 (I(t) / I(s) - 1). For a geometric aggregation, C_j = w_j ln(I_j(t) / I_j(s)) / ln(I(t) / I(s))
times the total. Across a link (a new weight set at a link month k between s and t), each segment's contributions are
taken on its own weights and carried forward by the growth after it: C_j = C_j(s, k) I(t) / I(k) + C_j(k, t), which add
up to the change over the whole span (the same telescoping for several links).

**Linking** (``link``): a new compilation, on new weights with its own price reference period, is chained on at the
link period ``at`` (by default its price reference period): after ``at`` each index is the old index at ``at`` times
the new one's change since (CPI Manual 2020, equation 9.2 and Table 9.1, p. 199), done by pymetrix's ``splice``.

**Confidentiality.** The result and its provenance record which aggregates, formulas, weights and periods were used,
and how many prices were priced, matched and imputed and by which method, never a price or a product or outlet
identifier; messages name aggregates and counts only (docs/design/official-statistics.md, section 3.6). The data are
identified by a fingerprint (a hash of the quotes), which reveals no value.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError
from pymetrix.extension import api

from .elementary import compute
from .spec import PriceIndexSpec
from .weights import WeightSet, _period_index, _refuse_dates

__all__ = ["PriceIndex", "price_index"]

COLUMNS = ("period", "aggregate", "product", "price")
def _span_words(index: pd.Index, over: int) -> str:
    """ "12-month" for 12 periods of a monthly index, "4-quarter" for a quarterly one, else "<over>-period"."""
    freq = index.freqstr if isinstance(index, pd.PeriodIndex) else ""
    unit = "month" if freq.startswith("M") else "quarter" if freq.startswith("Q") else "year" if freq.startswith(("A", "Y")) else "period"
    return f"{over}-{unit}"


LABEL = "PyMetrix's implementation of the CPI Manual's and HICP Manual's methods; not an ILO, IMF or Eurostat product"


@dataclass
class _Segment:
    """One compilation on one weight set: node levels on its own price reference period (raw, as computed), the
    normalised weights of every code and the aggregation."""

    levels: pd.DataFrame
    weights: pd.Series
    aggregation: str
    start: Any


class PriceIndex:
    """A compiled price index: the indices of every code by period (``levels``, on the index reference period), the
    weights used (``weights_used``, after price-updating), what was done to the prices (``counts``; ``imputed()``),
    the specification and weight set, and ``provenance``. Verbs: ``table``, ``contributions``, ``link``, ``summary``,
    ``to_frame``."""

    provenance: Any  # the specification, method, weights and counts (pymetrix.metadata.Provenance)

    def __init__(self, spec: PriceIndexSpec, weights: WeightSet | None, levels: pd.DataFrame, segments: list[_Segment],
                 counts: pd.DataFrame, provenance: Any, name: str = "", replaced: pd.DataFrame | None = None) -> None:
        self._replaced = replaced if replaced is not None else _NO_REPLACEMENTS.copy()
        self.spec = spec
        self.weights = weights
        self.levels = levels
        self._segments = segments
        self.counts = counts
        self.provenance = provenance
        self.name = name

    # -- reading ------------------------------------------------------------------------------------------------------

    @property
    def classification(self):
        return self.spec.classification

    @property
    def periods(self) -> pd.Index:
        return self.levels.index

    @property
    def all_items(self) -> pd.Series:
        """The all-items index."""
        return self.levels[self.classification.root].copy()

    def index(self, code: str | None = None) -> pd.Series:
        """One code's index (the all-items index by default)."""
        code = self.classification.root if code is None else str(code)
        if code not in self.levels.columns:
            raise SpecificationError(f"{code!r} is not a code of this index")
        return self.levels[code].copy()

    def table(self, level: int | None = None, codes: Any = None) -> pd.DataFrame:
        """The indices by period of the codes at ``level`` (0: all items; 1: divisions...) or of ``codes``; all codes
        by default."""
        if codes is not None:
            cols = [str(c) for c in codes]
        elif level is not None:
            cols = list(self.classification.codes_at(level))
        else:
            cols = list(self.levels.columns)
        return self.levels[cols].copy()

    @property
    def weights_used(self) -> pd.DataFrame:
        """The weights actually used (after price-updating for a Lowe index), normalised to 100 for all items, for
        every code, with its label and level; of the latest weight set when series were linked."""
        c = self.classification
        w = self._segments[-1].weights
        return pd.DataFrame({"label": [c.label(k) for k in w.index], "level": [c.level(k) for k in w.index],
                             "weight": w.to_numpy() * 100.0}, index=pd.Index(w.index, name="code"))

    def imputed(self, by_period: bool = False) -> pd.DataFrame:
        """How many prices were imputed, by elementary aggregate and method (and period, with ``by_period``), and how
        many aggregate-level indices were filled from the level above (``higher-level``) or carried forward: counts,
        never prices or products."""
        c = self.counts
        if "imputed" in c.columns:
            rows = c[c["imputed"] > 0][["aggregate", "period", "method", "imputed"]].rename(columns={"imputed": "count"})
        else:  # compiled from elementary indices: no prices to impute
            rows = pd.DataFrame({"aggregate": [], "period": [], "method": [], "count": []})
        agg = c[c["aggregate_filled"] != ""][["aggregate", "period", "aggregate_filled"]].assign(count=1)
        agg = agg.rename(columns={"aggregate_filled": "method"})
        out = pd.concat([rows, agg], ignore_index=True)
        if by_period:
            return out.sort_values(["aggregate", "period", "method"]).reset_index(drop=True)
        if out.empty:
            return pd.DataFrame({"aggregate": [], "method": [], "count": []}).astype({"count": int})
        return out.groupby(["aggregate", "method"], sort=True)["count"].sum().reset_index()

    def replacements(self, by_period: bool = False) -> pd.DataFrame:
        """How many replacements were linked in, by elementary aggregate and method (and period, with ``by_period``):
        counts, never the products. The methods are ``pymetrix_official_stats.quality``'s; a ``class-mean`` with no
        comparable or explicitly adjusted replacement to average counts as the ``bridged-overlap`` it fell back to,
        and an ``overlap`` with no overlap price as its fallback."""
        rows = getattr(self, "_replaced", None)
        rows = _NO_REPLACEMENTS.copy() if rows is None else rows
        if by_period:
            return rows.sort_values(["aggregate", "period", "method"]).reset_index(drop=True)
        if rows.empty:
            return pd.DataFrame({"aggregate": [], "method": [], "count": []}).astype({"count": int})
        return rows.groupby(["aggregate", "method"], sort=True)["count"].sum().reset_index()

    # -- changes and contributions ------------------------------------------------------------------------------------

    def _position(self, period: Any) -> int:
        idx = self.levels.index
        if isinstance(idx, pd.PeriodIndex):
            try:
                key = pd.Period(str(period), freq=idx.freq)
            except (ValueError, TypeError) as exc:
                raise SpecificationError(f"{period!r} is not a period of this index") from exc
        else:
            key = period
        if key not in idx:
            raise SpecificationError(f"{period!r} is not a period of this index ({idx[0]} to {idx[-1]})")
        return int(idx.get_loc(key))

    def change(self, period: Any, over: int = 1, code: str | None = None) -> float:
        """The percentage change of a code's index (all items by default) to ``period`` from ``over`` periods before."""
        t = self._position(period)
        if t - over < 0:
            raise SpecificationError(f"no period {over} before {period}")
        s = self.index(code)
        return float((s.iloc[t] / s.iloc[t - over] - 1.0) * 100.0)

    def contributions(self, period: Any, over: int = 1, level: int = 1) -> pd.DataFrame:
        """Each code's contribution, in percentage points, to the all-items change to ``period`` from ``over``
        periods before (1: the monthly change; 12: the 12-month change, for monthly data), by the codes at ``level``
        (a leaf above that level stands for itself). Columns: the code's ``label``, ``weight`` (per cent, of the
        latest weight set used), its own ``change`` (per cent), its ``contribution`` and ``share`` of the total
        change (per cent); they add up to the all-items change, in ``attrs["total"]`` (see the module docstring)."""
        t = self._position(period)
        s = t - int(over)
        if s < 0:
            raise SpecificationError(f"no period {over} before {period}: the index starts at {self.levels.index[0]}")
        c = self.classification
        groups = c.partition(level)
        codes = list(groups)
        idx = self.levels.index
        x, y = idx[s], idx[t]
        starts = [seg.start for seg in self._segments]
        cuts = [b for b in starts[1:] if self._position_of(b) > s and self._position_of(b) < t]
        bounds = [x, *cuts, y]
        pieces = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            seg = self._segment_at(a)
            pieces.append(self._piece(seg, a, b, codes, groups))
        total_factor = float(np.prod([p[1] for p in pieces]))
        contrib = np.zeros(len(codes))
        for i, (cj, _) in enumerate(pieces):
            later = float(np.prod([p[1] for p in pieces[i + 1:]])) if i + 1 < len(pieces) else 1.0
            contrib += cj * later
        contrib *= 100.0
        total = (total_factor - 1.0) * 100.0
        last = self._segment_at(bounds[-2])
        w = np.array([float(last.weights.reindex(list(groups[k])).sum()) for k in codes])
        change = [(self.levels[k].iloc[t] / self.levels[k].iloc[s] - 1.0) * 100.0 if k in self.levels.columns else np.nan
                  for k in codes]
        out = pd.DataFrame({"label": [c.label(k) for k in codes], "weight": w * 100.0, "change": change,
                            "contribution": contrib,
                            "share": contrib / total * 100.0 if abs(total) > 1e-12 else np.nan},
                           index=pd.Index(codes, name="code"))
        out.attrs["total"] = total
        out.attrs["span"] = (str(x), str(y))
        return out

    def _position_of(self, label: Any) -> int:
        return int(self.levels.index.get_loc(label))

    def _segment_at(self, label: Any) -> _Segment:
        """The latest segment that starts at or before ``label``."""
        pos = self._position_of(label)
        found = self._segments[0]
        for seg in self._segments:
            if self._position_of(seg.start) <= pos:
                found = seg
        return found

    @staticmethod
    def _piece(seg: _Segment, a: Any, b: Any, codes: list[str], groups: dict[str, tuple[str, ...]]) -> tuple[np.ndarray, float]:
        """Contributions (as fractions) within one segment from ``a`` to ``b``, and the all-items factor."""
        lv = seg.levels
        root = lv.columns[0]
        Ia, Ib = float(lv.at[a, root]), float(lv.at[b, root])
        factor = Ib / Ia
        w = np.array([float(seg.weights.reindex(list(groups[k])).sum()) for k in codes])
        ja = np.array([float(lv.at[a, k]) for k in codes])
        jb = np.array([float(lv.at[b, k]) for k in codes])
        if seg.aggregation in ("lowe", "young"):
            return w * (jb - ja) / float((w * ja).sum()), factor
        logs = w * np.log(jb / ja)
        if abs(np.log(factor)) < 1e-14:
            return logs, factor
        return logs / np.log(factor) * (factor - 1.0), factor

    # -- linking ------------------------------------------------------------------------------------------------------

    def link(self, new: PriceIndex, at: Any = None) -> PriceIndex:
        """This index with ``new`` (compiled on new weights, from its own price reference period) chained on at the
        link period ``at`` (``new``'s first period by default): after ``at``, each code's index is this one's at
        ``at`` times ``new``'s change since. The result keeps this index's index reference period."""
        from pymetrix import splice

        if not isinstance(new, PriceIndex):
            raise SpecificationError("link a PriceIndex (the new series compiled on the new weights)")
        at = new.levels.index[0] if at is None else at
        at_old, at_new = self._label(at), new._label(at)
        codes = [k for k in self.levels.columns]
        missing = [k for k in codes if k not in new.levels.columns]
        if missing:
            raise DataError(f"the new series has no index for {len(missing)} codes of the old one "
                            f"(first: {', '.join(missing[:5])}); link series on the same classification")
        old_raw, new_raw = self._raw(), new._raw()
        if isinstance(old_raw.index, pd.PeriodIndex) and isinstance(new_raw.index, pd.PeriodIndex) \
                and old_raw.index.freq == new_raw.index.freq:
            raw = pd.DataFrame({k: splice(old_raw[k], new_raw[k], at=str(at_old), backcast=False) for k in codes})
            keep = old_raw.index[old_raw.index <= at_old].append(new_raw.index[new_raw.index > at_new])
            raw = raw.reindex(keep)
        else:  # labels that are not periods: the same chaining, in the given order
            after = new_raw.index[new_raw.index.get_loc(at_new) + 1:]
            upto = old_raw.index[:old_raw.index.get_loc(at_old) + 1]
            scale = old_raw.loc[at_old] / new_raw.loc[at_new]
            raw = pd.concat([old_raw.loc[upto, codes], new_raw.loc[after, codes] * scale[codes]])
        first, *rest = new._segments
        segments = [*self._segments, _Segment(first.levels, first.weights, first.aggregation, at_old), *rest]
        levels = _published(raw, self.spec.index_reference)
        cut = list(raw.index).index(at_old) + 1
        old_periods, new_periods = set(raw.index[:cut].astype(str)), set(raw.index[cut:].astype(str))
        counts = pd.concat([self.counts[self.counts["period"].isin(old_periods)],
                            new.counts[new.counts["period"].isin(new_periods)]], ignore_index=True)
        from pymetrix.metadata import Provenance

        prov = Provenance.from_inputs(
            {"old": self.spec.describe(), "new": new.spec.describe()},
            {"type": "price index, linked", "plugin": f"pymetrix-official-stats {_version()}", "label": LABEL,
             "linking": "each code's new index times its old level at the link period (CPI Manual 2020, equation 9.2)"},
            resolved={"link_period": str(at_old), "old_weights": self.weights.describe() if self.weights else None,
                      "new_weights": new.weights.describe() if new.weights else None,
                      "periods": [str(levels.index[0]), str(levels.index[-1])]},
            wraps="pymetrix_official_stats.PriceIndex.link")
        mine, theirs = self.replacements(by_period=True), new.replacements(by_period=True)
        replaced = pd.concat([mine[mine["period"].isin(old_periods)], theirs[theirs["period"].isin(new_periods)]],
                             ignore_index=True)
        out = PriceIndex(self.spec, new.weights, levels, segments, counts, prov, name=self.name, replaced=replaced)
        out._raw_levels = raw
        return out

    def _label(self, period: Any) -> Any:
        return self.levels.index[self._position(period)]

    def _raw(self) -> pd.DataFrame:
        return getattr(self, "_raw_levels", None) if getattr(self, "_raw_levels", None) is not None else self._segments[0].levels

    # -- output -------------------------------------------------------------------------------------------------------

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The indices: a row per period, a column per code (the all-items code first)."""
        if view is None:
            return self.levels.copy()
        if view == "weights":
            return self.weights_used
        if view == "imputed":
            return self.imputed()
        if view == "counts":
            return self.counts.copy()
        if view == "tree":
            return self.tree()
        if view == "contributions":
            return self.contributions_path()
        if view == "aggregates":
            return self.aggregates()
        if view == "replacements":
            return self.replacements()
        from pymetrix.extension import views_frame

        return views_frame(self, view)  # a view by its title ("Index tree", "Elementary aggregates", ...)

    # -- for the views ---------------------------------------------------------------------------------------------

    def _over(self) -> int:
        """12 for a monthly index (the 12-month change), 4 for a quarterly one, else 1."""
        idx = self.levels.index
        freq = idx.freqstr if isinstance(idx, pd.PeriodIndex) else ""
        return 12 if freq.startswith("M") else 4 if freq.startswith("Q") else 1

    def contributions_path(self, over: int | None = None, level: int = 1) -> pd.DataFrame:
        """``contributions`` for every period that has one: a row per period, a column per code at ``level`` (its
        contribution, percentage points) and ``total`` (the all-items change, per cent). ``over``: 12 for a monthly
        index, 4 for a quarterly one, by default."""
        over = self._over() if over is None else int(over)
        idx = self.levels.index
        rows, periods = [], []
        for p in idx[over:]:
            frame = self.contributions(p, over=over, level=level)
            rows.append({**frame["contribution"].to_dict(), "total": frame.attrs["total"]})
            periods.append(p)
        out = pd.DataFrame(rows, index=pd.Index(periods, name=idx.name or "period"))
        out.attrs["over"] = over
        return out

    def tree(self, period: Any = None, over: int | None = None) -> pd.DataFrame:
        """The index tree at ``period`` (the last by default): a row per code, the all-items code first and each code
        under its parent, with its ``label`` (indented by level), ``level``, ``weight`` (per cent of all items, of the
        latest weight set used), ``index``, the change on the previous period and on ``over`` periods before (12 for a
        monthly index), its ``contribution`` to the all-items change over ``over`` periods (percentage points, among
        the codes at its level) and, for codes compiled from prices, the share of that period's prices that were
        imputed (per cent, over the elementary aggregates below it)."""
        c = self.classification
        over = self._over() if over is None else int(over)
        idx = self.levels.index
        t = len(idx) - 1 if period is None else self._position(period)
        p = idx[t]
        weights = self.weights_used["weight"]
        contribution: dict[str, float] = {}
        if t - over >= 0:
            for level in range(1, c.depth + 1):
                part = self.contributions(p, over=over, level=level)
                for code, value in part["contribution"].items():
                    contribution.setdefault(str(code), float(value))
            contribution[c.root] = self.change(p, over)
        share: dict[str, float] = {}
        if "priced" in self.counts.columns and len(self.counts):
            now = self.counts[self.counts["period"].astype(str) == str(p)]
            by = now.groupby("aggregate")[["priced", "imputed"]].sum()
            for code in [c.root, *c.codes]:
                leaves = [k for k in (c.leaves if code == c.root else c.leaves_under(code)) if k in by.index]
                total = float(by.loc[leaves, "priced"].sum() + by.loc[leaves, "imputed"].sum()) if leaves else 0.0
                if total:
                    share[code] = float(by.loc[leaves, "imputed"].sum()) / total * 100.0
        rows = []

        def walk(code: str) -> None:
            level = 0 if code == c.root else c.level(code)
            s = self.levels[code] if code in self.levels.columns else None
            rows.append({"code": code, "label": "  " * level + (c.root_label if code == c.root else c.label(code)),
                         "level": level, "weight": 100.0 if code == c.root else float(weights.get(code, np.nan)),
                         "index": float(s.iloc[t]) if s is not None else np.nan,
                         "change": float((s.iloc[t] / s.iloc[t - 1] - 1) * 100) if s is not None and t >= 1 else np.nan,
                         f"change over {over}": (float((s.iloc[t] / s.iloc[t - over] - 1) * 100)
                                                 if s is not None and t - over >= 0 else np.nan),
                         "contribution": contribution.get(code, np.nan), "imputed share": share.get(code, np.nan)})
            for child in c.children(None if code == c.root else code):
                walk(child)

        walk(c.root)
        out = pd.DataFrame(rows).set_index("code")
        out.attrs.update({"period": str(p), "over": over})
        return out

    def aggregates(self) -> pd.DataFrame:
        """Each elementary aggregate's settings and what was done to its prices over the whole span: the formula
        (direct or chained), imputation, whether seasonal or regulated, the strata, the quality adjustment of
        replacements, and the numbers of prices used, matched, imputed and left out, of strata filled, of replacements
        linked in and of those adjusted explicitly (option cost, quantity, hedonic), of products that reached the
        imputation limit and were neither priced again nor replaced (replacements due), and of periods its index was
        filled from above or carried forward. Counts only: never prices or products."""
        c = self.classification
        rows = []
        for code in c.leaves:
            ea = self.spec.elementary(code)
            here = self.counts[self.counts["aggregate"] == code]
            row = {"code": code, "label": c.label(code), "formula": ea.formula + (" chained" if ea.chained else " direct"),
                   "imputation": ea.imputation, "seasonal": ea.seasonal, "regulated": ea.regulated,
                   "strata": ", ".join(f"{k} {v:g}" for k, v in ea.strata.items()) or "none",
                   "quality adjustment": ea.quality.method}
            for col in ("priced", "matched", "imputed", "left_out", "strata_filled", "replaced", "quality_adjusted",
                        "replacement_due"):
                if col in here.columns:
                    row[{"replacement_due": "replacements due"}.get(col, col.replace("_", " "))] = int(here[col].sum())
            row["periods filled"] = int((here["aggregate_filled"] != "").sum()) if "aggregate_filled" in here.columns else 0
            rows.append(row)
        return pd.DataFrame(rows).set_index("code")

    def plot(self, level: int = 1, title: str = "") -> Any:
        """The all-items index and the codes at ``level`` (1: divisions) as lines."""
        from pymetrix import Dataset

        c = self.classification
        codes = [c.root, *[k for k in c.codes_at(level) if k in self.levels.columns]]
        frame = self.levels[codes].copy()
        frame.columns = [c.root_label if k == c.root else f"{k} {c.label(k)}" for k in codes]
        return Dataset.from_frame(frame).plot(title=title or f"Price index{': ' + self.name if self.name else ''}")

    def plot_contributions(self, over: int | None = None, level: int = 1, title: str = "") -> Any:
        """Contributions of the codes at ``level`` to the all-items change over ``over`` periods (12 for a monthly
        index), as stacked bars, with the all-items change as a line."""
        from pymetrix import Dataset

        c = self.classification
        path = self.contributions_path(over, level)
        frame = path.rename(columns={k: f"{k} {c.label(k)}" for k in path.columns if k != "total"})
        frame = frame.rename(columns={"total": f"{c.root_label} (per cent)"})
        over = path.attrs["over"]
        parts = [k for k in frame.columns if k != f"{c.root_label} (per cent)"]
        return Dataset.from_frame(frame).plot(parts, kind="contributions", total=f"{c.root_label} (per cent)",
                                              title=title or f"Contributions to the {_span_words(self.levels.index, over)} "
                                                             "change, percentage points")

    def summary(self) -> Any:
        from pymetrix.output import Table

        spec, c = self.spec, self.classification
        idx = self.levels.index
        last = idx[-1]
        formulas = pd.Series([spec.elementary(k).formula + (" chained" if spec.elementary(k).chained else " direct")
                              for k in c.leaves]).value_counts()
        imputed = self.imputed()
        rows = [["standard claimed", spec.standard if spec.rules else "none (no rule set)"],
                ["higher-level aggregation", {"lowe": "Lowe (weights price-updated to the price reference period)",
                                              "young": "Young (the weight reference period's shares)",
                                              "geometric": "weighted geometric mean"}[spec.aggregation]],
                ["elementary aggregates", str(len(c.leaves))],
                ["elementary formulas", "; ".join(f"{k}: {v}" for k, v in formulas.items())],
                ["periods", f"{idx[0]} to {last}"],
                ["price reference period", str(self._segments[0].start)
                 + (f" (linked at {', '.join(str(s.start) for s in self._segments[1:])})" if len(self._segments) > 1 else "")],
                ["index reference period", spec.index_reference or f"{self._segments[0].start} (= 100)"]]
        if self.weights is not None:
            w = self.weights
            rows.append(["weights", f"{w.source or 'source not given'}; weight reference period {w.weight_period}"
                         + (f", price-updated to {w.price_reference_period}" if w.updated else "")])
        if "priced" in self.counts.columns and len(self.counts):
            rows.append(["prices used", f"{int(self.counts['priced'].sum()):,}"])
        if len(imputed):
            for method, n in imputed.groupby("method")["count"].sum().items():
                rows.append([f"imputed ({method})", f"{int(n):,}"])
        else:
            rows.append(["imputed", "none"])
        replaced = self.replacements()
        for method, n in (replaced.groupby("method")["count"].sum().items() if len(replaced) else ()):
            rows.append([f"replacements ({method})", f"{int(n):,}"])
        due = int(self.counts["replacement_due"].sum()) if "replacement_due" in self.counts.columns else 0
        if due:
            limit = ("an estimated price for at most two months, then a replacement (HICP, Article 9 of Regulation "
                     "2020/1148)" if spec.rules == "hicp-2024" else "the imputation limit reached")
            rows.append([f"replacements due ({limit})", f"{due:,}"])
        rows.append([f"all items, {last}", f"{self.all_items.iloc[-1]:.2f}"])
        if len(idx) > 1:
            rows.append([f"change on the previous period, {last}", f"{self.change(last, 1):+.2f} %"])
        if isinstance(idx, pd.PeriodIndex) and idx.freqstr.startswith("M") and len(idx) > 12:
            rows.append([f"change on 12 months before, {last}", f"{self.change(last, 12):+.2f} %"])
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Price index{': ' + self.name if self.name else ''}", notes=[LABEL + "."])

    def __repr__(self) -> str:
        idx = self.levels.index
        return (f"PriceIndex({len(self.classification.leaves)} elementary aggregates, {idx[0]} to {idx[-1]}, "
                f"{self.spec.aggregation}, rules={self.spec.rules or 'none'})")


# -- compilation ----------------------------------------------------------------------------------------------------


def _version() -> str:
    from ._version import __version__

    return __version__


def _frame(prices: Any) -> pd.DataFrame:
    if isinstance(prices, pd.DataFrame):
        frame = prices.reset_index() if any(n is not None for n in prices.index.names) else prices.copy()
    elif hasattr(prices, "frame") and isinstance(getattr(prices, "frame"), pd.DataFrame):  # a Dataset
        frame = prices.frame.reset_index()
        if "period" not in frame.columns:
            periodic = [col for col in frame.columns if isinstance(frame[col].dtype, pd.PeriodDtype)]
            if len(periodic) == 1:
                frame = frame.rename(columns={periodic[0]: "period"})
    else:
        raise SpecificationError("prices is a DataFrame (or Dataset) of price quotes: columns period, aggregate, product, price")
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(f"the price quotes have no column {', '.join(missing)} (they need {', '.join(COLUMNS)})")
    return frame


def _periods(values: pd.Series) -> tuple[pd.Series, pd.Index]:
    """The quotes' periods as Periods when they read as such (sorted), else as labels in order of appearance."""
    if isinstance(values.dtype, pd.PeriodDtype):
        p = values
    else:
        _refuse_dates(values, "the price quotes' periods")
        try:
            p = pd.Series(pd.PeriodIndex([pd.Period(str(x)) for x in values]), index=values.index)
        except (ValueError, TypeError):
            labels = pd.Index(pd.unique(values.astype(str)))
            return values.astype(str), labels
    return p, pd.PeriodIndex(sorted(pd.unique(p)))


def _start(spec: PriceIndexSpec, periods: pd.Index) -> Any:
    if spec.price_reference is not None:
        found = [p for p in periods if str(p) == spec.price_reference]
        if not found:
            raise DataError(f"the price reference period {spec.price_reference} is not among the periods of the data "
                            f"({periods[0]} to {periods[-1]})")
        return found[0]
    if spec.link_month is not None and isinstance(periods, pd.PeriodIndex) and periods.freqstr.startswith("M"):
        found = [p for p in periods if p.month == spec.link_month]
        if not found:
            raise DataError(f"no period in the link month ({spec.link_month}) to use as the price reference period")
        return found[0]
    return periods[0]


def _fingerprint(frame: pd.DataFrame) -> str:
    cols = [c for c in ("period", "aggregate", "product", "stratum", "price", "weight", "replaces") if c in frame.columns]
    hashed = pd.util.hash_pandas_object(frame[cols].astype(str), index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _leaf_weights(spec: PriceIndexSpec, weights: WeightSet | None, start: Any) -> pd.Series:
    leaves = list(spec.classification.leaves)
    if weights is None:
        raise SpecificationError("give the weight set (weights=WeightSet(...))")
    if not isinstance(weights, WeightSet):
        raise SpecificationError(f"weights is a WeightSet, not {type(weights).__name__}")
    if spec.aggregation == "lowe":
        if weights.updated and weights.price_reference_period != str(start):
            raise SpecificationError(f"the weights were price-updated to {weights.price_reference_period}, but the price "
                                     f"reference period is {start}: price-update them to {start}")
        if not weights.updated and weights.weight_period != str(start):
            raise SpecificationError(f"a Lowe index weights by the quantities of the weight reference period "
                                     f"({weights.weight_period}) at the prices of the price reference period ({start}): "
                                     f"price-update the weights first (weights.price_updated(prices, to='{start}')), "
                                     "or aggregate by 'young'")
    elif weights.updated:
        raise SpecificationError(f"a {spec.aggregation.title()} aggregation uses the weight reference period's shares as "
                                 f"they are; these were price-updated to {weights.price_reference_period} (use 'lowe')")
    w = weights.weights
    missing = [k for k in leaves if k not in w.index]
    if missing:
        raise DataError(f"{len(missing)} elementary aggregates have no weight (first: {', '.join(missing[:5])})")
    w = w.reindex(leaves)
    if float(w.sum()) <= 0:
        raise DataError("the elementary aggregates' weights add up to zero")
    return w / float(w.sum())


def _node_levels(spec: PriceIndexSpec, leaf_levels: pd.DataFrame, w: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Every code's index (the root first) from the elementary indices, and every code's weight (sum of its leaves)."""
    c = spec.classification
    geometric = spec.aggregation == "geometric"
    cols, weights = {}, {}
    for code in (c.root, *c.codes):
        leaves = list(c.leaves_under(code))
        L = leaf_levels[leaves].to_numpy(dtype=float)
        ww = w.reindex(leaves).to_numpy(dtype=float)
        weights[code] = float(ww.sum())
        if ww.sum() <= 0:
            cols[code] = np.full(len(leaf_levels), np.nan)
            continue
        ww = ww / ww.sum()
        with np.errstate(all="ignore"):
            cols[code] = np.exp(np.log(L) @ ww) if geometric else L @ ww
    return pd.DataFrame(cols, index=leaf_levels.index), pd.Series(weights)


def _fill_aggregates(spec: PriceIndexSpec, R: pd.DataFrame, chained: dict[str, bool], w: pd.Series,
                     bridges: dict[str, dict] | None = None) -> tuple[pd.DataFrame, dict]:
    """Elementary levels from their relatives, a gap filled by the aggregate's fallback (see the module docstring);
    a chained aggregate priced again after a gap continues from its level before it (its ``bridges``)."""
    c = spec.classification
    leaves = list(R.columns)
    geometric = spec.aggregation == "geometric"
    T = len(R)
    L = np.full((T, len(leaves)), np.nan)
    L[0] = R.iloc[0].to_numpy(dtype=float)
    filled: dict[tuple[str, Any], str] = {}
    pos = {k: i for i, k in enumerate(leaves)}
    Rv = R.to_numpy(dtype=float)
    wv = w.reindex(leaves).to_numpy(dtype=float)
    for t in range(1, T):
        prov = np.array([L[t - 1, i] * Rv[t, i] if chained[k] else Rv[t, i] for i, k in enumerate(leaves)])
        for k, bridge in (bridges or {}).items():
            if R.index[t] in bridge and not np.isfinite(prov[pos[k]]):
                last, value = bridge[R.index[t]]
                prov[pos[k]] = L[R.index.get_loc(last), pos[k]] * value
        gaps = [k for k in leaves if not np.isfinite(prov[pos[k]])]
        for k in gaps:
            ea = spec.elementary(k)
            i = pos[k]
            if ea.fallback == "error":
                raise DataError(f"elementary aggregate {k} has no matched prices in {R.index[t]} (fallback='error')")
            if ea.fallback == "carry-forward":
                prov[i] = L[t - 1, i]
                filled[(k, R.index[t])] = "carry-forward"
                continue
            for anc in c.ancestors(k):
                others = [pos[j] for j in c.leaves_under(anc) if j != k and np.isfinite(prov[pos[j]]) and j not in gaps
                          and wv[pos[j]] > 0]
                if others:
                    r = prov[others] / L[t - 1, others]
                    ww = wv[others] / wv[others].sum()
                    link = float(np.exp((ww * np.log(r)).sum())) if geometric else float((ww * r).sum())
                    prov[i] = L[t - 1, i] * link
                    filled[(k, R.index[t])] = "higher-level"
                    break
            else:
                raise DataError(f"no elementary aggregate has matched prices in {R.index[t]}: nothing to impute from")
        L[t] = prov
    return pd.DataFrame(L, index=R.index, columns=leaves), filled


@api("officialstats:price_index")
def price_index(spec: PriceIndexSpec, prices: Any = None, weights: WeightSet | None = None, *,
                elementary: pd.DataFrame | None = None, name: str = "") -> PriceIndex:
    """Compile the price index ``spec`` describes from price quotes (``prices``: columns period, aggregate, product,
    price, and optionally stratum and weight) or from elementary indices (``elementary=``: a column per elementary
    aggregate, a row per period), weighted by ``weights`` (a ``WeightSet``; price-updated to the price reference
    period for a Lowe index). Returns a ``PriceIndex``; see the module docstring."""
    from pymetrix.metadata import Provenance

    if not isinstance(spec, PriceIndexSpec):
        raise SpecificationError(f"spec is a PriceIndexSpec, not {type(spec).__name__}")
    if (prices is None) == (elementary is None):
        raise SpecificationError("give the price quotes (prices=) or the elementary indices (elementary=), one of the two")
    c = spec.classification
    leaves = list(c.leaves)
    resolved: dict[str, Any] = {}
    bridges: dict[str, dict] = {}
    replaced = _NO_REPLACEMENTS.copy()
    if elementary is not None:
        R, counts, chained, start = _from_elementary(spec, elementary)
        resolved["input"] = "elementary indices"
    else:
        R, counts, chained, start, info, bridges, replaced = _from_quotes(spec, prices)
        resolved.update(info)
    w = _leaf_weights(spec, weights, start)
    leaf_levels, filled = _fill_aggregates(spec, R[leaves], chained, w, bridges)
    counts["aggregate_filled"] = [filled.get((a, p), "") for a, p in zip(counts["aggregate"], counts["_label"])]
    counts = counts.drop(columns="_label")
    scale = 100.0 if elementary is None or spec.price_reference is not None else 1.0
    nodes, node_w = _node_levels(spec, leaf_levels * scale, w)
    segment = _Segment(nodes, node_w, spec.aggregation, start)
    levels = _published(nodes, spec.index_reference)
    resolved.update({"price_reference_period": str(start), "periods": [str(levels.index[0]), str(levels.index[-1])],
                     "weights": weights.describe(),
                     "aggregates_filled": {m: sum(1 for v in filled.values() if v == m) for m in set(filled.values())}})
    if "imputed" in counts.columns:
        by = counts.groupby("method")["imputed"].sum()
        resolved["prices_imputed"] = {str(k): int(v) for k, v in by.items() if v}
    if len(replaced):
        resolved["replacements"] = {str(k): int(v) for k, v in replaced.groupby("method")["count"].sum().items()}
    if "replacement_due" in counts.columns and int(counts["replacement_due"].sum()):
        resolved["replacements_due"] = int(counts["replacement_due"].sum())
    method = {"type": "price index", "plugin": f"pymetrix-official-stats {_version()}", "label": LABEL,
              "aggregation": spec.aggregation, "rules": spec.rules or "none", "standard": spec.standard}
    given = [x for x in (prices, elementary) if x is not None and hasattr(x, "frame")]  # confidential quotes mark it so
    import inspect

    marks = "inputs" in inspect.signature(Provenance.from_inputs).parameters  # pymetrix after 0.1.0a25
    prov = Provenance.from_inputs(spec.describe(), method, resolved=resolved, wraps="pymetrix_official_stats.price_index",
                                  **({"inputs": given} if marks else {}))
    return PriceIndex(spec, weights, levels, [segment], counts, prov, name=name, replaced=replaced)


def _published(raw: pd.DataFrame, reference: str | None) -> pd.DataFrame:
    if reference is None:
        return raw.copy()
    from pymetrix import rebase

    if not isinstance(raw.index, pd.PeriodIndex):
        raise SpecificationError("an index reference period needs periods (2025, 2025-12) as the data's periods")
    try:
        return rebase(raw, reference)
    except Exception as exc:  # noqa: BLE001 - say which reference failed, in the plugin's words
        raise DataError(f"cannot set the index reference period {reference}: {exc}") from exc


def _from_elementary(spec: PriceIndexSpec, elementary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict, Any]:
    if not isinstance(elementary, pd.DataFrame):
        raise SpecificationError("elementary is a DataFrame: a column per elementary aggregate, a row per period")
    E = elementary.copy()
    E.columns = E.columns.map(str)
    _refuse_dates(E.index, "the elementary indices' periods")
    E.index = _period_index(E.index)
    leaves = list(spec.classification.leaves)
    missing = [k for k in leaves if k not in E.columns]
    if missing:
        raise DataError(f"no index for {len(missing)} elementary aggregates (first: {', '.join(missing[:5])})")
    E = E[leaves].astype(float)
    start = _start(spec, E.index)
    E = E.loc[E.index[E.index.get_loc(start):]]
    if spec.price_reference is not None:
        E = E / E.iloc[0]
    if E.iloc[0].isna().any():
        raise DataError(f"{int(E.iloc[0].isna().sum())} elementary aggregates have no index in {start}")
    counts = pd.DataFrame({"aggregate": np.repeat(leaves, len(E)), "period": [str(p) for _ in leaves for p in E.index],
                           "_label": [p for _ in leaves for p in E.index]})
    return E, counts, {k: False for k in leaves}, start  # levels on one reference: direct


def _replacements(rows: pd.DataFrame, ea: Any, products: pd.Index, code: str) -> tuple[list[tuple[str, str, Any]], Any]:
    """An aggregate's replacements, (replaced product, replacement, method or None) from the ``replaces`` and
    ``quality`` columns, and its products' attributes (sizes, option values, characteristics), a row per product."""
    if "replaces" not in rows.columns:
        return [], None
    flagged = rows.dropna(subset=["replaces"])
    flagged = flagged[flagged["replaces"].astype(str).str.strip() != ""]
    if flagged.empty:
        return [], None
    pairs: dict[str, tuple[str, str, Any]] = {}
    for r in flagged.itertuples(index=False):
        new, old = str(getattr(r, "product")), str(getattr(r, "replaces")).strip()
        method = getattr(r, "quality", None) if "quality" in flagged.columns else None
        method = str(method).strip() if isinstance(method, str) and method.strip() else None
        if new in pairs and pairs[new][0] != old:
            raise DataError(f"aggregate {code}: a product's quotes name two different replaced products")
        pairs[new] = (old, new, method or (pairs[new][2] if new in pairs else None))
    q = ea.quality
    wanted = [c for c in (q.size, q.option, *q.characteristics, "size", "option_value") if c in rows.columns]
    attributes = None
    if wanted:
        attributes = (rows[["product", *dict.fromkeys(wanted)]].groupby("product", sort=False).first().reindex(products))
    return list(pairs.values()), attributes


_NO_REPLACEMENTS = pd.DataFrame({"aggregate": pd.Series(dtype=str), "period": pd.Series(dtype=str),
                                 "method": pd.Series(dtype=str), "count": pd.Series(dtype=int)})


def _from_quotes(spec: PriceIndexSpec, prices: Any) -> tuple[pd.DataFrame, pd.DataFrame, dict, Any, dict, dict, pd.DataFrame]:
    frame = _frame(prices)
    frame = frame[frame["price"].notna()].copy()
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    bad = int(frame["price"].isna().sum() + (frame["price"] <= 0).sum())
    if bad:
        raise DataError(f"{bad} prices are not positive numbers")
    frame["aggregate"] = frame["aggregate"].astype(str)
    frame["product"] = frame["product"].astype(str)
    fingerprint = _fingerprint(frame)
    frame["period"], periods = _periods(frame["period"])
    start = _start(spec, periods)
    periods = periods[periods.get_loc(start):]
    before = int((~frame["period"].isin(periods)).sum())
    frame = frame[frame["period"].isin(periods)]
    leaves = list(spec.classification.leaves)
    unknown = sorted(set(frame["aggregate"]) - set(leaves))
    if unknown:
        raise DataError(f"{len(unknown)} aggregates in the prices are not leaves of the classification "
                        f"(first: {', '.join(unknown[:5])})")
    dup = frame.duplicated(["aggregate", "product", "period"])
    if dup.any():
        raise DataError(f"{int(dup.sum())} prices are given twice for the same product and period (aggregates "
                        f"{', '.join(sorted(frame.loc[dup, 'aggregate'].unique())[:5])})")
    rel, counts, chained, bridges, linked = {}, [], {}, {}, []
    for code in leaves:
        rows = frame[frame["aggregate"] == code]
        if rows.empty:
            raise DataError(f"elementary aggregate {code} has no prices")
        ea = spec.elementary(code)
        wide = rows.pivot(index="product", columns="period", values="price").reindex(columns=periods)
        firsts = rows.drop_duplicates("product").set_index("product")
        weights = strata = None
        if ea.weighted:
            if "weight" not in rows.columns:
                raise DataError(f"aggregate {code} uses the {ea.formula} formula: give the products' weights (a weight column)")
            weights = rows.dropna(subset=["weight"]).drop_duplicates("product").set_index("product")["weight"].reindex(wide.index)
            if weights.isna().any():
                raise DataError(f"aggregate {code}: {int(weights.isna().sum())} products have no weight")
            weights = weights.to_numpy(dtype=float)
        if ea.strata:
            if "stratum" not in rows.columns:
                raise DataError(f"aggregate {code} has strata: give the products' strata (a stratum column)")
            strata = firsts["stratum"].reindex(wide.index).astype(str).to_numpy()
        replacements, attributes = _replacements(rows, ea, wide.index, code)
        shown = sum(1 for _, _, m in replacements if m == "link-to-show-no-change")
        if shown and spec.rules == "cpi-manual-2020":
            raise SpecificationError(f"aggregate {code}: {shown} replacements are linked in to show no price change (the "
                                     "quality column), which the CPI Manual 2020 does not recommend (paragraph 6.115, "
                                     "p. 136); the specification claims cpi-manual-2020")
        out = compute(wide, ea, weights=weights, strata=strata, max_imputed=spec.max_imputed(ea), label=f"aggregate {code}",
                      replacements=replacements, attributes=attributes)
        rel[code] = out.relatives.to_numpy()
        bridges[code] = out.bridges
        chained[code] = ea.chained
        if len(out.replacements):
            linked.append(out.replacements.assign(aggregate=code, period=out.replacements["period"].astype(str)))
        k = out.counts.reset_index(names="_label")
        k.insert(0, "aggregate", code)
        k.insert(1, "period", k["_label"].astype(str))
        counts.append(k)
    R = pd.DataFrame(rel, index=periods)
    if "replaces" in frame.columns:
        named = frame.dropna(subset=["replaces"])
        known = set(zip(frame["aggregate"], frame["product"]))
        stray = sum(1 for a, r in zip(named["aggregate"], named["replaces"].astype(str)) if (a, r) not in known)
        if stray:
            raise DataError(f"{stray} quotes name a replaced product that is not priced in the same aggregate")
    info = {"input": "price quotes", "quotes": int(len(frame)), "quotes_before_price_reference": before,
            "products": int(frame.drop_duplicates(["aggregate", "product"]).shape[0]), "data_fingerprint": fingerprint}
    replaced = (pd.concat(linked, ignore_index=True)[["aggregate", "period", "method", "count"]] if linked else _NO_REPLACEMENTS.copy())
    return R, pd.concat(counts, ignore_index=True), chained, start, info, bridges, replaced
