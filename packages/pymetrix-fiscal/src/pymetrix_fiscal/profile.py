"""``DebtProfile``: the debt stock and its composition by year, with the data's provenance (data, not a specification)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError

from . import layout
from .engine import contributions as _contributions

# the keyword arguments of from_data: a column of the layout, or a level to be divided by GDP
_LEVELS = ("debt", "primary_balance", "other_flows", "amortisation", "revenue")


@dataclass(frozen=True, eq=False)
class DebtProfile:
    """The history of a country's (or a public sector's) debt: its ratio to GDP and composition (currency, short-term
    share, creditor groups) by year, and the drivers the debt-dynamics identity needs (growth, inflation, effective
    interest rates, the exchange rate, the primary balance, other flows), in the layout's columns and units
    (``pymetrix_fiscal.layout``). ``coverage`` says which public sector the debt covers; ``balance`` how the primary
    balance is defined (the SRDSF's excludes interest revenue as well as interest spending: its guidance note,
    footnote 35)."""

    frame: pd.DataFrame  # history, by year (annual periods): the layout's columns, in its units
    name: str = ""
    coverage: str = "general government"
    balance: str = "primary balance excluding interest revenue and spending"
    mapping: dict[str, str] = field(default_factory=dict)  # layout column -> the data's column (or expression)
    data: Any = field(default=None, repr=False)  # the Dataset it was made from, for provenance
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "data"
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        ("Debt sustainability…", "DebtSustainability", "profile", "forecast"),
        ("Stress tests…", "DebtStressTests", "profile", "forecast"))

    def __post_init__(self) -> None:
        frame = self.frame
        if "debt" not in frame.columns or frame["debt"].notna().sum() < 1:
            raise DataError("a debt profile needs the debt ratio (debt, % of GDP) for at least one year")
        unknown = layout.unknown_columns(frame)
        if unknown:
            raise DataError(f"columns not in the layout: {', '.join(unknown)} (see pymetrix_fiscal.layout.COLUMNS)")
        layout.check_ranges(frame, "the debt profile")
        kept = frame.loc[frame["debt"].notna()].copy()
        years = kept.index
        if isinstance(years, pd.PeriodIndex) and len(years) > 1:  # the identity runs year to year: no year left out
            gone = pd.period_range(years.min(), years.max(), freq=years.freq).difference(years)
            if len(gone):
                raise DataError(f"the debt history must be consecutive years: {', '.join(map(str, gone[:5]))}"
                                f"{' ...' if len(gone) > 5 else ''} {'has' if len(gone) == 1 else 'have'} no debt ratio "
                                "(limit the history with span=, or fill the year)")
        object.__setattr__(self, "frame", kept)
        if self.provenance is None:
            object.__setattr__(self, "provenance", self._provenance())

    # construction -------------------------------------------------------------------------------------------------

    @classmethod
    def from_data(cls, data: Any, debt: str, *, gdp: str | None = None, real_gdp: str | None = None,
                  growth: str | None = None, inflation: str | None = None, interest: str | None = None,
                  interest_paid: str | None = None, interest_domestic: str | None = None,
                  interest_foreign: str | None = None, fx_share: str | None = None, short_term_share: str | None = None,
                  exchange_rate: str | None = None, exchange_rate_avg: str | None = None,
                  primary_balance: str | None = None, other_flows: str | None = None, amortisation: str | None = None,
                  foreign_inflation: str | None = None, revenue: str | None = None,
                  creditors: dict[str, str] | None = None, name: str = "", coverage: str = "general government",
                  span: Any = None) -> DebtProfile:
        """A profile from an annual ``Dataset``, naming the series that hold each part of the layout.

        With ``gdp`` (nominal GDP, in local currency), ``debt``, ``primary_balance``, ``other_flows``,
        ``amortisation`` and ``revenue`` are levels in local currency, divided by GDP here; without it they are
        already in per cent of GDP. ``real_gdp`` gives growth (and, with ``gdp``, the deflator's inflation) when
        ``growth`` and ``inflation`` are not named. ``interest_paid`` (a level) gives the effective rate, interest paid
        over last year's debt. ``creditors`` maps a group's name to the series of its share of the debt (per cent).
        Years with the debt ratio are the history; ``span`` limits them. The call, with this mapping, is recorded,
        and the profile's provenance names the data's series and vintages."""
        frame = data.frame
        if not isinstance(frame.index, pd.PeriodIndex) or frame.index.freqstr[0] not in "YA":
            raise DataError("a debt profile is built from annual data (a dataset with yearly periods)")
        if len(frame.index):  # on every year from the first to the last: growth and last year's debt are the year before's
            frame = frame.reindex(pd.period_range(frame.index.min(), frame.index.max(), freq=frame.index.freq))
        named = {"debt": debt, "gdp": gdp, "real_gdp": real_gdp, "growth": growth, "inflation": inflation, "interest": interest,
                 "interest_paid": interest_paid, "interest_domestic": interest_domestic, "interest_foreign": interest_foreign,
                 "fx_share": fx_share, "short_term_share": short_term_share, "exchange_rate": exchange_rate,
                 "exchange_rate_avg": exchange_rate_avg, "primary_balance": primary_balance, "other_flows": other_flows,
                 "amortisation": amortisation, "foreign_inflation": foreign_inflation, "revenue": revenue,
                 **{f"creditor_{k}": v for k, v in (creditors or {}).items()}}
        named = {k: v for k, v in named.items() if v}
        missing = [v for v in named.values() if v not in frame.columns]
        if missing:
            raise DataError(f"not in the data: {', '.join(missing)}")
        out = pd.DataFrame(index=frame.index.rename("year"))
        for key, column in named.items():
            if key not in ("gdp", "real_gdp", "interest_paid"):
                out[key] = frame[column].astype(float)
        if gdp:
            for key in _LEVELS:
                if key in out:
                    out[key] = 100 * out[key] / frame[gdp].astype(float)
        if real_gdp and "growth" not in out:
            out["growth"] = 100 * frame[real_gdp].astype(float).pct_change(fill_method=None)
        if real_gdp and gdp and "inflation" not in out:
            deflator = frame[gdp].astype(float) / frame[real_gdp].astype(float)
            out["inflation"] = 100 * deflator.pct_change(fill_method=None)
        if interest_paid:
            if "interest" in out or interest_domestic or interest_foreign:
                raise SpecificationError("give interest_paid or an effective rate (interest, or interest_domestic and "
                                         "interest_foreign), not both")
            if not gdp:
                raise SpecificationError("interest_paid is a level: give gdp too, so that debt is a level as well")
            out["interest"] = 100 * frame[interest_paid].astype(float) / frame[debt].astype(float).shift(1)
        if span is not None:
            out = out.loc[str(span[0]):str(span[1])]
        return cls(out, name=name, coverage=coverage, mapping=named, data=data)

    @classmethod
    def read(cls, path: str, *, sheet: Any = None, name: str = "", coverage: str = "general government") -> DebtProfile:
        """A profile from a CSV or Excel file in the documented layout (``layout.COLUMNS``; the plugin's
        ``docs/data-layout.md``): a ``year`` column, then the layout's columns by name. The rows with ``debt`` are
        the history; later rows (assumptions) are left for ``Assumptions.read``."""
        from pymetrix import Dataset

        frame = layout.to_annual(layout.read_table(path, sheet))
        data = Dataset.from_frame(frame, source=f"file:{path}")
        return cls(frame, name=name, coverage=coverage, mapping={c: c for c in frame.columns}, data=data)

    # what it holds ---------------------------------------------------------------------------------------------------

    @property
    def years(self) -> pd.PeriodIndex:
        return self.frame.index

    @property
    def last(self) -> pd.Period:
        """The last year of history."""
        return self.frame.index[-1]

    @property
    def debt(self) -> pd.Series:
        return self.frame["debt"]

    @property
    def creditors(self) -> list[str]:
        return [c.removeprefix("creditor_") for c in self.frame.columns if c.startswith("creditor_")]

    def composition(self) -> pd.DataFrame:
        """The debt by currency, maturity and creditor group, in per cent of GDP, by year (the shares times the
        ratio)."""
        f = self.frame
        out = pd.DataFrame({"debt": f["debt"]})
        if "fx_share" in f:
            out["foreign currency"] = f["debt"] * f["fx_share"] / 100
            out["local currency"] = f["debt"] - out["foreign currency"]
        if "short_term_share" in f:
            out["short term (original maturity)"] = f["debt"] * f["short_term_share"] / 100
        for g in self.creditors:
            out[g] = f["debt"] * f[f"creditor_{g}"] / 100
        return out

    def previous(self, year: pd.Period) -> pd.Series:
        """The row of the year before ``year`` (the history's)."""
        before = year - 1
        if before not in self.frame.index:
            raise DataError(f"the profile has no {before} (its history is {self.frame.index[0]} to {self.last})")
        return self.frame.loc[before]

    def history(self, span: Any = None, exchange: str = "average") -> tuple[float, Any, pd.DataFrame, list[str]]:
        """``(d0, drivers, rows, notes)``: the drivers of each year of history in ``span`` (all years after the
        first by default), and the debt ratio the year before (fractions)."""
        rows = self.frame
        if span is not None:
            rows = rows.loc[str(span[0]):str(span[1])]
        if len(rows) and rows.index[0] == self.frame.index[0]:
            rows = rows.iloc[1:]  # the first year has no year before it
        if not len(rows):
            raise DataError("the identity needs two years of history at least")
        notes: list[str] = []
        prev = self.previous(rows.index[0])
        x = layout.drivers(rows, prev, exchange, notes)
        return float(prev["debt"]) / 100, x, rows, notes

    def identity(self, span: Any = None, style: str = "srdsf", exchange: str = "average") -> pd.DataFrame:
        """The identity applied to the history: each year's change in debt split into its contributions (per cent of
        GDP), with the residual the identity leaves unexplained (``style``: ``"srdsf"`` or ``"mac2013"``)."""
        d0, x, rows, _ = self.history(span, exchange)
        parts = _contributions(rows["debt"].to_numpy(dtype=float) / 100, d0, x, style)
        out = pd.DataFrame({k: 100 * v for k, v in parts.items()}, index=rows.index)
        out.insert(0, "change", rows["debt"].diff().fillna(rows["debt"].iloc[0] - 100 * d0) if len(rows) else [])
        return out

    def check(self, tolerance: float = 0.5, exchange: str = "average") -> Any:
        """Whether the identity holds on the history: a ``Table`` of each year's change in debt, the change the
        identity explains and the residual, flagging the years whose residual is above ``tolerance`` (percentage
        points of GDP) in absolute value. Large residuals point to flows missing from other_flows, valuation changes
        of debt in other currencies, or coverage that differs between the debt and the balance."""
        from pymetrix.output import Table

        ident = self.identity(exchange=exchange)
        rows = [[float(c), float(c - r), float(r), "yes" if abs(r) > tolerance else ""]
                for c, r in zip(ident["change"], ident["residual"])]
        flagged = [str(p) for p, r in ident["residual"].items() if abs(r) > tolerance]
        notes = [f"Residual above {tolerance:g} points of GDP in {', '.join(flagged)}." if flagged else
                 f"The identity holds within {tolerance:g} points of GDP in every year."]
        return Table(["change in debt", "explained", "residual", "flagged"], rows, index=[str(p) for p in ident.index],
                     title="The debt-dynamics identity on history (per cent of GDP)", notes=notes, index_name="year")

    def history_moments(self, window: int = 10, exchange: str = "average") -> tuple[pd.Series, pd.Series, pd.DataFrame]:
        """``(means, standard deviations, values)`` of the drivers over the last ``window`` years of history, in the
        layout's units: growth, inflation, interest rates, depreciation, the primary balance, other flows and the
        identity's residual. Changes (depreciation) and the residual need the year before, so within a window of
        10 years they have 9 values, as the Debt Dynamics Tool's 10 years of history give (its section VI, footnotes
        14 and 16). Standard deviations are the sample's (n - 1)."""
        rows = self.frame.iloc[-window:]
        if len(rows) < 3:
            raise DataError(f"historical averages and standard deviations need at least 3 years of history; the profile has {len(rows)}")
        cols = [c for c in ("growth", "inflation", "interest", "interest_domestic", "interest_foreign", "primary_balance",
                            "other_flows") if c in rows.columns and rows[c].notna().any()]
        values = rows[cols].copy()
        if "exchange_rate" in rows.columns and rows["exchange_rate"].notna().any():
            values["depreciation"] = 100 * rows["exchange_rate"].pct_change(fill_method=None)
        try:
            ident = self.identity((str(rows.index[1]), str(rows.index[-1])), exchange=exchange)
            values["residual"] = ident["residual"]
        except (DataError, SpecificationError):
            values["residual"] = np.nan
        return values.mean(), values.std(ddof=1), values

    # results' verbs ----------------------------------------------------------------------------------------------------

    def summary(self) -> Any:
        from pymetrix.output import Table

        f = self.frame
        last = f.iloc[-1]
        rows = [["years", f"{f.index[0]} to {f.index[-1]} ({len(f)})"], ["coverage", self.coverage],
                ["primary balance", self.balance], ["debt, last year", f"{last['debt']:.1f} % of GDP"]]
        if "fx_share" in f and pd.notna(last.get("fx_share")):
            rows.append(["in foreign currency", f"{last['fx_share']:.1f} % of debt"])
        if "short_term_share" in f and pd.notna(last.get("short_term_share")):
            rows.append(["short term (original maturity)", f"{last['short_term_share']:.1f} % of debt"])
        for g in self.creditors:
            rows.append([f"creditor: {g}", f"{last[f'creditor_{g}']:.1f} % of debt"])
        try:
            rows.append(["largest residual of the identity", f"{self.identity()['residual'].abs().max():.2f} points of GDP"])
        except (DataError, SpecificationError) as exc:
            rows.append(["identity", f"not checked: {exc}"])
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Debt profile{': ' + self.name if self.name else ''}")

    def table(self) -> Any:
        from pymetrix.extension import frame_table

        return frame_table(self.frame, "The profile, by year (the layout's units)")

    def plot(self) -> Any:
        from pymetrix.figures import Bars, Figure, Line, Panel

        comp = self.composition()
        layers: list[Any] = []
        if "foreign currency" in comp:
            layers += [Bars(comp["local currency"], "local currency", stacked=True),
                       Bars(comp["foreign currency"], "foreign currency", stacked=True)]
        layers.append(Line(comp["debt"], "debt"))
        return Figure((Panel(tuple(layers), ylabel="% of GDP"),), title="Public debt by currency")

    def _provenance(self) -> Any:
        from pymetrix.metadata import Provenance

        spec = {"type": "debt profile", "name": self.name, "coverage": self.coverage, "balance": self.balance,
                "mapping": dict(self.mapping)}
        method = {"type": "debt profile", "plugin": f"pymetrix-fiscal {_plugin_version()}"}
        if self.data is None:
            return Provenance(data_vintages={}, spec=spec, method=method, sample=(str(self.frame.index[0]), str(self.last)),
                              nobs=len(self.frame), dropped=0, package_version=_core_version())
        names = [v for v in self.mapping.values() if v in getattr(self.data, "frame", pd.DataFrame()).columns]
        return Provenance.from_data(spec, self.data, names, self.frame.index, method, wraps="pymetrix_fiscal.DebtProfile")


def _core_version() -> str:
    import pymetrix

    return str(pymetrix.__version__)


def _plugin_version() -> str:
    from ._version import __version__

    return __version__
