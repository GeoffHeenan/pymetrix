"""Tracking a nowcast through a quarter: its path day by day, and the news that moved it.

    dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"])
    track = nowcast_tracking(dfm, quarterly, monthly, "gy", "2024Q4", step=7,
                             groups={"surveys": ["pmi"], "real": ["gr", "gip", "gemp"]})
    track.path               # the nowcast on each day, its change, and the parts of the change
    track.contributions()    # the change on each day by group of series, revisions and re-estimation
    track.news               # every new figure: its group, expected value, news, weight and impact
    track.plot()             # the nowcast as steps over stacked bars of the news (the tracking chart)

On each day the data are as known then (``as_of``). The nowcast's change from one day to the next is split into the
news of the figures published in between (a dynamic factor model's ``news``, figure by figure, chained), the effect of
revised figures, and, on days the model is re-estimated, the effect of the new parameters (the nowcast with the new
parameters less that with the old ones, both on the new data). The parts add up to the change exactly. Bridge
equations and MIDAS have no figure-by-figure news: their change is split into new data (the old parameters on the new
data) and re-estimation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .nowcast_backtest import NowcastBacktestError, _estimation_days, _information, _inherited_lags, _model, _offsets, _quarter_end, _stage
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["NowcastTracking", "nowcast_tracking"]

REVISIONS, REESTIMATION, NEW_DATA = "revisions", "re-estimation", "new data"


def _group_of(groups: Mapping[str, Sequence[str]] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for group, names in (groups or {}).items():
        for name in [names] if isinstance(names, str) else names:
            if name in out:
                raise SpecificationError(f"{name} is in two groups: {out[name]} and {group}")
            out[str(name)] = str(group)
    return out


@dataclass(frozen=True, eq=False)
class NowcastTracking:
    """A target quarter's nowcast day by day, and what moved it.

    ``path``: by day, the ``nowcast``, its ``change`` from the day before, the ``news`` of the figures published in
    between, the effect of ``revisions`` to earlier figures and of ``re-estimation``, and the ``stage`` (forecast,
    nowcast, backcast). ``news``: one row per new figure (day, period, series, group, observed, expected, news, weight,
    impact). ``actual``: the outturn in the data given (NaN if not yet known)."""

    variable: str
    quarter: str
    path: pd.DataFrame
    news: pd.DataFrame
    actual: float = float("nan")
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    label: str = ""
    provenance: Any = None
    components: tuple[str, ...] = ()  # a component bridge's components: the parts of each day's change (news rows by component)

    @property
    def parts(self) -> list[str]:
        """The columns of ``contributions``: groups (in the order given, then series in no group), new data for a model
        without news, then revisions and re-estimation when they moved the nowcast."""
        names = list(self.groups)
        seen = [g for g in dict.fromkeys(self.news["group"]) if g not in names] if len(self.news) else []
        out = names + sorted(seen)
        if NEW_DATA in self.path.columns:
            out.append(NEW_DATA)
        out += [c for c in (REVISIONS, REESTIMATION) if c in self.path.columns and self.path[c].abs().max() > 0]
        return out

    def contributions(self, cumulative: bool = False) -> pd.DataFrame:
        """The change in the nowcast on each day (after the first), by group of series (each series alone when no
        group names it) plus revisions and re-estimation; ``cumulative``: added up from the first day, so each row sums
        to the nowcast less the first day's."""
        days = self.path.index[1:]
        frame = pd.DataFrame(0.0, index=days, columns=self.parts)
        if len(self.news):
            by = self.news.groupby(["date", "group"])["impact"].sum().unstack(fill_value=0.0)
            by.index = pd.PeriodIndex(by.index, freq="D")
            frame.loc[:, list(by.columns)] = by.reindex(days, fill_value=0.0).to_numpy(float)
        for c in (NEW_DATA, REVISIONS, REESTIMATION):
            if c in frame.columns:
                frame[c] = self.path[c].reindex(days).to_numpy(float)
        return frame.cumsum() if cumulative else frame

    @property
    def discrepancy(self) -> float:
        """The largest gap between a day's change in the nowcast and the sum of its parts (zero but for rounding)."""
        if len(self.path) < 2:
            return 0.0
        parts = self.contributions().sum(axis=1)
        return float(np.max(np.abs(self.path["change"].iloc[1:].to_numpy(float) - parts.to_numpy(float))))

    def by_group(self) -> pd.Series:
        """Each part's total contribution over all the days."""
        return self.contributions().sum()

    def summary(self) -> Table:
        p = self.path
        rows = [[str(d), r["stage"], r["nowcast"], r["change"], *[r[c] for c in self._path_parts()]] for d, r in p.iterrows()]
        first, last = p["nowcast"].iloc[0], p["nowcast"].iloc[-1]
        notes = [f"{self.variable} for {self.quarter}: {first:.4g} on {p.index[0]}, {last:.4g} on {p.index[-1]} "
                 f"(change {last - first:+.4g})"]
        if np.isfinite(self.actual):
            notes.append(f"Outturn: {self.actual:.4g} (error of the last nowcast {self.actual - last:+.4g})")
        totals = self.by_group()
        if len(totals):
            notes.append("Contributions: " + "; ".join(f"{k} {v:+.4g}" for k, v in totals.items()))
        if self.provenance is not None:
            notes.append(f"Parameters: {self.provenance.spec.get('reestimate', '')}")
        return Table(["stage", "nowcast", "change", *self._path_parts()], [r[1:] for r in rows], index=[r[0] for r in rows],
                     index_name="day", title=f"Nowcast tracking: {self.variable} {self.quarter}" + (f" ({self.label})" if self.label else ""),
                     notes=notes)

    def _path_parts(self) -> list[str]:
        if self.components:
            return [c for c in self.components if c in self.path.columns]
        return [c for c in ("news", NEW_DATA, REVISIONS, REESTIMATION) if c in self.path.columns]

    def within(self, component: str, cumulative: bool = False) -> pd.DataFrame:
        """A component bridge's tracking: one component's contribution to each day's change, by release (each
        series' figures, or the release a calendar puts it in, for a dynamic factor model's news) and by part (new
        data for a model without news, revisions, re-estimation, its own published figure, and changes in the shares
        or in the other components that move its contribution). Each row adds up to the component's column of
        ``contributions``."""
        if not self.components:
            raise NowcastBacktestError("this tracking is not of a component bridge: contributions() splits its change")
        if component not in self.components:
            raise NowcastBacktestError(f"no component {component!r}; the components are {', '.join(self.components)}")
        days = self.path.index[1:]
        rows = self.news[self.news["group"] == component]
        frame = rows.groupby(["date", "release"])["impact"].sum().unstack(fill_value=0.0) if len(rows) else pd.DataFrame(index=days)
        frame.index = pd.PeriodIndex(frame.index, freq="D") if len(frame) else days
        frame = frame.reindex(days, fill_value=0.0)
        return frame.cumsum() if cumulative else frame

    def news_table(self) -> Table:
        """Every new figure, with its group."""
        frame = self.news.copy()
        frame["date"] = frame["date"].astype(str)
        return Table.from_frame(frame.set_index("date"), title=f"News: {self.variable} {self.quarter}",
                                notes=["impact = weight x news (observed less expected); impacts, revisions and re-estimation add up to "
                                       "the change in the nowcast"])

    def plot(self, cumulative: bool = False) -> Any:
        """The tracking chart: the nowcast as steps over stacked bars of each day's contributions by group (with
        ``cumulative``, the contributions added up since the first day, against the nowcast's change since then), and
        the outturn when known."""
        from .figures import Figure, Line, Panel, contribution_layers

        days = pd.PeriodIndex(self.path.index, freq="D")
        nowcast = pd.Series(self.path["nowcast"].to_numpy(float), index=days)
        layers: list[Any] = []
        parts = self.contributions(cumulative)
        if len(parts) and len(parts.columns):
            parts.index = days[1:]
            bars = contribution_layers(parts)
            layers += [layer for layer in bars if type(layer).__name__ == "Bars"]
        line = nowcast - nowcast.iloc[0] if cumulative else nowcast
        layers.append(Line(line, "change in the nowcast" if cumulative else "nowcast", color="#222222", step=True))
        if np.isfinite(self.actual) and not cumulative:
            layers.append(Line(pd.Series(self.actual, index=days), "outturn", color="#888888", style="--"))
        what = "cumulative contributions" if cumulative else "contributions on each day"
        return Figure((Panel(tuple(layers), ylabel=self.variable, legend_loc="above"),),
                      title=f"{self.variable} {self.quarter}: nowcast and {what}")

    def __repr__(self) -> str:
        return f"<NowcastTracking {self.variable} {self.quarter}: {len(self.path)} days, {len(self.news)} new figures>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def _value(series: pd.Series, q: pd.Period) -> float:
    from .nowcast_backtest import _as_quarterly

    s = _as_quarterly(series) if len(series) else series
    if q not in s.index:
        raise NowcastBacktestError(f"the model gives no nowcast of {q}")
    return float(s[q])


def _fit(spec: Any, low: Dataset, high: Dataset) -> Any:
    """Estimate; a dynamic factor model's estimates are then applied to the same data (``update``), as every later day's
    are, so that each day's nowcast is the one the news starts from (an estimate that stopped before converging keeps
    the states of its next-to-last step)."""
    fitted = spec.fit(low, high)
    return fitted.update(low, high) if spec.is_factor else fitted


@api("pymetrix:nowcast_tracking")
def nowcast_tracking(model: Any, low: Dataset, high: Dataset, variable: str, quarter: Any, days: tuple[int, int] = (-180, 30),
                     step: int = 7, groups: Mapping[str, Sequence[str]] | None = None, reestimate: Any = "once",
                     lags: Mapping[str, int] | None = None, label: str = "", calendar: Any = None,
                     weekly: Dataset | None = None) -> NowcastTracking:
    """Follow the nowcast of ``variable`` for ``quarter`` from ``days[0]`` to ``days[1]`` days around the quarter's end,
    every ``step`` days (stopping when the quarter's figure comes out), from the data as known on each day.

    ``model``: a ``DynamicFactor`` specification or fitted model (news figure by figure), or a ``Bridge``, ``MIDAS``
    or any specification with ``fit(low, high)`` (the change split into new data and re-estimation), as for
    ``nowcast_backtest``. ``groups``: names for sets of series, e.g. {"surveys": ["pmi"], "real": ["gr", "gip"]}, whose
    news is added up; series in no group stand alone. ``reestimate``: "once" (on the first day; the default, so every
    change is news), on the first day of each "quarter" or "year", "each" day, or a number of days. ``lags``:
    publication lags, as for ``as_of``. ``calendar``: a ``ReleaseCalendar``, the actual release dates (as for
    ``as_of``); series in no group then have their news added up by the release they come out in (the Employment
    Situation's payrolls, unemployment and hours together), and with ``step=0`` the days are the calendar's release
    days in the window instead of a fixed grid. ``weekly``: weekly or daily series for the model, made monthly on each
    day from what was known then (``weekly_to_monthly``: complete months' means, and the month so far as ``name_mtd``)
    and put beside ``high``, as in ``nowcast_backtest``.

    The parts of each day's change (news by figure, revisions, re-estimation) add up to the change exactly."""
    from .metadata import Provenance
    from .nowcast_backtest import _REESTIMATE, _calendar_text, _Known, _reestimate_text

    if variable not in low.names:
        raise SpecificationError(f"no series {variable!r} in the quarterly data")
    if isinstance(reestimate, str) and reestimate.strip().isdigit():
        reestimate = int(reestimate)
    if not isinstance(reestimate, (int, np.integer)) and reestimate not in _REESTIMATE:
        raise SpecificationError(f"reestimate is one of {', '.join(_REESTIMATE)} or a number of days; not {reestimate!r}")
    q = pd.Period(str(quarter), freq="Q")
    spec = _model(model, variable)
    from .nowcast_components import ComponentBridge

    if isinstance(spec.spec, ComponentBridge):  # each day's change by component, and within each by release
        from .nowcast_components import track_components

        return track_components(spec.spec, low, high, variable, q, days, step, groups, reestimate, lags, label, calendar, weekly)
    group_of = _group_of(groups)
    lags = {**_inherited_lags(high, None), **_inherited_lags(low, None), **dict(lags or {})} or None
    if calendar is not None:
        resolved = calendar.for_data(high).for_data(low)
        group_of = {**{s: resolved.release_of(s) for s in [*high.names, *low.names] if s in set(resolved.series)}, **group_of}
    if int(step) == 0:
        if calendar is None:
            raise SpecificationError("step=0 means the release days of a calendar: give calendar=")
        first_day, last_day = _quarter_end(q) + pd.Timedelta(days=int(days[0])), _quarter_end(q) + pd.Timedelta(days=int(days[1]))
        dates = [first_day, *[d for d in calendar.release_days(first_day, last_day) if d > first_day]]
    else:
        dates = [_quarter_end(q) + pd.Timedelta(days=d) for d in _offsets(days, int(step))]
    at, plain = _Known(lags, calendar, None, weekly), _Known(lags, calendar)
    known = []
    for day in dates:  # only the days before the quarter's figure is out
        lo = plain(low, low, day)[0]
        last = lo.frame[variable].last_valid_index()
        if last is not None and pd.Period(str(last), freq="Q") >= q:
            break
        known.append(day)
    if not known:
        raise NowcastBacktestError(f"{variable} for {q} is already published on the first day ({dates[0].date() if dates else ''})")
    flags = _estimation_days(known, reestimate if spec.refits else "each")
    rows, news_rows = [], []
    fitted, previous_key, value = None, None, np.nan
    for k, (day, new) in enumerate(zip(known, flags)):
        lo, hi, _ = at(low, high, day)
        key = _information(lo, hi)
        row = {"date": day, "stage": _stage(day, q)}
        parts = {"news": 0.0, REVISIONS: 0.0, REESTIMATION: 0.0} if spec.is_factor else {NEW_DATA: 0.0, REESTIMATION: 0.0}
        if k == 0:
            fitted = _fit(spec, lo, hi)
            value = _value(spec.predict(fitted, lo, hi, q, fresh=True), q)
        else:
            before = value
            if spec.is_factor:
                if key != previous_key:
                    updated = fitted.update(lo, hi)
                    news = updated.news(fitted, variable, str(q))
                    parts["news"], parts[REVISIONS] = float(news.details["impact"].sum()), float(news.revisions)
                    for d in news.details.itertuples(index=False):
                        news_rows.append({"date": day, "period": d.period, "series": d.series, "group": group_of.get(d.series, d.series),
                                          "observed": d.observed, "expected": d.expected, "news": d.news, "weight": d.weight, "impact": d.impact})
                    fitted, value = updated, float(news.after)
            elif spec.refits:
                if key != previous_key:
                    value = _value(spec.predict(fitted, lo, hi, q, fresh=False), q)
                    parts[NEW_DATA] = value - before
            else:
                value = _value(spec.predict(None, lo, hi, q, fresh=True), q)
                parts[NEW_DATA] = value - before
            if new and spec.refits:
                with_old = value
                fitted = _fit(spec, lo, hi)
                value = _value(spec.predict(fitted, lo, hi, q, fresh=True), q)
                parts[REESTIMATION] = value - with_old
            row["change"] = value - before
        previous_key = key
        rows.append({**row, "nowcast": value, "change": row.get("change", np.nan), **parts})
    path = pd.DataFrame(rows).set_index("date")
    path.index = pd.PeriodIndex(pd.DatetimeIndex(path.index), freq="D", name="date")
    if len(path):
        for c in path.columns.difference(["stage", "nowcast", "change"]):
            path.loc[path.index[0], c] = np.nan
    news_frame = pd.DataFrame(news_rows, columns=["date", "period", "series", "group", "observed", "expected", "news", "weight", "impact"])
    if len(news_frame):
        news_frame["date"] = pd.PeriodIndex(pd.DatetimeIndex(news_frame["date"]), freq="D")
    actual = float(low.frame[variable].astype(float).get(q, np.nan))
    from ._capture import data_fingerprint
    from ._version import __version__

    what = type(spec.spec).__name__ if spec.refits else getattr(spec.function, "__name__", type(spec.function).__name__)
    prov = Provenance(
        data_vintages={n: d.variables[n].vintage for d in (low, high) for n in d.names if n in d.variables},
        spec={"what": what, "target": variable, "quarter": str(q), "days": [int(days[0]), int(days[1])], "step": int(step),
              "reestimate": _reestimate_text(spec, reestimate), "groups": {g: list(v) for g, v in (groups or {}).items()},
              "publication lags": dict(lags) if lags else "each series' release_lag",
              **({"release calendar": _calendar_text(calendar)} if calendar is not None else {}),
              **({"weekly": f"{', '.join(weekly.names)} by {weekly.frame.index.freqstr}, made monthly on each day (month to date)"}
                 if weekly is not None else {})},
        method={"type": "nowcast tracking: news chained between days (data as known on each day, not revised)" if spec.is_factor
                else "nowcast tracking: changes split into new data and re-estimation", "estimations": int(sum(flags)) if spec.refits else 0},
        sample=(str(known[0].date()), str(known[-1].date())), nobs=len(path), dropped=len(dates) - len(known), package_version=__version__,
        data_fingerprint=data_fingerprint(high) or "")
    grouped = {str(g): tuple([v] if isinstance(v, str) else v) for g, v in (groups or {}).items()}
    return NowcastTracking(variable, str(q), path, news_frame, actual, grouped, label, prov)
