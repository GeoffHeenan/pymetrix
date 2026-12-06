"""Release calendars: the day each figure of each series was (or will be) published, by series or by release.

    cal = ReleaseCalendar.from_table("releases.csv")               # series (or release), period, date
    cal = ReleaseCalendar.from_table(frame, releases={"Employment situation": ["payrolls", "unrate", "hours"]})
    cal = ReleaseCalendar.from_lags(monthly)                        # period end plus each series' release_lag
    cal = ReleaseCalendar.from_vintages({"gdpc1": vintages})       # the first ALFRED vintage with each figure
    monthly.as_of("2025-02-15", calendar=cal)                       # what was known that day, by the calendar
    cal.between("2025-02-01", "2025-02-28")                         # the figures published in February
    nowcast_tracking(dfm, q, m, "gy", "2025Q1", calendar=cal)      # the news grouped by release

A fixed publication lag (``Variable.release_lag``, days after the period's end) is an approximation: statistical
offices publish on set days of the week, move around holidays, and publish several series together (the Employment
Situation: payrolls, the unemployment rate and hours). A calendar holds the actual days. A release groups series
published together; news can then be added up by release.

Series or periods the calendar does not list fall back to the fixed lag, so a calendar can cover just the series and
periods whose dates matter. A series made from others (``with_series`` or ``derive``: ``gemp = 1200*dlog(emp)``) that
the calendar does not list takes, for each period, the latest date of the series it is made from (calendar dates and
lag fallbacks alike), and their release; ``release_days`` gives every series' days as ``as_of`` masks by them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ._api import api
from .errors import PyMetrixError, SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["ReleaseCalendar", "ReleaseCalendarError"]

COLUMNS = ("series", "period", "date", "release")


class ReleaseCalendarError(PyMetrixError, ValueError):
    """A release calendar that cannot be built or read as asked (a table without the columns it needs)."""


def _day(when: Any) -> pd.Timestamp:
    return pd.Timestamp(str(when)).normalize()


def _column(frame: pd.DataFrame, *names: str) -> str | None:
    lower = {str(c).strip().lower().replace("_", " "): c for c in frame.columns}
    for n in names:
        if n in lower:
            return lower[n]
    return None


@dataclass(frozen=True, eq=False)
class ReleaseCalendar:
    """When each figure was published: ``table`` has a row per series and period (``series``, ``period`` as text,
    ``date``, ``release``: the release it came out in, the series' own name when it is in none). ``releases`` lists
    each release's series. ``source`` says how the calendar was made."""

    table: pd.DataFrame
    releases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        frame = self.table.reindex(columns=list(COLUMNS)).copy()
        frame["series"] = frame["series"].astype(str)
        frame["period"] = frame["period"].astype(str)
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame["release"] = frame["release"].where(frame["release"].notna(), frame["series"]).astype(str)
        frame = frame.drop_duplicates(["series", "period"], keep="last").sort_values(["date", "release", "series", "period"])
        object.__setattr__(self, "table", frame.reset_index(drop=True))
        object.__setattr__(self, "releases", {str(k): tuple(str(s) for s in v) for k, v in dict(self.releases).items()})
        object.__setattr__(self, "_lookup", {(s, p): d for s, p, d in zip(frame["series"], frame["period"], frame["date"])})
        object.__setattr__(self, "_release_of", dict(zip(frame["series"], frame["release"])))
        object.__setattr__(self, "_lookup_series", set(frame["series"]))

    # -- building ------------------------------------------------------------------------------------------------

    @classmethod
    @api("pymetrix:release_calendar.from_table")
    def from_table(cls, table: Any, releases: Mapping[str, Sequence[str]] | None = None) -> ReleaseCalendar:
        """From a table (a CSV file or a DataFrame) with a ``series`` or a ``release`` column, a ``period`` (2025-01,
        2025Q1) and a release ``date``. A row naming a release in ``releases`` stands for each of its series; a row
        with both a series and a release puts the series in that release."""
        if isinstance(table, (str, Path)):  # read as a project keeps it: opening one reads its copy (models.source_files)
            import io

            from .models.source_files import read_source_file

            table = pd.read_csv(io.StringIO(read_source_file(table)), dtype=str)
        if not isinstance(table, pd.DataFrame):
            raise ReleaseCalendarError(f"a release calendar's table is a CSV file or a DataFrame, not {type(table).__name__}")
        series_col, release_col = _column(table, "series", "variable"), _column(table, "release")
        period_col, date_col = _column(table, "period", "reference period", "time"), _column(table, "date", "release date", "published")
        if period_col is None or date_col is None or (series_col is None and release_col is None):
            raise ReleaseCalendarError("a release calendar's table needs a series (or release) column, a period column and a date "
                                       f"column; it has {', '.join(map(str, table.columns))}")
        groups = {str(k): [str(s) for s in ([v] if isinstance(v, str) else v)] for k, v in (releases or {}).items()}
        group_of = {s: g for g, names in groups.items() for s in names}
        rows = []
        for _, r in table.iterrows():
            series = str(r[series_col]).strip() if series_col is not None and pd.notna(r[series_col]) and str(r[series_col]).strip() else ""
            release = str(r[release_col]).strip() if release_col is not None and pd.notna(r[release_col]) and str(r[release_col]).strip() else ""
            period, when = str(r[period_col]).strip(), r[date_col]
            if not series and not release:
                raise ReleaseCalendarError(f"a row of the release calendar names neither a series nor a release (period {period})")
            if series:
                rows.append((series, period, when, release or group_of.get(series, series)))
            elif release in groups:
                rows += [(s, period, when, release) for s in groups[release]]
            else:
                raise ReleaseCalendarError(f"the release calendar names release {release!r} for {period}, but releases= does not list its "
                                           "series")
        for g, names in groups.items():
            group_of.update({s: g for s in names})
        return cls(pd.DataFrame(rows, columns=list(COLUMNS)), _groups(rows, groups), "table")

    @classmethod
    @api("pymetrix:release_calendar.from_lags")
    def from_lags(cls, *data: Dataset, lags: Mapping[str, int] | None = None,
                  releases: Mapping[str, Sequence[str]] | None = None) -> ReleaseCalendar:
        """Each period of each series of ``data`` published its period's last day plus the series' publication lag
        (``Variable.release_lag``, or ``lags``; none: on the period's last day): the fixed-lag rule ``as_of`` uses."""
        from .nowcast import _lags, _published, _time_index

        groups = {str(k): [str(s) for s in ([v] if isinstance(v, str) else v)] for k, v in (releases or {}).items()}
        group_of = {s: g for g, names in groups.items() for s in names}
        rows = []
        for d in data:
            index = _time_index(d)
            for name, lag in _lags(d, lags).items():
                var = d.variables.get(name)
                if name not in (lags or {}) and var is not None and var.release_lag is None and var.derived_from:
                    continue  # a series made from others: dated by theirs (for_data)
                for p, when in zip(index, _published(index, lag)):
                    rows.append((name, str(p), when, group_of.get(name, name)))
        return cls(pd.DataFrame(rows, columns=list(COLUMNS)), _groups(rows, groups), "fixed publication lags")

    @classmethod
    @api("pymetrix:release_calendar.from_vintages")
    def from_vintages(cls, vintages: Any, releases: Mapping[str, Sequence[str]] | None = None) -> ReleaseCalendar:
        """From vintage tables (``read_vintages``; one, or a dict from series to each): each period's release date is
        the first vintage in which it has a value. With ALFRED's vintages (each release date of the series), that is the
        day the figure first came out."""
        from .vintages import VintageTable

        tables = {vintages.variable: vintages} if isinstance(vintages, VintageTable) else dict(vintages)
        groups = {str(k): [str(s) for s in ([v] if isinstance(v, str) else v)] for k, v in (releases or {}).items()}
        group_of = {s: g for g, names in groups.items() for s in names}
        rows = []
        for name, table in tables.items():
            for p, when in table.first_release_dates().items():
                if pd.notna(when):
                    rows.append((str(name), str(p), when, group_of.get(str(name), str(name))))
        return cls(pd.DataFrame(rows, columns=list(COLUMNS)), _groups(rows, groups), "vintage dates")

    def merge(self, other: ReleaseCalendar) -> ReleaseCalendar:
        """This calendar with ``other``'s rows added (``other`` wins where both list a series and period)."""
        return ReleaseCalendar(pd.concat([self.table, other.table], ignore_index=True), {**self.releases, **other.releases},
                               " + ".join(s for s in (self.source, other.source) if s))

    # -- reading -------------------------------------------------------------------------------------------------

    @property
    def series(self) -> list[str]:
        return list(dict.fromkeys(self.table["series"]))

    def release_of(self, series: str) -> str:
        """The release ``series`` is published in (its own name when it is in none)."""
        return self._release_of.get(series, next((g for g, names in self.releases.items() if series in names), series))  # type: ignore[attr-defined]

    def release_date(self, series: str, period: Any) -> pd.Timestamp:
        """The day ``series``' value for ``period`` was published (NaT when the calendar does not say)."""
        return self._lookup.get((series, str(period)), pd.NaT)  # type: ignore[attr-defined]

    def published(self, series: str, index: pd.PeriodIndex, fallback: int | None = None) -> pd.DatetimeIndex:
        """For each period of ``index``, the day ``series``' value was published: the calendar's date, or the period's
        last day plus ``fallback`` days where it has none (NaT without a fallback)."""
        from .nowcast import _published

        lookup = self._lookup  # type: ignore[attr-defined]
        dates = pd.DatetimeIndex([lookup.get((series, str(p)), pd.NaT) for p in index])
        if fallback is not None:
            dates = dates.where(dates.notna(), _published(pd.PeriodIndex(index), int(fallback)))
        return dates

    def for_data(self, data: Dataset, lags: Mapping[str, int] | None = None) -> ReleaseCalendar:
        """The calendar with rows for ``data``'s series made from others (``with_series`` or ``derive``) that it does
        not list: each period published on the latest day of the series it is made from, in that series' release.
        Those series' dates are first resolved as ``as_of`` resolves them: the calendar's date, else the period's end
        plus the publication lag (``lags``, else ``Variable.release_lag``), else, for a series itself made from others,
        the latest of theirs. A row is added only for the periods where that day comes from the calendar; the other
        periods keep the lag rule (``release_days`` gives every period's day)."""
        if not isinstance(data.frame.index, pd.PeriodIndex):
            return self
        known = set(self.series)
        days = release_days(data, lags, self)
        rows = []
        for name, (dates, explicit, release) in days.items():
            var = data.variables.get(name)
            if name in known or var is None or not _sources(data, name):
                continue
            for p, when, listed, rel in zip(data.frame.index, dates, explicit, release):
                if listed:
                    rows.append((name, str(p), when, rel))
        if not rows:
            return self
        return ReleaseCalendar(pd.concat([self.table, pd.DataFrame(rows, columns=list(COLUMNS))], ignore_index=True), self.releases,
                               self.source)

    def between(self, first: Any, last: Any) -> pd.DataFrame:
        """The figures published from ``first`` to ``last`` (both included): date, release, series and period."""
        t = self.table
        return t[(t["date"] >= _day(first)) & (t["date"] <= _day(last))][["date", "release", "series", "period"]].reset_index(drop=True)

    def upcoming(self, after: Any, n: int = 10) -> pd.DataFrame:
        """The next ``n`` release days after ``after``: date, release and the series and periods it publishes."""
        t = self.table[self.table["date"] > _day(after)].copy()
        order = {s: i for names in self.releases.values() for i, s in enumerate(names)}
        t["_order"] = [order.get(s, 0) for s in t["series"]]
        t = t.sort_values(["date", "release", "_order"])
        out = t.groupby(["date", "release"], sort=True).agg(series=("series", lambda s: ", ".join(dict.fromkeys(s))),
                                                            periods=("period", lambda s: ", ".join(dict.fromkeys(s))))
        return out.reset_index().head(int(n))

    def release_days(self, first: Any = None, last: Any = None) -> list[pd.Timestamp]:
        """The days on which anything was published (between ``first`` and ``last``)."""
        t = self.table
        if first is not None:
            t = t[t["date"] >= _day(first)]
        if last is not None:
            t = t[t["date"] <= _day(last)]
        return sorted(set(t["date"]))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The release dates (series, period, date, release), or the table of the window's ``view``."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.table.copy()

    def summary(self) -> Table:
        t = self.table
        rows = []
        for (release, series), g in t.groupby(["release", "series"], sort=False):
            lag = _delays(g)
            order = g.sort_values("date")
            rows.append([release, len(g), order["period"].iloc[0], order["period"].iloc[-1], str(g["date"].min().date()),
                         str(g["date"].max().date()), float(np.median(lag)) if len(lag) else np.nan])
        notes = [f"{len(t)} figures of {len(self.series)} series in {t['release'].nunique()} release(s)" + (f"; from {self.source}" if self.source else ""),
                 "days after the period: the median number of days from each period's end to its release",
                 "series or periods not listed are published at their period's end plus their publication lag"]
        return Table(["release", "figures", "first period", "last period", "first release", "last release", "days after the period"],
                     [r[0:] for r in rows], index=[s for (_, s), _ in t.groupby(["release", "series"], sort=False)], index_name="series",
                     title="Release calendar", notes=notes)

    def plot(self) -> Any:
        """Days from each period's end to its release, by series: how the delay moves around."""
        from .figures import Figure, Line, Panel

        layers = []
        for series, g in self.table.groupby("series", sort=False):
            try:
                periods = pd.PeriodIndex([pd.Period(p) for p in g["period"]])
            except (ValueError, TypeError):
                continue
            layers.append(Line(pd.Series(_delays(g), index=periods).sort_index(), str(series)))
        return Figure((Panel(tuple(layers), ylabel="days after the period's end"),), title="Release calendar: publication delays")

    def __repr__(self) -> str:
        return f"<ReleaseCalendar: {len(self.table)} figures of {len(self.series)} series, {self.table['release'].nunique()} release(s)>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()

    def __reduce__(self) -> Any:  # the lookups are rebuilt from the table
        return (ReleaseCalendar, (self.table, dict(self.releases), self.source))


# How a value in period t uses a source: ("at", k) its value in period t + k (a lag or a lead); ("upto", k) every value
# to t + k (an expanding window); ("periods", k, positions) its values in those fixed periods, moved by k (the base of
# a rebase, the overlap of a splice); ("all",) every value it has (a group-wise statistic, or a calculation that does
# not say which periods it reads).
Use = tuple


def _sources(data: Dataset, name: str) -> list[str]:
    """The series of ``data`` that ``name`` is made from: a derived series' recipe inputs, or the series named in the
    formula of one made by ``with_series`` (``Variable.derived_from``); none for a series of data."""
    return list(uses_of(data, name)[0])


def uses_of(data: Dataset, name: str) -> tuple[dict[str, list[Use]], bool]:
    """The series of ``data`` that ``name`` is made from, each with the periods every period of ``name`` uses
    (``Use``), and whether those could be told. A formula's terms say it: ``x[+1]`` uses x's next period, ``x[-1]``
    its last, ``cumavg(x)`` every period to this one, ``mean(x)`` all of them, ``rebase(x, 2020)`` this one and 2020's.

    A series kept up to date (``derive``) is recomputed from what was known, so only the periods its terms name by
    lag or lead date it (a statistic of what was known is out with this period). A recipe other than a formula (a
    filter, an adjustment) is dated with its inputs' same period. A series with fixed values (``with_series``) whose
    ``derived_from`` is not a formula (a frozen filter or adjustment, user code) cannot say which periods it read: it
    uses every period of the series it names, and the flag is False."""
    from .data.derived import Formula
    from .expr import parse_expression

    var = data.variables.get(name)
    if var is None:
        return {}, True
    names = set(data.names) - {name}
    recipe = var.recipe
    if recipe is not None and not isinstance(recipe, Formula):
        return {s: [("at", 0)] for s in sorted(recipe.inputs(data)) if s in names}, True
    text = recipe.expr if recipe is not None else _formula(var.derived_from)
    if not text:
        return {}, True
    try:
        node = parse_expression(text)
    except PyMetrixError:  # not a formula: every period of the series it names
        words = dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(var.derived_from)))
        return {w: [("all",)] for w in words if w in names}, False
    found: dict[str, list[Use]] = {}
    _walk(node, None, found, data, names)
    if recipe is not None:
        found = {s: list(dict.fromkeys(u if u[0] == "at" else ("at", u[1] if u[0] == "upto" else 0) for u in us))
                 for s, us in sorted(found.items())}
    return {s: sorted(us, key=lambda u: (u != ("at", 0), str(u))) for s, us in found.items()}, True


def _formula(derived_from: str | None) -> str:
    """The formula of a series made by ``with_series``: its ``derived_from``, less any ``within`` sample."""
    text = str(derived_from or "")
    m = re.fullmatch(r"(.*\S) within \S.*", text, flags=re.DOTALL)
    return m.group(1) if m else text


def _walk(node: Any, ctx: str | None, found: dict[str, list[Use]], data: Dataset, names: set[str]) -> None:
    """Add the uses of ``node``'s series to ``found``; ``ctx``: inside an expanding window ("upto") or a statistic of
    every period ("all")."""
    from .expr.nodes import EXPANDING, GROUPWISE, SERIES_OP_INPUTS, SERIES_OPS, Call, Level, Name, Num, Text

    def add(series: str, use: Use) -> None:
        if series in names and use not in found.setdefault(series, []):
            found[series].append(use)

    if isinstance(node, Name):
        add(node.id, ("all",) if ctx == "all" else (ctx or "at", int(node.lag)))
        return
    if isinstance(node, Level) and not isinstance(node, Text):  # a grouping series: every period of it
        add(node.id, ("all",))
        return
    if isinstance(node, Call) and node.fn in GROUPWISE and not node.elementwise:
        for a in node.args:
            _walk(a, "all", found, data, names)
        return
    if isinstance(node, Call) and node.fn in EXPANDING:
        for a in node.args:
            _walk(a, "all" if ctx == "all" else "upto", found, data, names)
        return
    if isinstance(node, Call) and node.fn in SERIES_OPS and ctx != "all":
        k = SERIES_OP_INPUTS[node.fn]
        series, constants = node.args[:k], node.args[k:]
        try:
            if not all(isinstance(c, (Text, Num)) for c in constants):
                raise SpecificationError("a constant computed from the data")
            fixed = _fixed_periods(node.fn, series, [c.id if isinstance(c, Text) else c.value for c in constants], data)
        except (PyMetrixError, ValueError, KeyError, TypeError, IndexError):  # which periods it reads cannot be told
            for a in node.args:
                _walk(a, "all", found, data, names)
            return
        for i, a in enumerate(series):
            _walk(a, ctx, found, data, names)
            for ref in (a.refs() if i in fixed else ()):
                add(ref.id, ("periods", int(ref.lag), fixed[i]))
        return
    for child in node.children():
        _walk(child, ctx, found, data, names)


def _fixed_periods(fn: str, series: Sequence[Any], constants: Sequence[Any], data: Dataset) -> dict[int, tuple[int, ...]]:
    """The positions of the periods an index-number operation reads besides each period's own, by series argument:
    the base of ``rebase`` and of ``deflate``'s price index, the overlap of ``splice``."""
    from .indexnumbers import WORDS, _aligned, _overlap, base_periods

    index = data.frame.index
    if fn == "rebase":
        return {0: tuple(int(i) for i in np.flatnonzero(base_periods(index, constants[0])))}
    if fn == "deflate" and constants:
        return {1: tuple(int(i) for i in np.flatnonzero(base_periods(index, constants[0])))}
    if fn == "splice":
        at = next((c for c in constants if not WORDS.get(str(c).strip().lower())), None)
        old, new = _aligned(data.eval(str(series[0])), data.eval(str(series[1])))
        hits = tuple(int(i) for i in np.flatnonzero(_overlap(old.reindex(index), new.reindex(index), at)))
        return {0: hits, 1: hits}
    return {}


def _own_lag(data: Dataset, name: str, lags: Mapping[str, int] | None) -> int | None:
    given = (lags or {}).get(name)
    if given is not None:
        return int(given)
    var = data.variables.get(name)
    return int(var.release_lag) if var is not None and var.release_lag is not None else None


def _positions(use: Use, days: pd.DatetimeIndex, values: pd.Series) -> np.ndarray:
    """For each period, the period of a source whose release ``use`` waits for (its latest, for a use of several).
    A lag or lead outside the data is taken at the data's first or last period (the value is missing there anyway)."""
    n = len(days)
    i = np.arange(n)
    kind = use[0]
    if kind in ("at", "upto"):
        at = np.clip(i + int(use[1]), 0, n - 1)
        if kind == "at":
            return at
        ns = days.as_unit("ns").asi8
        latest = np.zeros(n, dtype=int)  # the latest day to each period
        for j in range(1, n):
            latest[j] = j if ns[j] > ns[latest[j - 1]] else latest[j - 1]
        return latest[at]
    if kind == "periods":
        where = np.clip(np.asarray(use[2], dtype=int) + int(use[1]), 0, n - 1)
    else:  # every period the source has a value in
        where = np.flatnonzero(values.notna().to_numpy()) if values.notna().any() else i
    ns = days.as_unit("ns").asi8
    return np.full(n, where[int(np.argmax(ns[where]))], dtype=int)


def release_days(data: Dataset, lags: Mapping[str, int] | None = None, calendar: ReleaseCalendar | None = None,
                 undated: dict[str, str] | None = None) -> dict[str, tuple[pd.DatetimeIndex, np.ndarray, list[str]]]:
    """The day each period of each series of ``data`` (a time series) is published, the rule ``as_of`` masks by:
    {series: (days, whether each day comes from ``calendar``, the release of each)}.

    A series of data: ``calendar``'s date, else the period's end plus its publication lag (``lags``, else
    ``Variable.release_lag``, else none). A series made from others takes, in each period, the latest day of the
    figures it is made from (their own days resolved first, in dependency order), so it is never known before them.
    Each term counts with the period it names (``uses_of``): ``x[+1]`` in November waits for December's x, ``x[-1]``
    in February only for January's; an expanding window for every period to its own, a statistic of the whole series
    for all of them:

    - one kept up to date (``derive``: a recipe, recomputed by ``as_of`` from the known inputs) can only be later than
      its inputs: its own calendar date or lag counts only where it is later than theirs;
    - one with fixed values (``with_series``) that has its own calendar date or lag is taken as released separately
      (an aggregate published before its components): its own day, even if earlier; without one, its inputs' day.
      One whose ``derived_from`` is not a formula (a frozen filter or adjustment, user code) cannot say which periods
      it read, so without its own day it waits for every figure of the series it names; ``undated``, a dict, is given
      the reason for each such series.
    """
    from ._calendar import full_calendar
    from .nowcast import _published, _time_index

    index = _time_index(data)
    full = full_calendar(index)
    if full is not None and len(full) != len(index):  # a period omitted from the index: as the same period left blank
        keep = full.get_indexer(index)
        whole = release_days(data.complete(), lags, calendar, undated)
        return {name: (days[keep], flags[keep], [release[i] for i in keep]) for name, (days, flags, release) in whole.items()}
    end = _published(index, 0).as_unit("ns")
    out: dict[str, tuple[pd.DatetimeIndex, np.ndarray, list[str]]] = {}
    visiting: set[str] = set()

    def resolve(name: str) -> None:
        if name in out or name in visiting:
            return
        visiting.add(name)
        uses, told = uses_of(data, name)
        for s in uses:
            resolve(s)
        sources = [s for s in uses if s in out]  # a circular reference counts as none
        visiting.discard(name)
        n = len(index)
        lag = _own_lag(data, name, lags)
        listed = calendar.published(name, index) if calendar is not None and name in calendar._lookup_series else pd.DatetimeIndex([pd.NaT] * n)  # type: ignore[attr-defined]
        listed = listed.as_unit("ns")
        explicit = np.asarray(listed.notna())
        own = listed.where(explicit, end + pd.Timedelta(days=lag)) if lag is not None else listed
        own_known = np.asarray(own.notna())
        release = [calendar.release_of(name) if calendar is not None else name] * n
        if not sources:
            days = own.where(own_known, end)
            out[name] = (pd.DatetimeIndex(days), explicit, release)
            return
        # each use of each source: the period of the source whose day it waits for, in each period
        used = [(s, _positions(u, out[s][0], data.frame[s])) for s in sources for u in uses[s]]
        stack = np.stack([out[s][0].as_unit("ns").asi8[at] for s, at in used])  # resolved: no missing days
        pick = stack.argmax(axis=0)
        cols = np.arange(n)
        inputs = pd.DatetimeIndex(stack[pick, cols].astype("datetime64[ns]"))
        in_explicit = np.array([out[used[k][0]][1][used[k][1][i]] for i, k in enumerate(pick)], dtype=bool)
        in_release = [out[used[k][0]][2][used[k][1][i]] for i, k in enumerate(pick)]
        recipe = data.variables[name].recipe is not None
        own_ns = own.asi8
        if recipe:
            use_own = own_known & (own_ns > inputs.asi8)
        else:
            use_own = own_known
            if not told and undated is not None and not use_own.all():
                undated[name] = (f"{name} is withheld until every figure of {', '.join(sources)} it could use is out: its "
                                 f"values were fixed by {data.variables[name].derived_from!r}, which does not say which "
                                 "periods it read; give it a release lag or calendar dates, or make it with derive "
                                 "so it is recomputed from what was known")
        days = pd.DatetimeIndex(np.where(use_own, own_ns, inputs.asi8).astype("datetime64[ns]"))
        flags = np.where(use_own, explicit, in_explicit)
        out[name] = (days, flags, [r if u else ir for u, r, ir in zip(use_own, release, in_release)])

    for name in data.names:
        resolve(name)
    return out


def _delays(rows: pd.DataFrame) -> np.ndarray:
    """Days from each row's period end to its release date (NaN where the period cannot be read)."""
    out = []
    for p, when in zip(rows["period"], rows["date"]):
        try:
            end = pd.Period(p).end_time.normalize()
        except (ValueError, TypeError):
            out.append(np.nan)
            continue
        out.append(float((when - end).days))
    return np.asarray(out, dtype=float)


def _groups(rows: list[tuple[Any, ...]], given: Mapping[str, Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Each release and its series: those given, and every release a row names with more than its own series."""
    out = {g: list(v) for g, v in given.items()}
    for series, _, _, release in rows:
        if release != series:
            names = out.setdefault(release, [])
            if series not in names:
                names.append(series)
    return {g: tuple(v) for g, v in out.items()}
