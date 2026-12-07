"""Realised volatility from intraday returns, jump tests, and the HAR model of Corsi (2009).

    daily = realized_measures(data, "r")              # intraday returns -> rv, bv, jump statistics, one row a day
    fit = har(daily, "rv")                            # RV(t+1) on yesterday's, last week's and last month's RV
    fit.summary(); fit.forecast(22); fit.value_at_risk(0.99)

**Realised measures**, for each day of n intraday returns r_1..r_n:
    RV = sum r_j^2;   BV = (pi / 2) n / (n - 1) sum |r_j| |r_(j-1)|   (bipower variation, robust to jumps);
    TQ = n mu^-3 n / (n - 2) sum |r_j r_(j-1) r_(j-2)|^(4/3),  mu = 2^(2/3) Gamma(7/6) / Gamma(1/2)   (tripower quarticity);
    the Barndorff-Nielsen and Shephard (2006) ratio statistic for a jump that day,
    z = ((RV - BV) / RV) / sqrt((pi^2 / 4 + pi - 5) max(1, TQ / BV^2) / n),   standard normal without jumps;
and the jump's variation max(RV - BV, 0) on days the test rejects at ``jump_level``. RV estimates the day's integrated
variance plus its squared jumps; BV the integrated variance alone, though in a finite day a large jump still
leaks into it a little through its neighbouring returns.

**HAR**, by least squares with Newey-West standard errors: RV_(t+1) = b0 + b_d RV_t + b_w RV_t^(w) + b_m RV_t^(m), where
RV^(w) and RV^(m) are the averages of the last 5 and 22 days (``lags``); with ``log=True`` in logs. Forecasts h days
ahead iterate the fitted equation, with each average updated by the forecasts before it.

**Days** are trading days on the data's calendar: business days for a business-day index, and for a daily index
with no weekend observations (as ``realized_measures`` gives for weekday data); every day for a daily index that has
weekend observations; the index's own periods otherwise. A weekend is not a gap, but a trading day missing from the
data (omitted or blank) is: no day's lag or average reaches across it, so the rows whose averages would include it
are left out of the fit, and a forecast whose last ``lags[-1]`` days include it is refused.

**Holidays** (``holidays=``) are the exchange's non-trading weekdays: a list of dates (or one string of dates
separated by commas), a pandas holiday calendar (``AbstractHolidayCalendar``, e.g. ``USFederalHolidayCalendar()``)
or a ``CustomBusinessDay`` with holidays. A listed holiday is not a trading day, so it is not a gap: the day before a
holiday is the next trading day's yesterday, the averages run over trading days, Newey-West's lags count them, and
the forecast's dates skip holidays. A weekday missing from the data that is not listed is still a gap. A listed day on
which the data have a value is kept as a trading day (calendars list days some exchanges open, such as Columbus Day).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gamma, pi
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
from ._lazy import stats as sps

from pymetrix.extension import api, renamed_arguments
from pymetrix.errors import SpecificationError
from pymetrix.output import Table
from pymetrix.extension import plugin_context
from . import PLUGIN

if TYPE_CHECKING:
    from pymetrix.data import Dataset
    from pymetrix.figures import Figure

_MU43 = 2 ** (2 / 3) * gamma(7 / 6) / gamma(1 / 2)  # E|Z|^(4/3)


def day_measures(r: np.ndarray, jump_level: float = 0.999) -> dict[str, float]:
    """The realised measures of one day's intraday returns (see the module notes)."""
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 3:
        return {k: np.nan for k in ("rv", "bv", "tq", "jump z", "jump p", "jump", "n")}
    a = np.abs(r)
    rv = float(np.sum(r**2))
    bv = float(pi / 2 * n / (n - 1) * np.sum(a[1:] * a[:-1]))
    tq = float(n * _MU43**-3 * n / (n - 2) * np.sum((a[2:] * a[1:-1] * a[:-2]) ** (4 / 3)))
    z = ((rv - bv) / rv) / np.sqrt((pi**2 / 4 + pi - 5) * max(1.0, tq / bv**2) / n) if rv > 0 and bv > 0 else np.nan
    p = float(sps.norm.sf(z)) if np.isfinite(z) else np.nan
    return {"rv": rv, "bv": bv, "tq": tq, "jump z": float(z), "jump p": p,
            "jump": max(rv - bv, 0.0) if np.isfinite(p) and p < 1 - jump_level else 0.0, "n": float(n)}


def har_design(rv: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    """The HAR regressors at each day t: RV_t and the averages of the last lags[1], lags[2], ... days."""
    s = pd.Series(rv)
    return np.column_stack([s.rolling(int(k)).mean().to_numpy() for k in lags])


# The trading calendar below (holiday_dates, trading_calendar, on_calendar, _next_days) is a copy of pymetrix's own
# (pymetrix._calendar), kept because the plugin's floor, pymetrix 0.1.0a25, has no public name for it. Extension API
# 1.15 exports it (holiday_dates, trading_calendar, on_trading_calendar, next_trading_days): once the floor reaches the
# release that has it, import those from pymetrix.extension and drop this copy (tests/test_extension_archive_calendar.py
# checks the two agree).
def holiday_dates(holidays: Any, start: Any = None, end: Any = None) -> tuple[str, ...]:
    """The exchange holidays as ISO dates (sorted, unique), from ``start`` to ``end`` when given: ``holidays`` a list
    of dates, a string of dates separated by commas, semicolons or spaces, a pandas ``AbstractHolidayCalendar`` (its
    holidays from ``start`` to ``end``) or a ``CustomBusinessDay`` (its holidays; its week must be Monday to Friday)."""
    if holidays is None or (isinstance(holidays, str) and not holidays.strip()):
        return ()
    from pandas.tseries.holiday import AbstractHolidayCalendar
    from pandas.tseries.offsets import CustomBusinessDay

    lo = pd.Timestamp(str(start)).normalize() if start is not None else None
    hi = pd.Timestamp(str(end)).normalize() if end is not None else None
    if isinstance(holidays, CustomBusinessDay):
        if holidays.weekmask != "Mon Tue Wed Thu Fri":
            raise SpecificationError(f"holidays: a CustomBusinessDay's week must be Monday to Friday, not {holidays.weekmask!r}")
        dates = pd.DatetimeIndex(list(holidays.holidays))
    elif isinstance(holidays, AbstractHolidayCalendar):
        if lo is None or hi is None:
            raise SpecificationError("holidays: a holiday calendar needs the span of dates to list")
        dates = holidays.holidays(lo, hi)
    else:
        items = [x for x in holidays.replace(";", ",").replace(",", " ").split()] if isinstance(holidays, str) else list(holidays)
        try:
            dates = pd.DatetimeIndex([pd.Timestamp(str(x)) for x in items])
        except (ValueError, TypeError) as exc:
            raise SpecificationError(f"holidays are dates (e.g. 2024-12-25, 2025-01-01): {exc}") from None
    dates = dates.normalize()
    if lo is not None:
        dates = dates[dates >= lo]
    if hi is not None:
        dates = dates[dates <= hi]
    return tuple(sorted({d.strftime("%Y-%m-%d") for d in dates}))


def _days(index: pd.PeriodIndex) -> pd.DatetimeIndex:
    return index.to_timestamp().normalize()


def trading_calendar(index: pd.Index, holidays: Sequence[str] = ()) -> pd.Index | None:
    """Every trading day from the first in ``index`` to the last (see the module notes on days and holidays); None
    without dates. ``holidays``: ISO dates (``holiday_dates``), left out unless ``index`` has them."""
    if not isinstance(index, pd.PeriodIndex) or not len(index):
        return None
    if index.freqstr == "D" and not (index.dayofweek >= 5).any():  # daily data observed on weekdays only
        days = pd.period_range(index.min(), index.max(), freq="D", name=index.name)
        days = days[days.dayofweek < 5]
    elif index.freqstr in ("B", "D"):
        days = pd.period_range(index.min(), index.max(), freq=index.freq, name=index.name)
    else:
        if holidays:
            raise SpecificationError(f"holidays are for daily data; this index is {index.freqstr}")
        return pd.period_range(index.min(), index.max(), freq=index.freq, name=index.name)
    if holidays:
        closed = _days(days).isin(pd.DatetimeIndex(list(holidays))) & ~days.isin(index)  # a listed day with data trades
        days = days[~closed]
    return days


def on_calendar(rv: pd.Series, holidays: Sequence[str] = ()) -> pd.Series:
    """``rv`` on its trading calendar: a missing trading day (omitted or blank) becomes a blank; a listed holiday
    without data is not a day."""
    observed = rv.dropna()
    calendar = trading_calendar(observed.index, holidays)
    return observed if calendar is None else observed.reindex(calendar)


def _next_days(last: Any, horizon: int, observed: pd.Index, holidays: Sequence[str] = ()) -> pd.Index:
    """The ``horizon`` trading days after ``last``, on the calendar of the ``observed`` days, skipping ``holidays``."""
    if not isinstance(last, pd.Period):
        return pd.RangeIndex(1, horizon + 1)
    weekdays = last.freqstr == "D" and not (pd.PeriodIndex(observed).dayofweek >= 5).any()
    if not holidays and not weekdays:
        return pd.period_range(last + 1, periods=horizon, freq=last.freq)
    closed = pd.DatetimeIndex(list(holidays))
    span = 2 * horizon + 7
    while True:
        days = pd.period_range(last + 1, periods=span, freq=last.freq)
        if weekdays:
            days = days[days.dayofweek < 5]
        days = days[~_days(days).isin(closed)]
        if len(days) >= horizon:
            return days[:horizon]
        span *= 2


def _trading_day_hac(fit: Any, positions: np.ndarray) -> Any:
    """``fit`` with its Newey-West covariance recomputed with lags counted in trading days (``positions``: each row's
    trading day, counted from the first), so a holiday is not a gap between the days around it: Bartlett weights,
    pairs of rows j trading days apart, the lag 4 (T / 100)^(2/9) for the T trading days spanned unless the method
    gives one, and the factor n / (n - k), as pymetrix's OLS(cov="hac") does on calendar periods."""
    from dataclasses import replace

    X = np.asarray(fit.design, dtype=float)
    u = np.asarray(fit.resid, dtype=float)
    pos = np.asarray(positions, dtype=np.int64)
    n, k = X.shape
    given = getattr(fit.method, "hac_lags", None)
    lags = int(given) if given not in (None, "") else int(np.floor(4 * ((int(pos.max() - pos.min()) + 1) / 100) ** (2 / 9)))
    scores = X * u[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        at = np.searchsorted(pos, pos + lag)
        hit = at < n
        hit[hit] = pos[at[hit]] == pos[hit] + lag
        gamma = scores[at[hit]].T @ scores[hit]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(X.T @ X)
    factor = n / (n - k) if getattr(fit.method, "hac_correction", True) else 1.0
    cov = factor * bread @ meat @ bread
    return replace(fit, params=replace(fit.params, cov=cov), stats={**dict(fit.stats), "hac_lags": float(lags)})


@dataclass(frozen=True, eq=False)
class FittedHAR:
    """A heterogeneous autoregression of realised variance (Corsi 2009)."""

    series: str
    lags: tuple[int, ...]
    log: bool
    fit: Any = field(repr=False)  # the FittedEquation
    rv: pd.Series = field(repr=False)  # the realised variance, as given
    names: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)  # data, sample and method (pymetrix.metadata.Provenance)
    holidays: tuple[str, ...] = ()  # the exchange holidays (ISO dates): not trading days, so not gaps

    stage = "finance"

    @property
    def params(self) -> pd.Series:
        return pd.Series(self.fit.params.values, index=list(self.fit.params.names))

    def _transform(self, x: np.ndarray) -> np.ndarray:
        return np.log(x) if self.log else x

    @renamed_arguments(h="horizon")
    def forecast(self, horizon: int = 22) -> pd.Series:
        """Realised variance forecast 1 to ``horizon`` days ahead (in levels; from logs by exponentiating, with no correction)."""
        b = self.params.to_numpy()
        observed = self.rv.dropna()
        if not len(observed):
            raise SpecificationError(f"{self.series} has no observations to forecast from")
        k = self.lags[-1]
        window = on_calendar(self.rv, self.holidays).iloc[-k:]  # the last k trading days, by the estimator's window rule
        missing = window.index[window.isna().to_numpy()]
        if len(window) < k or len(missing):
            span = f"to {window.index[-1]}" if len(window) < k else f"{window.index[0]} to {window.index[-1]}"
            raise SpecificationError(
                f"the forecast needs {self.series} on each of the last {k} trading days ({span}), but "
                + (f"{', '.join(map(str, missing))} {'is' if len(missing) == 1 else 'are'} missing (a gap in the calendar)"
                   if len(missing) else f"the data have only {len(window)}"))
        hist = list(self._transform(window.to_numpy(float)))
        out = []
        for _ in range(horizon):
            x = [1.0] + [float(np.mean(hist[-k:])) for k in self.lags]
            nxt = float(np.dot(b, x))
            hist.append(nxt)
            out.append(np.exp(nxt) if self.log else nxt)
        index = _next_days(observed.index[-1], horizon, observed.index, self.holidays)
        return pd.Series(out, index=index, name=f"{self.series} forecast")

    def value_at_risk(self, level: float = 0.99, mean: float = 0.0) -> dict[str, float]:
        """Tomorrow's normal VaR and ES of the daily return, with the HAR's variance forecast."""
        from .risk import normal

        sd = float(np.sqrt(self.forecast(1).iloc[0]))
        v, e = normal(mean, sd, 1 - level)
        return {"var": float(v), "es": float(e), "sd": sd}

    def summary(self) -> Table:
        f = self.fit
        rows = [[float(v), float(s), float(v / s) if s > 0 else np.nan] for v, s in zip(f.params.values, f.params.se)]
        return Table(["coefficient", "std err", "t"], rows, index=list(self.names), index_name="", title="HAR",
                     notes=(f"{'log ' if self.log else ''}{self.series} on its averages over the last {', '.join(map(str, self.lags))} days; "
                            f"Newey-West standard errors; R2 {float(f.stats.get('r2', np.nan)):.4f}, {int(f.stats.get('nobs', 0))} days.",))

    def plot(self) -> Figure:
        from pymetrix.figures import Figure, Line, Panel

        fitted = self.fit.fitted
        fitted = np.exp(fitted) if self.log else fitted
        if isinstance(fitted.index, pd.PeriodIndex) and isinstance(self.rv.index, pd.PeriodIndex) and fitted.index.freq != self.rv.index.freq:
            fitted = fitted.set_axis(fitted.index.asfreq(self.rv.index.freq))  # weekday data fitted on business days
        actual = self.rv.reindex(fitted.index)
        panel = Panel((Line(actual, self.series), Line(fitted.rename("fitted"), "fitted")), title="Realised variance and the HAR fit")
        try:
            forecast = self.forecast(22)
        except SpecificationError:  # a gap in the last days: no forecast to draw
            return Figure((panel,))
        return Figure((panel, Panel((Line(forecast, "forecast"),), title="Forecast")))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from pymetrix.extension import views_frame

            return views_frame(self, view)
        return self.summary().to_frame()

    def __repr__(self) -> str:
        return f"<FittedHAR of {self.series}, lags {self.lags}>"


with plugin_context(PLUGIN):
    @api("finance:realized_measures")
    def realized_measures(data: Dataset, series: str, jump_level: float = 0.999, annualize: int = 252) -> Dataset:
        """Each day's realised variance (rv), bipower variation (bv), tripower quarticity, the BNS jump statistic and its
        p-value, the jump variation on days it rejects at ``jump_level``, the intraday returns counted, and the
        annualised realised volatility (rvol), from the intraday returns ``series``."""
        from pymetrix.data import Dataset as _D

        if series not in data.names:
            raise SpecificationError(f"no series {series!r} in the dataset")
        index = data.frame.index
        if not isinstance(index, pd.PeriodIndex):
            raise SpecificationError("realised measures need intraday returns over time")
        r = data.frame[series]
        days = index.to_timestamp().normalize()
        if len(set(days)) == len(days):
            raise SpecificationError("each day has one return: realised measures need several returns a day (intraday data)")
        rows = {pd.Period(d, "D"): day_measures(g.to_numpy(float), jump_level) for d, g in r.groupby(days)}
        out = pd.DataFrame.from_dict(rows, orient="index")
        out.index = pd.PeriodIndex(out.index, freq="D", name="time")
        out["rvol"] = np.sqrt(out["rv"] * annualize)
        return _D.from_frame(out)

    @api("finance:har")
    def har(data: Dataset, series: str = "rv", lags: Sequence[int] = (1, 5, 22), log: bool = False,
            holidays: Any = None) -> FittedHAR:
        """The HAR model of realised variance ``series``: tomorrow's on today's and its averages over the ``lags`` days,
        by least squares with Newey-West standard errors. Days are trading days: business days, less the exchange
        ``holidays`` (a list of dates, a string of them, a pandas ``AbstractHolidayCalendar`` or ``CustomBusinessDay``;
        see the module notes). A listed calendar's holidays are kept through a year after the data's last day, for
        the forecasts."""
        from pymetrix.data import Dataset as _D
        from pymetrix.estimation import OLS, Equation

        lags = tuple(int(k) for k in lags)
        if series not in data.names:
            raise SpecificationError(f"no series {series!r} in the dataset")
        if not lags or lags[0] != 1 or list(lags) != sorted(set(lags)):
            raise SpecificationError("lags start at 1 and rise, as (1, 5, 22)")
        rv = data[series].dropna()
        if (rv <= 0).any() and log:
            raise SpecificationError(f"{series} has values at or below zero: no logs")
        if len(rv) < lags[-1] + 30:
            raise SpecificationError(f"{len(rv)} days are too few for a HAR with a {lags[-1]}-day average")
        closed: tuple[str, ...] = ()
        if holidays is not None and not (isinstance(holidays, str) and not holidays.strip()):
            if not isinstance(rv.index, pd.PeriodIndex) or not len(rv):
                raise SpecificationError("holidays need data dated by day")
            first, last = rv.index.min().start_time, rv.index.max().start_time
            closed = holiday_dates(holidays, first, last + pd.Timedelta(days=366))
        grid = on_calendar(rv, closed)  # the lag and the averages count trading days, not rows: a missing day is a blank
        y = np.log(grid.to_numpy(float)) if log else grid.to_numpy(float)
        X = har_design(y, lags)  # an average over a window with a missing day is missing
        names = ["d" if k == 1 else f"avg{k}" for k in lags]
        frame = pd.DataFrame(X[:-1], columns=names, index=grid.index[1:])
        frame.insert(0, "target", y[1:])
        used = frame.dropna()
        regression = used
        if isinstance(used.index, pd.PeriodIndex) and used.index.freqstr == "D" and len(grid) and not (grid.index.dayofweek >= 5).any():
            regression = used.set_axis(used.index.asfreq("B"))  # weekday data: Newey-West's lags count trading days too
        fit = Equation(f"target ~ {' + '.join(names)}").fit(_D.from_frame(regression), method=OLS(cov="hac"))
        if closed and len(grid) != len(trading_calendar(grid.index)):  # a holiday left out: Newey-West's lags in trading days
            fit = _trading_day_hac(fit, grid.index.get_indexer(used.index))
        labels = ("const", *(f"{'log ' if log else ''}RV {'day' if k == 1 else f'{k}-day average'}" for k in lags))
        from pymetrix.metadata import Provenance

        spec = {"type": "HAR", "series": series, "lags": list(lags), "log": bool(log)}
        if closed:
            spec["holidays"] = list(closed)
        prov = Provenance.from_data(spec, data, [series], used.index,
                                    {"type": "HAR (Corsi 2009)", "estimation": "least squares, Newey-West standard errors",
                                     "log": bool(log)}, before=lags[-1], wraps="pymetrix_finance.har")
        return FittedHAR(series, lags, bool(log), fit, rv, labels, prov, closed)
