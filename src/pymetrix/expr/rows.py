"""Functions of a dataset's rows: the calendar of the time axis and seeded random draws.

``year()``, ``quarter()``, ``month()`` and ``day()`` are the year, quarter, month and day of each period's first day
(the period's own year and quarter for calendar years and quarters; ``month()`` of a quarter is its first month, 1, 4,
7 or 10); ``obsnum()`` numbers the observations from 1, within each entity of a panel, in time order (the row number
of data with no time axis). ``normrnd(mu = 0, sigma = 1, seed=s)`` and ``unifrnd(a = 0, b = 1, seed=s)`` make one
draw a row, in the dataset's row order, from ``pymetrix._random.generator(s)``: the bit generator
``set_random_generator`` chose, seeded, so the same formula gives the same draws each time it is computed and when a
session is replayed (each step is replayed with the generator it ran with). They are
``mu + sigma * standard_normal(n)`` and ``a + (b - a) * random(n)`` (NumPy's ``Generator.normal`` and ``uniform``
compute the same numbers).

They need the dataset (``data.eval``, Calculate series, regressors written in an equation): a model has no rows, so
models refuse them, as they refuse expanding windows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .nodes import RANDOM, Call, ExpressionError

__all__ = ["calendar", "dataset_of", "draws", "intervention", "intervention_values", "period_of", "round_half_away"]


def dataset_of(resolve: Any) -> Any:
    """The dataset a resolver reads from (``Dataset.lagged``, bound), or None."""
    owner = getattr(resolve, "__self__", None)
    return owner if hasattr(owner, "frame") and hasattr(owner, "time_axis") else None


def _need_data(fn: str) -> ExpressionError:
    what = "draws one number for each row" if fn in RANDOM else "comes from the data's time axis"
    return ExpressionError(f"{fn}() {what}: it works on a dataset (data.eval, Calculate series, regressors), not inside "
                           "estimation or model solvers; make it a series first")


def calendar(fn: str, data: Any) -> pd.Series:
    """``year()``, ``quarter()``, ``month()``, ``day()`` or ``obsnum()`` for each row of ``data``."""
    if data is None:
        raise _need_data(fn)
    frame = data.frame
    index = frame.index
    t = data.time_axis
    if fn == "obsnum":
        if t is None or t.name not in (index.names or []):
            return pd.Series(np.arange(1, len(index) + 1, dtype=float), index=index)
        keys = [n for n in index.names if n != t.name] if isinstance(index, pd.MultiIndex) else []
        order = pd.DataFrame({"time": np.asarray(index.get_level_values(t.name))})
        for k in keys:
            order[k] = np.asarray(index.get_level_values(k))
        ranks = order.groupby(keys, sort=False)["time"].rank(method="first") if keys else order["time"].rank(method="first")
        return pd.Series(ranks.to_numpy(float), index=index)
    if t is None or t.name not in (index.names or []):
        raise ExpressionError(f"{fn}() needs a time axis, and this dataset has none")
    periods = index.get_level_values(t.name)
    starts = pd.DatetimeIndex(periods.start_time if isinstance(periods, pd.PeriodIndex) else periods)
    values = {"year": starts.year, "quarter": starts.quarter, "month": starts.month, "day": starts.day}[fn]
    return pd.Series(np.asarray(values, dtype=float), index=index)


def _periods_of(data: Any, fn: str) -> tuple[pd.Index, pd.PeriodIndex]:
    """The rows' index and each row's period, for an intervention ``fn``."""
    if data is None:
        raise _need_data(fn)
    index = data.frame.index
    t = data.time_axis
    if t is None or t.name not in (index.names or []):
        raise ExpressionError(f"{fn}() needs a time axis, and this dataset has none")
    periods = index.get_level_values(t.name)
    if not isinstance(periods, pd.PeriodIndex):
        try:
            periods = pd.PeriodIndex(periods, freq=getattr(periods, "freq", None) or pd.infer_freq(periods))
        except (TypeError, ValueError):
            raise ExpressionError(f"{fn}() needs dates with a frequency (quarterly, monthly...)") from None
    return index, periods


def period_of(text: str, freq: Any, fn: str) -> pd.Period:
    """The period a date in quotes names, at the data's frequency."""
    try:
        return pd.Period(text, freq=freq)
    except (TypeError, ValueError):
        raise ExpressionError(f"{fn}(): {text!r} is not a date at the data's frequency ({getattr(freq, 'freqstr', freq)})") from None


def intervention_values(fn: str, args: Sequence[Any], periods: pd.PeriodIndex) -> np.ndarray:
    """The values of intervention ``fn`` at ``periods``; ``args`` are its arguments (dates as text, the decay as a
    number). pulse: 1 at the date; step: 1 from the date on; ramp(start): 1, 2, 3... from start on; ramp(start, end):
    from 1/n at start up to 1 at end (n periods), then 1; temporary(date, decay): decay^k k periods after the date;
    seasonal_pulse(date): 1 at the date and at the same season of every later year."""
    from ..filters import periods_per_year

    freq = periods.freq
    start = period_of(str(args[0]), freq, fn)
    k = np.asarray(periods.asi8, dtype=np.int64) - start.ordinal  # periods since the date
    after = k >= 0
    if fn == "pulse":
        out = (k == 0) * 1.0
    elif fn == "step":
        out = after * 1.0
    elif fn == "ramp":
        if len(args) > 1:
            end = period_of(str(args[1]), freq, fn)
            n = end.ordinal - start.ordinal + 1
            if n < 1:
                raise ExpressionError(f"ramp(): the end {end} is before the start {start}")
            out = np.where(after, np.minimum((k + 1) / n, 1.0), 0.0)
        else:
            out = np.where(after, k + 1.0, 0.0)
    elif fn == "temporary":
        decay = float(args[1])
        out = np.where(after, np.power(decay, np.maximum(k, 0).astype(float)), 0.0)
    elif fn == "seasonal_pulse":
        try:
            s = max(int(periods_per_year(periods.freqstr)), 1)
        except Exception:  # noqa: BLE001 - a frequency without seasons: every period is the season
            s = 1
        out = (after & (k % s == 0)) * 1.0
    else:  # pragma: no cover - the parser admits only the interventions
        raise ExpressionError(f"unknown intervention {fn!r}")
    return np.asarray(out, dtype=float)


def intervention(node: Call, data: Any) -> pd.Series:
    """An intervention regressor (``pulse("2024Q1")`` and the rest) on each row of ``data``."""
    index, periods = _periods_of(data, node.fn)
    args = [a.id if hasattr(a, "id") else a.value for a in node.args]  # type: ignore[attr-defined]
    return pd.Series(intervention_values(node.fn, args, periods), index=index)


def draws(node: Call, args: Sequence[Any], data: Any) -> pd.Series:
    """One random draw a row of ``data`` for ``normrnd`` or ``unifrnd``; ``args`` are the two parameters' values
    (numbers or Series), the seed is the node's last argument."""
    from .._random import generator

    if data is None:
        raise _need_data(node.fn)
    seed = int(node.args[-1].value)  # type: ignore[attr-defined]
    index = data.frame.index
    rng = generator(seed)
    first, second = (np.asarray(a.reindex(index) if isinstance(a, pd.Series) else a, dtype=float) for a in args)
    with np.errstate(all="ignore"):
        if node.fn == "normrnd":
            out = first + second * rng.standard_normal(len(index))
            out = np.where(second >= 0, out, np.nan)  # a negative standard deviation: missing, as normpdf gives
        else:
            out = first + (second - first) * rng.random(len(index))
    return pd.Series(np.broadcast_to(out, (len(index),)).astype(float), index=index)


def _half_up(value: float, n: int) -> float:
    """One number rounded as written: its shortest decimal form (``repr``), halves away from zero."""
    from decimal import ROUND_HALF_UP, Decimal

    return float(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def round_half_away(x: Any, n: Any = 0.0) -> Any:
    """x rounded to n decimals, halves away from zero (MATLAB's and Excel's rule; NumPy's ``round`` takes halves to
    the even neighbour), on the number as written: 1.005 and 2.675 are halves (to 1.01 and 2.68), as typed, though in
    binary they are just below. ``sign(x) * floor(|x| * 10^n + 0.5) / 10^n``, with values within a few units in the
    last place of a half worked out on their shortest decimal form. A Series stays a Series."""
    values = np.asarray(x, dtype=float)
    digits = np.broadcast_to(np.asarray(n, dtype=float), values.shape)
    scale = np.power(10.0, digits)
    with np.errstate(all="ignore"):
        scaled = np.abs(values) * scale
        out = np.sign(values) * np.floor(scaled + 0.5) / scale
        near = np.isfinite(scaled) & (np.abs(scaled - np.floor(scaled) - 0.5) < 1e-9 * np.maximum(scaled, 1.0))
    if near.any():
        out = np.array(out, dtype=float, copy=True)
        flat_out, flat_values, flat_digits = out.reshape(-1), values.reshape(-1), digits.reshape(-1)
        for i in np.flatnonzero(near.reshape(-1)):
            flat_out[i] = _half_up(flat_values[i], int(flat_digits[i]))
    if isinstance(x, pd.Series):
        return pd.Series(out, index=x.index)
    return float(out) if np.ndim(out) == 0 else out
