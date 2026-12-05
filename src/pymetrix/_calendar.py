"""Period-on-period operations on the calendar, not on rows: a period whose row is absent is the same gap as one
present but blank, so a difference, change or lag never joins the periods on either side of it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd


def on_calendar(x: Any, fn: Callable[[Any], Any]) -> Any:
    """``fn`` (a ``diff``, ``pct_change``, ``shift``...) applied to ``x`` (a Series or DataFrame) put on every period of
    its calendar from its first to its last, then returned on ``x``'s own index. Anything not on a unique
    ``PeriodIndex`` (a panel, undated rows) is passed to ``fn`` as it is."""
    index = x.index
    if not isinstance(index, pd.PeriodIndex) or not len(index) or not index.is_unique:
        return fn(x)
    grid = pd.period_range(index.min(), index.max(), freq=index.freq, name=index.name)
    if len(grid) == len(index) and grid.equals(index):
        return fn(x)
    return fn(x.reindex(grid)).reindex(index)


def dated_lag(x: pd.Series, k: int) -> pd.Series:
    """``x`` lagged ``k`` calendar periods (its value ``k`` periods before each row's), on ``x``'s index."""
    return on_calendar(x, lambda s: s.shift(k))


def as_period(value: Any, freq: Any = None) -> pd.Period:
    """``value`` as a Period of ``freq``: a Period as it is (in ``freq``), else read from its text. A year before 1000
    written short ("1Q1", as pandas before 2.3 writes Dynare's first year) is read as the year it is ("0001Q1"), which
    those versions cannot parse."""
    import re

    if isinstance(value, pd.Period):
        return value.asfreq(freq) if freq is not None else value
    text = str(value).strip()
    short = re.fullmatch(r"(\d{1,3})([QqMm])(\d{1,2})", text)
    if short:
        year, kind, n = int(short.group(1)), short.group(2).upper(), int(short.group(3))
        text = f"{year:04d}Q{n}" if kind == "Q" else f"{year:04d}-{n:02d}"
    return pd.Period(text, freq=freq)

