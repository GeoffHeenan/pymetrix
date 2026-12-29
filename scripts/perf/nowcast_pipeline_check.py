"""A bridge-equation nowcast backtest timed as the library is, then with two candidate fixes patched in for this run
only, and the results compared: python scripts/perf/nowcast_pipeline_check.py

The fixes (docs/design/speed-report.md, items N1 and N2), applied by monkeypatching, not in the library:

- ``Dataset.to_freq``: the number of high-frequency periods in each low-frequency period counted with one vectorised
  ``asfreq`` instead of one ``pd.period_range`` per period;
- ``release_days``: computed once per dataset (and lags and calendar) and reused, since ``as_of`` asks for the same
  dataset's release days on every day of a backtest.

Prints both wall-clock times and the largest difference between the two runs' scores (expected: exactly zero).
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore")

import pymetrix as pm  # noqa: E402
from pymetrix import Dataset  # noqa: E402
from pymetrix.data import dataset as dataset_module  # noqa: E402
from pymetrix import release_calendar  # noqa: E402


def run() -> tuple[float, pd.DataFrame]:
    q = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    start = time.perf_counter()
    bt = pm.nowcast_backtest(pm.Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2019Q1", "2024Q4"), step=14)
    return time.perf_counter() - start, bt.scores()


def counts(target: pd.PeriodIndex, old_freq) -> np.ndarray:
    """High-frequency periods in each low-frequency period, all at once."""
    return (target.asfreq(old_freq, how="end").asi8 - target.asfreq(old_freq, how="start").asi8 + 1).astype(int)


def patched_to_freq(self, freq, how=None):
    t = self.time_axis
    old = self.frame.index.get_level_values(t.name)
    new = old.asfreq(freq)
    keys = [self.frame.index.get_level_values(e.name) for e in self.entity_axes]
    keys.append(pd.PeriodIndex(new, name=t.name))
    numeric = self.frame.select_dtypes("number")
    grouped = numeric.groupby(keys)
    out = grouped.agg({c: self._how(c, how, dataset_module._OVER_TIME) for c in numeric.columns})
    target = out.index.get_level_values(t.name)
    if old.freqstr in ("D", "B"):
        out = out.where(dataset_module._weeks_covered(numeric, keys, old, out.index))
    else:
        out = out.where(grouped.count().to_numpy() >= counts(pd.PeriodIndex(target), old.freq)[:, None])
    axes = tuple(dataset_module.TimeAxis(t.name, out.index.get_level_values(t.name).freqstr, t.calendar) if a is t else a
                 for a in self.axes)
    return Dataset(out, axes, self._static(), meta=self.meta)


def check_counts() -> None:
    """The vectorised count equals the period_range count, for the conversions the library makes."""
    for old_freq, new_freq in (("M", "Q"), ("M", "Y"), ("Q", "Y"), ("Q", "Y-JUN"), ("W-SAT", "M"), ("M", "Y-MAR")):
        idx = pd.period_range("1999-01-01", "2026-12-31", freq=old_freq)
        target = pd.PeriodIndex(idx.asfreq(new_freq).unique())
        slow = np.array([len(pd.period_range(p.start_time, p.end_time, freq=idx.freq)) for p in target])
        assert np.array_equal(slow, counts(target, idx.freq)), (old_freq, new_freq)


def main() -> None:
    check_counts()
    base_time, base = run()
    original_to_freq, original_days = Dataset.to_freq, release_calendar.release_days
    memo: dict = {}

    def cached_days(data, lags=None, calendar=None, undated=None):
        key = (id(data), tuple(sorted((lags or {}).items())), id(calendar))
        if key not in memo:
            found: dict = {}
            memo[key] = (data, original_days(data, lags, calendar, found), found)  # data kept, so its id stays its own
        _, days, found = memo[key]
        if undated is not None:
            undated.update(found)
        return days

    Dataset.to_freq = patched_to_freq
    release_calendar.release_days = cached_days
    try:
        new_time, new = run()
    finally:
        Dataset.to_freq, release_calendar.release_days = original_to_freq, original_days
    diff = (new.select_dtypes("number") - base.select_dtypes("number")).abs().to_numpy()
    print(f"bridge backtest: {base_time:.2f} s as is, {new_time:.2f} s with both fixes ({base_time / new_time:.1f}x); "
          f"largest difference in the scores {np.nanmax(diff) if diff.size else 0.0:.3g}")


if __name__ == "__main__":
    main()
