"""Derived series in an as-of snapshot, from the independent QA review of 0.1.0a24.

Two findings. A delayed intermediate series leaked into the snapshot: with ``a = 2*x``, ``b = a + 1`` and a 17-day
release lag on ``a``, the 15 March snapshot blanked February's ``a`` but showed February's ``b = 23``, because the
recomputation masked ``a`` only after ``b`` had been computed from it. And a sparse release calendar aborted a
snapshot with derived data: an explicit February date for ``x`` alone and a derived ``a = 2*x`` raised pandas'
"Encountered all NA values" (``idxmax`` over months the calendar does not list). The fixtures are the review's.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, ReleaseCalendar
from pymetrix.release_calendar import release_days

DAY = "2025-03-15"
MONTHS = pd.period_range("2025-01", "2025-06", freq="M")


def _x():
    return Dataset.from_frame(pd.DataFrame({"x": np.arange(10.0, 16.0)}, index=MONTHS))


def _value(data, name, period):
    return data.frame.loc[pd.Period(period, freq="M"), name]


# -- finding A: the intermediate series' release date applies before its dependents are computed ----------------------

@pytest.mark.parametrize("how", ["lags", "release_lag"])
def test_delayed_intermediate_does_not_leak_into_its_dependent(how):
    data = _x().derive(a="2*x", b="a+1")
    if how == "lags":
        known = data.as_of(DAY, lags={"a": 17})
    else:
        known = data.with_info("a", release_lag=17).as_of(DAY)
    assert np.isnan(_value(known, "a", "2025-02"))  # out on 17 March
    assert np.isnan(_value(known, "b", "2025-02"))  # was 23: made from a February a that was not yet out
    assert _value(known, "x", "2025-02") == 11.0
    assert (_value(known, "a", "2025-01"), _value(known, "b", "2025-01")) == (20.0, 21.0)
    assert known.frame.loc["2025-03":, ["a", "b"]].isna().all().all()
    # b is out when a is: its ragged edge says so
    assert known.meta.extra["as_of"]["last_published"]["b"][:2] == ["2025-01", "2025-02-17"]
    # on 17 March February's a and b are both out
    later = data.as_of("2025-03-17", lags={"a": 17})
    assert (_value(later, "a", "2025-02"), _value(later, "b", "2025-02")) == (22.0, 23.0)


def test_derived_series_with_an_earlier_own_lag_waits_for_its_inputs():
    # a recipe is recomputed from what was known: its own lag cannot make it known before its inputs
    data = _x().with_info("x", release_lag=20).derive(a="2*x")
    known = data.as_of(DAY, lags={"a": 0})
    assert np.isnan(_value(known, "a", "2025-02")) and np.isnan(_value(known, "x", "2025-02"))
    # a later own lag still counts
    known = data.as_of("2025-02-25", lags={"a": 40})
    assert np.isnan(_value(known, "a", "2025-01")) and _value(known, "x", "2025-01") == 10.0


def test_separately_released_fixed_series_keeps_its_own_earlier_date():
    # the documented exception: a series with fixed values (with_series) and its own lag is taken as released
    # separately, as an aggregate published before its components; without its own lag it waits for them
    base = _x().with_info("x", release_lag=20)
    agg = base.with_series(total="x*3").with_info("total", release_lag=5)
    known = agg.as_of(DAY)
    assert _value(known, "total", "2025-02") == 33.0 and np.isnan(_value(known, "x", "2025-02"))
    plain = base.with_series(total="x*3").as_of(DAY)
    assert np.isnan(_value(plain, "total", "2025-02"))  # was 33: dated at the period's end
    assert _value(plain, "total", "2025-01") == 30.0


def test_fixed_chain_waits_for_the_delayed_intermediate():
    data = _x().with_series(a="2*x").with_series(b="a+1")
    known = data.as_of(DAY, lags={"a": 17})
    assert np.isnan(_value(known, "a", "2025-02")) and np.isnan(_value(known, "b", "2025-02"))
    assert _value(known, "b", "2025-01") == 21.0


# -- finding B: a sparse calendar with derived data ------------------------------------------------------------------

def _sparse_calendar():
    return ReleaseCalendar.from_table(pd.DataFrame({"series": ["x"], "period": ["2025-02"], "date": ["2025-03-10"]}))


def test_sparse_calendar_with_derived_series():
    data = _x().derive(a="2*x")
    cal = _sparse_calendar()
    known = data.as_of(DAY, calendar=cal)  # raised ValueError: Encountered all NA values
    assert (_value(known, "x", "2025-02"), _value(known, "a", "2025-02")) == (11.0, 22.0)
    assert known.frame.loc["2025-03":, ["x", "a"]].isna().all().all()
    days = release_days(data, None, cal)
    expected = pd.DatetimeIndex(["2025-01-31", "2025-03-10", "2025-03-31", "2025-04-30", "2025-05-31", "2025-06-30"])
    for name in ("x", "a"):
        assert list(days[name][0]) == list(expected)  # x's calendar date where it has one, its fallback elsewhere
        assert list(days[name][1]) == [False, True, False, False, False, False]
    resolved = cal.for_data(data)  # the calendar dates a in February only, where x's date is the calendar's
    assert resolved.release_date("a", "2025-02") == pd.Timestamp("2025-03-10")
    assert pd.isna(resolved.release_date("a", "2025-01"))
    assert known.meta.extra["as_of"]["last_published"]["a"] == ["2025-02", "2025-03-10", "calendar"]


def test_sparse_calendar_mixed_explicit_and_fallback_dates():
    # x's February is in the calendar, y has a 45-day lag and no calendar dates: a = x + y is out on the later of
    # the two, which is y's fallback date; its dates are never taken from months without any calendar entry
    data = (Dataset.from_frame(pd.DataFrame({"x": np.arange(10.0, 16.0), "y": np.ones(6)}, index=MONTHS))
            .with_info("y", release_lag=45).derive(a="x+y"))
    cal = _sparse_calendar()
    days = release_days(data, None, cal)["a"]
    assert list(days[0][:3]) == [pd.Timestamp("2025-03-17"), pd.Timestamp("2025-04-14"), pd.Timestamp("2025-05-15")]
    assert not days[1].any()  # each from y's lag
    known = data.as_of("2025-04-01", calendar=cal)
    assert _value(known, "x", "2025-02") == 11.0 and np.isnan(_value(known, "a", "2025-02"))
    assert _value(known, "a", "2025-01") == 11.0
    # with x the later one in February, a takes x's calendar date there and y's fallback elsewhere
    late = ReleaseCalendar.from_table(pd.DataFrame({"series": ["x"], "period": ["2025-02"], "date": ["2025-04-20"]}))
    days = release_days(data, None, late)["a"]
    assert list(days[0][:3]) == [pd.Timestamp("2025-03-17"), pd.Timestamp("2025-04-20"), pd.Timestamp("2025-05-15")]
    assert list(days[1][:3]) == [False, True, False]
    assert late.for_data(data).release_date("a", "2025-02") == pd.Timestamp("2025-04-20")


def test_sparse_calendar_chain_of_derived_series():
    data = _x().derive(a="2*x", b="a+1")
    known = data.as_of(DAY, calendar=_sparse_calendar())
    assert (_value(known, "a", "2025-02"), _value(known, "b", "2025-02")) == (22.0, 23.0)
    resolved = _sparse_calendar().for_data(data)
    assert resolved.release_date("b", "2025-02") == pd.Timestamp("2025-03-10")
    assert resolved.release_of("b") == "x"
