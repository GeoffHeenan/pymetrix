"""The calendar rules (pymetrix._calendar): a period omitted from a dated index behaves exactly as the same period
present with blank values; repeated periods and undated rows are left to count rows; weekday-only daily data has no
weekend gaps, and listed holidays are not trading days."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import SpecificationError
from pymetrix._calendar import (
    calendar_grid,
    calendar_in,
    calendar_lags,
    calendar_positions,
    calendar_span,
    calendar_trend,
    date_frequency,
    dated_lag,
    full_calendar,
    has_calendar_gap,
    holiday_dates,
    missing_periods,
    next_trading_days,
    on_calendar,
    on_trading_calendar,
    periods_spanned,
    put_on_calendar,
    trading_calendar,
    weekdays_only,
    window_bounds,
    window_ends,
)


def _quarters(n: int = 8) -> pd.PeriodIndex:
    return pd.period_range("2020Q1", periods=n, freq="Q", name="time")


@pytest.fixture
def blank_and_omitted() -> tuple[pd.Series, pd.Series]:
    """The same series with 2020Q4 blank, and with 2020Q4 left out."""
    values = pd.Series([1.0, 2.0, 4.0, np.nan, 7.0, 11.0, 16.0, 22.0], index=_quarters())
    return values, values.drop(pd.Period("2020Q4", "Q"))


# -- the calendar of an index ------------------------------------------------------------------------------------------


def test_the_grid_runs_from_first_to_last_once_each_and_keeps_the_name():
    index = pd.PeriodIndex(["2021Q2", "2020Q1", "2020Q3", "2020Q3"], freq="Q", name="time")
    grid = calendar_grid(index)
    assert list(map(str, grid)) == ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2"]
    assert grid.name == "time" and calendar_grid(index, named=False).name is None


def test_undated_rows_have_no_calendar():
    assert calendar_grid(pd.RangeIndex(5)) is None
    assert calendar_grid(pd.Index(["a", "b"])) is None
    assert calendar_grid(pd.PeriodIndex([], freq="Q")) is None
    assert full_calendar(pd.RangeIndex(3)) is None
    assert list(missing_periods(pd.RangeIndex(3))) == []


def test_dates_with_a_step_have_a_calendar_only_when_asked():
    dates = pd.DatetimeIndex(["2020-01-01", "2020-02-01", "2020-03-01", "2020-05-01"])
    assert calendar_grid(dates) is None
    assert date_frequency(dates) == "MS"
    assert list(missing_periods(dates, dates=True)) == [pd.Timestamp("2020-04-01")]
    assert date_frequency(pd.DatetimeIndex(["2020-01-01", "2020-03-07"])) is None  # two dates: no step to infer
    irregular = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-10", "2020-03-01"])
    assert date_frequency(irregular) is None and calendar_grid(irregular, dates=True) is None


def test_a_repeated_period_is_one_period_of_the_grid_but_has_no_full_calendar():
    index = pd.PeriodIndex(["2020Q1", "2020Q1", "2020Q3"], freq="Q")
    assert len(calendar_grid(index)) == 3
    assert full_calendar(index) is None
    assert list(map(str, missing_periods(index))) == ["2020Q2"]


def test_missing_periods_of_a_panel_are_those_no_unit_has():
    units = pd.MultiIndex.from_tuples([(u, p) for u in "ab" for p in _quarters(6) if not (u == "a" and str(p) == "2020Q2")
                                       and str(p) != "2020Q4"], names=["unit", "time"])
    times = units.get_level_values("time")
    assert list(map(str, missing_periods(times))) == ["2020Q4"]  # 2020Q2 is b's


def test_the_calendar_in_another_frequency_holds_the_first_and_last_period():
    months = pd.period_range("2020-02", "2020-08", freq="M")
    assert list(map(str, calendar_in(months, "Q"))) == ["2020Q1", "2020Q2", "2020Q3"]


# -- data on the calendar ----------------------------------------------------------------------------------------------


def test_put_on_calendar_makes_an_omitted_period_a_blank_one(blank_and_omitted):
    blank, omitted = blank_and_omitted
    pd.testing.assert_series_equal(put_on_calendar(omitted), blank)
    assert put_on_calendar(blank) is blank  # already on its calendar: as it is
    shuffled = omitted.iloc[::-1]
    pd.testing.assert_series_equal(put_on_calendar(shuffled), blank)  # in time order


def test_put_on_calendar_leaves_undated_and_repeated_rows():
    undated = pd.Series([1.0, 2.0], index=[0, 5])
    repeated = pd.Series([1.0, 2.0, 3.0], index=pd.PeriodIndex(["2020Q1", "2020Q1", "2020Q3"], freq="Q"))
    panel = pd.Series([1.0, 2.0], index=pd.MultiIndex.from_tuples([("a", pd.Period("2020Q1", "Q")), ("a", pd.Period("2020Q3", "Q"))]))
    assert put_on_calendar(undated) is undated and put_on_calendar(repeated) is repeated and put_on_calendar(panel) is panel


@pytest.mark.parametrize("fn", [lambda s: s.diff(), lambda s: s.pct_change(fill_method=None), lambda s: s.shift(1)])
def test_an_operation_on_the_calendar_treats_omitted_as_blank(blank_and_omitted, fn):
    blank, omitted = blank_and_omitted
    on_blank, on_omitted = on_calendar(blank, fn), on_calendar(omitted, fn)
    pd.testing.assert_series_equal(on_omitted, on_blank.drop(pd.Period("2020Q4", "Q")))
    assert np.isnan(on_omitted[pd.Period("2021Q1", "Q")])  # never joins 2020Q3 and 2021Q1


def test_an_operation_on_undated_or_repeated_rows_counts_rows():
    undated = pd.Series([1.0, 2.0, 4.0], index=[0, 5, 9])
    pd.testing.assert_series_equal(on_calendar(undated, lambda s: s.diff()), undated.diff())
    repeated = pd.Series([1.0, 2.0, 4.0], index=pd.PeriodIndex(["2020Q1", "2020Q1", "2020Q3"], freq="Q"))
    pd.testing.assert_series_equal(on_calendar(repeated, lambda s: s.diff()), repeated.diff())


def test_a_dated_lag_is_the_value_k_periods_before(blank_and_omitted):
    _, omitted = blank_and_omitted
    lag = dated_lag(omitted, 1)
    assert lag.index.equals(omitted.index)
    assert lag[pd.Period("2020Q3", "Q")] == 2.0 and np.isnan(lag[pd.Period("2021Q1", "Q")])
    assert dated_lag(omitted, 2)[pd.Period("2021Q1", "Q")] == 4.0  # 2020Q3, two quarters before
    assert np.isnan(dated_lag(omitted, 2)[pd.Period("2021Q2", "Q")])  # 2020Q4: no row


# -- positions ---------------------------------------------------------------------------------------------------------


def test_positions_count_periods_from_the_first():
    index = pd.PeriodIndex(["2020Q3", "2020Q1", "2021Q1"], freq="Q")
    positions = calendar_positions(index)
    assert positions.tolist() == [2, 0, 4]
    assert calendar_span(3, positions) == 5 and has_calendar_gap(positions)
    assert calendar_positions(pd.MultiIndex.from_arrays([index])).tolist() == [2, 0, 4]  # one level of periods


def test_positions_need_each_period_once_and_dates():
    assert calendar_positions(pd.PeriodIndex(["2020Q1", "2020Q1"], freq="Q")) is None
    assert calendar_positions(pd.RangeIndex(4)) is None and calendar_positions(None) is None
    assert calendar_positions(pd.PeriodIndex(["2020Q1", None], freq="Q")) is None
    panel = pd.MultiIndex.from_product([["a", "b"], _quarters(2)])
    assert calendar_positions(panel) is None
    assert calendar_span(7, None) == 7 and not has_calendar_gap(None)
    assert not has_calendar_gap(calendar_positions(_quarters()))


def test_the_trend_counts_periods_from_the_first_row():
    index = pd.PeriodIndex(["2020Q1", "2020Q2", "2020Q4"], freq="Q")
    assert calendar_trend(index).tolist() == [0.0, 1.0, 3.0]
    assert calendar_trend(pd.RangeIndex(3)).tolist() == [0.0, 1.0, 2.0]


def test_lags_on_arrays_are_unknown_across_a_gap():
    x = np.array([1.0, 2.0, 3.0, 5.0])
    index = pd.PeriodIndex(["2020Q1", "2020Q2", "2020Q3", "2021Q1"], freq="Q")
    lagged = calendar_lags(x, index, 2)
    np.testing.assert_array_equal(lagged[3], [np.nan, 3.0])  # 2021Q1: 2020Q4 has no row, 2020Q3 is two periods before
    np.testing.assert_array_equal(lagged[:3, 0], [np.nan, 1.0, 2.0])
    np.testing.assert_array_equal(calendar_lags(x, pd.RangeIndex(4), 1)[:, 0], [np.nan, 1.0, 2.0, 3.0])  # rows
    np.testing.assert_array_equal(calendar_lags(x, index[:3], 1)[:, 0], [np.nan, 1.0, 2.0, 3.0])  # not one per value


def test_lags_on_arrays_with_omitted_and_blank_periods_agree():
    blank = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0], index=_quarters(5)).dropna()  # rows left out: a blank dropped
    lagged = calendar_lags(blank.to_numpy(), blank.index, 1)
    np.testing.assert_array_equal(lagged[:, 0], [np.nan, 1.0, np.nan, 4.0])


# -- rolling windows ---------------------------------------------------------------------------------------------------


def test_a_window_keeps_its_calendar_bounds_with_fewer_observations():
    periods = pd.period_range("2015Q1", "2020Q4", freq="Q").delete(20)  # 2020Q1 left out
    first, last = window_bounds(pd.Period("2020Q4", "Q"), 12)
    assert (str(first), str(last)) == ("2018Q1", "2020Q4")
    assert int(((periods >= first) & (periods <= last)).sum()) == 11  # 12 quarters, 11 usable
    assert periods_spanned(periods) == 24 and periods_spanned(pd.PeriodIndex([], freq="Q")) == 0
    ends = window_ends(periods, 12)
    assert str(ends[0]) == "2017Q4" and len(ends) == 12


# -- trading days ------------------------------------------------------------------------------------------------------


def _weekdays(start: str, end: str) -> pd.PeriodIndex:
    days = pd.period_range(start, end, freq="D", name="day")
    return days[days.day_of_week < 5]


def test_weekday_daily_data_has_no_weekend_gaps():
    days = _weekdays("2024-01-01", "2024-01-31")
    assert weekdays_only(days) and not weekdays_only(pd.period_range("2024-01-01", "2024-01-31", freq="D"))
    assert not weekdays_only(pd.RangeIndex(3)) and not weekdays_only(_quarters())
    assert trading_calendar(days).equals(days)
    rv = pd.Series(np.arange(len(days), dtype=float) + 1, index=days)
    pd.testing.assert_series_equal(on_trading_calendar(rv), rv)


def test_a_missing_trading_day_omitted_or_blank_is_a_blank():
    days = _weekdays("2024-01-01", "2024-01-31")
    rv = pd.Series(np.arange(len(days), dtype=float) + 1, index=days)
    gap = pd.Period("2024-01-10", "D")
    blank, omitted = rv.copy(), rv.drop(gap)
    blank[gap] = np.nan
    pd.testing.assert_series_equal(on_trading_calendar(blank), on_trading_calendar(omitted))
    assert np.isnan(on_trading_calendar(omitted)[gap])


def test_a_listed_holiday_without_data_is_not_a_day():
    days = _weekdays("2024-12-16", "2025-01-10")
    closed = holiday_dates("2024-12-25, 2025-01-01")
    assert closed == ("2024-12-25", "2025-01-01")
    held = days[~days.to_timestamp().isin(pd.DatetimeIndex(list(closed)))]
    calendar = trading_calendar(held, closed)
    assert calendar.equals(held)  # no gap at the holidays
    assert len(trading_calendar(held)) == len(held) + 2  # unlisted: two weekdays missing
    with_data = trading_calendar(days, closed)
    assert with_data.equals(days)  # a listed day with data trades
    rv = pd.Series(1.0, index=held)
    assert not on_trading_calendar(rv, closed).isna().any()


def test_holidays_are_for_daily_data_and_read_from_calendars():
    with pytest.raises(SpecificationError):
        trading_calendar(_quarters(), ("2024-12-25",))
    assert trading_calendar(pd.RangeIndex(3)) is None
    from pandas.tseries.holiday import USFederalHolidayCalendar
    from pandas.tseries.offsets import CustomBusinessDay

    us = holiday_dates(USFederalHolidayCalendar(), "2024-12-01", "2025-01-31")
    assert "2024-12-25" in us and "2025-01-01" in us
    assert holiday_dates(CustomBusinessDay(holidays=["2024-07-04"])) == ("2024-07-04",)
    assert holiday_dates(None) == () and holiday_dates("  ") == ()
    with pytest.raises(SpecificationError):
        holiday_dates("not a date")


def test_the_next_trading_days_skip_weekends_and_holidays():
    days = _weekdays("2024-12-02", "2024-12-24")
    nxt = next_trading_days(days[-1], 3, days, ("2024-12-25",))
    assert list(map(str, nxt)) == ["2024-12-26", "2024-12-27", "2024-12-30"]
    every = pd.period_range("2024-12-01", "2024-12-24", freq="D")  # weekends observed: every day trades
    assert list(map(str, next_trading_days(every[-1], 2, every))) == ["2024-12-25", "2024-12-26"]
    assert list(next_trading_days(10, 3, pd.RangeIndex(10))) == [1, 2, 3]


def test_an_empty_dataset_completes_to_an_empty_dataset():
    from pymetrix import Dataset

    full = Dataset.from_frame(pd.DataFrame({"y": [1.0, 2.0]}, index=pd.period_range("2000Q1", periods=2, freq="Q", name="time")))
    assert len(Dataset.from_frame(full.frame.iloc[:0]).complete().frame) == 0
