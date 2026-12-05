"""The HAR on the trading-day calendar (calendar-gap QA sweep): a trading day omitted from the data gives the same
fit as that day present as a blank, both matching least squares on features built and lagged on the full business-day
grid with pandas; a normal weekend is not a gap; and a forecast whose last days include a gap is refused."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pymetrix import Dataset, har
from pymetrix.errors import SpecificationError


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8)


def rv_frame(freq="B", n=100):
    rng = np.random.default_rng(42)
    x, e = rng.normal(size=(2, n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .7 * y[t - 1] + .45 * x[t] + .6 * e[t]
    index = pd.period_range("2000-01-03", periods=n, freq=freq, name="time")
    return pd.DataFrame({"rv": np.exp(.5 * y)}, index=index)


def variants(frame, at):
    gap = frame.index[at]
    return frame, frame.drop(index=gap), frame.assign(rv=frame.rv.mask(frame.index == gap))


def reference(rv, span=5):
    """Daily and weekly features built and lagged on the business-day grid by pandas, then least squares."""
    d = pd.DataFrame({"y": rv, "d": rv.shift(1), "week": rv.shift(1).rolling(span).mean()}).dropna()
    return sm.OLS(d.y, sm.add_constant(d[["d", "week"]])).fit(), len(d)


def test_har_missing_business_day_matches_the_calendar_reference():
    full = rv_frame()
    complete, absent, blank = variants(full, 49)  # 2000-03-10, a Friday
    fits = []
    for f in (complete, absent, blank):
        wanted, n = reference(f.rv.reindex(full.index))
        got = har(Dataset.from_frame(f), "rv", lags=(1, 5), log=False)
        close(np.r_[got.params, got.provenance.nobs], np.r_[wanted.params, n])
        fits.append(got)
    assert fits[0].provenance.nobs == 95 and fits[1].provenance.nobs == fits[2].provenance.nobs == 89
    close(fits[1].params, fits[2].params)
    close(fits[1].fit.params.se, fits[2].fit.params.se)


def test_a_weekend_is_not_a_gap():
    """Weekday data on a daily index (as realized_measures gives) fit as the same data on business days: lags, the
    averages and Newey-West's lags all count trading days, so Friday is Monday's yesterday."""
    b = rv_frame("B")
    d = b.set_axis(b.index.asfreq("D"))
    assert (d.index.dayofweek < 5).all() and (d.index[1:] - d.index[:-1] != 1 * d.index.freq).any()  # weekends absent
    fb = har(Dataset.from_frame(b), "rv", lags=(1, 5))
    fd = har(Dataset.from_frame(d), "rv", lags=(1, 5))
    wanted, n = reference(b.rv)
    close(np.r_[fd.params, fd.provenance.nobs], np.r_[wanted.params, n])
    close(fd.fit.params.se, fb.fit.params.se)
    close(fd.forecast(3), fb.forecast(3))
    last = d.index[-1]
    assert last.dayofweek == 4  # a Friday: the next trading days are Monday to Wednesday
    assert list(fd.forecast(3).index) == [last + 3, last + 4, last + 5]
    # a weekday missing from the daily index is a gap, as on the business-day index
    gap = d.index[49]
    fdg = har(Dataset.from_frame(d.drop(index=gap)), "rv", lags=(1, 5))
    fbg = har(Dataset.from_frame(b.drop(index=b.index[49])), "rv", lags=(1, 5))
    close(np.r_[fdg.params, fdg.provenance.nobs], np.r_[fbg.params, fbg.provenance.nobs])


def test_daily_index_with_weekends_counts_every_day():
    d = rv_frame("D", n=120)
    wanted, n = reference(d.rv)
    got = har(Dataset.from_frame(d), "rv", lags=(1, 5))
    close(np.r_[got.params, got.provenance.nobs], np.r_[wanted.params, n])


def test_har_forecast_checks_the_calendar_history_even_after_fit():
    full = rv_frame()
    result = har(Dataset.from_frame(full), "rv", lags=(1, 5), log=False)
    next_day = full.index[-1] + 1
    expected = result.params.to_numpy() @ [1, full.rv.iloc[-1], full.rv.iloc[-5:].mean()]  # by hand
    close(result.forecast(1).loc[next_day], expected)
    missing = full.index[-2]
    for rv in (full.rv.drop(index=missing), full.rv.mask(full.index == missing)):
        with pytest.raises(SpecificationError, match=rf"last 5 trading days .*{missing} is missing \(a gap in the calendar\)"):
            replace(result, rv=rv).forecast(1)
    # a gap further back than the five days the forecast needs does not matter
    early = full.index[-6]
    for rv in (full.rv.drop(index=early), full.rv.mask(full.index == early)):
        close(replace(result, rv=rv).forecast(1).loc[next_day], expected)


def test_har_fitted_with_a_gap_in_its_last_days_refuses_to_forecast():
    full = rv_frame()
    for f in variants(full, 97)[1:]:
        fit = har(Dataset.from_frame(f), "rv", lags=(1, 5))
        with pytest.raises(SpecificationError, match="gap in the calendar"):
            fit.forecast(1)
        assert len(fit.plot().panels) == 1  # the fit is still drawn, without a forecast
        from pymetrix.views import sections

        assert "Forecast" not in [t for t, _ in sections(fit)] and "Summary" in [t for t, _ in sections(fit)]
