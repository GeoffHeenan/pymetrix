"""Calendar gaps, second QA sweep: a period omitted from the index gives the same result as that period present as a
blank, and both match a reference built on the full calendar (pandas / statsmodels), or the call refuses with a
message naming the gap."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pymetrix import Dataset, Equation


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=1e-8, equal_nan=True)


def ar_frame(freq: str = "Q", n: int = 75) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x, e = rng.normal(size=(2, n))
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = .7 * y[t - 1] + .45 * x[t] + .6 * e[t]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        index = pd.period_range("2000-01-03", periods=n, freq=freq, name="time")
    return pd.DataFrame({"y": y, "x": x}, index=index)


def variants(frame: pd.DataFrame, at: int):
    """Complete, period omitted, period blank; and the gap period."""
    gap = frame.index[at]
    blank = frame.copy()
    blank.loc[gap] = np.nan
    return frame, frame.drop(index=gap), blank, gap


# C1: a rolling window is `window` calendar periods ending at its end period ------------------------------------------

@pytest.mark.parametrize("position", [1, 37, 73])
def test_rolling_window_is_calendar_width_after_a_gap(position):
    full, absent, blank, gap = variants(ar_frame(), position)
    window = 12
    end = full.index[max(window, position + 1)]
    for f in (full, absent, blank):
        g = f.reindex(full.index).loc[end - window + 1:end].dropna()  # the dated slice, listwise deletion
        expected = sm.OLS(g.y, sm.add_constant(g[["x"]])).fit()
        fit = Equation("y ~ x").fit_rolling(Dataset.from_frame(f), window=window)
        got = fit.fits[end]
        close([got.params["x"], got.stats["nobs"]], [expected.params.x, len(g)])
        assert len(g) == (window if f is full else window - 1)


def test_rolling_omitted_equals_blank_in_every_window():
    full, absent, blank, gap = variants(ar_frame(), 37)
    a = Equation("y ~ x").fit_rolling(Dataset.from_frame(absent), window=12)
    b = Equation("y ~ x").fit_rolling(Dataset.from_frame(blank), window=12)
    assert list(a.fits) == list(b.fits)
    pd.testing.assert_frame_equal(a.params.frame, b.params.frame)
    # the windows that contain the gap hold 11 observations; the others 12
    nobs = a.stats.frame["nobs"]
    has_gap = [(end - 11 <= gap <= end) for end in nobs.index]
    assert (nobs[has_gap] == 11).all() and (nobs[[not h for h in has_gap]] == 12).all()


def test_rolling_complete_data_unchanged_windows():
    full = ar_frame()
    fit = Equation("y ~ x").fit_rolling(Dataset.from_frame(full), window=12)
    assert min(fit.fits) == full.index[11] and max(fit.fits) == full.index[-1]
    assert len(fit.fits) == len(full) - 11 and not fit.failed
    g = full.iloc[20:32]
    close(fit.fits[full.index[31]].params["x"], sm.OLS(g.y, sm.add_constant(g[["x"]])).fit().params.x)


def test_rolling_window_without_enough_observations_is_listed_as_failed():
    full = ar_frame()
    sparse = full.drop(index=full.index[20:30])  # ten quarters omitted
    fit = Equation("y ~ x").fit_rolling(Dataset.from_frame(sparse), window=12)
    # the window ending at index 30 covers indices 19..30: two usable periods (19, 30) for two parameters
    assert "2 usable periods" in fit.failed[full.index[30]] and full.index[30] not in fit.fits
    assert "2 usable periods" in fit.failed[full.index[31]]  # 20..31: periods 30 and 31
    assert fit.fits[full.index[32]].stats["nobs"] == 3
    assert not any(full.index[i] in fit.fits or full.index[i] in fit.failed for i in range(20, 30))  # ends are observed
