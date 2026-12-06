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
    full, absent, blank, _gap = variants(ar_frame(), position)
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
    _full, absent, blank, gap = variants(ar_frame(), 37)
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


# C4: panel first differences do not cross a period missing for every entity -----------------------------------------

def _panel():
    g = ar_frame().reset_index()
    return g, pd.concat([g.assign(id=str(i), y=g.y + i * g.x / 3) for i in range(6)], ignore_index=True)


def _fd_reference(f, ids, times, cluster=False):
    """Within-entity differences on the full (entity x calendar) grid with pandas, then least squares."""
    long = f.set_index(["id", "time"]).reindex(pd.MultiIndex.from_product([ids, times], names=["id", "time"]))
    dx = long.groupby(level=0)[["y", "x"]].diff().dropna()
    if cluster:
        groups = pd.factorize(dx.index.get_level_values(0))[0]
        return sm.OLS(dx.y, dx[["x"]]).fit(cov_type="cluster", cov_kwds={"groups": groups}), dx
    return sm.OLS(dx.y, dx[["x"]]).fit(), dx


@pytest.mark.parametrize("complete_gap", [False, True])
def test_panel_first_difference_does_not_cross_missing_periods(complete_gap):
    pytest.importorskip("linearmodels")
    from pymetrix.ext.linearmodels import FirstDifference

    g, panels = _panel()
    missing = g.time.iloc[37]  # 2009Q2
    row = (panels.time == missing) & ((panels.id == "1") | complete_gap)
    out = []
    for f in (panels, panels.loc[~row], panels.assign(y=panels.y.mask(row), x=panels.x.mask(row))):
        ref, dx = _fd_reference(f, panels.id.unique(), g.time)
        got = Equation("y ~ x").fit(Dataset.from_frame(f, time="time", entity="id", freq="Q"), method=FirstDifference())
        close([got.params["x"], got.params.se[0], got.stats["nobs"]], [ref.params.x, ref.bse.x, len(dx)])
        out.append(got)
    if complete_gap:
        assert [o.stats["nobs"] for o in out] == [444, 432, 432]
    pd.testing.assert_series_equal(out[1].resid, out[2].resid)
    assert out[1].resid.index.names == ["id", "time"] and set(out[1].resid.index.get_level_values(0)) == set("012345")


def test_panel_first_difference_across_whole_panel_gaps_with_entity_clusters():
    pytest.importorskip("linearmodels")
    from pymetrix.estimation.covariance import Cluster
    from pymetrix.ext.linearmodels import FirstDifference

    g, panels = _panel()
    panels["id"] = panels.id.astype(int)  # integer entity labels
    gone = panels.time.isin(g.time.iloc[[20, 21, 50]])  # two adjacent periods and one more, for every entity
    ref, dx = _fd_reference(panels.loc[~gone], list(range(6)), g.time, cluster=True)
    data = Dataset.from_frame(panels.loc[~gone], time="time", entity="id", freq="Q")
    got = Equation("y ~ x").fit(data, method=FirstDifference(cov=Cluster("id")))
    close([got.params["x"], got.stats["nobs"]], [ref.params.x, len(dx)])
    assert len(dx) == 6 * (74 - 3 - 2)  # 74 differences an entity, less the 3 missing and the 2 after a gap
    # clustered by the six entities (not by the runs between gaps). statsmodels scales the cluster sandwich by
    # G / (G - 1) (N - 1) / (N - K), linearmodels (debiased) by N / (N - K): with G = 6 and K = 1
    n = len(dx)
    close(got.params.se[0], ref.bse.x * np.sqrt(5 / 6 * n / (n - 1)))
    runs = pd.factorize(pd.Index([f"{e}/{int(t > g.time.iloc[21]) + int(t > g.time.iloc[50])}" for e, t in dx.index]))[0]
    by_run = sm.OLS(dx.y, dx[["x"]]).fit(cov_type="cluster", cov_kwds={"groups": runs})
    assert not np.isclose(got.params.se[0], by_run.bse.x * np.sqrt((runs.max()) / (runs.max() + 1) * n / (n - 1)))


# C5: the dynamic factor model's monthly calendar is completed before statsmodels sees it -----------------------------

def _mixed_frame():
    m = ar_frame("M", n=120)
    m["z"] = .9 * m.x + m.y
    q = m.groupby(m.index.asfreq("Q"))[["x", "y"]].sum()
    q["y"] = .5 * q.x + .25 * q.y
    return q[["y"]], m[["x", "z"]]


def test_dynamic_factor_omitted_month_equals_blank_month_and_statsmodels():
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    from pymetrix import DynamicFactor

    q, m = _mixed_frame()
    low = Dataset.from_frame(q.iloc[:-1])
    complete, absent, blank, _gap = variants(m, 62)  # 2005-03
    spec = DynamicFactor(monthly=["x", "z"], quarterly=["y"], factor_order=1, max_iter=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # the reference: statsmodels on the regular monthly grid with the month blank, matched EM and refinement
        model = DynamicFactorMQ(blank, endog_quarterly=q.iloc[:-1], factors=1, factor_orders=1, idiosyncratic_ar1=True)
        em = model.fit(disp=False, maxiter=20, em_initialization=False)
        reference = model.fit(start_params=em.params, method="lbfgs", maxiter=1000, disp=False)
        fits = [spec.fit(low, Dataset.from_frame(f)) for f in (complete, absent, blank)]
    close(fits[2].result.llf, reference.llf)
    close(fits[1].result.llf, reference.llf)
    close(fits[1].result.params, fits[2].result.params)
    assert len(fits[1].result.model.endog) == len(fits[0].result.model.endog) == 120
    pd.testing.assert_series_equal(fits[1].nowcast("y"), fits[2].nowcast("y"))


def test_dynamic_factor_update_and_news_with_an_omitted_month():
    from pymetrix import DynamicFactor

    q, m = _mixed_frame()
    low = Dataset.from_frame(q.iloc[:-1])
    spec = DynamicFactor(monthly=["x", "z"], quarterly=["y"], factor_order=1, max_iter=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = spec.fit(low, Dataset.from_frame(m.iloc[:-2]))
        old = fit.update(low, Dataset.from_frame(m.iloc[:-1]))
        new_data = m.copy()
        gap = new_data.index[100]
        blank = new_data.copy()
        blank.loc[gap] = np.nan
        a = fit.update(low, Dataset.from_frame(new_data.drop(index=gap)))
        b = fit.update(low, Dataset.from_frame(blank))
        news_a, news_b = a.news(old, "y"), b.news(old, "y")
    close(a.result.llf, b.result.llf)
    pd.testing.assert_series_equal(a.nowcast("y"), b.nowcast("y"))
    close([news_a.before, news_a.after], [news_b.before, news_b.after])
    pd.testing.assert_frame_equal(news_a.details, news_b.details)
