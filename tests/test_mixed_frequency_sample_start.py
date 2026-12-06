"""The monthly indicators' sample start in the dynamic factor model and the mixed-frequency BVAR: the months before it
are lag history, as the bridge equation keeps them (``indicator_sample``), not trimmed away.

The MF-BVAR's first equation is for the sample's first month and its lags are the p months before it, from the data
where there are any; the dynamic factor model runs the Kalman filter through the earlier months, so they condition the
state, and counts the likelihood from the sample's start. Months after the sample's end, or left out inside it, are not
used. A sample that starts with the data changes nothing.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, DynamicFactor, MixedFrequencyBVAR, Sample
from pymetrix.data.sample import active_frame, history_frame

START = "2010-01"


@pytest.fixture(scope="module")
def data():
    quarterly = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gemp="1200*dlog(emp)")
    return quarterly, monthly


def _changed(monthly, periods, by=50.0):
    """``monthly`` (no active sample) with gr and pmi moved by ``by`` in ``periods`` (a slice of months)."""
    frame = monthly.frame.copy()
    frame.loc[periods, ["gr", "pmi"]] += by
    return Dataset(frame, monthly.axes, monthly.variables, monthly.flags, monthly.meta)


def test_history_frame_keeps_the_months_before_the_start(data):
    _, monthly = data
    started = monthly.with_sample(start=START, end="2024-06")
    frame, begins = history_frame(started, ["gr"])
    assert begins == pd.Period(START, "M") and frame.index[0] == monthly.frame.index[0] and str(frame.index[-1]) == "2024-06"
    pd.testing.assert_frame_equal(frame.loc[START:], active_frame(started, ["gr"]))  # from the start: the trimmed frame
    gaps = monthly.with_sample(Sample(start=START) & ~Sample(start="2015-01", end="2015-03"))
    assert history_frame(gaps, ["gr"])[0].loc["2015-01":"2015-03", "gr"].isna().all()
    assert history_frame(monthly, ["gr"])[1] is None


# -- the mixed-frequency BVAR -------------------------------------------------------------------------------------------


SPEC = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=3, draws=30, burn=10, seed=5)


def _fit(q, m, spec=SPEC):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spec.fit(q, m)


def test_mfbvar_takes_its_lags_from_before_the_sample(data):
    quarterly, monthly = data
    started = _fit(quarterly, monthly.with_sample(start=START))
    absent = _fit(quarterly, monthly.select(span=(START, None)))  # the earlier months physically absent
    # with them: the panel starts p = 3 months earlier, holding the data, and the first equation is for January 2010
    assert str(started.panel.index[0]) == "2009-10" and str(absent.panel.index[0]) == START
    np.testing.assert_array_equal(started.panel.values[:3, :2], monthly.frame.loc["2009-10":"2009-12", ["gr", "pmi"]].to_numpy())
    assert len(started.panel.index) == len(absent.panel.index) + 3
    assert started.panel.targets.size == absent.panel.targets.size + 1  # 2009Q4's figure: lag history of gy's months
    assert not np.allclose(started.draws_B, absent.draws_B)
    # without them, the sample's first three months are the initial conditions, as before this change
    assert started.provenance.sample[0] == "2009-10" and absent.provenance.sample[0] == START


def test_mfbvar_differs_only_through_the_lags(data):
    quarterly, monthly = data
    started = _fit(quarterly, monthly.with_sample(start=START))
    # the same with the data starting at the lags: identical, so nothing earlier enters
    lags_only = _fit(quarterly, monthly.select(span=("2009-10", None)).with_sample(start=START))
    np.testing.assert_array_equal(started.draws_B, lags_only.draws_B)
    np.testing.assert_array_equal(started.draws_z, lags_only.draws_z)
    # moving the months before the lags changes nothing; moving a lag changes the estimates
    early = _fit(quarterly, _changed(monthly, slice("2005-01", "2009-09")).with_sample(start=START))
    np.testing.assert_array_equal(started.draws_B, early.draws_B)
    lag = _fit(quarterly, _changed(monthly, slice("2009-12", "2009-12")).with_sample(start=START))
    assert not np.allclose(started.draws_B, lag.draws_B)


def test_mfbvar_ignores_months_after_the_end_and_in_gaps(data):
    quarterly, monthly = data
    sample = Sample(start=START, end="2022-12") & ~Sample(start="2015-04", end="2015-06")
    fit = _fit(quarterly, monthly.with_sample(sample))
    moved = _fit(quarterly, _changed(monthly, slice("2015-04", "2015-06")).with_sample(sample))
    later = _fit(quarterly, _changed(monthly, slice("2023-01", None)).with_sample(sample))
    np.testing.assert_array_equal(fit.draws_B, moved.draws_B)
    np.testing.assert_array_equal(fit.draws_B, later.draws_B)


def test_mfbvar_unchanged_when_the_sample_starts_with_the_data(data):
    quarterly, monthly = data
    first = str(monthly.frame.index[0])
    np.testing.assert_array_equal(_fit(quarterly, monthly.with_sample(start=first)).draws_B, _fit(quarterly, monthly).draws_B)
    cut = monthly.select(span=(START, None))
    np.testing.assert_array_equal(_fit(quarterly, cut.with_sample(start=START)).draws_B, _fit(quarterly, cut).draws_B)


# -- the dynamic factor model -------------------------------------------------------------------------------------------


DFM = DynamicFactor(monthly=["gr", "gemp", "pmi"], quarterly=["gy"])


def _dfm(q, m, spec=DFM):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spec.fit(q, m)


def test_dfm_conditions_on_the_months_before_the_sample(data):
    quarterly, monthly = data
    started = _dfm(quarterly, monthly.with_sample(start=START))
    absent = _dfm(quarterly, monthly.select(span=(START, None)))
    burn = len(pd.period_range("2000-02", "2009-12", freq="M"))  # from the first month every series has data
    assert started.result.model.loglikelihood_burn == burn and absent.result.model.loglikelihood_burn == 0
    assert started.provenance.sample[0] == START and started.provenance.nobs == absent.provenance.nobs
    assert "condition the state" in started.provenance.method["lag_history"] and "Lag history" in str(started.summary())
    # the likelihood is that of the sample's months given the earlier ones
    assert started.result.llf == pytest.approx(np.sum(started.result.llf_obs[burn:]))
    # the filter ran through the earlier months: the state at the start is conditioned on them
    assert str(started.factors.index[0]) == "2000-02" and str(absent.factors.index[0]) == START
    assert started.nowcast("gy").index.equals(absent.nowcast("gy").index)
    assert started.result.llf != pytest.approx(absent.result.llf)


def test_dfm_differs_only_through_the_lag_history(data):
    """EM (the starting values) and the standardisation are on the sample's months alone, so with EM only, the
    parameters with and without the earlier months are the same; the earlier months enter through the state."""
    quarterly, monthly = data
    em = DynamicFactor(monthly=["gr", "gemp", "pmi"], quarterly=["gy"], refine=False)
    started = _dfm(quarterly, monthly.with_sample(start=START), em)
    absent = _dfm(quarterly, monthly.select(span=(START, None)), em)
    np.testing.assert_allclose(started.result.params, absent.result.params, rtol=1e-10)
    np.testing.assert_allclose(started.result.model._endog_std, absent.result.model._endog_std, rtol=1e-12)
    first = started.factors.loc[START].to_numpy(), absent.factors.loc[START].to_numpy()
    assert not np.allclose(*first)  # the smoothed factor at the start: conditioned on the earlier months, or not
    later = slice("2020-01", None)  # far from the start the filter has forgotten it
    np.testing.assert_allclose(started.factors.loc[later], absent.factors.loc[later], atol=1e-6)


def test_dfm_quarter_starting_before_the_sample_is_not_used(data):
    quarterly, monthly = data
    month, quarter, burn = DFM._sample(quarterly, monthly.with_sample(start="2010-02"))
    assert np.isnan(quarter.loc[pd.Period("2010Q1", "Q"), "gy"]) and not np.isnan(quarter.loc[pd.Period("2009Q4", "Q"), "gy"])
    assert burn == len(pd.period_range("2000-02", "2010-01", freq="M"))


def test_dfm_ignores_months_after_the_end_and_is_unchanged_from_the_data_start(data):
    quarterly, monthly = data
    ended = monthly.with_sample(end="2022-12")
    fit = _dfm(quarterly, ended)
    later = _dfm(quarterly, _changed(monthly, slice("2023-01", None)).with_sample(end="2022-12"))
    np.testing.assert_array_equal(fit.result.params, later.result.params)
    first = str(monthly.frame.index[0])
    np.testing.assert_array_equal(_dfm(quarterly, monthly.with_sample(start=first)).result.params, _dfm(quarterly, monthly).result.params)


def test_dfm_update_and_news_keep_the_lag_history(data):
    quarterly, monthly = data
    feb = _dfm(quarterly, monthly.as_of("2025-02-15").with_sample(start=START))
    apr = feb.update(quarterly, monthly.as_of("2025-04-15").with_sample(start=START))
    assert apr.result.model.loglikelihood_burn == feb.result.model.loglikelihood_burn > 0
    assert apr.provenance.sample[0] == START and "lag_history" in apr.provenance.method
    news = apr.news(feb, "gy")
    assert abs(news.after - news.before - news.details["impact"].sum() - news.revisions) < 1e-8
