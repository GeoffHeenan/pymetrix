"""A dynamic factor model's news under the default fit (EM, then quasi-Newton refinement): the breakdown adds up to the
change in the nowcast and equals statsmodels' own news at the same parameters; one that does not add up is reported
as unavailable, not as numbers."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, DynamicFactor

pytest.importorskip("statsmodels")


def _mixed():
    rng = np.random.default_rng(98)
    months = pd.period_range("2010-01", periods=96, freq="M")
    f = rng.normal(size=len(months))
    for k in range(1, len(f)):
        f[k] += .55 * f[k - 1]
    month = pd.DataFrame({"x": f + .3 * rng.normal(size=len(f)), "z": .9 * f + .5 * rng.normal(size=len(f))}, index=months)
    quarter = (1 + 1.9 * month.x.groupby(months.asfreq("Q")).mean() + rng.normal(0, .35, len(months) // 3)).to_frame("y")
    return quarter.iloc[:-1], month


@pytest.fixture(scope="module")
def release_and_revision():
    """A default fit on data without December's x, and the update with it and a revised November z."""
    q, m = _mixed()
    old, updated = m.copy(), m.copy()
    old.iloc[-1, 0] = np.nan
    updated.iloc[-2, 1] += .8
    spec = DynamicFactor(monthly=["x", "z"], quarterly=["y"], factor_order=1, max_iter=30)  # refine: the default
    before = spec.fit(Dataset.from_frame(q), Dataset.from_frame(old))
    after = before.update(Dataset.from_frame(q), Dataset.from_frame(updated))
    return q, old, updated, before, after


def test_default_fit_news_adds_up_and_is_statsmodels_news_at_the_same_parameters(release_and_revision):
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    q, old, updated, before, after = release_and_revision
    assert before.provenance.method.get("refine")  # the default fit refines EM's estimates
    month = old.index[-1]
    news = after.news(before, "y", period=str(month.asfreq("Q")))
    assert news.available and news.note == ""
    # the identity: the new figure's impact plus the revision's is the change in the nowcast
    assert news.details["impact"].sum() + news.revisions == pytest.approx(news.after - news.before, rel=1e-9, abs=1e-9)
    # statsmodels' own news from a model built afresh at the fitted parameters
    model = DynamicFactorMQ(old, endog_quarterly=q, factors=1, factor_orders=1, idiosyncratic_ar1=True)
    previous = model.smooth(before.result.params)
    raw = previous.apply(updated, endog_quarterly=q).news(previous, impact_date=month, impacted_variable="y",
                                                          comparison_type="previous")
    expected = [raw.prev_impacted_forecasts.loc[month, "y"], raw.post_impacted_forecasts.loc[month, "y"],
                raw.revision_impacts.loc[month, "y"], raw.details_by_impact["impact"].sum()]
    np.testing.assert_allclose([news.before, news.after, news.revisions, news.details["impact"].sum()], expected,
                               rtol=1e-7, atol=1e-9)
    assert abs(news.revisions) > 1e-3 and len(news.details) == 1  # a revision and a release, both moving the nowcast


def test_a_breakdown_that_does_not_add_up_is_unavailable(release_and_revision):
    q, old, updated, before, after = release_and_revision
    good = after.news(before, "y")
    # rebind the previous results' state-space matrices to other parameters (what a likelihood evaluated after the
    # fit did): the forecasts before and after are kept, the impacts no longer add up to their difference
    params = before.result.params.copy()
    params[[n.startswith("loading.") for n in before.result.model.param_names]] *= 1.2
    model = before.result.model
    try:
        model.update(params)
        news = after.news(before, "y")
    finally:
        model.update(before.result.params)
    assert not news.available
    assert "unavailable" in news.note and "not the change in the nowcast" in news.note
    assert np.isnan(news.revisions) and news.details["impact"].isna().all() and news.by_series.isna().all()
    assert news.before == pytest.approx(good.before) and news.after == pytest.approx(good.after)
    assert len(news.details) == 1 and news.details["observed"].notna().all()  # the figure is still listed
    notes = " ".join(news.summary().notes)
    assert "breakdown unavailable" in notes and news.note in notes and "nan" not in notes.split("unavailable for")[0]
    assert after.news(before, "y").available  # restored, it adds up again


def test_tracking_reports_an_unavailable_breakdown_as_missing(release_and_revision, monkeypatch):
    import pymetrix.nowcast as nowcast
    from pymetrix import nowcast_tracking

    real = nowcast._reconciled
    monkeypatch.setattr(nowcast, "_reconciled", lambda d, r, b, a, what: real(d, r + 1.0, b, a, what))  # off by one
    q, old, updated, before, after = release_and_revision
    spec = DynamicFactor(monthly=["x", "z"], quarterly=["y"], factor_order=1, max_iter=30, refine=False)
    track = nowcast_tracking(spec, Dataset.from_frame(q), Dataset.from_frame(updated), "y", "2017Q4", days=(-40, 0), step=20)
    later = track.path.iloc[1:]
    assert len(later) and later["news"].isna().all() and later["revisions"].isna().all()
    assert later["nowcast"].notna().all() and later["change"].notna().all()
