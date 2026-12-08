"""Check 5 of the multivariate filter (docs/design/multivariate-filter.md, section 9; section 15 for what was run):
the real-time study of HP, Hamilton, an unobserved-components model and the annual multivariate filter on real GDP's
vintages for the United States (ALFRED) and the euro area (the ECB), from the committed fixtures in
``fixtures/real_time`` (built by ``scripts/make_real_time_fixtures.py``; offline).

The revision statistics are a documented example, not a pass/fail test of which method is better (section 9). What is
checked: the fixtures are what the study reads (a vintage for each end's first release); each real-time estimate is
the method run by hand on the vintage published the day its end's figure first came out, cut at the end; the annual
vintages are the quarterly ones averaged; every statistic is there and finite. While the fixtures are the synthetic
stand-ins (``meta.json``), the test also checks what their construction implies: data revisions add to the end-point
revisions."""

from __future__ import annotations

import math

import _check5 as check5
import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.filters import hp_trend

COUNTRIES = list(check5.COUNTRIES)


@pytest.fixture(scope="module")
def tables():
    """{country: {"real": {freq: frame}, "quasi": {freq: frame}}}: the statistics side by side, computed once."""
    return {c: {"real": check5.table(c, real=True), "quasi": check5.table(c, real=False)} for c in COUNTRIES}


@pytest.mark.parametrize("country", COUNTRIES)
def test_the_fixtures_are_what_the_study_reads(country):
    meta = check5.meta(country)
    assert {"synthetic", "source", "series", "retrieved"} <= set(meta)
    assert "api_key" not in str(meta).lower() and "key=" not in str(meta)
    table = check5.gdp_vintages(country)
    firsts = table.first_release_dates()
    ends = table.periods[table.periods >= pd.Period("1995Q1")]
    assert len(ends) >= 100 and firsts[ends].notna().all()  # every end has the vintage of its first release
    assert firsts[ends].is_monotonic_increasing and firsts[ends].is_unique  # each quarter first out after the one before
    assert table.vintage_dates[-1] == max(table.vintage_dates)  # the latest vintage is kept
    q, _, a, _ = check5.data(country)
    assert {"gdp", "cpi", "unrate", "ly"} <= set(q.names) and {"obs_l_gdp", "obs_pi", "obs_u"} <= set(a.names)


@pytest.mark.reference("real_time", ref="pymetrix.filters.hp_trend on the vintage published the day each end's figure first came out, "
                                        "cut at the end (VintageTable.as_of)",
                       what="real-time HP (1600) gaps of 100*log real GDP at three ends, on the check 5 fixtures (United States "
                            "and euro area)", tol="1e-10")
@pytest.mark.parametrize("country", COUNTRIES)
def test_each_real_time_estimate_is_the_vintage_of_its_first_release(country):
    _, table, _, _ = check5.data(country)
    rt = check5.studies(country)["quarterly"]["HP (1600)"]
    for end in ("1995Q1", "2008Q4", "2020Q2"):
        day = check5.first_release_day(table, end)
        assert rt.estimates.loc[pd.Period(end), "as of"] == day
        y = 100 * np.log(table.as_of(day).loc[:end].dropna().to_numpy(float))
        assert rt.real[end] == pytest.approx(y[-1] - hp_trend(y, 1600)[-1], abs=1e-10)
    final = 100 * np.log(table.latest().dropna().to_numpy(float))
    assert rt.final.iloc[-1] == pytest.approx((final - hp_trend(final, 1600))[-1], abs=1e-10)


@pytest.mark.parametrize("country", COUNTRIES)
def test_the_annual_vintages_are_the_quarterly_ones_averaged(country):
    _, table, annual, yearly = check5.data(country)
    day = check5.first_release_day(table, "2010Q4")
    assert check5.first_release_day(yearly, "2010") == day  # a year first out with its fourth quarter
    assert yearly.as_of(day)["2010"] == pytest.approx(table.as_of(day).loc["2010Q1":"2010Q4"].mean(), rel=1e-12)
    assert math.isnan(yearly.as_of(check5.first_release_day(table, "2010Q3")).get(pd.Period("2010"), math.nan))
    assert annual.frame["obs_l_gdp"].iloc[-1] == pytest.approx(100 * math.log(yearly.latest().iloc[-1]))


@pytest.mark.parametrize("country", COUNTRIES)
def test_the_mvfs_real_time_gap_is_the_template_on_that_vintage(country):
    _, _, annual, yearly = check5.data(country)
    rt = check5.studies(country)["annual"]["MVF (annual)"]
    end = "2009"
    day = check5.first_release_day(yearly, end)
    frame = annual.frame.loc[:end, ["cpi", "unrate"]].copy()
    frame["gdp"] = yearly.as_of(day).reindex(frame.index)
    known = Dataset.from_frame(frame).derive(obs_l_gdp="100*log(gdp)", obs_pi="100*dlog(cpi)", obs_u="unrate")
    by_hand = check5.mvf_for(annual).system().filter(known)["y_gap"].iloc[-1]
    assert rt.real[end] == pytest.approx(by_hand, abs=1e-8)
    assert rt.variable == "y_gap" and rt.provenance.spec["parameters"] == "held at the template's own values"


@pytest.mark.parametrize("country", COUNTRIES)
def test_the_statistics_side_by_side(country, tables):
    for kind in ("real", "quasi"):
        quarterly, annual = tables[country][kind]["quarterly"], tables[country][kind]["annual"]
        assert list(quarterly.columns) == ["HP (1600)", "Hamilton (8, 4)", "UC (smooth trend, AR(2))"]
        assert list(annual.columns) == ["HP (100)", "Hamilton (2, 2)", "MVF (annual)"]
        assert list(quarterly.index) == check5.ROWS
        assert np.isfinite(quarterly.to_numpy(float)).all() and np.isfinite(annual.to_numpy(float)).all()
        assert (quarterly.loc["ends"] >= 100).all() and (annual.loc["ends"] >= 25).all()
    text = check5.markdown(country)
    assert text.count("| statistic |") == 4


@pytest.mark.parametrize("country", COUNTRIES)
def test_data_revisions_add_to_the_end_point_revisions_in_the_stand_ins(country, tables):
    """The synthetic vintages add a measurement error to every figure that fades as it ages, so the real-time revisions
    of HP must be larger than its quasi-real-time ones. Real data need not show it, so real fixtures skip this."""
    if not check5.meta(country)["synthetic"]:
        pytest.skip("real vintages: the comparison is the documented example of section 15, not a test")
    real, quasi = tables[country]["real"]["quarterly"], tables[country]["quasi"]["quarterly"]
    assert real.loc["RMS revision", "HP (1600)"] > quasi.loc["RMS revision", "HP (1600)"]
