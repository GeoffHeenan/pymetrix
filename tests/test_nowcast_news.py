"""News for every nowcasting model: a bridge equation's and a MIDAS model's figure by figure (each figure added in the
order it was published, parameters held fixed), checked step by step by hand; a factor model's revisions by series
against statsmodels; and tracking and the refresh store splitting a bridge equation's change by figure."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import MIDAS, Bridge, Dataset, DynamicFactor, nowcast_tracking
from pymetrix.data import Dataset as _Dataset
from pymetrix.nowcast import fill_edge
from pymetrix.release_calendar import ReleaseCalendar

BEFORE, AFTER = "2025-01-10", "2025-03-01"


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


def _with(data, cells):
    """``data`` with the cells {(series, period): value} set."""
    frame = data.frame.copy()
    for (name, period), value in cells.items():
        frame.loc[pd.Period(period, freq=frame.index.freq), name] = value
    return _Dataset(frame, data.axes, data.variables, None, data.meta)


def _revised(growth):
    """The data as known on BEFORE and on AFTER, with two of gr's earlier months and one of pmi's revised by AFTER."""
    quarterly, monthly = growth
    lo0, hi0 = quarterly.as_of(BEFORE), monthly.as_of(BEFORE)
    lo1, hi1 = quarterly.as_of(AFTER), monthly.as_of(AFTER)
    f = hi1.frame
    hi1 = _with(hi1, {("gr", "2024-10"): f.loc["2024-10", "gr"] + 2.0, ("gr", "2024-11"): f.loc["2024-11", "gr"] - 1.0,
                      ("pmi", "2024-12"): f.loc["2024-12", "pmi"] + 0.5})
    return lo0, hi0, lo1, hi1


@pytest.mark.reference("Bridge", ref="hand calculation", what="news by figure: each impact the change in the nowcast as the figures are "
                       "added in publication order, expected values the AR fill, revisions by series; the parts add up", tol="1e-12")
def test_a_bridge_equations_news_figure_by_figure(growth):
    lo0, hi0, lo1, hi1 = _revised(growth)
    fit = Bridge("gy ~ gr + pmi + gemp").fit(lo0, hi0)
    news = fit.news(lo1, hi1, lo0, hi0, period="2025Q1")
    assert news.available and news.period == "2025Q1" and news.variable == "gy"
    assert news.before == pytest.approx(fit.nowcast(lo0, hi0, through="2025Q1")["2025Q1"], abs=1e-12)
    assert news.after == pytest.approx(fit.nowcast(lo1, hi1, through="2025Q1")["2025Q1"], abs=1e-12)
    # the parts add up to the change
    assert news.details["impact"].sum() + news.revisions == pytest.approx(news.after - news.before, abs=1e-12)
    assert news.revisions_by_series.sum() == pytest.approx(news.revisions, abs=1e-12)
    # in the order published: each series' publication lag (retail 15 days, y 30, pmi 1, emp 5)
    d = news.details
    assert list(zip(d["series"], d["period"])) == [("gr", "2024-12"), ("gy", "2024Q4"), ("pmi", "2025-01"), ("gemp", "2025-01"),
                                                   ("gr", "2025-01"), ("pmi", "2025-02")]
    assert list(d["released"]) == ["2025-01-15", "2025-01-30", "2025-02-01", "2025-02-05", "2025-02-15", "2025-03-01"]
    assert list(d["release"]) == ["retail", "y", "pmi", "emp", "retail", "pmi"]
    # by hand: the revisions (gr's two months together, then pmi's), then each figure, the nowcast taken at each step
    def nowcast(lo, hi):
        return fit.nowcast(lo, hi, through="2025Q1")["2025Q1"]

    lo, hi = lo0, _with(hi0, {})
    steps = [nowcast(lo, hi)]
    hi = _with(hi, {("gr", "2024-10"): hi1.frame.loc["2024-10", "gr"], ("gr", "2024-11"): hi1.frame.loc["2024-11", "gr"]})
    steps.append(nowcast(lo, hi))
    hi = _with(hi, {("pmi", "2024-12"): hi1.frame.loc["2024-12", "pmi"]})
    steps.append(nowcast(lo, hi))
    r = news.revision_details.set_index("series")
    assert r.loc["gr", "impact"] == pytest.approx(steps[1] - steps[0], abs=1e-12) and r.loc["gr", "period"] == "2024-10 to 2024-11 (2 figures)"
    assert r.loc["pmi", "impact"] == pytest.approx(steps[2] - steps[1], abs=1e-12)
    assert r.loc["pmi", "revision"] == pytest.approx(0.5, abs=1e-12)
    expected, impacts = [], []
    for row in d.itertuples(index=False):
        if row.series == "gy":
            lo = _with(lo, {("gy", row.period): lo1.frame.loc[row.period, "gy"]})
            expected.append(np.nan)
        else:
            month = pd.Period("2025-03", freq="M")
            expected.append(fill_edge(hi, 2, through=month).frame.loc[row.period, row.series])
            hi = _with(hi, {(row.series, row.period): hi1.frame.loc[row.period, row.series]})
        steps.append(nowcast(lo, hi))
        impacts.append(steps[-1] - steps[-2])
    np.testing.assert_allclose(d["impact"], impacts, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d["expected"], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d["news"], d["observed"] - d["expected"], rtol=0, atol=1e-12)
    known = d["news"].notna()
    np.testing.assert_allclose(d.loc[known, "weight"] * d.loc[known, "news"], d.loc[known, "impact"], rtol=1e-12)
    # the record: how the figures were taken, and the data before and after
    prov = news.provenance
    assert "one at a time" in prov.method["news"]["order"] and prov.method["news"]["previous data"]["asked for"]["date"] == BEFORE
    assert prov.vintage_request["date"] == AFTER
    text = " ".join(news.summary().notes)
    assert "Figures taken one at a time" in text and "Revisions by series: pmi" in text and f"before: data as known on {BEFORE}" in text
    from pymetrix.views import titles

    assert titles(news)[:3] == ["News", "By series", "Revisions"]


def test_a_calendar_orders_the_figures(growth):
    quarterly, monthly = growth
    lo0, hi0, lo1, hi1 = quarterly.as_of(BEFORE), monthly.as_of(BEFORE), quarterly.as_of(AFTER), monthly.as_of(AFTER)
    fit = Bridge("gy ~ gr + pmi").fit(lo0, hi0)
    # pmi's January figure a fortnight late (after retail sales), in one release with retail sales
    cal = ReleaseCalendar.from_table(pd.DataFrame({"series": ["pmi", "retail"], "period": ["2025-01", "2025-01"],
                                                   "date": ["2025-02-15", "2025-02-15"]}),
                                     releases={"activity": ["pmi", "retail"]})
    plain = fit.news(lo1, hi1, lo0, hi0, period="2025Q1")
    dated = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", calendar=cal)
    order = list(zip(dated.details["series"], dated.details["period"]))
    assert order.index(("pmi", "2025-01")) > order.index(("gr", "2024-12")) and set(dated.details["release"]) >= {"activity"}
    assert dated.details.loc[dated.details["series"] == "pmi", "released"].iloc[0] == "2025-02-15"
    assert dated.after == pytest.approx(plain.after, abs=1e-12) and dated.before == pytest.approx(plain.before, abs=1e-12)
    assert dated.details["impact"].sum() == pytest.approx(plain.details["impact"].sum(), abs=1e-12)  # the total, whatever the order
    assert "release calendar" in dated.order


@pytest.mark.reference("MIDAS", ref="hand calculation", what="news by figure: each impact the change in the backtest's nowcast (AR(2) "
                       "fill, then the MIDAS prediction) as the figures are added in publication order; the parts add up", tol="1e-12")
def test_a_midas_models_news_figure_by_figure(growth):
    lo0, hi0, lo1, hi1 = _revised(growth)
    fit = MIDAS("gy ~ gr + pmi", lags=6, weights="unrestricted").fit(lo0, hi0)
    news = fit.news(lo1, hi1, lo0, hi0, period="2025Q1")

    def nowcast(lo, hi):
        return fit.nowcast(lo, fill_edge(hi, 2, through="2025-03", names=["gr", "pmi"]), through="2025Q1")["2025Q1"]

    assert news.before == pytest.approx(nowcast(lo0, hi0), abs=1e-12) and news.after == pytest.approx(nowcast(lo1, hi1), abs=1e-12)
    assert news.details["impact"].sum() + news.revisions == pytest.approx(news.after - news.before, abs=1e-12)
    assert set(news.revisions_by_series.index) == {"gr", "pmi"} and "gemp" not in set(news.details["series"])
    lo, hi = lo0, _with(hi0, {(s, p): hi1.frame.loc[p, s] for s, p in (("gr", "2024-10"), ("gr", "2024-11"), ("pmi", "2024-12"))})
    previous = nowcast(lo, hi)
    for row in news.details.itertuples(index=False):
        if row.series == "gy":
            lo = _with(lo, {("gy", row.period): lo1.frame.loc[row.period, "gy"]})
        else:
            hi = _with(hi, {(row.series, row.period): hi1.frame.loc[row.period, row.series]})
        now = nowcast(lo, hi)
        assert row.impact == pytest.approx(now - previous, abs=1e-12)
        previous = now


@pytest.mark.reference("DynamicFactor", ref="statsmodels DynamicFactorMQResults.news", what="each revised figure's impact (revision "
                       "times weight), by series, adding up to the revisions' total", tol="1e-12")
def test_a_factor_models_revisions_by_series():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(98)
    months = pd.period_range("2010-01", periods=96, freq="M")
    f = rng.normal(size=len(months))
    for k in range(1, len(f)):
        f[k] += .55 * f[k - 1]
    m = pd.DataFrame({"x": f + .3 * rng.normal(size=len(f)), "z": .9 * f + .5 * rng.normal(size=len(f))}, index=months)
    q = (1 + 1.9 * m.x.groupby(months.asfreq("Q")).mean() + rng.normal(0, .35, len(months) // 3)).to_frame("y").iloc[:-1]
    old, new = m.copy(), m.copy()
    old.iloc[-1, 0] = np.nan
    new.iloc[-2, 1] += .8  # November's z revised
    new.iloc[-3, 0] -= .5  # and October's x
    spec = DynamicFactor(monthly=["x", "z"], quarterly=["y"], factor_order=1, max_iter=30, refine=False)
    before = spec.fit(Dataset.from_frame(q), Dataset.from_frame(old))
    after = before.update(Dataset.from_frame(q), Dataset.from_frame(new))
    news = after.news(before, "y")
    assert news.available
    r = news.revision_details
    assert list(r.columns) == ["period", "series", "previous", "revised", "revision", "weight", "impact"]
    assert sorted(zip(r["series"], r["period"])) == [("x", str(months[-3])), ("z", str(months[-2]))]
    np.testing.assert_allclose(r["revision"], r["revised"] - r["previous"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r["impact"], r["revision"] * r["weight"], rtol=1e-12, atol=1e-14)
    assert news.revisions_by_series.sum() == pytest.approx(news.revisions, abs=1e-12)
    assert r.set_index("series").loc["z", "revision"] == pytest.approx(.8, abs=1e-12)
    assert news.details["impact"].sum() + news.revisions == pytest.approx(news.after - news.before, rel=1e-9, abs=1e-9)
    raw = after.result.news(before.result, impact_date=months[-1], impacted_variable="y", comparison_type="previous",
                            revisions_details_start=True)
    direct = raw.revision_details_by_impact.reset_index().set_index("revised variable")["impact"]
    np.testing.assert_allclose(news.revisions_by_series.sort_index(), direct.sort_index(), rtol=1e-12)
    assert "Revisions by series" in " ".join(news.summary().notes) and news.revisions_table().title.startswith("Revisions")


def test_tracking_a_bridge_equation_figure_by_figure(growth):
    quarterly, monthly = growth
    track = nowcast_tracking(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", "2024Q4", days=(-60, 30), step=10, reestimate="each")
    path = track.path
    assert "new data" not in path.columns and {"news", "revisions", "re-estimation"} <= set(path.columns)
    np.testing.assert_allclose(path["news"].iloc[1:] + path["revisions"].iloc[1:] + path["re-estimation"].iloc[1:], path["change"].iloc[1:],
                               atol=1e-10)
    assert track.discrepancy < 1e-10 and len(track.news) and set(track.news["series"]) <= {"gr", "pmi", "gy"}
    np.testing.assert_allclose(track.news.groupby("date")["impact"].sum(), path.loc[sorted(set(track.news["date"])), "news"], atol=1e-12)
    assert "figure by figure" in track.provenance.method["type"]
    assert set(track.contributions(by="kind").columns) <= {"news", "revisions", "re-estimation"}


def test_the_refresh_store_keeps_a_bridge_equations_news(tmp_path):
    from pymetrix.nowcast_refresh import nowcast_refresh

    spec = {"variable": "gy", "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
            "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)"}},
            "models": [{"name": "bridge", "type": "Bridge", "formula": "gy ~ gr + pmi"},
                       {"name": "midas", "type": "MIDAS", "formula": "gy ~ gr + pmi", "lags": 6, "weights": "unrestricted", "high_lag": 2}]}
    store = tmp_path / "nowcasts.csv"
    nowcast_refresh(spec, store, day="2025-02-15")
    second = nowcast_refresh(spec, store, day="2025-04-15")
    for name in ("bridge", "midas"):
        row = second.rows[(second.rows["model"] == name) & (second.rows["quarter"] == "2025Q1")].iloc[0]
        assert np.isfinite(row["news"]) and np.isclose(row["change"], row["news"] + row["revisions"] + row["other"])
        news = second.news[(second.news["model"] == name) & (second.news["quarter"] == "2025Q1")]
        assert np.isclose(news["impact"].sum(), row["news"]) and set(news["series"]) <= {"gr", "pmi", "gy"}
        assert set(news["release"]) <= {"retail", "pmi", "y"}
        assert len(news) and (name == "midas" or (news["impact"].abs() > 1e-6).any())  # a MIDAS model two months short reads none
