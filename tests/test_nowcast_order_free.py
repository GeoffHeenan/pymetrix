"""Order-free (Shapley) news wherever news is made: nowcast tracking (``shapley=``), the refresh store (``shapley`` in
the specification, ``--shapley``) and the Track a nowcast dialog (Order of releases), with the choice recorded in the
provenance and the generated script; and the holidays of the Release calendar from rules dialog."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, ReleaseCalendar, nowcast_tracking
from pymetrix.errors import SpecificationError


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


def test_tracking_order_free_adds_up_and_matches_news(growth):
    quarterly, monthly = growth
    model = Bridge("gy ~ gr + pmi + gip")
    ordered = nowcast_tracking(model, quarterly, monthly, "gy", "2024Q4", days=(-90, 30), step=30, groups={"hard": ["gr", "gip"]})
    free = nowcast_tracking(model, quarterly, monthly, "gy", "2024Q4", days=(-90, 30), step=30, groups={"hard": ["gr", "gip"]}, shapley=True)
    assert ordered.shapley is None and not ordered.order_free and free.order_free
    np.testing.assert_allclose(free.path["nowcast"], ordered.path["nowcast"], atol=1e-12)  # the same path, split another way
    path, values = free.path, free.shapley
    news = values[values["kind"] != "revision"].groupby("date")["shapley"].sum()
    np.testing.assert_allclose(news.to_numpy(), path.loc[news.index, "news"].to_numpy(), atol=1e-12)
    assert free.discrepancy < 1e-10
    np.testing.assert_allclose(free.contributions().sum(axis=1), path["change"].iloc[1:], atol=1e-10)
    assert set(free.contributions().columns) >= {"hard", "pmi"} and set(values["group"]) <= {"hard", "pmi", "gy", "revisions"}
    # one day's values are the news's own: the data of the day before and of the day, the parameters of the first day
    day = values["date"].iloc[-1]
    days = list(path.index)
    k = days.index(day)
    fitted = model.fit(quarterly.as_of(days[0].to_timestamp()), monthly.as_of(days[0].to_timestamp()))
    direct = fitted.news(quarterly.as_of(day.to_timestamp()), monthly.as_of(day.to_timestamp()), quarterly.as_of(days[k - 1].to_timestamp()),
                         monthly.as_of(days[k - 1].to_timestamp()), period="2024Q4", shapley=True)
    mine = values[values["date"] == day].set_index("player")["shapley"]
    np.testing.assert_allclose(mine.sort_index(), direct.shapley.set_index("player")["shapley"].sort_index(), atol=1e-12)
    # said where it is read
    assert free.provenance.spec["news order"].startswith("order-free (Shapley values of each release")
    assert free.provenance.method["order-free"].startswith("Shapley values, exact")
    assert "order-free" in free.provenance.method["type"] and "figure by figure" in ordered.provenance.method["type"]
    assert any(n.startswith("News: order-free (Shapley values") for n in free.summary().notes)
    assert any(n.startswith("News: figure by figure") for n in ordered.summary().notes)
    assert free.shapley_table().title.startswith("Order-free news") and "news order" not in ordered.provenance.spec
    with pytest.raises(SpecificationError, match="no order-free split"):
        ordered.shapley_table()


def test_tracking_order_free_by_figure(growth):
    quarterly, monthly = growth
    track = nowcast_tracking(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", "2024Q4", days=(-60, 30), step=45, shapley="figure")
    assert set(track.shapley["kind"]) <= {"figure", "revision"} and track.provenance.spec["news order"].startswith(
        "order-free (Shapley values of each figure")
    np.testing.assert_allclose(track.shapley.groupby("date")["shapley"].sum(), track.shapley.groupby("date")["ordered"].sum(), atol=1e-10)
    by = track.contributions(by="indicator")
    np.testing.assert_allclose(by.sum(axis=1), track.path["change"].iloc[1:], atol=1e-10)


def test_tracking_order_free_where_it_does_not_apply(growth):
    quarterly, monthly = growth
    with pytest.raises(SpecificationError, match="shapley is False"):
        nowcast_tracking(Bridge("gy ~ gr"), quarterly, monthly, "gy", "2024Q4", days=(-30, 0), step=30, shapley="yes")
    with pytest.raises(SpecificationError, match="needs news figure by figure"):
        nowcast_tracking(lambda lo, hi: pd.Series([1.0], index=pd.PeriodIndex(["2024Q4"], freq="Q")), quarterly, monthly, "gy", "2024Q4",
                         days=(-30, 0), step=30, shapley=True)


def test_a_factor_models_news_needs_no_order(growth):
    quarterly, monthly = growth
    dfm = DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"], factors=1, factor_order=1, max_iter=5)
    a = nowcast_tracking(dfm, quarterly, monthly, "gy", "2024Q4", days=(-40, 0), step=20)
    b = nowcast_tracking(dfm, quarterly, monthly, "gy", "2024Q4", days=(-40, 0), step=20, shapley=True)
    pd.testing.assert_frame_equal(a.path, b.path)
    assert b.shapley is None and "factor model's news is all the figures at once" in b.provenance.spec["news order"]
    assert any("Kalman filter: no order" in n for n in b.summary().notes)


def test_the_refresh_store_keeps_the_news_order(tmp_path):
    from pymetrix.nowcast_refresh import main, nowcast_refresh

    spec = {"variable": "gy", "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
            "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)"}}, "shapley": True,
            "models": [{"name": "bridge", "type": "Bridge", "formula": "gy ~ gr + pmi"}]}
    store = tmp_path / "nowcasts.csv"
    nowcast_refresh(spec, store, day="2025-02-15")
    second = nowcast_refresh(spec, store, day="2025-04-15", report=tmp_path / "report.md")
    row = second.rows[second.rows["quarter"] == "2025Q1"].iloc[0]
    assert row["news order"].startswith("order-free (Shapley values, exact")
    free = second.shapley[second.shapley["quarter"] == "2025Q1"]
    assert np.isclose(free.loc[free["kind"] != "revision", "shapley"].sum(), row["news"])
    assert np.isclose(row["change"], row["news"] + row["revisions"] + row["other"])
    kept = pd.read_csv(tmp_path / "nowcasts_shapley.csv", dtype={"quarter": str})
    assert len(kept) == len(second.shapley) and "news order" in pd.read_csv(store).columns
    assert "Order-free news (Shapley values)" in (tmp_path / "report.md").read_text()
    assert second.provenance.spec["news order"].startswith("order-free") and second.shapley_table().title.startswith("Order-free")
    # the argument overrides the specification; in the order published, the store says so
    third = nowcast_refresh(spec, store, day="2025-04-15", shapley=False)
    assert third.rows["news order"].iloc[-1] == "as released" and third.shapley is None
    assert third.provenance.spec["news order"] == "as released"
    with pytest.raises(Exception, match="shapley is false"):
        nowcast_refresh({**spec, "shapley": "sometimes"}, store, day="2025-04-15")
    # the command line: --shapley (by release), --shapley figure, --shapley none
    import json

    path = tmp_path / "spec.json"
    path.write_text(json.dumps({k: v for k, v in spec.items() if k != "shapley"}))
    assert main(["refresh", str(path), "--store", str(store), "--day", "2025-04-15", "--shapley"]) == 0
    assert pd.read_csv(store)["news order"].iloc[-1].startswith("order-free")
    assert main(["refresh", str(path), "--store", str(store), "--day", "2025-04-15", "--shapley", "none"]) == 0
    assert pd.read_csv(store)["news order"].iloc[-1] == "as released"


def test_the_track_a_nowcast_dialog_offers_the_order(growth, tmp_path):
    from pymetrix.commands import FitBridge, Session, TrackNowcast
    from pymetrix.testing import check_project
    from pymetrix.views import titles

    quarterly, monthly = growth
    s = Session()
    s.objects["quarterly"], s.objects["monthly"] = quarterly, monthly
    check_project(s, FitBridge("gy ~ gr + pmi", low="quarterly", high="monthly"), tmp_path)
    assert TrackNowcast.__dataclass_fields__["news_order"].default == "as released"  # the default unchanged
    plain = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=30, step=30)
    assert "shapley" not in plain.to_code()
    track = TrackNowcast("bridge", "gy", "2024Q4", low="quarterly", high="monthly", before=60, after=30, step=30,
                         news_order="order-free (Shapley)", name="free")
    assert track.validate(s) == []
    check_project(s, track, tmp_path)
    assert "free = nowcast_tracking(bridge, quarterly, monthly, 'gy', '2024Q4', days=(-60, 30), step=30, shapley=True)" in s.script()
    assert s["free"].order_free and s["free"].provenance.spec["news order"].startswith("order-free")
    assert "Order-free" in titles(s["free"])
    from pymetrix.forms import form_spec

    field = {f.name: f for f in form_spec(TrackNowcast)}["news_order"]
    assert field.label == "Order of releases" and field.choices == ("as released", "order-free (Shapley)")


def test_the_rules_dialog_offers_uk_and_target_holidays(tmp_path):
    from pymetrix.commands import ReleaseCalendarFromRules, Session
    from pymetrix.commands.registry import upgrade
    from pymetrix.testing import check_project

    s = Session()
    rules = "pmi: first business day; emp: first Friday"
    for choice, holidays in (("England and Wales", "UK"), ("euro area (TARGET)", "TARGET"), ("US federal", "US"), ("none", None)):
        run = ReleaseCalendarFromRules(rules, "2024-01", "2025-12", holidays=choice, name="cal")
        assert run.validate(s) == []
        check_project(s, run, tmp_path)
        expected = ReleaseCalendar.from_rules({"pmi": "first business day", "emp": "first Friday"}, "2024-01", "2025-12", holidays=holidays)
        pd.testing.assert_frame_equal(s["cal"].table, expected.table)
        code = run.to_code()
        assert (f"holidays={holidays!r}" in code) if holidays != "US" else ("holidays" not in code or "holidays='US'" in code)
    # 1 May 2023 (a Monday) is England and Wales' early May bank holiday and a TARGET2 closing day, not a US holiday
    first = {c: ReleaseCalendarFromRules("pmi: first business day", "2023-04", "2023-04", holidays=c).to_call().run(Session()).table
             for c in ("US federal", "England and Wales", "euro area (TARGET)", "none")}
    assert [str(pd.Timestamp(t["date"].iloc[0]).date()) for t in first.values()] == ["2023-05-01", "2023-05-02", "2023-05-02", "2023-05-01"]
    assert ReleaseCalendarFromRules.__dataclass_fields__["holidays"].default == "US federal"  # the default unchanged
    # a step saved before (Skip US federal holidays, a checkbox) opens with the same choice
    assert upgrade(ReleaseCalendarFromRules.command_id, 1, {"rules": rules, "start": "2024-01", "end": "2025-12", "us_holidays": False,
                                                            "releases": "", "name": "calendar"})["holidays"] == "none"
    assert upgrade(ReleaseCalendarFromRules.command_id, 1, {"rules": rules, "start": "2024-01", "end": "2025-12", "us_holidays": True,
                                                            "releases": "", "name": "calendar"})["holidays"] == "US federal"


def test_order_free_news_with_nothing_new(growth):
    quarterly, monthly = growth
    lo, hi = quarterly.as_of("2025-02-15"), monthly.as_of("2025-02-15")
    news = Bridge("gy ~ gr + pmi").fit(lo, hi).news(lo, hi, lo, hi, shapley=True)
    assert len(news.shapley) == 0 and news.shapley_method.startswith("none") and news.after == pytest.approx(news.before)
