"""The order-free news of a bridge equation and a MIDAS model (``news(..., shapley=True)``): each release's and each
series' revisions' impact averaged over every order they could have come in (each series' figures kept in period
order), checked against a brute-force average over all those orders; sampled when there are too many, reproducibly
with a seed and within its standard error of the exact value; adding up to the change in the nowcast either way."""

import itertools

import numpy as np
import pandas as pd
import pytest

from pymetrix import MIDAS, Bridge, Dataset, nowcast_news
from pymetrix.data import Dataset as _Dataset
from pymetrix.errors import SpecificationError

BEFORE, AFTER = "2025-01-10", "2025-03-01"


@pytest.fixture(scope="module")
def growth():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return quarterly, monthly


def _with(data, cells):
    frame = data.frame.copy()
    for (name, period), value in cells.items():
        frame.loc[pd.Period(period, freq=frame.index.freq), name] = value
    return _Dataset(frame, data.axes, data.variables, None, data.meta)


@pytest.fixture(scope="module")
def revised(growth):
    """The data on BEFORE and on AFTER, with two of gr's earlier months and one of pmi's revised by AFTER."""
    quarterly, monthly = growth
    lo0, hi0 = quarterly.as_of(BEFORE), monthly.as_of(BEFORE)
    lo1, hi1 = quarterly.as_of(AFTER), monthly.as_of(AFTER)
    f = hi1.frame
    hi1 = _with(hi1, {("gr", "2024-10"): f.loc["2024-10", "gr"] + 2.0, ("gr", "2024-11"): f.loc["2024-11", "gr"] - 1.0,
                      ("pmi", "2024-12"): f.loc["2024-12", "pmi"] + 0.5})
    return lo0, hi0, lo1, hi1


def _brute_force(news, nowcast, lo0, hi0, lo1, hi1):
    """Each player's impact averaged over every order of the players that keeps each series' figures in period order,
    the nowcast taken afresh at each step (independently of pymetrix's counting)."""
    rev = news.revision_details
    players = []
    for series in rev["series"]:
        old, new = hi0.frame[series], hi1.frame[series]
        cells = [("high", series, p) for p in new.index if pd.notna(old.get(p)) and (pd.isna(new[p]) or new[p] != old[p])]
        players.append(cells)
    figures = news.details
    for row in news.shapley.itertuples():
        if row.kind == "revision":
            continue
        day, release = row.released, row.player.split(" ")[0]
        chosen = figures[(figures["released"] == day) & (figures["release"] == release)]
        players.append([("low" if s == "gy" else "high", s, p) for s, p in zip(chosen["series"], chosen["period"])])
    n = len(players)

    def valid(order):
        seen = set()
        for i in order:
            for which, s, p in players[i]:
                if which == "high" or s == "gy":
                    later = [(w, s2, p2) for j in range(n) if j not in seen and j != i for w, s2, p2 in players[j]
                             if s2 == s and pd.Period(p2) < pd.Period(p) and news.shapley.iloc[j]["kind"] != "revision"]
                    if later and news.shapley.iloc[i]["kind"] != "revision":
                        return False
            seen.add(i)
        return True

    memo = {}

    def value(members):
        key = frozenset(members)
        if key not in memo:
            lo, hi = lo0, hi0
            for i in members:
                for which, s, p in players[i]:
                    if which == "low":
                        lo = _with(lo, {(s, p): lo1.frame.loc[p, s]})
                    else:
                        hi = _with(hi, {(s, p): hi1.frame.loc[p, s]})
            memo[key] = nowcast(lo, hi)
        return memo[key]

    totals, count = np.zeros(n), 0
    for order in itertools.permutations(range(n)):
        if not valid(order):
            continue
        count += 1
        done = []
        for i in order:
            start = value(done)
            done.append(i)
            totals[i] += value(done) - start
    return totals / count, count


@pytest.mark.reference("Bridge", ref="brute-force average over orders", what="order-free news: each release's and each series' "
                       "revisions' Shapley value (each series' figures in period order) against the average over every such order "
                       "of the nowcast's change; they add up to the change", tol="1e-10")
def test_a_bridge_equations_order_free_news_is_the_average_over_orders(revised):
    lo0, hi0, lo1, hi1 = revised
    fit = Bridge("gy ~ gr + pmi + gemp").fit(lo0, hi0)
    news = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley=True)
    table = news.shapley
    assert list(table.columns) == nowcast_news.SHAPLEY_COLUMNS
    assert table["shapley"].sum() == pytest.approx(news.after - news.before, abs=1e-10)
    assert table["ordered"].sum() == pytest.approx(news.after - news.before, abs=1e-10)
    np.testing.assert_allclose(table.loc[table["kind"] == "release", "ordered"].to_numpy(), news.details.groupby(
        ["released", "release"], sort=False)["impact"].sum().to_numpy(), atol=1e-12)
    assert (table["se"] == 0).all() and news.shapley_method.startswith("exact")

    def nowcast(lo, hi):
        return fit.nowcast(lo, hi, through="2025Q1")["2025Q1"]

    expected, orders = _brute_force(news, nowcast, lo0, hi0, lo1, hi1)
    np.testing.assert_allclose(table["shapley"].to_numpy(), expected, atol=1e-10)
    assert f"all {orders} orders" in news.shapley_method
    # revisions and new figures of the same series interact (the AR fill is re-estimated), so the two splits differ
    assert not np.allclose(table["shapley"], table["ordered"], atol=1e-6)
    # series do not interact: a release of a series with no revision has the same impact in any order
    emp = table.set_index("player").loc["emp 2025-02-05"]
    assert emp["shapley"] == pytest.approx(emp["ordered"], abs=1e-10)
    # said: in the summary, a tab of its own and the provenance
    text = " ".join(news.summary().notes)
    assert "Order-free (Shapley) impacts: revisions: pmi" in text and "(exact)" in text
    from pymetrix.views import titles

    assert "Order-free" in titles(news)
    assert "Shapley values, exact" in news.provenance.method["news"]["order-free"]
    assert "add up to" in " ".join(news.shapley_table().notes)


def test_without_revisions_the_order_free_split_is_the_ordered_one(growth):
    """A linear bridge equation whose series are not revised: no figure's impact depends on the order."""
    quarterly, monthly = growth
    lo0, hi0, lo1, hi1 = quarterly.as_of(BEFORE), monthly.as_of(BEFORE), quarterly.as_of(AFTER), monthly.as_of(AFTER)
    fit = Bridge("gy ~ gr + pmi + gemp").fit(lo0, hi0)
    news = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley="figure")
    np.testing.assert_allclose(news.shapley["shapley"], news.shapley["ordered"], atol=1e-10)
    assert set(news.shapley["kind"]) == {"figure"} and len(news.shapley) == len(news.details)


def test_sampled_orders_are_reproducible_and_within_their_error(revised, monkeypatch):
    lo0, hi0, lo1, hi1 = revised
    fit = Bridge("gy ~ gr + pmi + gemp").fit(lo0, hi0)
    exact = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley=True).shapley
    monkeypatch.setattr(nowcast_news, "SHAPLEY_EXACT", 4)
    one = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley=True, draws=400, seed=7)
    two = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley=True, draws=400, seed=7)
    assert one.shapley_method.startswith("sampled: 400 orders") and "drawn uniformly, seed 7 (pcg64)" in one.shapley_method
    pd.testing.assert_frame_equal(one.shapley, two.shapley)
    table = one.shapley
    assert table["shapley"].sum() == pytest.approx(one.after - one.before, abs=1e-10)  # every order adds up
    gap = (table["shapley"] - exact["shapley"]).abs()
    assert (gap <= 4 * table["se"] + 1e-10).all()
    assert table["se"].max() > 0


def test_a_midas_models_order_free_news(revised):
    lo0, hi0, lo1, hi1 = revised
    fit = MIDAS("gy ~ gr + pmi", lags=6, weights="unrestricted").fit(lo0, hi0)
    news = fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley=True)
    table = news.shapley
    assert table["shapley"].sum() == pytest.approx(news.after - news.before, abs=1e-10)
    assert set(table.loc[table["kind"] == "revision", "player"]) == {"revisions: gr", "revisions: pmi"}
    assert news.shapley_method.startswith("exact")


def test_order_free_news_is_asked_for(revised):
    lo0, hi0, lo1, hi1 = revised
    fit = Bridge("gy ~ gr + pmi").fit(lo0, hi0)
    plain = fit.news(lo1, hi1, lo0, hi0, period="2025Q1")
    assert plain.shapley is None and "Order-free" not in " ".join(plain.summary().notes)
    with pytest.raises(SpecificationError, match="shapley=True"):
        plain.shapley_table()
    with pytest.raises(SpecificationError, match="shapley must be"):
        fit.news(lo1, hi1, lo0, hi0, period="2025Q1", shapley="series")
