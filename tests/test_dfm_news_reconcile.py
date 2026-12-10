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


def test_a_breakdown_that_does_not_add_up_is_unavailable(release_and_revision, monkeypatch):
    import pymetrix.nowcast as nowcast

    q, old, updated, before, after = release_and_revision
    good = after.news(before, "y")
    real = nowcast._reconciled
    # the backend's revisions off by one: the forecasts before and after are kept, the parts no longer add up
    monkeypatch.setattr(nowcast, "_reconciled", lambda d, r, b, a, what: real(d, r + 1.0, b, a, what))
    news = after.news(before, "y")
    assert not news.available
    assert "unavailable" in news.note and "not the change in the nowcast" in news.note
    assert np.isnan(news.revisions) and news.details["impact"].isna().all() and news.by_series.isna().all()
    assert news.before == pytest.approx(good.before) and news.after == pytest.approx(good.after)
    assert len(news.details) == 1 and news.details["observed"].notna().all()  # the figure is still listed
    notes = " ".join(news.summary().notes)
    assert "breakdown unavailable" in notes and news.note in notes and "nan" not in notes.split("unavailable for")[0]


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


@pytest.fixture
def app():
    import os

    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _workbook(news, path, tab):
    """The news exported from the Report panel's outline: its default views (``tab`` None) or one tab; each sheet's
    rows, and the cautions at the top of Contents."""
    import json

    from openpyxl import load_workbook

    from pymetrix.commands import Session
    from pymetrix.commands.report import ExportReport

    s = Session()
    s.objects["news"] = news
    outline = [{"kind": "item", "source": "news", "tab": tab, "caption": "news"}]
    s.run(ExportReport("", path=str(path), date="2026-12-09", provenance=False, use_outline=True, outline=json.dumps(outline)))
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = {ws.title: list(ws.values) for ws in book.worksheets}
    finally:
        book.close()
    return sheets, [str(r[0]) for r in sheets["Contents"] if r and str(r[0]).startswith("Caution:")]


def _impacts(sheets):
    """The impact column of the sheet that has one, for the series' rows."""
    for rows in sheets.values():
        for i, row in enumerate(rows):
            if row and "impact" in row:
                col = row.index("impact")
                return [r[col] for r in rows[i + 1:] if r and r[0] in ("x", "z")]
    raise AssertionError("no impact column")


def test_an_unavailable_breakdown_is_said_on_every_tab_and_in_every_export(release_and_revision, monkeypatch, app, tmp_path):
    import pymetrix.nowcast as nowcast
    from pymetrix.metadata import result_cautions
    from pymetrix.ui.qt import object_view

    pytest.importorskip("openpyxl")  # the workbooks

    q, old, updated, before, after = release_and_revision
    clean = after.news(before, "y")
    real = nowcast._reconciled
    monkeypatch.setattr(nowcast, "_reconciled", lambda d, r, b, a, what: real(d, r + 1.0, b, a, what))  # off by one
    news = after.news(before, "y")
    assert not news.available and result_cautions(news) == (news.note,)
    assert result_cautions(clean) == ()

    view = object_view(news, name="news")
    for title in ("News", "By series"):
        assert view.select(title)
        assert view.banner.isVisibleTo(view) and news.note in view.banner.toolTip()
    assert view.tables["By series"]["impact"].isna().all()  # blank, never zero
    control = object_view(clean, name="clean")
    assert control.select("By series") and not control.banner.isVisibleTo(control) and not control.banner.text()
    view.deleteLater()
    control.deleteLater()

    for tab in (None, "By series"):  # the default views, and By series alone
        sheets, cautions = _workbook(news, tmp_path / f"{tab or 'default'}.xlsx", tab)
        assert cautions == [f"Caution: news: {news.note}"]
        impacts = _impacts(sheets)
        assert impacts and all(v is None for v in impacts)  # blank cells, not zeros
        sheets, cautions = _workbook(clean, tmp_path / f"clean-{tab or 'default'}.xlsx", tab)
        assert cautions == [] and all(v is not None for v in _impacts(sheets))
