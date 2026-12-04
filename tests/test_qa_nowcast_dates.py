"""The dates behind a nowcast, from the independent QA review of 0.1.0a23 (two-release GDP nowcast).

Two findings. The as-of cut-off disappeared from standalone results: ``m.as_of("2025-02-15")`` gave a dataset whose
Overview showed the index through March with no word of the February cut-off, and the default HTML report of the
nowcasts and the news held neither cut-off date. And the ragged edge could report the wrong release date: with a
custom release calendar the February figure was released on 17 March, but ``ragged_edge()`` said 28 February, the
period's end under the fallback lag rule. The fixtures are the review's (its controlled calendar, and the nowcast how-to's
dynamic factor model on 15 February and 15 April 2025).
"""

from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, ReleaseCalendar, Report
from pymetrix.commands import DataAsOf, RaggedEdge, Session, load_project, save_project
from pymetrix.views import dataset_overview

DAYS = ("2025-02-15", "2025-04-15")

NOWCAST_SCRIPT = '''from pymetrix import Dataset, DynamicFactor
q = Dataset.example('sample_macro').derive(gy='400*dlog(y)')
m = Dataset.example('sample_monthly').derive(gr='1200*dlog(retail)', gip='1200*dlog(ip)', gemp='1200*dlog(emp)')
feb = m.as_of('2025-02-15')
apr = m.as_of('2025-04-15')
blocks = {'gr': ['Global', 'Real'], 'gip': ['Global', 'Real'], 'gemp': ['Global', 'Real'],
          'pmi': ['Global', 'Soft'], 'gy': ['Global', 'Real']}
dfm = DynamicFactor(monthly=['gr', 'gip', 'gemp', 'pmi'], quarterly=['gy'], factors=blocks).fit(q, feb)
april = dfm.update(q, apr)
news = april.news(dfm, 'gy', '2025Q1')
feb_density = dfm.nowcast_density('gy', through='2025Q1')
april_density = april.nowcast_density('gy', through='2025Q1')
'''


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.skip = [], False

    def handle_starttag(self, tag, attrs):
        self.skip = tag in ("style", "script")

    def handle_endtag(self, tag):
        self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def _html_text(path):
    parser = _Text()
    parser.feed(path.read_text(encoding="utf-8"))
    return " ".join(parser.parts)


# -- the review's controlled fixture: a calendar releasing February on 17 March ------------------------------------------


@pytest.fixture
def three_months():
    index = pd.period_range("2025-01", "2025-03", freq="M", name="time")
    data = Dataset.from_frame(pd.DataFrame({"activity": [1.0, 2.0, 1_000_000.0]}, index=index))
    calendar = ReleaseCalendar.from_table(pd.DataFrame({"series": ["activity"] * 3, "period": index.astype(str),
                                                        "date": ["2025-02-14", "2025-03-17", "2025-04-18"]}))
    return data, calendar


def test_ragged_edge_dates_the_last_value_by_the_calendar_that_masked_it(three_months):
    data, calendar = three_months
    known = data.as_of("2025-04-15", calendar=calendar)
    np.testing.assert_array_equal(known["activity"], [1.0, 2.0, np.nan])  # March is out on 18 April: masked
    row = known.ragged_edge("2025-04-15").to_frame().loc["activity"]
    assert row["last observation"] == "2025-02"
    assert row["published"] == "2025-03-17"  # was 2025-02-28: the period's end, the fallback lag rule
    assert row["release date from"] == "release calendar"
    # the calendar given to the diagnostic directly, on data not masked by it
    row = data.ragged_edge(calendar=calendar).to_frame().loc["activity"]
    assert (row["last observation"], row["published"], row["release date from"]) == ("2025-03", "2025-04-18", "release calendar")
    # without a calendar the day is worked out from the lag, and labelled an estimate
    table = data.ragged_edge()
    assert table.to_frame().loc["activity", "release date from"] == "estimated: period end + 0 days"
    assert any("estimate" in n for n in table.notes)


def test_the_review_fixture_calendar_and_ragged_edge_agree():
    """The review's controlled series: monthly x from 2013, January revised by +0.75 on 17 March."""
    rng = np.random.default_rng(42)
    months = pd.period_range("2013-01", "2025-03", freq="M", name="time")
    x = pd.Series(rng.normal(size=len(months)), index=months, name="x")
    calendar = ReleaseCalendar.from_table(pd.DataFrame({"series": ["x"] * 3, "period": ["2025-01", "2025-02", "2025-03"],
                                                        "date": ["2025-02-14", "2025-03-17", "2025-04-18"]}))
    later = x.copy()
    later.loc["2025-01"] += 0.75
    known = Dataset.from_frame(later.to_frame()).as_of(DAYS[1], calendar=calendar)
    assert known["x"].last_valid_index() == pd.Period("2025-02", "M") and np.isnan(known["x"].loc["2025-03"])
    row = known.ragged_edge(DAYS[1]).to_frame().loc["x"]
    assert pd.Timestamp(row["published"]) == calendar.release_date("x", "2025-02") == pd.Timestamp("2025-03-17")
    # masking on 15 February keeps the later January revision: recorded as a mask, not a historical vintage
    feb = Dataset.from_frame(later.to_frame()).as_of(DAYS[0], calendar=calendar)
    assert feb["x"].loc["2025-01"] == pytest.approx(x.loc["2025-01"] + 0.75)
    request = feb.meta.vintage
    assert request["policy"] == "masked" and request["date"] == DAYS[0] and request["release_dates"] == "release calendar"
    overview = dataset_overview(feb, "feb").to_frame()
    text = str(overview.loc["data as of", "value"])
    assert DAYS[0] in text and "unpublished observations masked" in text and "not a historical vintage" in text


# -- the how-to's two-release nowcast: the cut-offs in the window and the report -----------------------------------------


@pytest.fixture(scope="module")
def nowcast(tmp_path_factory):
    session = Session()
    session.run_code(NOWCAST_SCRIPT)
    path = save_project(session, tmp_path_factory.mktemp("nowcast") / "nowcast.pymx")
    reopened = load_project(path, trust=True)
    if "news" not in reopened.objects:
        reopened.compute()
    return reopened


def test_the_masked_data_and_results_record_the_cut_off(nowcast):
    feb = nowcast["feb"]
    assert feb.frame.index[-1] == pd.Period("2025-03", "M")  # the index runs on: the cut-off must be said
    assert feb.meta.vintage["date"] == DAYS[0] and feb.meta.vintage["release_dates"] == "publication lags"
    assert "2025-02-15" in str(dataset_overview(feb, "feb").to_frame().loc["data as of", "value"])
    for name, day in (("feb_density", DAYS[0]), ("april_density", DAYS[1]), ("dfm", DAYS[0]), ("april", DAYS[1])):
        assert nowcast[name].provenance.vintage_request["date"] == day, name
    notes = " ".join(nowcast["news"].summary().notes)
    assert "2025Q1" in notes and DAYS[0] in notes and DAYS[1] in notes
    density = " ".join(nowcast["feb_density"].summary().notes)
    assert "2025Q1" in density and DAYS[0] in density


def test_the_report_identifies_both_as_of_dates(nowcast, tmp_path):
    report = Report("GDP nowcast handoff")
    for name in ("feb_density", "april_density", "news"):
        report.add(nowcast[name])
    text = _html_text(report.save(tmp_path / "nowcast.html"))
    missing = [day for day in DAYS if day not in text]
    assert not missing, f"the report omits the as-of dates {missing}"
    assert "2025Q1" in text and "unpublished observations masked" in text
    appendix = report._appendix()
    assert appendix.columns[-1] == "data as of" and all(DAYS[0] in r[-1] or DAYS[1] in r[-1] for r in appendix.rows)
    pytest.importorskip("openpyxl")
    from openpyxl import load_workbook

    book = load_workbook(report.save(tmp_path / "nowcast.xlsx"))
    cells = " ".join(str(c.value) for ws in book.worksheets for row in ws.iter_rows() for c in row if c.value is not None)
    assert all(day in cells for day in DAYS)


def test_the_word_report_identifies_both_as_of_dates(nowcast, tmp_path):
    docx = pytest.importorskip("docx")
    report = Report("GDP nowcast handoff").add(nowcast["news"])
    doc = docx.Document(str(report.save(tmp_path / "nowcast.docx")))
    text = " ".join([p.text for p in doc.paragraphs] + [c.text for t in doc.tables for row in t.rows for c in row.cells])
    assert all(day in text for day in DAYS)


# -- the dialogs: a calendar beside the cut-off ---------------------------------------------------------------------------


def test_the_cut_off_and_ragged_edge_dialogs_take_a_calendar(three_months, tmp_path):
    data, calendar = three_months
    s = Session()
    s.objects.update(data=data, cal=calendar)
    s.run(DataAsOf("2025-04-15", data="data", calendar="cal"))
    np.testing.assert_array_equal(s["known"]["activity"], [1.0, 2.0, np.nan])
    assert "known = data.as_of('2025-04-15', calendar=cal)" in s.script()
    s.run(RaggedEdge(data="known", when="2025-04-15"))
    assert s["edge"].to_frame().loc["activity", "published"] == "2025-03-17"
    s.run(RaggedEdge(data="data", calendar="cal", name="edge_all"))
    assert s["edge_all"].to_frame().loc["activity", "published"] == "2025-04-18"
    assert "edge_all = data.ragged_edge(calendar=cal)" in s.script()
    assert DataAsOf("2025-04-15", data="data", calendar="nothing").validate(s) == ["no object named 'nothing'"]
    assert DataAsOf("2025-04-15", data="data", calendar="data").validate(s) == ["data is not a release calendar"]
    # without a calendar the steps are written as before
    assert "calendar" not in DataAsOf("2025-04-15", data="data").to_code()
    help_text = DataAsOf.__doc__ + str(DataAsOf.__dataclass_fields__["when"].type)
    assert "Mask unpublished observations" in help_text and "Use historical vintage" in help_text
