"""SECO's real-time database for Switzerland (seco-rt://): the workbook found from SECO's page, a sheet's columns
turned into vintages (dated the day SECO gives, or the quarter's last day), read_vintages' table shaped as ALFRED's,
the cache, and one vintage through Dataset.read. Never the network: the answers are SECO's, recorded on 21 December
2026 (the workbook of 18 June 2026), the workbook cut to its info sheet and two variables, gdp and ur_sa, each with
four vintages and four quarters, the page to its link."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, connectors
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import seco_rt
from pymetrix.vintages import VintageError, clear_vintage_cache, read_vintages, vintage_cache_info

openpyxl = pytest.importorskip("openpyxl")  # the workbook is read with it (pymetrix[excel])

FIX = Path(__file__).parent / "fixtures" / "connectors"
BOOK = (FIX / "seco_rt.xlsx").read_bytes()
PAGE = (FIX / "seco_rt_page.html").read_bytes()
ANSWERS = {seco_rt.PAGE: PAGE, seco_rt.WORKBOOK: BOOK}


@pytest.fixture()
def seco(monkeypatch, tmp_path):
    """SECO's answers from the recorded files; the URLs asked for."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []

    def fake(url: str, headers=None) -> bytes:
        asked.append(url)
        if url in ANSWERS:
            return ANSWERS[url]
        raise ConnectionError(f"HTTP 404 Not Found ({url})")

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    seco_rt._RECENT.clear()  # no workbook kept from another test
    yield asked
    seco_rt._RECENT.clear()
    connectors.configure_cache(enabled=True)


def _cell(frame, period, day):
    return frame.loc[pd.Period(period), pd.Timestamp(day)]


def _table(name):
    rows, info = seco_rt.parse_sheet(BOOK, name)
    return seco_rt.vintages_table(rows), info


# -- the workbook's vintages ---------------------------------------------------------------------------------------------

def test_each_column_is_a_vintage_dated_the_day_seco_published_it():
    table, info = _table("GDP")
    assert info == {"title": "Switzerland, QNA: Gross Domestic Product", "units": "Mio. CHF, real, seasonally adjusted"}
    assert list(table.index.astype(str)) == ["1980Q1", "2008Q4", "2009Q1", "2026Q1"]
    assert list(table.columns.strftime("%Y-%m-%d")) == ["2009-03-03", "2009-06-02", "2009-09-01", "2026-06-01"]
    assert round(_cell(table, "2008Q4", "2009-03-03"), 3) == 121796.938 and round(_cell(table, "2008Q4", "2009-06-02"), 3) == 121431.899
    assert np.isnan(_cell(table, "2009Q1", "2009-03-03")) and round(_cell(table, "2009Q1", "2009-06-02"), 3) == 120448.677
    assert round(_cell(table, "2026Q1", "2026-06-01"), 3) == 203544.329


def test_a_vintage_without_a_day_is_dated_its_quarters_last():
    table, info = _table("UR_SA")  # 2002q4 and 2009q2 have no day in SECO's row of days
    assert list(table.columns.strftime("%Y-%m-%d")) == ["2002-12-31", "2009-06-30", "2015-03-27", "2026-06-15"]
    assert round(_cell(table, "2009Q1", "2009-06-30"), 4) == 3.0728 and round(_cell(table, "2002Q3", "2002-12-31"), 4) == 2.9859
    assert seco_rt.units(info) == "Percentage points, seasonally adjusted"


def test_the_workbook_is_found_from_secos_page():
    moved = PAGE.replace(b"MPCPHCXIDH6N", b"NEWADDRESS01")
    assert seco_rt.workbook_url(moved) == "https://www.seco.admin.ch/dam/en/sd-web/NEWADDRESS01/realtime-database.xlsx"
    assert seco_rt.workbook_url(b'<a href="/dam/de/x/realtime-database.xlsx">') == "https://www.seco.admin.ch/dam/de/x/realtime-database.xlsx"
    assert seco_rt.workbook_url(b"<html>moved</html>") == seco_rt.WORKBOOK  # the last address seen


def test_a_sheet_that_is_not_there_or_not_a_workbook():
    with pytest.raises(NotFoundError, match=r"no sheet cpi_nsa \(its sheets: info, gdp, ur_sa\)"):
        seco_rt.parse_sheet(BOOK, "CPI_NSA")
    with pytest.raises(SpecificationError, match="not an xlsx workbook"):
        seco_rt.parse_sheet(b"<html>", "GDP")
    empty = openpyxl.Workbook()
    empty.active.title = "gdp"
    empty.active["A1"] = "Switzerland, QNA: Gross Domestic Product"
    buffer = io.BytesIO()
    empty.save(buffer)
    with pytest.raises(SpecificationError, match="has no vintages"):
        seco_rt.parse_sheet(buffer.getvalue(), "GDP")


@pytest.mark.parametrize("given, name", [("seco-rt://gdp", "GDP"), ("seco-rt://UR_SA/", "UR_SA"),
                                         ("seco-rt://cpi_nsa?vintage=2009-06-30", "CPI_NSA")])
def test_an_address_names_one_variable(given, name):
    assert seco_rt.address(given)[0] == name


@pytest.mark.parametrize("given", ["seco-rt://", "seco-rt://GDP,CPI_NSA", "seco-rt://info", "snb://GDP"])
def test_an_address_that_is_not_one_variable_is_refused(given):
    with pytest.raises(SpecificationError):
        seco_rt.address(given)


# -- read_vintages ------------------------------------------------------------------------------------------------------

def test_read_vintages_gives_every_vintage_as_alfreds_table(seco):
    table = read_vintages("seco-rt://GDP")
    pd.testing.assert_frame_equal(table.values, read_vintages("seco-rt://GDP", cache=False).values)
    assert table.variable == "gdp" and table.units == "millions of CHF, real, seasonally adjusted" and "SECO" in table.license
    assert "every vintage, 2009-03-03 to 2026-06-01" in table.source
    assert round(table.first_release()[pd.Period("2009Q1")], 3) == 120448.677
    assert round(table.as_of("2009-06-01")[pd.Period("2008Q4")], 3) == 121796.938
    assert round(table.as_of("2009-06-02")[pd.Period("2008Q4")], 3) == 121431.899


def test_chosen_days_and_periods(seco):
    table = read_vintages("seco-rt://UR_SA", vintages=["2009-07-15", "2001-01-01"], start="2009Q1", end="2009Q1")
    assert list(table.values.columns) == [pd.Timestamp("2001-01-01"), pd.Timestamp("2009-07-15")]
    assert table.values.iloc[:, 0].isna().all() and "vintages in force on" in table.source
    assert round(table.values.iloc[0, 1], 4) == 3.0728


def test_variables_read_in_turn_share_the_workbook_and_the_cache_keeps_each_for_a_day(seco):
    tables = read_vintages(["seco-rt://GDP", "seco-rt://UR_SA"])
    assert list(tables) == ["gdp", "ur_sa"] and seco == [seco_rt.PAGE, seco_rt.WORKBOOK]
    again = read_vintages("seco-rt://GDP", vintages=["2009-06-30"])
    assert len(seco) == 2 and "cached copy of SECO's workbook" in again.cached and again.units == tables["gdp"].units
    info = vintage_cache_info()
    assert sorted(info["series"]) == ["seco-rt://GDP", "seco-rt://UR_SA"]
    read_vintages("seco-rt://GDP", refresh=True)  # asked afresh: the page and the workbook too
    assert seco[2:] == [seco_rt.PAGE, seco_rt.WORKBOOK]
    assert clear_vintage_cache(series="seco-rt://GDP") == 1


def test_seco_not_answering_or_without_the_variable_is_a_vintage_error(seco, monkeypatch):
    with pytest.raises(VintageError, match="no sheet cpi_nsa"):
        read_vintages("seco-rt://CPI_NSA", cache=False)
    seco_rt._RECENT.clear()
    answers_down = {seco_rt.PAGE: PAGE}
    from pymetrix.ext import connectors as ext

    def down(url, headers=None):
        if url in answers_down:
            return answers_down[url]
        raise ConnectionError(f"HTTP 503 Service Unavailable ({url})")

    monkeypatch.setattr(ext, "_get", down)
    with pytest.raises(VintageError, match="could not be read for GDP: HTTP 503"):
        read_vintages("seco-rt://GDP", cache=False)


# -- Dataset.read ---------------------------------------------------------------------------------------------------------

def test_dataset_read_gives_the_latest_vintage_or_the_one_in_force_on_a_day(seco):
    latest = Dataset.read("seco-rt://GDP")
    var = latest.variables["gdp"]
    assert var.label == "Gross domestic product (Switzerland, QNA: Gross Domestic Product)"
    assert var.units == "millions of CHF, real, seasonally adjusted" and var.extra["seco_vintage"] == "2026-06-01"
    assert "the latest" in var.source and "SECO" in latest.meta.license
    assert var.source.endswith(latest.meta.license)
    then = Dataset.read("seco-rt://GDP?vintage=2009-07-01")
    tvar = then.variables["gdp"]
    assert str(tvar.vintage.released) == "2009-06-02" and then.meta.vintage == {"policy": "as_of", "date": "2009-06-02"}
    assert then.frame["gdp"].dropna().index.astype(str).tolist() == ["1980Q1", "2008Q4", "2009Q1"]
    same = Dataset.read("seco-rt://GDP", vintage="2009-07-01")
    pd.testing.assert_frame_equal(then.frame, same.frame)


def test_a_day_before_the_first_vintage_or_two_days_are_refused(seco):
    with pytest.raises(SpecificationError, match="first vintage of GDP is dated 2009-03-03"):
        Dataset.read("seco-rt://GDP?vintage=2009-01-01")
    with pytest.raises(SpecificationError, match="two different vintages"):
        Dataset.read("seco-rt://GDP?vintage=2009-06-30", vintage="2010-01-01")
