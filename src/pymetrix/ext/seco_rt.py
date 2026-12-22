"""Switzerland's real-time data, from SECO's real-time database: seco-rt://.

    Dataset.read("seco-rt://GDP")                       # Swiss real GDP as last published
    Dataset.read("seco-rt://GDP?vintage=2009-06-30")    # the vintage in force that day
    read_vintages("seco-rt://UR_SA")                    # every vintage of the unemployment rate (pymetrix.vintages)

The State Secretariat for Economic Affairs (SECO), which compiles Switzerland's quarterly national accounts, keeps a
real-time data set: every vintage, quarterly since 2000Q2, of GDP and its expenditure components, the GDP deflator,
consumer prices, interest rates, employment and unemployment, and the foreign GDP that SECO uses (the United States,
the euro area, Japan and a weighted proxy of the three). It is the updated data set of Indergand and Leist (2014), "A
Real-Time Data Set for Switzerland", Swiss Journal of Economics and Statistics 150(4), 331-352. SECO publishes it as
one workbook (``realtime-database.xlsx``, linked from ``PAGE``), a sheet per variable (``VARIABLES``), a column per
vintage, named by the quarter it was published (2009q2) with, where SECO has it, the day: the national accounts'
publication day, the day other variables were extracted. A vintage is dated that day, or, without one, its quarter's
last day, the first day it is sure to have been out.

All variables are quarterly (monthly ones as quarterly averages). The values are as SECO gives them, with its units:
the national accounts in millions of francs, real, seasonally adjusted (and calendar adjusted from the vintage of
2014Q3), rates in percentage points. No key is needed. The data are SECO's, reused with attribution under the
Swiss federal administration's terms (``TERMS``); each series' ``source`` gives it. The workbook is read with
openpyxl (``pymetrix[excel]``).
"""

from __future__ import annotations

import io
import re
import time
import urllib.parse
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import NotFoundError, SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Variable, Vintage

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["PAGE", "TERMS", "VARIABLES", "WORKBOOK", "address", "parse_sheet", "read_seco_rt", "vintages_table",
           "workbook_url"]

SITE = "https://www.seco.admin.ch"
PAGE = SITE + "/en/further-information-gdp"  # links the workbook; its address changes when SECO updates it
WORKBOOK = SITE + "/dam/en/sd-web/MPCPHCXIDH6N/realtime-database.xlsx"  # the last address seen, used if the page has none
SOURCE = "SECO, real-time database (Indergand and Leist, 2014, updated)"
TERMS = ("SECO data, reused with attribution under the terms of use of the Swiss federal administration "
         "(www.admin.ch/gov/en/start/terms-and-conditions.html); attribute the source: SECO, real-time database.")
VARIABLES = {  # SECO's sheets, as SECO names their variables
    "GDP": "Gross domestic product",
    "GDP_CSSA": "Gross domestic product, sport event adjusted",
    "CONS_PRIV": "Private consumption",
    "CONS_GOV": "Government consumption",
    "INV_GFCF": "Gross fixed investment",
    "INV_CONSTR": "Investment in construction",
    "INV_FIXED": "Investment in equipment",
    "EXP": "Exports",
    "IMP": "Imports",
    "EXP_EX_V": "Exports without valuables",
    "IMP_EX_V": "Imports without valuables",
    "GDP_D": "GDP deflator",
    "CPI_NSA": "Consumer price index, not seasonally adjusted",
    "CPI_SA": "Consumer price index, seasonally adjusted",
    "I": "Nominal interest rate (3-month LIBOR)",
    "RR": "Real interest rate",
    "EMPL_NSA": "Employment (full-time equivalents), not seasonally adjusted",
    "EMPL_SA": "Employment (full-time equivalents), seasonally adjusted",
    "RU_NSA": "Registered unemployed, not seasonally adjusted",
    "RU_SA": "Registered unemployed, seasonally adjusted",
    "UR_NSA": "Unemployment rate, not seasonally adjusted",
    "UR_SA": "Unemployment rate, seasonally adjusted",
    "GDP_F": "Foreign GDP proxy (euro area, United States and Japan)",
    "GDP_US": "United States GDP",
    "GDP_EA": "Euro area GDP",
    "GDP_JP": "Japan GDP",
}
REUSE_SECONDS = 600  # the workbook fetched is used again for this long (variables read in turn share it)
_RECENT: dict[str, tuple[float, bytes]] = {}
_LINK = re.compile(r'href="((?:https://www\.seco\.admin\.ch)?/dam/[^"]*realtime-database\.xlsx)"', re.I)
_DATES_ROW, _LABELS_ROW = 10, 11  # the release days and the vintages' quarters (1-based rows of each sheet)


def address(source: str) -> tuple[str, dict[str, str]]:
    """``seco-rt://GDP?vintage=2009-06-30`` -> ("GDP", {"vintage": "2009-06-30"}): one of ``VARIABLES``."""
    parts = urllib.parse.urlsplit(str(source))
    if parts.scheme.lower() != "seco-rt":
        raise SpecificationError(f"{source!r} is not a seco-rt:// address")
    name = (parts.netloc + parts.path).strip("/").strip().upper()
    if name not in VARIABLES:
        raise SpecificationError(f"give one variable of SECO's real-time database, e.g. seco-rt://GDP: one of "
                                 f"{', '.join(VARIABLES)}")
    return name, dict(urllib.parse.parse_qsl(parts.query))


def download(url: str) -> bytes:
    """A file of SECO's site (through the connectors' one fetch, which tests replace with recorded files)."""
    from . import connectors as transport

    return transport._get(url)


def workbook_url(page: bytes | None) -> str:
    """The workbook's address from SECO's page (``PAGE``), or ``WORKBOOK`` if the page links none."""
    found = _LINK.search(page.decode("utf-8", "replace")) if page else None
    if not found:
        return WORKBOOK
    link = found.group(1)
    return link if link.startswith("http") else SITE + link


def fetch_workbook(fresh: bool = False) -> tuple[bytes, str]:
    """The workbook and its address, fetched once for ``REUSE_SECONDS`` (variables read in turn share it);
    ``fresh`` fetches it again."""
    now = time.monotonic()
    for old in [u for u, (t, _) in _RECENT.items() if now - t > REUSE_SECONDS or fresh]:
        del _RECENT[old]
    if not _RECENT:
        url = workbook_url(download(PAGE))
        _RECENT[url] = (now, download(url))
    url, (_t, content) = next(iter(_RECENT.items()))
    return content, url


def _quarter(value: Any) -> pd.Period | None:
    match = re.fullmatch(r"(\d{4})\s*[qQ]([1-4])", str(value or "").strip())
    return pd.Period(f"{match.group(1)}Q{match.group(2)}", freq="Q") if match else None


def _day(value: Any) -> pd.Timestamp | None:
    if isinstance(value, datetime):
        return pd.Timestamp(value).normalize()
    try:
        return pd.Timestamp(str(value).strip()).normalize() if value not in (None, "") else None
    except ValueError:
        return None


def parse_sheet(content: bytes, name: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """A variable's sheet as observations {"vintage" (its day), "period", "value"}, and its description
    ({"title", "units"}, the sheet's first two lines). A vintage without a day is dated its quarter's last day; of
    two vintages dated the same day, the later is kept."""
    from .philly import _check_workbook

    _check_workbook(content, name, what="SECO's real-time workbook")
    try:
        import openpyxl
    except ImportError as exc:  # pragma: no cover - the extra is installed in CI
        raise ImportError("Reading SECO's real-time database needs openpyxl: pip install 'pymetrix[excel]'") from exc
    book = openpyxl.load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    try:
        sheet = next((ws for ws in book.worksheets if ws.title.strip().upper() == name), None)
        if sheet is None:
            raise NotFoundError(f"SECO's real-time workbook has no sheet {name.lower()} "
                                f"(its sheets: {', '.join(book.sheetnames)})")
        sheet.reset_dimensions()  # the sheets declare no size: read every row there is
        rows = [tuple(r) for r in sheet.iter_rows(values_only=True)]
    finally:
        book.close()
    if len(rows) <= _LABELS_ROW:
        raise SpecificationError(f"SECO's sheet {name.lower()} has no vintages (rows: {len(rows)})")
    cell = lambda r, c: rows[r][c] if c < len(rows[r]) else None  # noqa: E731 - rows are ragged
    title, units = (str(cell(i, 0) or "").strip() for i in (0, 1))
    dates, labels = _DATES_ROW - 1, _LABELS_ROW - 1
    columns: dict[pd.Timestamp, int] = {}
    for j in range(1, len(rows[labels])):
        quarter = _quarter(cell(labels, j))
        if quarter is None:
            continue
        day = _day(cell(dates, j)) or quarter.end_time.normalize()
        columns[day] = j  # the later column wins a shared day
    if not columns:
        raise SpecificationError(f"SECO's sheet {name.lower()} names no vintages in row {_LABELS_ROW} (e.g. 2009q2)")
    out: list[dict[str, Any]] = []
    for row in rows[labels + 1:]:
        when = _day(row[0] if row else None)
        if when is None:
            continue
        period = str(pd.Period(when, freq="Q"))
        for day, j in columns.items():
            value = row[j] if j < len(row) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
                out.append({"vintage": str(day.date()), "period": period, "value": float(value)})
    if not out:
        raise NotFoundError(f"SECO's sheet {name.lower()} holds no values")
    return out, {"title": title, "units": units}


def vintages_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """A row per quarter, a column per vintage (its day), each the series as published then."""
    periods = pd.PeriodIndex(sorted({pd.Period(r["period"], freq="Q") for r in rows}), freq="Q")
    row_of = {str(p): i for i, p in enumerate(periods)}
    days = sorted({str(r["vintage"]) for r in rows})
    col_of = {d: j for j, d in enumerate(days)}
    grid = np.full((len(periods), len(days)), np.nan)
    for r in rows:
        grid[row_of[str(r["period"])], col_of[str(r["vintage"])]] = float(r["value"])
    return pd.DataFrame(grid, index=periods, columns=pd.DatetimeIndex(days))


def units(info: dict[str, str]) -> str:
    """SECO's units in words: "Mio. CHF, real, seasonally adjusted" -> "millions of CHF, real, seasonally adjusted"."""
    return re.sub(r"^Mio\.\s*", "millions of ", info.get("units", "")).strip()


def read_seco_rt(source: str, **kw: Any) -> Dataset:
    """``seco-rt://GDP``: SECO's latest vintage of a variable; ``?vintage=2009-06-30`` (or ``vintage=``) the vintage
    in force that day; ``start=`` and ``end=`` keep the periods between them."""
    from .connectors import _dataset, _now

    name, query = address(source)
    asked = [v for v in (query.get("vintage"), kw.get("vintage")) if v not in (None, "", "latest")]
    if len({str(pd.Timestamp(str(v)).date()) for v in asked}) > 1:
        raise SpecificationError(f"two different vintages asked for: {asked[0]} in the address and {asked[1]} as vintage=; give one of them")
    content, _url = fetch_workbook()
    rows, info = parse_sheet(content, name)
    frame = vintages_table(rows)
    if asked:
        day = pd.Timestamp(str(asked[0])).normalize()
        live = [c for c in frame.columns if c <= day]
        if not live:
            raise SpecificationError(f"SECO's first vintage of {name} is dated {frame.columns[0].date()}, after {day.date()}")
        column = live[-1]
    else:
        column = frame.columns[-1]
    series = frame[column].dropna()
    ident = name.lower()
    note = f"vintage of {column.date()}" + ("" if asked else ", the latest")
    var = Variable(ident, label=f"{VARIABLES[name]} ({info['title']})" if info.get("title") else VARIABLES[name],
                   units=units(info), source=f"{SOURCE}: {ident} ({note}). {TERMS}", source_key=ident,
                   vintage=Vintage(column.date(), retrieved=datetime.now()), retrieved=_now(),
                   extra={"seco_vintage": str(column.date())})
    request = {"policy": "as_of", "date": str(column.date())} if asked else None
    data = _dataset(pd.DataFrame({ident: series}), {ident: var}, f"SECO real-time database: {ident} ({column.date()})",
                    vintage=request, license=TERMS)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


register_reader("seco-rt", read_seco_rt, Connector("SECO real-time database (Switzerland, vintages since 2000)",
                                                   "one variable, e.g. GDP, CPI_NSA, UR_SA (vintage=2009-06-30 for one "
                                                   "vintage)", "start", "end", vintage=True))
