"""Build the fixtures of the multivariate filter's check 5 (docs/design/multivariate-filter.md, section 9, check 5;
section 16): real GDP's vintages, and the latest CPI and unemployment rate, for the United States (ALFRED) and the euro
area (the ECB), in ``packages/pymetrix-macro/tests/fixtures/real_time``. Run from the repository's root:

    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py us          # ALFRED's public download, no key
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py ea          # the ECB's data API, no key
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py ea --dry-run   # the requests, fetching nothing
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py synthetic   # stand-ins, offline: overwrites the real ones
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py report      # check 5's tables from the fixtures

The tests read only the committed files, so they run offline. ``us --fred-key`` uses ALFRED's API through
``read_vintages`` instead of the public download; **the FRED API key is then read from the environment
(``FRED_API_KEY``) and never written anywhere**: not in this file, the fixtures, their ``meta.json`` or the output.
Both sources are asked politely: a pause between requests, as few requests as the services allow.

Each country's files are:

- ``<country>_gdp.csv``: a vintage table of real GDP (a row per quarter, a column per vintage date, as
  ``pymetrix.vintages.VintageTable.values``), thinned to the vintages a real-time study reads: for each quarter, the
  first vintage that has it (the day its figure first came out), and the latest vintage;
- ``<country>_latest.csv``: the latest quarterly CPI (an index) and unemployment rate (percent), not vintaged;
- an entry in ``meta.json``: where the data came from, when, which series, the study's first end, and whether they are
  synthetic.

**United States** (ALFRED's graph download, ``alfredgraph.csv?id=...&vintage_date=...``, as
``scripts/make_benes_us.py``): every vintage of GDPC1 (real GDP, chained dollars, SAAR) from 1995, twelve a request,
the dates read from ALFRED's download page; CPIAUCSL (the CPI, all urban consumers, SA) and UNRATE (the civilian
unemployment rate, SA), latest, monthly series averaged to quarters.

**Euro area** (the ECB's data API, ``format=csvdata``): real GDP's vintages from the ECB's Real-Time Database
(``RTD``, every version of the series with ``includeHistory=true``; its vintages start in January 2001, with data from
1995Q1, so the euro area's study starts with 2000Q4, the first quarter published after that), the HICP (2025 = 100)
and the unemployment rate (the euro area's changing composition), latest. The keys are in ``ECB_KEYS``.

**Synthetic** (``synthetic``): stand-ins of the same shape, made here with fixed seeds, for trying the study offline.
They are simulated, not anyone's data, and ``meta.json`` says so (``"synthetic": true``); the report labels results
from them as synthetic. The committed fixtures are the real data.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "real_time"
FIRST_END = "1995Q1"  # the first end period of the study (section 9, check 5: the 1990s onward)
HISTORY_START = "1965Q1"  # the first period kept in each vintage

ECB_API = "https://data-api.ecb.europa.eu/service/data"
ECB_KEYS = {  # checked against the service on 8 December 2026
    "gdp": ("RTD", "Q.S0.S.G_GDPM_TO_C.E"),
    "cpi": ("HICP", "M.U2.N.000000.4D0.INX"),  # 2025 = 100 (ICP's 2015 = 100 index stops in December 2025)
    "unrate": ("LFSI", "M.U2.S.UNEHRT.TOTAL0.15_74.T"),  # from 1995 (the fixed-composition I9 and I10 from 2000)
}
RTD_FIRST = 1995  # the first year of the Real-Time Database's GDP (its vintages start in 2001)


# -- shared -------------------------------------------------------------------------------------------------------------

def thin(values: pd.DataFrame) -> pd.DataFrame:
    """Keep, of a vintage table's columns, the first vintage that has each period and the latest vintage."""
    keep = set()
    for period, row in values.iterrows():
        seen = row.dropna()
        if len(seen):
            keep.add(seen.index[0])
    keep.add(values.columns[-1])
    return values[sorted(keep)]


def quarterly(monthly: pd.Series) -> pd.Series:
    """A monthly series averaged to quarters: complete quarters, and a quarter inside the sample with one month missing
    (the average of the other two: the US October 2025 CPI and unemployment rate were never published, the federal
    government being shut down); a last quarter not yet complete is left out."""
    s = monthly.dropna()
    s.index = pd.PeriodIndex(s.index, freq="M")
    q = s.groupby(s.index.asfreq("Q")).agg(["mean", "count"])
    last_complete = q.index[q["count"] == 3].max()
    return q.loc[(q["count"] == 3) | ((q["count"] == 2) & (q.index < last_complete)), "mean"]


def write(country: str, gdp: pd.DataFrame, latest: pd.DataFrame, meta: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gdp = gdp.loc[gdp.index >= pd.Period(HISTORY_START, freq="Q")]
    gdp = thin(gdp)
    gdp = gdp[[c for c in gdp.columns if c >= pd.Timestamp(_first_release_floor(gdp))]]
    frame = gdp.copy()
    frame.index = frame.index.astype(str)
    frame.columns = [str(pd.Timestamp(c).date()) for c in frame.columns]
    frame.round(3).to_csv(OUT / f"{country}_gdp.csv", index_label="period")
    latest = latest.loc[latest.index >= pd.Period(HISTORY_START, freq="Q")].copy()
    latest.index = latest.index.astype(str)
    latest.round(3).to_csv(OUT / f"{country}_latest.csv", index_label="period")
    path = OUT / "meta.json"
    allmeta = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    allmeta[country] = {**meta, "vintages kept": int(frame.shape[1]), "periods": [frame.index[0], frame.index[-1]]}
    path.write_text(json.dumps(allmeta, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {country}: {frame.shape[1]} vintages of {frame.shape[0]} quarters; latest {latest.shape}")


def _first_release_floor(gdp: pd.DataFrame) -> str:
    """The day before the first vintage the study needs: the one that first has FIRST_END (earlier ones are not read)."""
    row = gdp.loc[pd.Period(FIRST_END, freq="Q")].dropna()
    return str(row.index[0].date()) if len(row) else str(gdp.columns[0].date())


# -- the United States: ALFRED ------------------------------------------------------------------------------------------

ALFRED_GRAPH = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
ALFRED_DATES = "https://alfred.stlouisfed.org/series/downloaddata?seid={series}"
BATCH = 12  # vintages per request (a graph download returns at most 12 series)
PAUSE = 1.0  # seconds between requests


def _http(url: str, accept: str = "*/*") -> bytes:
    # urllib's own User-Agent: ALFRED closes the connection on some custom ones
    request = urllib.request.Request(url, headers={"Accept": accept})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _alfred_vintage_dates(series: str) -> list[str]:
    """Every vintage date ALFRED keeps of ``series``, from the choices of its public download page."""
    page = _http(ALFRED_DATES.format(series=series)).decode("utf-8", "replace")
    start = page.index('id="form_selected_vintage_dates"')
    block = page[start:page.index("</select>", start)]
    dates = sorted(set(re.findall(r'<option value="(\d{4}-\d{2}-\d{2})"', block)))
    if not dates:
        raise RuntimeError(f"no vintage dates found for {series} on ALFRED's download page")
    return dates


def _alfred_csv(series: str, vintages: list[str] | None = None) -> pd.DataFrame:
    """ALFRED's public graph download (no key): a column per vintage (the latest when ``vintages`` is None)."""
    query = {"id": series} if not vintages else {"id": ",".join([series] * len(vintages)),
                                                  "vintage_date": ",".join(vintages)}
    raw = _http(f"{ALFRED_GRAPH}?{urllib.parse.urlencode(query, safe=',')}", accept="text/csv")
    frame = pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True, na_values=".")
    if vintages:
        frame.columns = [pd.Timestamp(c.rsplit("_", 1)[1]) for c in frame.columns]
        if len(frame.columns) != len(vintages):
            raise RuntimeError(f"asked ALFRED for {len(vintages)} vintages of {series}, got {len(frame.columns)}")
    return frame.astype(float)


def _alfred_vintages(series: str, since: str) -> pd.DataFrame:
    """Every vintage of a quarterly ``series`` published on or after ``since``: a row per quarter, a column per vintage
    date, fetched ``BATCH`` vintages a request with a pause between requests."""
    dates = [d for d in _alfred_vintage_dates(series) if d >= since]
    parts = []
    for i in range(0, len(dates), BATCH):
        time.sleep(PAUSE)
        parts.append(_alfred_csv(series, dates[i:i + BATCH]))
        print(f"  {series}: vintages {dates[i]} to {dates[min(i + BATCH, len(dates)) - 1]}", file=sys.stderr)
    frame = pd.concat(parts, axis=1).sort_index(axis=1)
    frame.index = pd.PeriodIndex(frame.index, freq="Q")
    return frame


def us(use_key: bool = False) -> None:
    """GDPC1's vintages and the latest CPIAUCSL and UNRATE, by ALFRED's public download (no key), or with
    ``use_key`` through ``read_vintages`` and ``FRED_API_KEY`` (read from the environment, never written)."""
    since = "1995-01-01"  # the vintages before the first end's first release are not read
    if use_key:
        if not os.environ.get("FRED_API_KEY"):
            sys.exit("set FRED_API_KEY in the environment (a free key from FRED); it is read from there and never written")
        from pymetrix.vintages import read_vintages

        gdp = read_vintages("GDPC1").values
        gdp = gdp[[c for c in gdp.columns if c >= pd.Timestamp(since)]]
        cpi = read_vintages("CPIAUCSL").latest()
        unrate = read_vintages("UNRATE").latest()
        how, cpi_day, u_day = "ALFRED's API (read_vintages)", "latest", "latest"
    else:
        gdp = _alfred_vintages("GDPC1", since)
        time.sleep(PAUSE)
        cpi_frame = _alfred_csv("CPIAUCSL")
        time.sleep(PAUSE)
        u_frame = _alfred_csv("UNRATE")
        cpi, unrate = cpi_frame.iloc[:, 0], u_frame.iloc[:, 0]
        how = f"ALFRED's public graph download ({ALFRED_GRAPH}), no key"
        cpi_day, u_day = (str(pd.Timestamp(f.columns[0].rsplit("_", 1)[1]).date()) for f in (cpi_frame, u_frame))
    latest = pd.DataFrame({"cpi": quarterly(cpi), "unrate": quarterly(unrate)}).dropna()
    write("us", gdp, latest, {
        "synthetic": False, "source": "ALFRED, Federal Reserve Bank of St. Louis",
        "series": {"gdp": "GDPC1 (real GDP, billions of chained dollars, SAAR; every vintage from 1995)",
                   "cpi": f"CPIAUCSL (vintage {cpi_day}, monthly averaged to quarters)",
                   "unrate": f"UNRATE (vintage {u_day}, monthly averaged to quarters)"},
        "how": how, "first end": FIRST_END,
        "retrieved": datetime.now(UTC).isoformat(timespec="seconds"),
        "terms": "US government statistics (BEA, BLS) as archived by ALFRED; public domain, source acknowledged"})


# -- the euro area: the ECB's data API ----------------------------------------------------------------------------------

def _ecb_csv(flow: str, key: str, **query: str) -> pd.DataFrame:
    """A data API request as CSV (``format=csvdata``), tried up to five times: the service answers 503 now and then,
    and to large ``includeHistory`` requests (hence the year ranges in ``_ecb_versions``)."""
    url = f"{ECB_API}/{flow}/{key}?{urllib.parse.urlencode({'format': 'csvdata', **query})}"
    for attempt in range(5):
        time.sleep(PAUSE if attempt == 0 else 30 * attempt)
        try:
            raw = _http(url, accept="text/csv")
        except urllib.error.HTTPError as error:
            if error.code not in (500, 502, 503, 504) or attempt == 4:
                raise
            print(f"  {flow}/{key}: HTTP {error.code}, trying again", file=sys.stderr)
            continue
        return pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False)
    raise AssertionError("unreachable")


def _ecb_period(text: str) -> pd.Period:
    text = text.replace("-Q", "Q")
    return pd.Period(text, freq="Q") if "Q" in text else pd.Period(text, freq="M")


def _ecb_latest(flow: str, key: str) -> pd.Series:
    rows = _ecb_csv(flow, key, startPeriod="1990")
    rows = rows[rows["OBS_VALUE"] != ""]
    return pd.Series(rows["OBS_VALUE"].astype(float).to_numpy(), index=[_ecb_period(t) for t in rows["TIME_PERIOD"]])


def _ecb_versions(flow: str, key: str, first: int, last: int, years: int = 3) -> pd.DataFrame:
    """Every version of a quarterly series (``includeHistory=true``): a row per (period, valid from, value), fetched
    ``years`` periods' years a request. The deletions the service records without a ``VALID_FROM`` (a moment before a
    series is loaded again) are left out."""
    parts = []
    for start in range(first, last + 1, years):
        end = min(start + years - 1, last)
        rows = _ecb_csv(flow, key, includeHistory="true", startPeriod=f"{start}-Q1", endPeriod=f"{end}-Q4")
        parts.append(rows[(rows["ACTION"] == "Replace") & (rows["VALID_FROM"] != "") & (rows["OBS_VALUE"] != "")])
        print(f"  {flow}/{key}: {start}-{end}, {len(parts[-1])} versions", file=sys.stderr)
    rows = pd.concat(parts)
    return pd.DataFrame({"period": [_ecb_period(t) for t in rows["TIME_PERIOD"]],
                         "valid": pd.to_datetime(rows["VALID_FROM"].str[:10]).to_numpy(),
                         "value": rows["OBS_VALUE"].astype(float).to_numpy()})


def _ecb_table(versions: pd.DataFrame) -> pd.DataFrame:
    """A vintage table from the versions: a column per day a version became valid, each period's value the latest
    version valid on that day."""
    frame = versions.sort_values("valid").pivot_table(index="period", columns="valid", values="value", aggfunc="last")
    return frame.ffill(axis=1).sort_index()


def ea(dry_run: bool = False) -> None:
    """Real GDP's vintages from the ECB's Real-Time Database, and the latest HICP and unemployment rate."""
    flow, key = ECB_KEYS["gdp"]
    if dry_run:
        print(f"gdp: {ECB_API}/{flow}/{key}?format=csvdata&includeHistory=true&startPeriod=<year>-Q1&endPeriod=<year>-Q4, "
              f"{RTD_FIRST}-{datetime.now(UTC).year}, 3 years a request")
        for name in ("cpi", "unrate"):
            print(f"{name}: {ECB_API}/{'/'.join(ECB_KEYS[name])}?format=csvdata&startPeriod=1990")
        return
    gdp = _ecb_table(_ecb_versions(flow, key, RTD_FIRST, datetime.now(UTC).year))
    latest = {name: _ecb_latest(*ECB_KEYS[name]) for name in ("cpi", "unrate")}
    latest = {name: quarterly(s) if s.index[0].freqstr.startswith("M") else s for name, s in latest.items()}
    write("ea", gdp, pd.DataFrame(latest).dropna(), {
        "synthetic": False,
        "source": "European Central Bank: Real-Time Database (RTD) for GDP's vintages, ECB Data Portal for the rest",
        "series": {"gdp": f"{flow}.{key} (real GDP, chain-linked volumes, SA, the euro area's changing composition; "
                          "every version, includeHistory=true)",
                   "cpi": ".".join(ECB_KEYS["cpi"]) + " (HICP, overall index, 2025 = 100, latest, monthly averaged to quarters)",
                   "unrate": ".".join(ECB_KEYS["unrate"]) + " (unemployment rate, SA, the euro area's changing composition, "
                                                            "latest, monthly averaged to quarters)"},
        "how": f"the ECB's data API ({ECB_API}), format=csvdata, no key",
        "first vintage": str(gdp.columns[0].date()),
        "first end": str(gdp.iloc[:, 0].dropna().index[-1] + 1),  # the first quarter first published in a vintage
        "retrieved": datetime.now(UTC).isoformat(timespec="seconds"),
        "terms": "ECB statistics: reuse allowed with the source acknowledged (Source: ECB)"})


# -- synthetic stand-ins ------------------------------------------------------------------------------------------------

def _simulate(seed: int, growth: float, gap_ar: tuple[float, float], u_ss: float, pi_ss: float, last: str = "2024Q4"):
    """Quarterly "true" data: 100*log real GDP (a trend with level shocks and slowly moving growth, plus an AR(2) gap),
    the CPI (a Phillips curve in the gap) and unemployment (Okun's law); simulated, with a fixed seed."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range(HISTORY_START, last, freq="Q")
    n = len(periods)
    g = np.empty(n)
    trend = np.empty(n)
    gap = np.zeros(n)
    g[0], trend[0] = growth, 1000.0
    for t in range(1, n):
        g[t] = 0.95 * g[t - 1] + 0.05 * growth + rng.normal(0, 0.03)
        trend[t] = trend[t - 1] + g[t] + rng.normal(0, 0.15)
        gap[t] = gap_ar[0] * gap[t - 1] + gap_ar[1] * gap[max(t - 2, 0)] + rng.normal(0, 0.6)
    infl = np.empty(n)  # quarterly CPI inflation, annualised
    infl[0] = pi_ss
    for t in range(1, n):
        infl[t] = 0.7 * infl[t - 1] + 0.3 * pi_ss + 0.25 * gap[t - 1] + rng.normal(0, 0.8)
    cpi = 100 * np.exp(np.cumsum(infl / 400))
    nairu = u_ss + np.cumsum(rng.normal(0, 0.05, n))
    unrate = nairu - 0.4 * gap + rng.normal(0, 0.15, n)
    return periods, trend + gap, cpi, unrate


def _vintages(periods: pd.PeriodIndex, true_level: np.ndarray, seed: int, lag_days: int) -> pd.DataFrame:
    """A vintage per quarter: published ``lag_days`` after the quarter ends, holding every quarter up to it; each figure
    is the true value plus a measurement error that shrinks as the figure ages (and is revised in the July benchmark
    of every year for the last three years), so earlier vintages differ from the latest as real ones do."""
    rng = np.random.default_rng(seed)
    n = len(periods)
    first_end = list(periods).index(pd.Period(FIRST_END, freq="Q"))
    noise = rng.normal(0, 1, (n, n))  # the error of period t's figure as of vintage k, before scaling
    columns = {}
    for k in range(first_end, n):
        day = (periods[k].end_time + pd.Timedelta(days=lag_days)).normalize()
        values = np.full(n, np.nan)
        for t in range(k + 1):
            age = k - t
            scale = 0.5 * 0.75 ** age + (0.15 if age < 12 else 0.0)  # growth-level error: fades; benchmark years: some
            drift = 0.02 * (n - k)  # older vintages sit a little lower: definitional changes since
            values[t] = true_level[t] + scale * noise[t, k] - drift
        columns[day] = np.exp(values / 100)
    # the latest vintage: the true values, published a year after the last quarter (every benchmark done)
    columns[(periods[-1].end_time + pd.Timedelta(days=lag_days + 365)).normalize()] = np.exp(true_level / 100)
    frame = pd.DataFrame(columns, index=periods)
    return frame * (1.0 / frame.iloc[0, -1]) * 5000.0  # a level near 5000 in the first quarter


def synthetic() -> None:
    for country, seed, growth, ar, u_ss, pi_ss, lag in (("us", 20261208, 0.65, (1.25, -0.35), 5.5, 2.5, 30),
                                                        ("ea", 20261209, 0.45, (1.2, -0.3), 8.5, 2.0, 45)):
        periods, level, cpi, unrate = _simulate(seed, growth, ar, u_ss, pi_ss)
        gdp = _vintages(periods, level, seed + 1, lag)
        latest = pd.DataFrame({"cpi": cpi, "unrate": unrate}, index=periods)
        write(country, gdp, latest, {
            "synthetic": True, "source": "simulated by make_real_time_fixtures.py (BSD-3-Clause); no one's data",
            "series": {"gdp": "real GDP, vintages", "cpi": "CPI index", "unrate": "unemployment rate, percent"},
            "seed": seed, "retrieved": str(date(2026, 12, 8)),
            "how": "a trend with level shocks and slowly moving growth plus an AR(2) gap; a vintage per quarter, published "
                   f"{lag} days after it ends, each figure the true value plus an error that shrinks as it ages"})


# -- check 5's tables ---------------------------------------------------------------------------------------------------

def report() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    import _check5

    for country in ("us", "ea"):
        print(_check5.markdown(country))
        print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=["us", "ea", "synthetic", "report"])
    parser.add_argument("--dry-run", action="store_true", help="ea: print the requests, fetch nothing")
    parser.add_argument("--fred-key", action="store_true",
                        help="us: use ALFRED's API with FRED_API_KEY from the environment instead of the public download")
    args = parser.parse_args(argv)
    if args.what == "us":
        us(args.fred_key)
    elif args.what == "ea":
        ea(args.dry_run)
    elif args.what == "synthetic":
        synthetic()
    else:
        report()


if __name__ == "__main__":
    main()
