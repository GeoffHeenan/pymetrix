"""Build the fixtures of the multivariate filter's check 5 (docs/design/multivariate-filter.md, section 9, check 5;
section 15): real GDP's vintages, and the latest CPI and unemployment rate, for the United States (ALFRED) and the euro
area (the ECB), in ``packages/pymetrix-macro/tests/fixtures/real_time``. Run from the repository's root:

    FRED_API_KEY=... python packages/pymetrix-macro/scripts/make_real_time_fixtures.py us
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py ea          # the ECB's data API, no key
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py synthetic   # the stand-ins, offline
    python packages/pymetrix-macro/scripts/make_real_time_fixtures.py report      # check 5's tables from the fixtures

The tests read only the committed files, so they run offline. **The FRED API key is read from the environment
(``FRED_API_KEY``) and never written anywhere**: not in this file, the fixtures, their ``meta.json`` or the output.

Each country's files are:

- ``<country>_gdp.csv``: a vintage table of real GDP (a row per quarter, a column per vintage date, as
  ``pymetrix.vintages.VintageTable.values``), thinned to the vintages a real-time study reads: for each quarter, the
  first vintage that has it (the day its figure first came out), and the latest vintage;
- ``<country>_latest.csv``: the latest quarterly CPI (an index) and unemployment rate (percent), not vintaged;
- an entry in ``meta.json``: where the data came from, when, which series, and whether they are synthetic.

**United States** (ALFRED, ``read_vintages``, needs the key): GDPC1 (real GDP, chained dollars, SAAR), CPIAUCSL (the
CPI, all urban consumers, SA) and UNRATE (the civilian unemployment rate, SA), monthly series averaged to quarters.

**Euro area** (the ECB's data API, SDMX 2.1, ``includeHistory=true``, which returns every version of a series as it
was disseminated): real GDP from the main national accounts (``MNA``, chain-linked volumes, seasonally and calendar
adjusted), the HICP index (``ICP``) and the unemployment rate (``LFSI``). The keys are below; they, and how far back the
ECB's history goes, were **not checked against the service** when this script was written (no network): run
``ea --dry-run`` to print the requests, and adjust ``ECB_KEYS`` if the service has moved them. The ECB's Real-Time
Database (dataflow ``RTD``) is the alternative for vintages before the history the data API keeps.

**Synthetic** (``synthetic``): stand-ins of the same shape, made here with fixed seeds, so the test of check 5 has
something to run on before the real data are fetched. They are simulated, not anyone's data, and ``meta.json`` says
so (``"synthetic": true``); the test and the report label results from them as synthetic.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "real_time"
FIRST_END = "1995Q1"  # the first end period of the study (section 9, check 5: the 1990s onward)
HISTORY_START = "1965Q1"  # the first period kept in each vintage

ECB_API = "https://data-api.ecb.europa.eu/service/data"
ECB_KEYS = {  # unverified (see the docstring)
    "gdp": ("MNA", "Q.Y.I9.W2.S1.S1.B.B1GQ._Z._Z._Z.EUR.LR.N"),
    "cpi": ("ICP", "M.U2.Y.000000.4.INX"),
    "unrate": ("LFSI", "M.I9.S.UNEHRT.TOTAL0.15_74.T"),
}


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
    """A monthly series averaged to quarters (complete quarters only)."""
    s = monthly.dropna()
    s.index = pd.PeriodIndex(s.index, freq="M")
    q = s.groupby(s.index.asfreq("Q")).agg(["mean", "count"])
    return q.loc[q["count"] == 3, "mean"]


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

def us() -> None:
    if not os.environ.get("FRED_API_KEY"):
        sys.exit("set FRED_API_KEY in the environment (a free key from FRED); it is read from there and never written")
    from pymetrix.vintages import read_vintages

    gdp = read_vintages("GDPC1")  # the key from FRED_API_KEY
    cpi = read_vintages("CPIAUCSL").latest()
    unrate = read_vintages("UNRATE").latest()
    latest = pd.DataFrame({"cpi": quarterly(cpi), "unrate": quarterly(unrate)}).dropna()
    write("us", gdp.values, latest, {
        "synthetic": False, "source": "ALFRED, Federal Reserve Bank of St. Louis",
        "series": {"gdp": "GDPC1 (every vintage)", "cpi": "CPIAUCSL (latest, monthly averaged to quarters)",
                   "unrate": "UNRATE (latest, monthly averaged to quarters)"},
        "retrieved": datetime.now(UTC).isoformat(timespec="seconds"),
        "terms": "FRED/ALFRED data; check each series' notes for its copyright status"})


# -- the euro area: the ECB's data API ----------------------------------------------------------------------------------

def _ecb_url(flow: str, key: str, history: bool) -> str:
    query = {"startPeriod": "1990", **({"includeHistory": "true"} if history else {})}
    return f"{ECB_API}/{flow}/{key}?{urllib.parse.urlencode(query)}"


def _ecb_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.sdmx.structurespecificdata+xml;version=2.1",
                                                   "User-Agent": "pymetrix-fixtures"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def _ecb_period(text: str) -> pd.Period:
    text = text.replace("-Q", "Q")
    return pd.Period(text, freq="Q") if "Q" in text else pd.Period(text, freq="M")


def _ecb_versions(xml: bytes) -> list[tuple[pd.Timestamp, dict[pd.Period, float]]]:
    """Each version of the series in an ``includeHistory`` response: (valid from, {period: value}), oldest first."""
    root = ET.fromstring(xml)
    out = []
    for ds in root.iter():
        if not ds.tag.endswith("DataSet"):
            continue
        valid = ds.attrib.get("validFromDate") or ds.attrib.get("{http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message}validFromDate")
        values = {}
        for obs in ds.iter():
            if obs.tag.endswith("Obs") and "TIME_PERIOD" in obs.attrib and obs.attrib.get("OBS_VALUE", "NaN") not in ("", "NaN"):
                values[_ecb_period(obs.attrib["TIME_PERIOD"])] = float(obs.attrib["OBS_VALUE"])
        out.append((pd.Timestamp(valid).normalize() if valid else pd.NaT, values))
    return sorted(out, key=lambda v: (pd.isna(v[0]), v[0]))


def _ecb_table(versions: list[tuple[pd.Timestamp, dict[pd.Period, float]]]) -> pd.DataFrame:
    """A vintage table from the versions: each version's values replace or add to the previous one's."""
    current: dict[pd.Period, float] = {}
    columns = {}
    for valid, values in versions:
        if pd.isna(valid):
            continue
        current = {**current, **values}
        columns[valid] = dict(current)
    return pd.DataFrame(columns).sort_index()


def ea(dry_run: bool = False) -> None:
    urls = {name: _ecb_url(flow, key, history=(name == "gdp")) for name, (flow, key) in ECB_KEYS.items()}
    if dry_run:
        for name, url in urls.items():
            print(f"{name}: {url}")
        return
    gdp = _ecb_table(_ecb_versions(_ecb_get(urls["gdp"])))
    latest = {}
    for name in ("cpi", "unrate"):
        versions = _ecb_versions(_ecb_get(urls[name]))
        values = versions[-1][1] if versions else {}
        s = pd.Series(values).sort_index()
        latest[name] = quarterly(s) if len(s) and s.index[0].freqstr.startswith("M") else s
    write("ea", gdp, pd.DataFrame(latest).dropna(), {
        "synthetic": False, "source": "European Central Bank, data API (SDMX 2.1, includeHistory=true for GDP)",
        "series": {name: f"{flow}/{key}" for name, (flow, key) in ECB_KEYS.items()},
        "retrieved": datetime.now(UTC).isoformat(timespec="seconds"),
        "terms": "ECB statistics: reuse allowed with the source acknowledged"})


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
    args = parser.parse_args(argv)
    if args.what == "us":
        us()
    elif args.what == "ea":
        ea(args.dry_run)
    elif args.what == "synthetic":
        synthetic()
    else:
        report()


if __name__ == "__main__":
    main()
