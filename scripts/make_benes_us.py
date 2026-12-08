"""Build tests/fixtures/benes_us_2010.csv, the US data of validation check 3 of the multivariate filter.

The quarterly variant follows Benes et al. (2010), "Estimating Potential Output with a Multivariate Filter", IMF Working
Paper 10/285, whose US data are public series as published in early December 2010 (its Table 2). This script fetches
them from ALFRED, the St. Louis Fed's archive of past releases (no key: its public graph download), and writes the
observed series of ``templates.mvf(variant="quarterly")`` from 1967Q1 to 2010Q2:

- ``obs_l_gdp``: 100 * log of real GDP (GDPC1), vintage 6 December 2010;
- ``obs_pi4``: the year-on-year percentage change of core CPI (CPILFESL, quarterly averages), vintage 6 December 2010;
- ``obs_u``: the unemployment rate (UNRATE, quarterly averages), vintage 6 December 2010;
- ``obs_c``: capacity utilisation in manufacturing (CUMFNS, quarterly averages), vintage 15 May 2014, the earliest
  ALFRED keeps (later revisions to 2010's figures are not in the paper's data).

The series are US government data, in the public domain. Long-term inflation expectations (the paper's Consensus
Economics series) are proprietary and left out (docs/design/multivariate-filter.md, decision 2).

    python scripts/make_benes_us.py
"""
from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "benes_us_2010.csv"
URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={series}&vintage_date={vintage}"
VINTAGES = {"GDPC1": "2010-12-06", "CPILFESL": "2010-12-06", "UNRATE": "2010-12-06", "CUMFNS": "2014-05-15"}


def fetch(series: str, vintage: str) -> pd.Series:
    with urllib.request.urlopen(URL.format(series=series, vintage=vintage), timeout=60) as response:
        frame = pd.read_csv(io.BytesIO(response.read()), index_col=0, parse_dates=True, na_values=".")
    return frame.iloc[:, 0].astype(float)


def quarterly(series: pd.Series) -> pd.Series:
    return series.groupby(series.index.to_period("Q")).mean()


def main() -> None:
    raw = {name: fetch(name, vintage) for name, vintage in VINTAGES.items()}
    cpi = quarterly(raw["CPILFESL"])
    frame = pd.DataFrame({
        "obs_l_gdp": 100 * np.log(quarterly(raw["GDPC1"])),
        "obs_pi4": 100 * (cpi / cpi.shift(4) - 1),
        "obs_u": quarterly(raw["UNRATE"]),
        "obs_c": quarterly(raw["CUMFNS"]),
    }).loc["1967Q1":"2010Q2"]
    assert not frame.isna().any().any(), frame[frame.isna().any(axis=1)]
    frame.index = frame.index.astype(str)
    frame.index.name = "time"
    frame.round(6).to_csv(OUT, lineterminator="\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(frame)} quarters, {frame.index[0]} to {frame.index[-1]}")


if __name__ == "__main__":
    main()
