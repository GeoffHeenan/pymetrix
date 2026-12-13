"""Spike: US data for the nk_estimation demo, read through pymetrix's FRED connector (fredgraph.csv, no API key).

gap  = 100*log(GDPC1/GDPPOT)                  CBO output gap, percent of potential
infl = 400*dlog(PCEPI, quarterly average)     annualised quarterly PCE inflation, percent
rate = FEDFUNDS, quarterly average            percent a year

FRED's CSV edge currently drops requests whose User-Agent is "pymetrix/<version>" (curl's or Python's default UA get
200). Until the connector is fixed, the spike swaps only the User-Agent through the connector's ``_get`` seam (the one
its tests replace); everything else is the connector's own path (``Dataset.read("fred://...")``).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.ext import connectors as fred_connector

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("nk_us_data.csv")


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Python-urllib"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - FRED's https URL, built by the connector
        return response.read()


fred_connector._get = _get

quarterly = Dataset.read("fred://GDPC1,GDPPOT").to_frame()
monthly = Dataset.read("fred://PCEPI,FEDFUNDS").to_frame()
monthly.index = monthly.index.to_timestamp() if hasattr(monthly.index, "to_timestamp") else monthly.index
mq = monthly.groupby(pd.PeriodIndex(monthly.index, freq="Q")).mean()
quarterly.index = pd.PeriodIndex(quarterly.index, freq="Q")
frame = pd.DataFrame({
    "gap": 100 * np.log(quarterly["gdpc1"] / quarterly["gdppot"]),
    "infl": 400 * np.log(mq["pcepi"]).diff(),
    "rate": mq["fedfunds"],
}).loc["1984Q1":"2019Q4"]
frame.index.name = "time"
frame.to_csv(OUT)
print(frame.loc["1985Q1":].describe().round(2))
print(frame.loc["1985Q1":"2007Q4"].describe().round(2))
