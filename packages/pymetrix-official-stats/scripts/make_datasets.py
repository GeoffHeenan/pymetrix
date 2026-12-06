"""Build the official-statistics plugin's example data in src/pymetrix_official_stats/datasets (run from the
repository's root).

    python packages/pymetrix-official-stats/scripts/make_datasets.py

``cpi_quotes_example``: simulated monthly price quotes for a fictional country's small CPI, December 2024 to December
2026: seven elementary aggregates under two divisions and three groups (``cpi_classification_example.csv``), each with
six to ten products in two strata (urban and rural outlets), and the household budget survey's expenditure weights for
2023 (``cpi_weights_example.csv``). Each product's price follows its aggregate's trend plus its own noise, with some
prices missing at random (stock-outs) and one seasonal aggregate (fresh fruit) out of season from June to August.
Everything is simulated with a fixed seed: no statistics office's data are used. The results are committed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.metadata import DatasetMeta, Variable

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix_official_stats" / "datasets"
LICENSE = "simulated by pymetrix (BSD-3-Clause); a fictional country, no real data"
DESCRIPTION = ("simulated: monthly price quotes of a fictional country's small CPI, December 2024 to December 2026, "
               "seven elementary aggregates in two strata, with stock-outs and a seasonal item; price index "
               "compilation (pymetrix-official-stats)")  # as the plugin's datasets/__init__.py describes it

CLASSIFICATION = [  # code, label
    ("01", "Food and non-alcoholic beverages"),
    ("01.1", "Food"),
    ("01.1.1", "Bread and cereals"),
    ("01.1.2", "Meat"),
    ("01.1.3", "Fruit (fresh, seasonal)"),
    ("01.2", "Non-alcoholic beverages"),
    ("01.2.1", "Coffee and tea"),
    ("01.2.2", "Soft drinks"),
    ("07", "Transport"),
    ("07.1", "Fuels and transport services"),
    ("07.1.1", "Fuels and lubricants"),
    ("07.1.2", "Bus fares (regulated)"),
]
WEIGHTS = {"01.1.1": 92.0, "01.1.2": 118.0, "01.1.3": 41.0, "01.2.1": 23.0, "01.2.2": 36.0, "07.1.1": 160.0,
           "07.1.2": 30.0}
TREND = {"01.1.1": 0.004, "01.1.2": 0.006, "01.1.3": 0.003, "01.2.1": 0.002, "01.2.2": 0.003, "07.1.1": 0.001,
         "07.1.2": 0.0}
BASE = {"01.1.1": 2.5, "01.1.2": 9.0, "01.1.3": 3.2, "01.2.1": 6.0, "01.2.2": 1.4, "07.1.1": 1.6, "07.1.2": 0.8}


def quotes() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    periods = pd.period_range("2024-12", "2026-12", freq="M")
    rows = []
    serial = 0
    for code, trend in TREND.items():
        n = int(rng.integers(6, 11))
        common = np.cumsum(np.r_[0.0, trend + rng.normal(0, 0.006 if code != "07.1.1" else 0.02, len(periods) - 1)])
        for j in range(n):
            serial += 1
            stratum = "urban" if j % 2 == 0 else "rural"
            level = BASE[code] * np.exp(rng.normal(0, 0.15))
            own = np.cumsum(np.r_[0.0, rng.normal(0, 0.01, len(periods) - 1)])
            for t, p in enumerate(periods):
                if code == "07.1.2":  # a regulated fare: changed once, in July 2025
                    price = level * (1.0 if p < pd.Period("2025-07", "M") else 1.05)
                else:
                    price = level * np.exp(common[t] + own[t])
                if t > 0 and code != "07.1.2" and rng.random() < 0.04:
                    continue  # a stock-out: the price is missing
                if code == "01.1.3" and p.month in (6, 7, 8):
                    continue  # out of season
                rows.append({"period": p, "aggregate": code, "product": f"P{serial:03d}", "stratum": stratum,
                             "price": round(float(price), 2)})
    return pd.DataFrame(rows)


def main() -> None:
    frame = quotes()
    variables = {"price": Variable(name="price", label="Price quote", units="currency units",
                                   source="simulated (pymetrix-official-stats example)"),
                 "stratum": Variable(name="stratum", label="Outlet stratum (urban or rural)")}
    data = Dataset.from_frame(frame, time="period", entity=["aggregate", "product"], freq="M", variables=variables,
                              meta=DatasetMeta(title="Simulated CPI price quotes (fictional country)", license=LICENSE,
                                               description=DESCRIPTION))
    data.write(str(OUT / "cpi_quotes_example.parquet"))
    pd.DataFrame(CLASSIFICATION, columns=["code", "label"]).to_csv(OUT / "cpi_classification_example.csv", index=False)
    pd.DataFrame({"code": list(WEIGHTS), "weight": list(WEIGHTS.values())}).to_csv(OUT / "cpi_weights_example.csv",
                                                                                 index=False)
    print(f"{len(frame)} quotes, {frame['product'].nunique()} products -> {OUT}")


if __name__ == "__main__":
    main()
