"""Writes the fixture data the R scripts read (run once; the CSV files are committed): simulated, with a fixed seed,
so R and pymetrix read the same files.

    python packages/pymetrix-r/tests/fixtures/make_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def wages(rng: np.random.Generator, n: int = 400) -> pd.DataFrame:
    educ = rng.integers(8, 21, n)
    exper = rng.integers(0, 40, n)
    region = rng.choice(["north", "south", "west"], n)
    firm = rng.integers(1, 41, n)
    female = rng.integers(0, 2, n)
    noise = rng.normal(0, 0.4, n) * (1 + 0.04 * exper)  # heteroskedastic
    lw = 0.5 + 0.08 * educ + 0.03 * exper - 0.0005 * exper**2 + 0.1 * (region == "south") - 0.15 * female \
        + 0.05 * rng.normal(size=41)[firm] + noise
    wage = np.round(np.exp(lw), 4)
    wage[rng.choice(n, 6, replace=False)] = np.nan  # a few missing wages
    union = (0.2 * educ - 3 + rng.normal(size=n) > 0).astype(int)
    kids = rng.poisson(np.exp(0.2 + 0.05 * female - 0.02 * educ))
    return pd.DataFrame({"id": np.arange(1, n + 1), "wage": wage, "educ": educ, "exper": exper, "region": region,
                         "female": female, "firm": firm, "union": union, "kids": kids})


def panel(rng: np.random.Generator, firms: int = 25, years: int = 12) -> pd.DataFrame:
    rows = []
    effect = rng.normal(size=firms)
    shock = rng.normal(size=years)
    for f in range(firms):
        for t in range(years):
            x1 = rng.normal() + 0.5 * effect[f]
            x2 = rng.normal()
            y = 1.0 + 0.7 * x1 - 0.4 * x2 + effect[f] + 0.3 * shock[t] + rng.normal(0, 0.5)
            rows.append((f + 1, 2001 + t, round(y, 6), round(x1, 6), round(x2, 6)))
    return pd.DataFrame(rows, columns=["firm", "year", "y", "x1", "x2"])


def macro(rng: np.random.Generator, n: int = 120) -> pd.DataFrame:
    e = rng.normal(size=(n + 50, 2))
    a = np.array([[0.5, 0.1], [0.2, 0.4]])
    y = np.zeros((n + 50, 2))
    for t in range(1, n + 50):
        y[t] = a @ y[t - 1] + e[t] @ np.array([[1.0, 0.0], [0.3, 0.8]])
    y = y[50:]
    level = np.cumsum(0.5 + rng.normal(size=n)) + 100
    return pd.DataFrame({"growth": np.round(y[:, 0], 6), "inflation": np.round(y[:, 1], 6), "gdp": np.round(level, 6)})


if __name__ == "__main__":
    rng = np.random.default_rng(20261202)
    wages(rng).to_csv(HERE / "wages.csv", index=False)
    panel(rng).to_csv(HERE / "firms.csv", index=False)
    macro(rng).to_csv(HERE / "macro.csv", index=False)
