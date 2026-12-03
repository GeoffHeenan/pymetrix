"""Build the fiscal plugin's example data in src/pymetrix_fiscal/datasets (run from the repository's root).

    python packages/pymetrix-fiscal/scripts/make_datasets.py

``dsa_example``: a fictional country's debt and its drivers, 2010-2025, with projections for 2026-2031 (debt blank
there), in the documented layout (pymetrix_fiscal.layout). Everything is simulated with a fixed seed: no IMF, World
Bank or national data are used. The debt ratio follows the debt-dynamics identity from the simulated drivers, plus a
small residual (what unrecorded flows leave in real data), so that the identity's check has something to find. Written
twice: as a Parquet file for ``Dataset.example("dsa_example")`` and as a CSV file, the layout's example file
(``pymetrix_fiscal.layout.example_file()``). The results are committed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.metadata import DatasetMeta, Variable

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix_fiscal" / "datasets"
LICENSE = "simulated by pymetrix (BSD-3-Clause); a fictional country, no real data"


def example() -> pd.DataFrame:
    from pymetrix_fiscal import engine, layout

    rng = np.random.default_rng(20261203)
    hist = list(range(2010, 2026))
    proj = list(range(2026, 2032))
    n, m = len(hist), len(proj)
    growth = np.round(4.5 + rng.normal(0, 1.2, n), 2)
    growth[hist.index(2020)] = -5.8
    growth[hist.index(2021)] = 6.9
    inflation = np.round(5.0 + rng.normal(0, 1.0, n), 2)
    inflation[hist.index(2022)] = 9.4
    dep = 3.0 + rng.normal(0, 2.0, n)
    dep[hist.index(2015)] = 18.0
    dep[hist.index(2020)] = 9.0
    eop = 100 * np.cumprod(1 + dep / 100)
    eop = np.round(eop, 2)
    avg = np.round(eop / (1 + dep / 200), 2)
    fx = np.round(np.linspace(56.0, 47.0, n) + rng.normal(0, 0.6, n), 2)
    short = np.round(12.0 + rng.normal(0, 1.0, n), 2)
    i_d = np.round(9.0 + rng.normal(0, 0.7, n), 2)
    i_f = np.round(3.4 + rng.normal(0, 0.3, n), 2)
    pb = np.round(-0.8 + rng.normal(0, 0.8, n), 2)
    pb[hist.index(2020)] = -5.1
    pb[hist.index(2021)] = -3.2
    of = np.zeros(n)
    of[hist.index(2016)] = 2.0  # a bank recapitalisation
    amort = np.round(4.2 + rng.normal(0, 0.4, n), 2)
    pif = np.round(2.0 + rng.normal(0, 0.6, n), 2)
    revenue = np.round(18.5 + rng.normal(0, 0.5, n), 2)
    frame = pd.DataFrame({"fx_share": fx, "short_term_share": short, "growth": growth, "inflation": inflation,
                          "interest_domestic": i_d, "interest_foreign": i_f, "exchange_rate": eop, "exchange_rate_avg": avg,
                          "primary_balance": pb, "other_flows": of, "amortisation": amort, "foreign_inflation": pif,
                          "revenue": revenue}, index=pd.PeriodIndex([str(y) for y in hist], freq="Y", name="year"))
    debt = [38.0]
    for k in range(1, n):
        x = layout.drivers(frame.iloc[k:k + 1], frame.iloc[k - 1], "average")
        d = float(engine.project(debt[-1] / 100, x)[0]) * 100 + rng.normal(0, 0.12)
        if hist[k] == 2020:
            d += 1.8  # arrears cleared that the balance did not record: the identity's check finds them
        debt.append(round(d, 2))
    frame.insert(0, "debt", debt)
    frame["creditor_multilateral"] = np.round(fx * 0.52, 2)
    frame["creditor_bilateral"] = np.round(fx * 0.28, 2)
    frame["creditor_commercial"] = np.round(fx - frame["creditor_multilateral"] - frame["creditor_bilateral"], 2)
    frame["creditor_domestic"] = np.round(100 - fx, 2)
    # projections: a gradual consolidation, growth back to trend, a steady depreciation
    last_eop, last_avg_ratio = eop[-1], avg[-1] / eop[-1]
    p_eop = np.round(last_eop * np.cumprod(np.full(m, 1.035)), 2)
    future = pd.DataFrame({
        "debt": np.nan, "fx_share": np.round(np.linspace(fx[-1] - 0.5, 44.0, m), 2), "short_term_share": 11.5,
        "growth": [4.0, 4.3, 4.5, 4.5, 4.5, 4.5], "inflation": [5.5, 5.0, 4.8, 4.6, 4.5, 4.5],
        "interest_domestic": [9.2, 9.0, 8.9, 8.8, 8.8, 8.8], "interest_foreign": [3.6, 3.7, 3.8, 3.8, 3.8, 3.8],
        "exchange_rate": p_eop, "exchange_rate_avg": np.round(p_eop * last_avg_ratio, 2),
        "primary_balance": [-1.8, -1.0, -0.4, 0.0, 0.3, 0.5], "other_flows": [0.5, 0.3, 0.0, 0.0, 0.0, 0.0],
        "amortisation": [4.6, 4.8, 5.1, 4.9, 4.7, 4.6], "foreign_inflation": 2.0, "revenue": [18.8, 19.0, 19.3, 19.5, 19.6, 19.7]},
        index=pd.PeriodIndex([str(y) for y in proj], freq="Y", name="year"))
    for c in ("creditor_multilateral", "creditor_bilateral", "creditor_commercial", "creditor_domestic"):
        future[c] = np.nan
    return pd.concat([frame, future])


LABELS = {"debt": "gross public debt, % of GDP (blank in projection years)", "fx_share": "foreign-currency debt, % of debt",
          "short_term_share": "short-term debt (original maturity), % of debt", "growth": "real GDP growth, %",
          "inflation": "GDP deflator inflation, %", "interest_domestic": "effective interest rate, local-currency debt, %",
          "interest_foreign": "effective interest rate, foreign-currency debt, %",
          "exchange_rate": "exchange rate, end of year, local currency per unit of foreign currency",
          "exchange_rate_avg": "exchange rate, average of the year", "primary_balance": "primary balance, % of GDP",
          "other_flows": "other net debt-creating flows, % of GDP",
          "amortisation": "amortisation of medium- and long-term debt, % of GDP",
          "foreign_inflation": "foreign GDP deflator inflation, %", "revenue": "government revenue, % of GDP",
          "creditor_multilateral": "multilateral creditors, % of debt", "creditor_bilateral": "bilateral official creditors, % of debt",
          "creditor_commercial": "commercial external creditors, % of debt", "creditor_domestic": "domestic creditors, % of debt"}


def main() -> None:
    frame = example()
    variables = {c: Variable(c, label=LABELS[c]) for c in frame.columns}
    data = Dataset(frame, Dataset.from_frame(frame.iloc[:1]).axes, variables,
                   meta=DatasetMeta(title="A fictional country's public debt, 2010-2025, with projections to 2031",
                                    description="Simulated for pymetrix-fiscal's examples, in its documented layout: "
                                                "history 2010-2025 (debt given), assumptions 2026-2031 (debt blank)",
                                    license=LICENSE))
    data.write(str(OUT / "dsa_example.parquet"))
    out = frame.copy()
    out.insert(0, "year", [int(str(p)) for p in out.index])
    out.to_csv(OUT / "dsa_example.csv", index=False, float_format="%.2f")
    print(f"dsa_example: {len(frame)} rows, {len(frame.columns)} columns")


if __name__ == "__main__":
    main()
