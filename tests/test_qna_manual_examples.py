"""Published numbers: the worked examples of the IMF Quarterly National Accounts Manual (2017 edition), transcribed in
tests/fixtures/reference/imf_qna_2017.json with the chapter, page and example each comes from.

- Example 6.2 (chapter 6, p. 95): proportional Denton benchmarking of a quarterly indicator to three annual totals,
  with the fourth year extrapolated (``TemporalDisaggregation(method="denton")``);
- Example 8.6 (chapter 8, pp. 187-188): annual-overlap chain-linking of two components and their total, quarterly and
  annual (``chain_link(method="annual-overlap")``); and Example 8.7 (p. 190), the same data linked with the
  one-quarter overlap (``method="one-period-overlap"``, earlier ``"one-quarter-overlap"``);
- Example 8.9 (chapter 8, p. 197): contributions to percent change of the annual-overlap chain-linked volume,
  quarterly and annual (``contributions_to_growth(method="annual-overlap")``; equations 29 and 30, p. 196).

Every printed figure is compared within half its last printed digit (0.05 for one decimal, 0.005 for two). The
chain-linking inputs are Example 8.2's (p. 175): current prices and elementary price indices, from which Example 8.6's
values at previous year's prices (printed to one decimal, and checked here as a transcription check) are derived.
Linking the printed one-decimal values instead gives figures up to 0.15 away from the printed ones: the manual
computed its tables from the unrounded values. The one exception is Example 8.9's second component, B: the table is
made additive at two decimals (in every row, B is printed as the printed sum less the printed A), so B carries two
roundings and is compared within a whole last digit (0.01); 2012q3's B is -2.1575 by equation (29) even from the
table's own two-decimal inputs, printed -2.15 = 0.52 - 2.67.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import (
    Dataset,
    TemporalDisaggregation,
    chain_link,
    contributions_to_growth,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "reference" / "imf_qna_2017.json").read_text(encoding="utf-8"))


def _half_digit(decimals: int) -> float:
    return 0.5 * 10.0 ** -decimals


def _close(got, printed, decimals: int, what: str, digits: float = 0.5) -> None:
    """``got`` within ``digits`` of the last printed digit of ``printed`` (half of it by default)."""
    got, printed = np.asarray(got, dtype=float), np.asarray(printed, dtype=float)
    worst = np.abs(got - printed)
    assert worst.max() <= 2 * digits * _half_digit(decimals) + 1e-9, \
        f"{what}: off by {worst.max():.4f} at {int(worst.argmax())} (printed {printed[worst.argmax()]}, got {got[worst.argmax()]:.4f})"


@pytest.mark.reference("TemporalDisaggregation", ref="published (IMF QNA Manual 2017, Example 6.2, proportional Denton)",
                       what="16 benchmarked quarters (2013 extrapolated), quarterly BI ratios, annual totals",
                       tol="half the last printed digit (0.05; 0.00005 for the ratios)")
def test_proportional_denton_reproduces_example_6_2():
    ex = FIXTURE["denton"]
    quarters = pd.period_range(ex["first_quarter"], periods=len(ex["indicator"]), freq="Q", name="time")
    years = pd.period_range(ex["first_year"], periods=len(ex["annual"]), freq="Y", name="time")
    indicator = Dataset.from_frame(pd.DataFrame({"x": ex["indicator"]}, index=quarters))
    annual = Dataset.from_frame(pd.DataFrame({"y": ex["annual"]}, index=years))
    fit = TemporalDisaggregation("y ~ x", method="denton").fit(annual, indicator)
    got = np.asarray(fit.series, dtype=float)
    assert len(got) == 16  # the back series (2010-2012) and the forward series (2013)
    _close(got, ex["benchmarked"], ex["decimals"]["benchmarked"], "benchmarked data (column 4)")
    _close(got / np.asarray(ex["indicator"]), ex["bi_ratios"], ex["decimals"]["bi_ratios"], "quarterly BI ratios (column 5)")
    _close(got.reshape(4, 4).sum(axis=1), ex["annual_benchmarked"], ex["decimals"]["annual_benchmarked"], "annual sums")
    np.testing.assert_allclose(got[:12].reshape(3, 4).sum(axis=1), ex["annual"], rtol=1e-10)  # the benchmarks hold


def _chain_inputs():
    """Example 8.2's two components as prices and quantities: each quarter's price is the previous year's average
    price times its elementary price index (previous year = 100), the annual average price is the unit value, and
    the reference year 2010 (given only annually) is spread evenly over its quarters, which changes nothing after it
    (the first year's links are annual)."""
    ex = FIXTURE["chain_linking"]
    quarters = pd.period_range(f"{ex['base_year']}Q1", periods=16, freq="Q")
    prices, quantities = {}, {}
    for name, base in ex["base_year_values"].items():
        values = np.array([base / 4] * 4 + ex["current_prices"][name])
        price = np.ones(16)
        average = 1.0
        for year in range(1, 4):
            rows = slice(4 * year, 4 * year + 4)
            price[rows] = average * np.array(ex["price_indices"][name][4 * (year - 1):4 * year]) / 100
            average = values[rows].sum() / (values[rows] / price[rows]).sum()
        prices[name], quantities[name] = price, values / price
    return pd.DataFrame(prices, index=quarters), pd.DataFrame(quantities, index=quarters)


def _check_linked(out: pd.DataFrame, ex: dict, base: dict) -> None:
    quarters = out.iloc[4:]
    for name in ("A", "B", "total"):
        _close(quarters[name], ex["chain_volumes"][name], 1, f"{name}: chain volumes in monetary terms")
        _close(quarters[name] / (base[name] / 4) * 100, ex["chain_indices"][name], 2, f"{name}: chain indices (2010 = 100)")
    _close(-quarters["discrepancy"], ex["discrepancies"], 1, "discrepancies")  # the manual's sign: components less total
    annual = out.groupby(out.index.year).sum().loc[ex["annual"]["years"]]
    for name in ("A", "B", "total"):
        _close(annual[name], ex["annual"]["chain_volumes"][name], 1, f"{name}: sum of the quarters")
    _close(-annual["discrepancy"], ex["annual"]["discrepancies"], 1, "annual discrepancies")


@pytest.mark.reference("chain_link", ref="published (IMF QNA Manual 2017, Examples 8.6 and 8.7: annual-overlap and "
                       "one-quarter-overlap chain-linking)",
                       what="chain volumes, chain indices and discrepancies, quarterly and annual",
                       tol="half the last printed digit (0.05; 0.005 for indices)")
def test_chain_link_reproduces_examples_8_6_and_8_7():
    ex = FIXTURE["chain_linking"]
    prices, quantities = _chain_inputs()
    base = {**ex["base_year_values"], "total": sum(ex["base_year_values"].values())}
    ao, qo = ex["annual_overlap"], ex["one_quarter_overlap"]
    # the inputs as Examples 8.6 and 8.7 print them: values at previous year's prices, and at the same year's prices
    for name in ("A", "B"):
        _close((quantities[name] * _annual_average(prices, quantities, name, lag=1)).iloc[4:],
               ao["previous_year_prices"][name], 1, f"{name}: at previous year's prices (Example 8.6, column 2)")
        _close((quantities[name] * _annual_average(prices, quantities, name, lag=0)).iloc[4:],
               qo["current_year_prices"][name], 1, f"{name}: at the same year's prices (Example 8.7, column 1)")
    # Example 8.6: the annual overlap, from prices and quantities and from values at previous year's prices
    _check_linked(chain_link(quantities=quantities, prices=prices, method="annual-overlap", reference=2010), ao, base)
    values = prices * quantities
    at_previous = pd.DataFrame({n: quantities[n] * _annual_average(prices, quantities, n, lag=1) for n in ("A", "B")})
    at_previous.iloc[:4] = np.nan  # the table starts in 2011: no values at 2009's prices
    _check_linked(chain_link(values, previous_year_prices=at_previous, method="annual-overlap", reference=2010), ao, base)
    # ... and annual data linked annually: the chain-linked volumes of the table's annual rows
    years = pd.period_range("2010", periods=4, freq="Y")
    annual = chain_link(values.groupby(values.index.year).sum().set_axis(years),
                        previous_year_prices=at_previous.groupby(at_previous.index.year).sum(min_count=4).set_axis(years),
                        method="annual-overlap", reference=2010).iloc[1:]
    for name in ("A", "B", "total"):
        _close(annual[name], ao["annual"]["chain_volumes"][name], 1, f"{name}: annual chain volumes")
        _close(annual[name] / base[name] * 100, ao["annual"]["chain_indices"][name], 2, f"{name}: annual chain indices")
    _close(-annual["discrepancy"], ao["annual"]["discrepancies"], 1, "annual discrepancies")
    # Example 8.7: the one-quarter overlap, which needs the quarters at their own year's average prices
    _check_linked(chain_link(quantities=quantities, prices=prices, method="one-period-overlap", reference=2010), qo, base)


@pytest.mark.reference("contributions_to_growth", ref="published (IMF QNA Manual 2017, Example 8.9: contributions to "
                       "percent change of the annual-overlap chain-linked volume, equations 29 and 30)",
                       what="contributions of A and B and the total's percent change, quarterly and annual",
                       tol="half the last printed digit (0.005); B, printed as the sum less A, a whole digit (0.01)")
def test_contributions_reproduce_example_8_9():
    ex = FIXTURE["contributions"]
    digits = ex["decimals"]
    prices, quantities = _chain_inputs()
    got = contributions_to_growth(quantities=quantities, prices=prices, method="annual-overlap").loc[ex["first_quarter"]:]
    printed = ex["quarterly"]
    # B is printed as the printed sum less the printed A (the table adds up at two decimals): two roundings, a whole digit
    for name, slack in (("A", 0.5), ("B", 1.0), ("total", 0.5)):
        _close(got[name], printed[name], digits, f"{name}: quarterly contributions (column {5 if name == 'total' else 4})", slack)
    _close(got[["A", "B"]].sum(axis=1), printed["sum"], digits, "sum of the quarterly contributions (column 4)")
    # annual data, linked annually: equation (29) for the year
    values = prices * quantities
    at_previous = pd.DataFrame({n: quantities[n] * _annual_average(prices, quantities, n, lag=1) for n in ("A", "B")})
    years = pd.period_range("2010", periods=4, freq="Y")
    annual = contributions_to_growth(values.groupby(values.index.year).sum().set_axis(years),
                                     previous_year_prices=at_previous.groupby(at_previous.index.year).sum(min_count=4).set_axis(years),
                                     method="annual-overlap").iloc[1:]
    for name, slack in (("A", 0.5), ("B", 1.0), ("total", 0.5)):
        _close(annual[name], ex["annual"][name], digits, f"{name}: annual contributions", slack)
    _close(annual[["A", "B"]].sum(axis=1), ex["annual"]["sum"], digits, "sum of the annual contributions")


def _annual_average(prices: pd.DataFrame, quantities: pd.DataFrame, name: str, lag: int) -> pd.Series:
    """Each quarter's annual average price (the unit value) of its own year (``lag=0``) or the year before (1)."""
    years = prices.index.year
    value = (prices[name] * quantities[name]).groupby(years).sum()
    average = value / quantities[name].groupby(years).sum()
    return pd.Series([average.get(y - lag, np.nan) for y in years], index=prices.index)
