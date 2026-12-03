"""Published numbers: the worked examples of chapter 9 of the Consumer Price Index Manual (ILO, IMF, OECD, UNECE,
Eurostat and World Bank, 2020), transcribed in tests/fixtures/reference/cpi_manual_2020.json with the page and table
each comes from.

- Table 9.2 (p. 204): the 2015 expenditure shares price-updated to December 2017 (``price_update_weights``): update
  factors, updated weights and normalised weights;
- Table 9.4 (p. 207): the January 2018 CPI with December 2017 = 100, aggregated from the elementary indices with the
  2015 shares as they are (a Young index) and with the price-updated shares (a Lowe index), by
  ``price_index(formula="young" | "lowe", weight_period=2015, base="2017-12")``.

The tables print two groups of the division in full (Bread & Cereals and Meat) and elide the rest, so the groups'
figures are checked; the division's are not. A figure computed from printed inputs is compared within half its last
printed digit plus the effect of its inputs' own rounding (half their last printed digit, carried through the
formula): the Manual computed its tables from unrounded figures. Example: the Meat group's Young index is 100.1646
from the printed elementary indices, against 100.17 printed; corned beef's January 2018 relative, printed 70.20, is
70.24 in Table 9.3 (159.3 / 226.8), which gives 100.1666. One misprint is noted in the fixture (corned beef's update
factor and updated weight in Table 9.2) and that row is checked by its normalised weight and the group totals.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import price_index, price_update_weights

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "reference" / "cpi_manual_2020.json").read_text(encoding="utf-8"))
MISPRINTED = {"01.1.210"}  # corned beef: Table 9.2's F and G (see the fixture)


def _table_9_2(group: str) -> pd.DataFrame:
    items = FIXTURE["price_updating"]["groups"][group]["items"]
    return pd.DataFrame(items, columns=["code", "name", "C", "D", "E", "F", "G", "H"]).set_index("code")


def _table_9_4(group: str) -> pd.DataFrame:
    items = FIXTURE["new_price_reference_period"]["groups"][group]["items"]
    return pd.DataFrame(items, columns=["code", "C", "E", "F", "G"]).set_index("code")


def _indices(t92: pd.DataFrame, relatives: pd.Series) -> pd.DataFrame:
    """Each item's index by month from January 2015 to January 2018: the 2015 average (column D) in each month of 2015,
    December 2017 (column E) and January 2018 (December 2017 times the Table 9.4 relative); missing between."""
    months = pd.period_range("2015-01", "2018-01", freq="M")
    out = pd.DataFrame(np.nan, index=months, columns=t92.index)
    out.loc["2015"] = t92["D"].to_numpy()
    out.loc[pd.Period("2017-12", "M")] = t92["E"].to_numpy()
    out.loc[pd.Period("2018-01", "M")] = (t92["E"] * relatives / 100).to_numpy()
    return out


@pytest.mark.reference("price_update_weights", ref="published (ILO et al. CPI Manual 2020, Table 9.2, p. 204: updating "
                       "weights for price change from the weight reference period)",
                       what="update factors, updated and normalised weights of the Bread & Cereals and Meat items and "
                            "groups", tol="half the last printed digit plus the printed inputs' rounding carried through")
def test_price_updating_reproduces_table_9_2():
    pu = FIXTURE["price_updating"]
    total = pu["division_total_updated"]
    for group, printed in pu["groups"].items():
        t = _table_9_2(group)
        assert t["C"].sum() == pytest.approx(printed["C"], abs=0.0005)  # the transcription: the items add up
        prices = _indices(t, pd.Series(100.0, index=t.index))
        got = price_update_weights(t["C"], prices, 2015, "2017-12", total=100.0)
        # the inputs' rounding (D and E to 0.05) moves the factor by up to 0.05 / D + 0.05 / E of itself
        spread = got["factor"] * (0.05 / t["D"] + 0.05 / t["E"])
        ok = ~t.index.isin(MISPRINTED)
        assert (np.abs(got["factor"] - t["F"])[ok] <= 0.0005 + spread[ok]).all(), group
        updated_tol = 0.0005 + t["C"] * spread
        assert (np.abs(got["updated"] - t["G"])[ok] <= updated_tol[ok]).all(), group
        # normalised by the division's printed total (the other groups are not printed)
        share = got["updated"] / total * 100
        assert (np.abs(share - t["H"]) <= 0.0005 + updated_tol / total * 100).all(), group
        assert got["updated"].sum() == pytest.approx(printed["G"], abs=0.005 + updated_tol.sum())
        assert share.sum() == pytest.approx(printed["H"], abs=0.005 + updated_tol.sum() / total * 100)
        # the normalised shares are the updated weights' shares, whatever the total
        assert got["share"].sum() == pytest.approx(100.0, abs=1e-12)
        assert np.allclose(got["share"], got["updated"] / got["updated"].sum() * 100, rtol=1e-12)
    # the misprint: corned beef's factor from its own D and E gives the printed H and the Meat group's G
    meat = _table_9_2("01.1.2 Meat")
    beef = meat.loc["01.1.210"]
    assert beef["E"] / beef["D"] == pytest.approx(2.267, abs=0.0005) and beef["F"] == 2.114
    assert beef["C"] * beef["E"] / beef["D"] / total * 100 == pytest.approx(beef["H"], abs=0.0005)


@pytest.mark.reference("price_index", ref="published (ILO et al. CPI Manual 2020, Table 9.4, p. 207: the CPI with a new "
                       "price reference period, Young and Lowe)",
                       what="January 2018 indices (December 2017 = 100) of the Bread & Cereals and Meat groups, with the "
                            "2015 shares (Young) and the price-updated shares (Lowe)",
                       tol="half the last printed digit (0.005) plus the printed elementary indices' rounding (0.005)")
def test_young_and_lowe_reproduce_table_9_4():
    tables = FIXTURE["new_price_reference_period"]["groups"]
    for group, printed in tables.items():
        t94, t92 = _table_9_4(group), _table_9_2(group)
        assert (t94.index == t92.index).all()
        assert np.allclose(t94["C"], t92["C"]) and np.allclose(t94["F"], t92["H"])  # Table 9.4 takes Table 9.2's weights
        assert np.allclose(t94["E"], t94["G"])  # the same elementary indices, aggregated two ways
        prices = _indices(t92, t94["E"])
        values = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
        values.loc["2015"] = (t92["C"] / 12).to_numpy()  # the 2015 expenditure, spread over its months
        young = price_index(prices, values=values, formula="young", weight_period=2015, base="2017-12")
        lowe = price_index(prices, values=values, formula="lowe", weight_period=2015, base="2017-12")
        assert young["2017-12"] == pytest.approx(100.0, abs=1e-12) and lowe["2017-12"] == pytest.approx(100.0, abs=1e-12)
        assert young["2018-01"] == pytest.approx(printed["E"], abs=0.01), group
        assert lowe["2018-01"] == pytest.approx(printed["G"], abs=0.01), group
        # the same from the printed weights directly (Young: column C; Lowe: the price-updated column F)
        assert float(t94["C"] @ t94["E"] / t94["C"].sum()) == pytest.approx(young["2018-01"], abs=1e-12)
        assert float(t94["F"] @ t94["G"] / t94["F"].sum()) == pytest.approx(printed["G"], abs=0.01)
        # Lowe from the 2015 quantities is Young with the shares price-updated to December 2017 (exactly)
        updated = price_update_weights(t92["C"], prices, 2015, "2017-12")["share"]
        assert float(updated @ t94["E"] / 100) == pytest.approx(lowe["2018-01"], abs=1e-12)
    # Bread & Cereals within half the last printed digit alone
    bc = tables["01.1.1 Bread & Cereals"]
    t92, t94 = _table_9_2("01.1.1 Bread & Cereals"), _table_9_4("01.1.1 Bread & Cereals")
    assert float(t94["C"] @ t94["E"] / t94["C"].sum()) == pytest.approx(bc["E"], abs=0.005)
    lowe = float((t92["C"] * t92["E"] / t92["D"]) @ t94["G"] / (t92["C"] * t92["E"] / t92["D"]).sum())
    assert lowe == pytest.approx(bc["G"], abs=0.005)
