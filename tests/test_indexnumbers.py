"""Index numbers (pymetrix.indexnumbers): rebasing, splicing, deflating, index formulas, chain-linking and contributions
to growth, against hand calculations with the formulas written out here; the formula functions; the dialog.

The references are hand calculations: the formulas of the IMF Quarterly National Accounts Manual (2017, chapter 8)
and the ILO/IMF Consumer Price Index Manual (2020), applied by hand (or by plain loops below) to small examples. The
manuals' own example tables could not be fetched to compare with, so no published number is claimed."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pymetrix import (Dataset, chain_link, contributions_to_growth, deflate, implicit_deflator, link_factor, price_index,
                      quantity_index, rebase, splice, with_chain_linked, with_contributions, with_index)
from pymetrix.errors import DataError, SpecificationError
from pymetrix.expr import ExpressionError
from pymetrix.indexnumbers import fisher_contributions

# -- the two-product example of the help page (annual) -----------------------------------------------------------------

YEARS = pd.period_range("2001", periods=3, freq="Y")
P_ANNUAL = pd.DataFrame({"a": [1.0, 1.2, 1.5], "b": [2.0, 2.1, 2.0]}, index=YEARS)
Q_ANNUAL = pd.DataFrame({"a": [10.0, 11.0, 12.0], "b": [5.0, 6.0, 8.0]}, index=YEARS)
V_ANNUAL = P_ANNUAL * Q_ANNUAL  # 20, 25.8, 34


def _quarterly():
    """Two items over 2001Q1-2003Q4 (three complete years) and 2004Q1-Q2."""
    quarters = pd.period_range("2001Q1", periods=14, freq="Q")
    qa = [10, 11, 9, 12, 12, 13, 11, 14, 13, 15, 12, 16, 15, 16]
    qb = [20, 19, 22, 21, 23, 22, 25, 24, 26, 25, 27, 26, 28, 27]
    pa = [1.0, 1.02, 1.05, 1.04, 1.08, 1.10, 1.12, 1.15, 1.18, 1.20, 1.21, 1.25, 1.27, 1.30]
    pb = [2.0, 1.98, 1.95, 1.97, 1.94, 1.90, 1.92, 1.88, 1.86, 1.85, 1.83, 1.80, 1.78, 1.79]
    q = pd.DataFrame({"a": qa, "b": qb}, index=quarters, dtype=float)
    p = pd.DataFrame({"a": pa, "b": pb}, index=quarters, dtype=float)
    return q, p


def _by_hand(q, p, method, reference):
    """The QNA Manual's chain-linking (chapter 8), in plain loops over the items: annual average prices
    pbar(y) = sum_q v / sum_q q; W(y, q) = sum_i q_i(y, q) pbar_i(y - 1) (the first year at its own prices);
    X(y, q) = sum_i q_i(y, q) pbar_i(y); then the three linking rules and the reference year's scaling."""
    years = [per.year for per in q.index]
    items = list(q.columns)
    complete = [y for y in sorted(set(years)) if years.count(y) == 4]
    pbar = {y: {i: sum(p[i].iloc[t] * q[i].iloc[t] for t in range(len(years)) if years[t] == y)
                / sum(q[i].iloc[t] for t in range(len(years)) if years[t] == y) for i in items} for y in complete}
    first = complete[0]
    W = [sum(q[i].iloc[t] * pbar[max(years[t] - 1, first)][i] for i in items) for t in range(len(years))]
    X = [sum(q[i].iloc[t] * pbar[years[t]][i] for i in items) if years[t] in pbar else math.nan for t in range(len(years))]
    V = [sum(p[i].iloc[t] * q[i].iloc[t] for i in items) for t in range(len(years))]
    CL = [math.nan] * len(years)
    if method == "annual-overlap":
        link = 1.0
        for y in sorted(set(years)):
            rows = [t for t in range(len(years)) if years[t] == y]
            for t in rows:
                CL[t] = link * W[t]
            if y in complete:
                link = sum(CL[t] for t in rows) / sum(V[t] for t in rows)  # CL_A(y) / V_A(y), applied to y + 1
    else:
        for t in range(len(years)):
            if years[t] == first:
                CL[t] = W[t]
            elif method == "one-quarter-overlap":
                q4 = max(s for s in range(len(years)) if years[s] == years[t] - 1)  # Q4 of the year before
                CL[t] = W[t] * CL[q4] / X[q4]
            else:  # over the year: the same quarter a year before
                CL[t] = W[t] * CL[t - 4] / X[t - 4]
    rows = [t for t in range(len(years)) if years[t] == reference]
    scale = sum(V[t] for t in rows) / sum(CL[t] for t in rows)
    return np.array(CL) * scale, W, V


# -- rebasing, splicing, deflating -----------------------------------------------------------------------------------


@pytest.mark.reference("rebase", ref="hand calculation (x / its average over the base x 100)", what="rebased values",
                       tol="1e-12")
def test_rebase_by_hand():
    quarters = pd.period_range("2019Q1", periods=8, freq="Q")
    x = pd.Series([90.0, 92, 94, 96, 98, 100, 102, 104], index=quarters)
    out = rebase(x, 2020)  # 2020's quarters average 101
    assert out.iloc[0] == pytest.approx(100 * 90 / 101, abs=1e-12) and out["2020"].mean() == pytest.approx(100)
    assert rebase(x, "2020Q2")["2020Q2"] == pytest.approx(100) and rebase(x, "2020Q2", 1)["2019Q1"] == pytest.approx(0.9)
    assert rebase(x, "2019:2020").mean() == pytest.approx(100)  # a span: every period in it averaged
    assert rebase(x, ("2019Q4", "2020Q1")).iloc[0] == pytest.approx(100 * 90 / 97)
    frame = rebase(pd.DataFrame({"x": x, "y": 2 * x}), 2019)
    assert frame["x"].tolist() == pytest.approx(frame["y"].tolist())  # each column on its own base
    monthly = pd.Series(np.arange(1.0, 25.0), index=pd.period_range("2020-01", periods=24, freq="M"))
    assert rebase(monthly, 2021)["2021"].mean() == pytest.approx(100) and rebase(monthly, "2020-06")["2020-06"] == 100
    with pytest.raises(DataError, match="no period"):
        rebase(x, 2030)
    with pytest.raises(DataError, match="no period"):
        rebase(pd.Series([1.0, 2.0], index=pd.period_range("2019", periods=2, freq="Y")), "2019Q1")
    with pytest.raises(SpecificationError, match="not a period"):
        rebase(x, "soon")
    with pytest.raises(DataError, match="missing"):
        rebase(x.where(x != 98), 2020)


@pytest.mark.reference("splice", "link_factor", ref="hand calculation (ratio and difference links at an overlap)",
                       what="spliced values and the link factor", tol="1e-12")
def test_splice_by_hand():
    old = pd.Series([50.0, 51, 52, 53, 54], index=pd.period_range("2019Q1", periods=5, freq="Q"), name="old")
    new = pd.Series([106.0, 108, 111], index=pd.period_range("2019Q4", periods=3, freq="Q"), name="new")
    # the first period both have is 2019Q4: k = 106 / 53 = 2, the old series doubled before it
    out = splice(old, new)
    assert out.tolist() == pytest.approx([100, 102, 104, 106, 108, 111]) and out.attrs["link_factor"] == 2.0
    assert link_factor(old, new) == 2.0 and out.name == "new"
    # forward: the old level kept, the new series divided by 2 after the overlap
    assert splice(old, new, backcast=False).tolist() == pytest.approx([50, 51, 52, 53, 54, 55.5])
    # over a span: k = mean(106, 108) / mean(53, 54) = 214 / 107 = 2
    assert link_factor(old, new, "2019Q4:2020Q1") == pytest.approx(2.0)
    # the difference: 106 - 53 = 53 added to the old values
    diff = splice(old, new, method="difference")
    assert diff.tolist() == pytest.approx([103, 104, 105, 106, 108, 111]) and diff.attrs["link_factor"] == 53
    assert splice(old, new, "2020Q1", method="difference", backcast=False).tolist() == pytest.approx([50, 51, 52, 53, 54, 57])
    with pytest.raises(DataError, match="no period in common"):
        splice(old["2019Q1":"2019Q2"], new)
    with pytest.raises(DataError, match="do not both have"):
        splice(old, new, "2019")
    with pytest.raises(SpecificationError, match="method"):
        splice(old, new, method="chain")


@pytest.mark.reference("deflate", "implicit_deflator", ref="hand calculation (nominal x 100 / price index; 100 nominal / real)",
                       what="real values and the deflator", tol="1e-12")
def test_deflate_by_hand():
    years = pd.period_range("2019", periods=3, freq="Y")
    nominal = pd.Series([200.0, 220, 250], index=years)
    price = pd.Series([1.0, 1.1, 1.25], index=years)
    assert deflate(nominal, price, value=1).tolist() == pytest.approx([200, 200, 200])
    real = deflate(nominal, price, base=2020)  # in 2020 prices: the index rebased to 100 in 2020 first
    assert real.tolist() == pytest.approx([220, 220, 220])
    assert real["2020"] == pytest.approx(nominal["2020"])  # equal to the nominal value in the base year
    assert implicit_deflator(nominal, real).tolist() == pytest.approx([100 / 1.1, 100, 125 / 1.1])
    assert deflate(pd.DataFrame({"x": nominal, "y": 2 * nominal}), price, 2019, 1)["y"].tolist() == pytest.approx([400] * 3)


# -- index formulas --------------------------------------------------------------------------------------------------


@pytest.mark.reference("price_index", "quantity_index",
                       ref="hand calculation of the Laspeyres, Paasche, Fisher and Törnqvist formulas (ILO/IMF CPI Manual 2020)",
                       what="fixed-base and chained price and quantity indices", tol="1e-12")
def test_index_formulas_by_hand():
    p, q = P_ANNUAL, Q_ANNUAL
    # year 2 on year 1, by hand
    las = (1.2 * 10 + 2.1 * 5) / (1 * 10 + 2 * 5)  # 22.5 / 20 = 1.125
    paa = (1.2 * 11 + 2.1 * 6) / (1 * 11 + 2 * 6)  # 25.8 / 23
    s0, s1 = np.array([10, 10]) / 20, np.array([13.2, 12.6]) / 25.8
    tor = math.exp(sum(0.5 * (s0 + s1) * np.log([1.2 / 1.0, 2.1 / 2.0])))
    expected = {"laspeyres": las, "paasche": paa, "fisher": math.sqrt(las * paa), "tornqvist": tor}
    for formula, value in expected.items():
        out = price_index(p, q, formula=formula)
        assert out.iloc[0] == pytest.approx(100, abs=1e-12) and out.iloc[1] == pytest.approx(100 * value, abs=1e-12), formula
        assert price_index(p, values=p * q, formula=formula).tolist() == pytest.approx(out.tolist(), abs=1e-12)
    # fixed base, year 3 on year 1: Laspeyres (1.5 * 10 + 2 * 5) / 20
    assert price_index(p, q, formula="laspeyres").iloc[2] == pytest.approx(100 * 25 / 20, abs=1e-12)
    # chained: year 3 on year 2 linked on: Laspeyres (1.5 * 11 + 2 * 6) / 25.8
    chained = price_index(p, q, formula="laspeyres", chained=True)
    assert chained.iloc[2] == pytest.approx(100 * las * (1.5 * 11 + 2 * 6) / 25.8, abs=1e-12)
    # quantity indices swap the roles: Laspeyres sum p0 q1 / sum p0 q0 = 23 / 20
    assert quantity_index(p, q, formula="laspeyres").iloc[1] == pytest.approx(115, abs=1e-12)
    assert quantity_index(p, q, formula="paasche").iloc[1] == pytest.approx(100 * 25.8 / 22.5, abs=1e-12)
    # Fisher passes the factor reversal test: P x Q = the value ratio, every period, fixed-base and chained
    for chain in (False, True):
        ratio = price_index(p, q, chained=chain) * quantity_index(p, q, chained=chain) / 1e4
        value_ratio = (p * q).sum(axis=1) / (p * q).sum(axis=1).iloc[0]
        assert ratio.tolist() == pytest.approx(value_ratio.tolist(), abs=1e-12)
    # a base as reference: 100 at year 2; a span as base: each item's unit value over it as reference prices
    assert price_index(p, q, base=2002).iloc[1] == pytest.approx(100)
    span = price_index(p, q, formula="laspeyres", base="2001:2002")
    p0 = (p * q).iloc[:2].sum() / q.iloc[:2].sum()
    q0 = q.iloc[:2].mean()
    raw = (p * q0).sum(axis=1) / (p0 * q0).sum()
    assert span.tolist() == pytest.approx((100 * raw / raw.iloc[:2].mean()).tolist(), abs=1e-12)
    with pytest.raises(SpecificationError, match="formula"):
        price_index(p, q, formula="carli")
    with pytest.raises(SpecificationError, match="one of the two"):
        price_index(p)


# -- chain-linking ---------------------------------------------------------------------------------------------------


@pytest.mark.reference("chain_link", ref="hand calculation of the IMF QNA Manual 2017 (ch. 8) annual-overlap, one-quarter-overlap "
                       "and over-the-year chain-linking formulas", what="chain-linked volumes and their discrepancy", tol="1e-10")
def test_chain_linking_by_hand():
    # the help page's annual example: 20, 20 x 23 / 20, 23 x 31.2 / 25.8; components at year-1 prices
    cl = chain_link(V_ANNUAL, P_ANNUAL, reference=2001)
    assert cl["total"].tolist() == pytest.approx([20, 23, 23 * 31.2 / 25.8], abs=1e-12)
    assert cl["a"].tolist() == pytest.approx([10, 11, 12]) and cl["b"].tolist() == pytest.approx([10, 12, 16])
    assert cl["discrepancy"].tolist() == pytest.approx([0, 0, 23 * 31.2 / 25.8 - 28], abs=1e-12)
    # referenced to 2003: its sum is its current-price value, 34
    assert chain_link(V_ANNUAL, P_ANNUAL, reference=2003)["total"].iloc[2] == pytest.approx(34)
    # quarterly: the three techniques against plain loops
    q, p = _quarterly()
    for method in ("annual-overlap", "one-quarter-overlap", "over-the-year"):
        for reference in (2001, 2002):
            expected, _, _ = _by_hand(q, p, method, reference)
            got = chain_link(quantities=q, prices=p, method=method, reference=reference)
            assert np.allclose(got["total"].to_numpy(), expected, rtol=1e-12, equal_nan=True), (method, reference)
            for item in ("a", "b"):
                one, _, _ = _by_hand(q[[item]], p[[item]], method, reference)
                assert np.allclose(got[item].to_numpy(), one, rtol=1e-12, equal_nan=True), (method, item)
            total = got["a"] + got["b"]
            assert np.allclose(got["discrepancy"], got["total"] - total, atol=1e-12)
            ref_rows = got.index.year == reference
            assert got["total"][ref_rows].sum() == pytest.approx((p * q)[ref_rows].sum().sum(), rel=1e-12)
    # the three agree in the first year; the over-the-year and one-quarter overlap ones in every Q4
    ao, qo, oty = (chain_link(quantities=q, prices=p, method=m)["total"] for m in
                   ("annual-overlap", "one-quarter-overlap", "over-the-year"))
    assert np.allclose(ao.iloc[:4], qo.iloc[:4]) and np.allclose(qo.iloc[:4], oty.iloc[:4])
    q4 = q.index.quarter == 4
    assert np.allclose(qo[q4], oty[q4], rtol=1e-12)
    # annual overlap: the quarters add up to the annual chain-linked Laspeyres of the annual data
    annual_v, annual_q = (p * q).groupby(q.index.year).sum(), q.groupby(q.index.year).sum()
    annual = (annual_v / annual_q).iloc[:3]  # annual average prices
    years = pd.period_range("2001", periods=3, freq="Y")
    annual_cl = chain_link(annual_v.iloc[:3].set_axis(years), annual.set_axis(years))["total"]
    sums = ao.groupby(ao.index.year).sum().iloc[:3]
    assert np.allclose(sums.to_numpy(), annual_cl.to_numpy(), rtol=1e-12)
    # additive in the reference year (annually) and in the quarters of the year after it
    cl = chain_link(quantities=q, prices=p, reference=2002)
    assert abs(cl["discrepancy"]["2002"].sum()) < 1e-10 and np.allclose(cl["discrepancy"]["2003"], 0, atol=1e-10)
    assert not np.allclose(cl["discrepancy"]["2001"], 0, atol=1e-6)  # but not before
    # values at previous-year prices give the same quarters after the first year
    pyp = q * p.shift(0)  # placeholder shape; replaced below by the components' own values at previous-year prices
    for item in ("a", "b"):
        _, Wi, _ = _by_hand(q[[item]], p[[item]], "annual-overlap", 2002)
        pyp[item] = Wi
    from_pyp = chain_link(p * q, previous_year_prices=pyp, reference=2002)
    assert np.allclose(from_pyp["total"]["2002":], cl["total"]["2002":], rtol=1e-12)
    assert from_pyp["total"]["2001"].sum() == pytest.approx(cl["total"]["2001"].sum())  # the first year spread pro rata
    with pytest.raises(SpecificationError, match="own year's average prices"):
        chain_link(p * q, previous_year_prices=pyp, method="one-quarter-overlap")
    with pytest.raises(DataError, match="reference year"):
        chain_link(quantities=q, prices=p, reference=2004)  # incomplete
    with pytest.raises(SpecificationError, match="method"):
        chain_link(quantities=q, prices=p, method="annual")


# -- contributions to growth -----------------------------------------------------------------------------------------


@pytest.mark.reference("contributions_to_growth", ref="hand calculation (BEA Fisher contributions, Reinsdorf, Diewert and Ehemann "
                       "2002; IMF QNA Manual 2017 annual-overlap contributions)", what="contributions adding up to the growth",
                       tol="1e-12")
def test_contributions_by_hand():
    # annual example: year 3, A (12 x 1.2 - 13.2) / 25.8, B (8 x 2.1 - 12.6) / 25.8
    c = contributions_to_growth(V_ANNUAL, P_ANNUAL, method="annual-overlap")
    assert c.loc[YEARS[1]].tolist() == pytest.approx([5, 10, 15], abs=1e-12)
    assert c.loc[YEARS[2], "a"] == pytest.approx(100 * (14.4 - 13.2) / 25.8, abs=1e-12)
    assert c.loc[YEARS[2], "b"] == pytest.approx(100 * (16.8 - 12.6) / 25.8, abs=1e-12)
    assert np.isnan(c.iloc[0]).all()
    q, p = _quarterly()
    for method in ("fisher", "annual-overlap", "laspeyres"):
        c = contributions_to_growth(p * q, p, method=method)
        parts = c[["a", "b"]].sum(axis=1)
        assert np.nanmax(np.abs(parts - c["total"])) < 1e-12, method  # they add up
    # Fisher: the total is the chained Fisher quantity index's growth
    fisher = contributions_to_growth(p * q, p, method="fisher")
    growth = 100 * quantity_index(p, q, chained=True).pct_change()
    assert np.allclose(fisher["total"].iloc[1:], growth.iloc[1:], atol=1e-12)
    # by hand for one quarter (2001Q2 on Q1): V0 = (10, 40); r = (1.1, 0.95); p = (1.02, 0.99)
    v0, r, pr = np.array([10.0, 40.0]), np.array([1.1, 0.95]), np.array([1.02, 0.99])
    big_p = math.sqrt((v0 @ pr / v0.sum()) * ((v0 * pr * r).sum() / (v0 * r).sum()))
    w = (pr / big_p + 1) * v0
    assert fisher.iloc[1][["a", "b"]].tolist() == pytest.approx((100 * w * (r - 1) / w.sum()).tolist(), abs=1e-12)
    Q, C = fisher_contributions(v0, r, pr)
    assert C.sum() == pytest.approx(Q - 1, abs=1e-15)
    # annual overlap: the total is the chain-linked volume's growth, across the year boundary too
    ao = contributions_to_growth(p * q, p, method="annual-overlap")
    cl = chain_link(quantities=q, prices=p)["total"]
    assert np.allclose(ao["total"].iloc[1:], 100 * cl.pct_change().iloc[1:], atol=1e-12)
    # Laspeyres chained period to period: s_i (r_i - 1)
    las = contributions_to_growth(p * q, p, method="laspeyres")
    assert las.iloc[1][["a", "b"]].tolist() == pytest.approx((100 * v0 * (r - 1) / v0.sum()).tolist(), abs=1e-12)
    with pytest.raises(DataError, match="positive"):
        fisher_contributions([1.0, -2.0], [1.0, 1.0])


def test_the_nowcast_bridges_use_the_same_fisher_decomposition():
    from pymetrix.nowcast_components import chained_contributions

    v, x, p = np.array([60.0, 20, 25, -5]), np.array([2.0, 8.0, -3.0, 6.0]), np.array([1.01, 0.99, 1.02, 1.0])
    total, parts = chained_contributions(x, v, p, "percent", 400.0)
    Q, C = fisher_contributions(v, 1 + x / 400, p)
    assert total == pytest.approx(400 * (Q - 1)) and parts.tolist() == pytest.approx((400 * C).tolist())


# -- formula functions -------------------------------------------------------------------------------------------------


def _data():
    quarters = pd.period_range("2019Q1", periods=8, freq="Q")
    return Dataset.from_frame(pd.DataFrame({"cpi": [90.0, 92, 94, 96, 98, 100, 102, 104], "y": np.arange(200.0, 208.0),
                                 "old": [50.0, 51, 52, 53, np.nan, np.nan, np.nan, np.nan],
                                 "new": [np.nan, np.nan, np.nan, 106, 108, 111, 112, 113]}, index=quarters))


def test_rebase_splice_and_deflate_are_formula_functions():
    data = _data()
    out = data.derive(c20="rebase(cpi, 2020)", c1='rebase(cpi, "2020Q2", 1)', joined="splice(old, new)",
                      fwd='splice(old, new, "2019Q4", "difference", "forward")', real="deflate(y, cpi, 2020)")
    f = out.frame
    assert f["c20"].tolist() == pytest.approx(rebase(data["cpi"], 2020).tolist())
    assert f["c1"]["2020Q2"] == 1.0
    assert f["joined"].tolist() == pytest.approx([100, 102, 104, 106, 108, 111, 112, 113])
    assert f["fwd"].tolist() == pytest.approx([50, 51, 52, 53, 55, 58, 59, 60])
    assert f["real"].tolist() == pytest.approx(deflate(data["y"], data["cpi"], 2020).tolist())
    # derived: they follow their inputs
    edited = out.with_series(cpi=data["cpi"] * 2)
    assert edited.frame["c20"].tolist() == pytest.approx(f["c20"].tolist())
    assert edited.frame["real"].tolist() == pytest.approx(f["real"].tolist())
    from pymetrix.expr import parse_expression

    for text in ('rebase(cpi, 2020)', 'rebase(cpi, "2020Q1", 1)', 'splice(old, new, "2015", "difference", "forward")',
                 'deflate(y, cpi, "2019:2020", 1)'):
        assert str(parse_expression(text)) == text  # printed back as typed
    for bad, message in (("rebase(cpi)", "takes"), ("rebase(cpi, y)", "after the series"), ("rebase(cpi, 2020.5)", "a year"),
                         ("d(rebase(cpi, 2020))", "cannot be lagged"), ('rebase("2020", cpi)', "takes"),
                         ("deflate(y, cpi, 2020, x)", "a number")):
        with pytest.raises(ExpressionError, match=message):
            data.eval(bad)
    with pytest.raises(ExpressionError, match="no period"):
        data.eval("rebase(cpi, 2030)")


def test_the_formula_functions_work_within_each_entity_of_a_panel():
    rows = []
    for country, scale in (("fr", 1.0), ("de", 3.0)):
        for i, per in enumerate(pd.period_range("2019Q1", periods=8, freq="Q")):
            rows.append({"country": country, "time": per, "cpi": scale * (90 + 2 * i)})
    panel = Dataset.from_frame(pd.DataFrame(rows), time="time", entity="country")
    out = panel.derive(c20="rebase(cpi, 2020)").frame["c20"]
    assert out.loc["fr"].tolist() == pytest.approx(out.loc["de"].tolist())  # each on its own base
    assert out.loc["de"]["2020"].mean() == pytest.approx(100)


def test_models_and_derivatives_refuse_them():
    from pymetrix import Equation, Model
    from pymetrix.models.solvers import ModelError
    from pymetrix.expr import Name, diff, parse_expression
    from pymetrix.expr.compile import compilable

    node = parse_expression("rebase(cpi, 2020) * y")
    assert not compilable(node)
    with pytest.raises(ExpressionError, match="whole series"):
        diff(node, Name("cpi"))
    with pytest.raises(ModelError, match="whole series"):
        Model([Equation("y = 0.5*y[-1] + rebase(x, 2020)")])


# -- on a dataset, and the dialog ------------------------------------------------------------------------------------


def _accounts():
    q, p = _quarterly()
    frame = pd.concat([(p * q), p.add_prefix("p_"), q.add_prefix("q_")], axis=1)
    return Dataset.from_frame(frame), q, p


def test_the_dataset_functions_add_series():
    data, q, p = _accounts()
    out = with_index(data, "pi", ["p_a", "p_b"], values=["a", "b"], formula="tornqvist", chained=True)
    assert out["pi"].tolist() == pytest.approx(price_index(p, q, formula="tornqvist", chained=True).tolist())
    out = with_chain_linked(data, "vol", ["a", "b"], ["p_a", "p_b"], method="over-the-year", reference=2002, components=True)
    cl = chain_link(p * q, p, method="over-the-year", reference=2002)
    assert np.allclose(out["vol"], cl["total"], equal_nan=True) and np.allclose(out["vol_a"], cl["a"], equal_nan=True)
    assert np.allclose(out["vol_discrepancy"], cl["discrepancy"], equal_nan=True)
    out = with_contributions(data, "g", "a, b", "p_a, p_b")
    c = contributions_to_growth(p * q, p)
    assert np.allclose(out["g"], c["total"], equal_nan=True) and np.allclose(out["g_b"], c["b"], equal_nan=True)
    with pytest.raises(Exception, match="no series"):
        with_index(data, "pi", ["p_a", "nope"], values=["a", "b"])


def test_the_dialog_records_steps_that_replay(tmp_path):
    from pymetrix.commands import IndexNumbers, Session, load_project, save_project

    data, q, p = _accounts()
    s = Session()
    s.objects["data"] = data
    s.run(IndexNumbers("pa20", "rebase", series="p_a", base="2002"))
    s.run(IndexNumbers("joined", "splice", old="p_a", new="p_b", at="2002", splice_method="difference", backcast=False))
    s.run(IndexNumbers("real_a", "deflate", series="a", price="p_a", base="2002Q1"))
    s.run(IndexNumbers("defl", "implicit-deflator", series="a", real="real_a"))
    s.run(IndexNumbers("pf", "index", values="a, b", prices="p_a, p_b", chained=True))
    s.run(IndexNumbers("vol", "chain-link", values="a, b", prices="p_a, p_b", linking="one-quarter-overlap", reference="2002",
                       components=True))
    s.run(IndexNumbers("g", "contributions", values="a, b", prices="p_a, p_b", contribution_method="annual-overlap"))
    after = s["data"]
    assert after["pa20"]["2002"].mean() == pytest.approx(100)
    assert after["joined"].tolist() == pytest.approx(splice(data["p_a"], data["p_b"], "2002", "difference", False).tolist())
    assert after["defl"]["2002Q1"] == pytest.approx(100)
    assert np.allclose(after["vol"], chain_link(p * q, p, method="one-quarter-overlap", reference=2002)["total"], equal_nan=True)
    assert {"vol_a", "vol_b", "vol_discrepancy", "g", "g_a", "g_b"} <= set(after.names)
    script = s.script()
    assert "rebase(p_a, 2002)" in script and "with_chain_linked(" in script and "method='one-quarter-overlap'" in script
    ns = {"data": data}
    exec(script, ns)  # noqa: S102 - the session's own script
    pd.testing.assert_frame_equal(ns["data"].frame, after.frame)
    reopened = load_project(save_project(s, tmp_path / "index.pymx"))
    pd.testing.assert_frame_equal(reopened["data"].frame, after.frame)
    problems = IndexNumbers("x", "rebase", series="p_a").validate(s)
    assert problems == ["give the base"]
    assert IndexNumbers("pa20", "rebase", series="p_a", base="2002").validate(s)[0].startswith("data already has")
    assert "no series 'zz' in data" in IndexNumbers("v", "chain-link", values="a, zz", prices="p_a, p_b").validate(s)
