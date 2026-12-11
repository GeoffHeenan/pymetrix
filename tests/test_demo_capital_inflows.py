"""The capital inflows demo (pymetrix.demo("capital_inflows")): built offline from the bundled IMF snapshot, with the
numbers its heatmaps show."""

import socket

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, demo


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_the_snapshot_says_where_it_comes_from():
    data = Dataset.example("em_capital_flows")
    assert data.kind == "panel" and len(data.frame) == 20 * 106  # 20 countries, 2000Q1-2026Q2
    assert list(data.names) == ["fdi", "pdebt", "pequity", "other", "sdr", "gdp"]
    assert data.frame.loc[(slice(None), slice(pd.Period("2008Q1", "Q"), None)), :].notna().all().all()  # balanced from 2008Q1
    first = data.frame["fdi"].dropna().reset_index().groupby("country")["time"].min().astype(str)
    assert first[first != "2000Q1"].to_dict() == {"CHN": "2007Q1", "IND": "2008Q1", "MYS": "2002Q1"}  # unbroken runs
    sdr = data.frame["sdr"].groupby(level="time").sum()
    assert sdr[sdr.abs() > 1000].index.astype(str).tolist() == ["2009Q3", "2021Q3"]  # the IMF's two allocations
    assert "International Monetary Fund" in data.meta.license and "copyright-and-terms" in data.meta.license
    assert data.meta.extra["retrieved"] == "2026-12-11" and len(data.meta.extra["countries"]) == 20
    assert data.variables["pdebt"].source_key == "IMF.STA,BOP/*.L_NIL_T.P_F3.USD.Q"
    assert data.variables["sdr"].source_key == "IMF.STA,BOP/*.L_NIL_T.O_F12_S1N.USD.Q"
    assert data.variables["gdp"].source_key == "IMF.RES,WEO/*.NGDPD.A"


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    s = demo("capital_inflows")
    assert all(r.ok for r in s.history) and not s.dirty
    countries = s["inflows_heatmap"].to_frame()
    types = s["types_heatmap"].to_frame()
    surges = s["surges_heatmap"].to_frame()
    assert countries.shape == (24, 71) and types.shape == (5, 71)  # 20 countries, 3 regions and the composite; 2008Q4-2026Q2
    assert surges.shape == s["stops_heatmap"].to_frame().shape == (23, 78)  # 20 countries and 3 regional averages; 2007Q1-2026Q2
    q = lambda p: pd.Period(p, "Q")
    em = s["em"].frame
    assert em.loc[q("2009Q2"), "total_gdp"] == pytest.approx(2.303, abs=1e-3)  # the 20's inflows, % of their GDP
    assert em.loc[:q("2008Q3"), "total_gdp"].isna().all()  # totals over the 20 from 2008, when all 20 report
    assert types.loc["total_gdp", q("2009Q2")] == pytest.approx(-1.320, abs=1e-3)  # the stop after Lehman
    assert types.loc["total_gdp", q("2015Q4")] == pytest.approx(-1.836, abs=1e-3)  # China's devaluation and outflows
    assert types.loc["pdebt_gdp", q("2022Q4")] == pytest.approx(-2.733, abs=1e-3)  # portfolio debt as the Fed tightened
    assert types.loc["other_gdp", q("2021Q3")] == pytest.approx(0.123, abs=1e-3)  # the SDR allocation left out
    assert countries.loc["Composite", q("2026Q2")] == pytest.approx(-0.2320, abs=1e-4)
    count = s["flows"].frame["surges"].unstack("country")
    assert count.loc[q("2007Q4")].mean() == pytest.approx(2.471, abs=1e-3)  # the pre-crisis boom: 17 countries with all four rules
    assert count.loc[q("2009Q2")].mean() == pytest.approx(0.389, abs=1e-3)  # after Lehman
    assert count["BRA"].loc[q("2007Q2"):q("2008Q2")].tolist() == [4, 4, 3, 3, 0]
    stops = s["flows"].frame["stops"].unstack("country")
    assert stops.loc[q("2007Q4")].mean() == 0  # no stops in the boom
    assert stops.loc[q("2009Q2")].mean() == pytest.approx(2.0, abs=1e-3)  # after Lehman
    assert stops.loc[q("2020Q2")].mean() == pytest.approx(1.05, abs=1e-3)  # COVID
    assert stops["BRA"].loc[q("2008Q3"):q("2009Q4")].tolist() == [0, 0, 2, 2, 2, 0]
    assert {c: str(count[c].first_valid_index()) for c in ("CHN", "IND", "MYS")} == {"CHN": "2013Q3", "IND": "2014Q3", "MYS": "2008Q3"}


def test_a_cell_is_the_z_score_against_the_countrys_own_reference_span():
    s = demo("capital_inflows")
    x = s["by_country"].frame["inflows_MEX"]
    ref = x.loc[pd.Period("2008Q4", "Q"):pd.Period("2019Q4", "Q")]
    z = (x - ref.mean()) / ref.std(ddof=1)
    assert np.allclose(s["inflows_heatmap"].to_frame().loc["inflows_MEX"].to_numpy(float), z.loc["2008Q4":].to_numpy(), equal_nan=True)


def test_its_script_shows_the_live_imf_call_and_reads_the_snapshot():
    script = demo("capital_inflows").script()
    assert 'Dataset.read("sdmx://IMF/IMF.STA,BOP/ARG+BRA+' in script and ".L_NIL_T.D_F+P_F3+P_F5+O_F+O_F12_S1N.USD.Q" in script
    assert "flows = Dataset.example('em_capital_flows')" in script


def test_its_headline_windows_open_on_views_they_have():
    from pymetrix.demos import headline
    from pymetrix.views import view_sections

    s = demo("capital_inflows")
    for obj, view in headline("capital_inflows")[0]:
        assert view in [t for t, _ in view_sections(s[obj])]


def test_the_surge_and_stop_counts_are_the_four_published_rules():
    """Each rule and its mirror image recomputed by hand for Mexico (and the full sample for Ghosh et al.'s second percentile)."""
    s = demo("capital_inflows")
    f = s["flows"].frame
    raw = Dataset.example("em_capital_flows").frame  # the demo replaced other with other - sdr
    total = (raw["fdi"] + raw["pdebt"] + raw["pequity"] + raw["other"] - raw["sdr"]).unstack("country")
    gdp = f["gdp"].unstack("country")
    c4 = total.rolling(4).sum()
    inflows = 100 * c4 / gdp
    x, mex = inflows["MEX"], f.xs("MEX", level="country")

    change = c4["MEX"] - c4["MEX"].shift(4)
    z = (change - change.rolling(20).mean()) / change.rolling(20).std(ddof=1)  # Forbes and Warnock: 2 SD over 5 years
    fw = (z > 2).astype(float).where(z.notna())
    assert np.allclose(mex["forbes_warnock"], fw, equal_nan=True)
    fw_stop = (z < -2).astype(float).where(z.notna())
    assert np.allclose(mex["forbes_warnock_stop"], fw_stop, equal_nan=True)

    own = x.rank() > 0.7 * x.count()  # Ghosh et al.'s threshold: top 30% of the country's and of all 20's readings
    everyone = inflows.stack().rank() > 0.7 * inflows.stack().count()
    gh = (own & everyone.xs("MEX", level=1).reindex(x.index, fill_value=False)).astype(float).where(x.notna())
    assert np.allclose(mex["ghosh_threshold"], gh, equal_nan=True)
    low = x.rank() <= 0.3 * x.count()  # and their outflows: the bottom 30% of both
    low_all = inflows.stack().rank() <= 0.3 * inflows.stack().count()
    gh_stop = (low & low_all.xs("MEX", level=1).reindex(x.index, fill_value=False)).astype(float).where(x.notna())
    assert np.allclose(mex["ghosh_threshold_stop"], gh_stop, equal_nan=True)

    v = x.dropna().sort_values()  # Ghosh et al.'s clusters: the best split of the sorted readings into three runs
    a = v.to_numpy()
    ss = lambda lo, hi: ((a[lo:hi] - a[lo:hi].mean()) ** 2).sum()
    i, j = min(((i, j) for i in range(1, len(a) - 1) for j in range(i + 1, len(a))), key=lambda c: ss(0, c[0]) + ss(*c) + ss(c[1], len(a)))
    km = pd.Series(0.0, index=v.index)
    km.iloc[j:] = 1.0  # the highest cluster
    assert np.allclose(mex["ghosh_clusters"], km.reindex(x.index), equal_nan=True)
    km_stop = pd.Series(0.0, index=v.index)
    km_stop.iloc[:i] = 1.0  # the lowest
    assert np.allclose(mex["ghosh_clusters_stop"], km_stop.reindex(x.index), equal_nan=True)

    y = x.dropna()  # Hamilton: y[t] on a constant and y[t-8] .. y[t-11]; a surge more than one SD above the fit
    lags = pd.concat({k: y.shift(k) for k in range(8, 12)}, axis=1).dropna()
    X = np.column_stack([np.ones(len(lags)), lags.to_numpy()])
    beta = np.linalg.lstsq(X, y.loc[lags.index].to_numpy(), rcond=None)[0]
    cycle = (y.loc[lags.index] - X @ beta).reindex(x.index)
    ham = (cycle > cycle.std(ddof=1)).astype(float).where(cycle.notna())
    assert np.allclose(mex["hamilton"], ham, equal_nan=True)
    ham_stop = (cycle < -cycle.std(ddof=1)).astype(float).where(cycle.notna())
    assert np.allclose(mex["hamilton_stop"], ham_stop, equal_nan=True)

    assert np.allclose(mex["surges"], fw + gh + km.reindex(x.index) + ham, equal_nan=True)
    assert np.allclose(mex["stops"], fw_stop + gh_stop + km_stop.reindex(x.index) + ham_stop, equal_nan=True)
    assert set(np.unique(f["surges"].dropna())) == set(np.unique(f["stops"].dropna())) == {0, 1, 2, 3, 4}
