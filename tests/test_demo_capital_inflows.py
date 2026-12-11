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
    assert data.kind == "panel" and len(data.frame) == 20 * 74  # 20 countries, 2008Q1-2026Q2, balanced
    assert list(data.names) == ["fdi", "pdebt", "pequity", "other", "gdp"]
    assert data.frame.notna().all().all()
    assert "International Monetary Fund" in data.meta.license and "copyright-and-terms" in data.meta.license
    assert data.meta.extra["retrieved"] == "2026-12-11" and len(data.meta.extra["countries"]) == 20
    assert data.variables["pdebt"].source_key == "IMF.STA,BOP/*.L_NIL_T.P_F3.USD.Q"
    assert data.variables["gdp"].source_key == "IMF.RES,WEO/*.NGDPD.A"


def test_the_demo_builds_offline_with_the_numbers_it_shows(offline):
    s = demo("capital_inflows")
    assert all(r.ok for r in s.history) and not s.dirty
    countries = s["inflows_heatmap"].to_frame()
    types = s["types_heatmap"].to_frame()
    assert countries.shape == (24, 71) and types.shape == (5, 71)  # 20 countries, 3 regions and the composite; 2008Q4-2026Q2
    q = lambda p: pd.Period(p, "Q")
    em = s["em"].frame
    assert em.loc[q("2009Q2"), "total_gdp"] == pytest.approx(2.303, abs=1e-3)  # the 20's inflows, % of their GDP
    assert types.loc["total_gdp", q("2009Q2")] == pytest.approx(-1.339, abs=1e-3)  # the stop after Lehman
    assert types.loc["total_gdp", q("2015Q4")] == pytest.approx(-1.855, abs=1e-3)  # China's devaluation and outflows
    assert types.loc["pdebt_gdp", q("2022Q4")] == pytest.approx(-2.733, abs=1e-3)  # portfolio debt as the Fed tightened
    assert countries.loc["Composite", q("2026Q2")] == pytest.approx(-0.2515, abs=1e-4)


def test_a_cell_is_the_z_score_against_the_countrys_own_reference_span():
    s = demo("capital_inflows")
    x = s["by_country"].frame["inflows_MEX"]
    ref = x.loc[pd.Period("2008Q4", "Q"):pd.Period("2019Q4", "Q")]
    z = (x - ref.mean()) / ref.std(ddof=1)
    assert np.allclose(s["inflows_heatmap"].to_frame().loc["inflows_MEX"].to_numpy(float), z.loc["2008Q4":].to_numpy(), equal_nan=True)


def test_its_script_shows_the_live_imf_call_and_reads_the_snapshot():
    script = demo("capital_inflows").script()
    assert 'Dataset.read("sdmx://IMF/IMF.STA,BOP/ARG+BRA+' in script and ".L_NIL_T.D_F+P_F3+P_F5+O_F.USD.Q" in script
    assert "flows = Dataset.example('em_capital_flows')" in script


def test_its_headline_windows_open_on_views_they_have():
    from pymetrix.demos import headline
    from pymetrix.views import view_sections

    s = demo("capital_inflows")
    for obj, view in headline("capital_inflows")[0]:
        assert view in [t for t, _ in view_sections(s[obj])]
