"""Vintage coverage of a real-time study of the multivariate filter: a study with only GDP vintaged takes the other
inputs from the latest data, where a cut by period cannot leave out a later revision of an earlier period. The
acceptance case (independent QA, December 2026): the year's one-year-ahead consensus updated by 4 points eight days
after the end's GDP release moves a GDP-only study's estimate "as of" the GDP release, so such a study is labelled
partial real time and ``strict=True`` refuses it; with every populated input vintaged the dated estimate does not move."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Report, real_time, templates
from pymetrix.real_time_study import RealTimeError
from pymetrix.vintages import VintageTable

YEARS = pd.period_range("2000", "2024", freq="Y")
GDP_DAY, CONSENSUS_DAY = pd.Timestamp("2025-02-12"), pd.Timestamp("2025-02-20")
C1 = "obs_growth_c1"


def _latest(update: float) -> pd.DataFrame:
    """The latest data: the last year's one-year-ahead consensus 2.4 when first out, then 2.4 + ``update``."""
    rng = np.random.default_rng(7)
    growth = 2.5 + np.cumsum(rng.normal(0, .4, len(YEARS))) * .3
    ahead = np.r_[growth[1:], 0.0] + rng.normal(0, .3, len(YEARS))
    ahead[-1] = 2.4 + update
    return pd.DataFrame({"obs_l_gdp": 400 + np.cumsum(growth), "obs_pi": 2 + rng.normal(0, .5, len(YEARS)),
                         "obs_growth_c0": growth + rng.normal(0, .3, len(YEARS)), C1: ahead}, index=YEARS)


def _tables(latest: pd.DataFrame, update: float) -> dict[str, VintageTable]:
    """A vintage a year, on 12 February after it: each year's figures (and the consensus for it) first out then; the
    last year's consensus updated on 20 February 2025, after its GDP release."""
    days = [pd.Timestamp(f"{p.year + 1}-02-12") for p in YEARS]
    out = {}
    for name in latest:
        frame = pd.DataFrame({d: latest[name].where(latest.index <= p) for d, p in zip(days, YEARS)})
        if name == C1:
            frame[GDP_DAY] = frame[GDP_DAY].where(frame.index != YEARS[-1], 2.4)
            frame[CONSENSUS_DAY] = latest[name]
        out[name] = VintageTable(name, frame, "synthetic")
    return out


def _study(update: float, names: list[str], **options):
    latest = _latest(update)
    tables = _tables(latest, update)
    system = templates.mvf(unemployment=False, g_ss=3, consensus="growth").system()
    unobserved = {f"obs_growth_c{j}": np.nan for j in range(2, 6)}  # the longer horizons: empty, so not inputs to cover
    return real_time(system, Dataset.from_frame(latest.assign(**unobserved)), ["2024"], vintages=[tables[n] for n in names], **options)


def test_a_gdp_only_study_is_labelled_partial_and_strict_refuses_it():
    base, moved = _study(0.3, ["obs_l_gdp"]), _study(4.3, ["obs_l_gdp"])
    assert base.estimates["as of"].iloc[0] == moved.estimates["as of"].iloc[0] == "2025-02-12"
    assert abs(moved.real.iloc[0] - base.real.iloc[0]) > 0.1  # the later consensus release leaks into the dated estimate
    coverage = "obs_l_gdp vintaged; obs_pi, obs_growth_c0, obs_growth_c1 from latest data"
    assert base.estimates["coverage"].iloc[0] == f"partial: {coverage}"
    kind = base.provenance.method["type"]
    assert kind.startswith(f"partial real time: {coverage}") and base.provenance.method["coverage"] == coverage
    assert base.provenance.spec["inputs"] == {"vintaged": ["obs_l_gdp"], "latest": ["obs_pi", "obs_growth_c0", C1]}
    assert f"Coverage: {coverage}" in str(base.summary())
    report = Report("t")
    report.add(base, "MVF real-time estimates", sections=["Estimates"])
    assert report._appendix()._flat()["method"].iloc[0].startswith("partial real time: obs_l_gdp vintaged")
    with pytest.raises(RealTimeError, match="obs_pi, obs_growth_c0, obs_growth_c1 would come from the latest data"):
        _study(0.3, ["obs_l_gdp"], strict=True)


def test_with_every_input_vintaged_the_dated_estimate_ignores_the_later_release():
    names = ["obs_l_gdp", "obs_pi", "obs_growth_c0", C1]
    base, moved = _study(0.3, names, strict=True), _study(4.3, names, strict=True)
    assert moved.real.iloc[0] == pytest.approx(base.real.iloc[0], abs=1e-10)
    assert moved.final.iloc[0] != pytest.approx(base.final.iloc[0], abs=1e-3)  # the final estimate sees it
    assert base.estimates["coverage"].iloc[0] == "full: obs_l_gdp, obs_pi, obs_growth_c0, obs_growth_c1 vintaged"
    assert base.provenance.method["type"].startswith("real time: ")


def test_an_input_declared_fixed_counts_as_covered():
    rt = _study(0.3, ["obs_l_gdp", "obs_growth_c0", C1], fixed="obs_pi", strict=True)
    assert rt.estimates["coverage"].iloc[0] == ("full: obs_l_gdp, obs_growth_c0, obs_growth_c1 vintaged; "
                                                "obs_pi fixed (known in advance)")
    with pytest.raises(Exception, match="not in the data"):
        _study(0.3, ["obs_l_gdp"], fixed="nothing")
