"""Monetary policy rule benchmarks (pymetrix.policy_rules): each rule by hand, the published prescriptions of the
Federal Reserve (the Monetary Policy Report of July 2026 and the Board's policy-rules page of March 2018), the
unemployment-gap form, real-time prescriptions from vintages, the QPM recipe, the views and the dialog."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, PolicyRules, VintageTable, policy_rules
from pymetrix.errors import SpecificationError

FIXTURES = Path(__file__).parent / "fixtures"


def _quarters(n: int, start: str = "2020Q1") -> pd.PeriodIndex:
    return pd.period_range(start, periods=n, freq="Q", name="time")


def _small() -> Dataset:
    """Six quarters of made-up figures, small enough to work each rule out by hand."""
    frame = pd.DataFrame({"rate": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
                          "infl": [2.0, 2.4, 3.0, 3.2, 2.8, 2.6],
                          "gap": [-1.0, -0.5, 0.0, 0.5, 1.0, 1.2],
                          "rstar": [0.5, 0.5, 0.6, 0.6, 0.7, 0.7]}, index=_quarters(6))
    return Dataset.from_frame(frame)


@pytest.mark.reference("policy_rules", ref="hand calculation of each rule's formula (Monetary Policy Report, July 2026, Box 4, "
                                            "Table A; inertial rule: the Board's policy-rules page, March 2018)",
                       what="Taylor, balanced-approach, inertial, first-difference and custom prescriptions on six quarters",
                       tol="1e-12")
def test_each_rule_by_hand():
    r = policy_rules(_small(), rate="rate", inflation="infl", gap="gap", neutral_rate="rstar", inflation_target=2.0,
                     custom={"hawk": {"inflation": 1.0, "gap": 0.25, "smoothing": 0.5}, "fd2": {"inflation": 0.2, "gap": 0.3, "difference": True}})
    p = r.prescriptions
    assert list(p.columns) == ["Taylor (1993)", "Balanced approach", "Adjusted Taylor (1993)", "Inertial", "First difference", "hawk", "fd2"]
    q = pd.Period("2021Q2", "Q")  # the sixth quarter: R[-1] = 3.0, pi = 2.6, gap = 1.2, gap four quarters earlier -0.5, r* = 0.7
    assert p.loc[q, "Taylor (1993)"] == pytest.approx(0.7 + 2.6 + 0.5 * 0.6 + 0.5 * 1.2, abs=1e-12)          # 4.2
    assert p.loc[q, "Balanced approach"] == pytest.approx(0.7 + 2.6 + 0.5 * 0.6 + 1.0 * 1.2, abs=1e-12)      # 4.8
    assert p.loc[q, "Adjusted Taylor (1993)"] == pytest.approx(4.2, abs=1e-12)  # the rule never below the bound: Z = 0
    assert p.loc[q, "Inertial"] == pytest.approx(0.85 * 3.0 + 0.15 * 4.8, abs=1e-12)                        # 3.27
    assert p.loc[q, "First difference"] == pytest.approx(3.0 + 0.5 * 0.6 + 0.5 * (1.2 + 0.5), abs=1e-12)    # 4.15
    assert p.loc[q, "hawk"] == pytest.approx(0.5 * 3.0 + 0.5 * (0.7 + 2.6 + 1.0 * 0.6 + 0.25 * 1.2), abs=1e-12)
    assert p.loc[q, "fd2"] == pytest.approx(3.0 + 0.2 * 0.6 + 0.3 * 1.7, abs=1e-12)
    first = pd.Period("2020Q1", "Q")
    assert np.isnan(p.loc[first, "Inertial"]) and np.isnan(p.loc[first, "First difference"])  # no rate a quarter earlier
    assert np.isnan(p.loc[pd.Period("2020Q4", "Q"), "First difference"])  # no gap four quarters earlier
    rng = r.range.loc[q]
    assert (rng["low"], rng["high"]) == (pytest.approx(3.27), pytest.approx(4.8))
    assert rng["median"] == pytest.approx(np.median(p.loc[q].to_numpy()))
    assert r.deviations.loc[q, "Taylor (1993)"] == pytest.approx(3.5 - 4.2)
    frame = r.to_frame()
    assert list(frame.columns[:1]) == ["rate"] and list(frame.columns[-3:]) == ["low", "median", "high"]


@pytest.mark.reference("policy_rules", ref="Federal Reserve Board, Policy Rules and How Policymakers Use Them (Principles and "
                                            "Practice, 8 March 2018): the Taylor rule's worked example",
                       what="Taylor (1993) prescribes 4 percent with inflation at the 2 percent objective, output at potential and r* = 2; "
                            "1.5 times a rise in inflation, 0.5 times the gap", tol="1e-12")
def test_the_boards_worked_example_of_the_taylor_rule():
    frame = pd.DataFrame({"rate": [4.0, 4.0, 4.0], "infl": [2.0, 3.0, 2.0], "gap": [0.0, 0.0, 1.0]}, index=_quarters(3))
    taylor = policy_rules(Dataset.from_frame(frame), rate="rate", inflation="infl", gap="gap", rules=["taylor"]).prescriptions.iloc[:, 0]
    assert taylor.tolist() == pytest.approx([4.0, 5.5, 4.5], abs=1e-12)


def _published(name: str) -> pd.DataFrame:
    frame = pd.read_csv(FIXTURES / name, comment="#")
    frame.index = pd.PeriodIndex(frame.pop("period"), freq="Q", name="time")
    return frame


def _through(rule: pd.Series, rate: pd.Series, elb: float, which: list[str]) -> PolicyRules:
    """The prescriptions with the Taylor (and balanced-approach) prescription set to a published column: zero inflation,
    objective and gap, and the neutral rate the column."""
    data = Dataset.from_frame(pd.DataFrame({"rate": rate, "zero": 0.0, "rule": rule}))
    return policy_rules(data, rate="rate", inflation="zero", gap="zero", inflation_target=0.0, neutral_rate="rule", elb=elb, rules=which)


@pytest.mark.reference("policy_rules", ref="Federal Reserve, Monetary Policy Report, July 2026, Box 4, Figure A (the data of its "
                                            "accessible version)",
                       what="the adjusted Taylor (1993) prescriptions, 2019Q1-2026Q1, from the published Taylor (1993) prescriptions "
                            "and the target range's midpoint", tol="0.006 (the published two decimals)")
def test_the_adjusted_taylor_rule_reproduces_the_july_2026_report():
    pub = _published("fed_mpr_2026_07_box4.csv")
    # the federal funds rate (the target range's midpoint, quarterly average) matters only while Z is building or paid
    # back: 2020Q2-2021Q4 at 0.125 (the range 0 to 1/4); 2022Q1 about 0.17 (the rise of 16 March), any value below the
    # Taylor prescription less Z gives the same result
    rate = pd.Series(np.nan, index=pub.index)
    rate.loc["2020Q2":"2021Q4"] = 0.125
    rate.loc["2022Q1"] = 0.17
    r = _through(pub["taylor"], rate, 0.125, ["taylor", "adjusted_taylor"])
    adjusted = r.prescriptions["Adjusted Taylor (1993)"]
    assert np.abs(adjusted - pub["adjusted_taylor"]).max() < 0.006
    assert adjusted.loc["2022Q1"] == pytest.approx(6.935, abs=1e-9)  # Z = 0.725 still to make up in 2022Q1, published 6.93
    assert r.inputs["shortfall Z"].loc["2022Q1"] == pytest.approx(0.725, abs=1e-9)
    assert r.inputs["shortfall Z"].loc["2022Q2"] == 0.0


@pytest.mark.reference("policy_rules", ref="Federal Reserve Board, Policy Rules and How Policymakers Use Them (8 March 2018), "
                                            "Figure 1 (the data of its accessible version)",
                       what="the inertial prescriptions, 2000Q1-2017Q3, from the published balanced-approach prescriptions and the "
                            "effective federal funds rate; the ELB-adjusted prescriptions (the make-up rule on the balanced approach, "
                            "ELB 0) the same way", tol="0.01 (the published two decimals)")
def test_the_inertial_and_elb_adjusted_rules_reproduce_the_boards_2018_page():
    pub = _published("fed_policy_rules_2018.csv")
    r = _through(pub["balanced_approach"], pub["ffr"], 0.0, ["taylor", "adjusted_taylor", "inertial"])
    inertial = r.prescriptions["Inertial"]
    assert np.abs(inertial - pub["inertial"]).iloc[1:].max() < 0.01  # 0.85 FFR[-1] + 0.15 balanced approach
    adjusted = r.prescriptions["Adjusted Taylor (1993)"]  # here the make-up rule on the balanced approach, ELB 0, as on that page
    assert np.abs(adjusted - pub["elb_adjusted"]).max() < 1e-9  # held at zero from 2008Q4 to 2017Q3, as published
    assert adjusted.loc["2017Q3"] == 0.0 and pub["balanced_approach"].loc["2017Q3"] == pytest.approx(1.99)


def test_the_unemployment_gap_form_is_the_reports():
    frame = pd.DataFrame({"rate": [1.0, 1.25, 1.5, 1.75, 2.0], "infl": [2.5, 2.6, 2.7, 2.8, 3.0],
                          "u": [5.0, 4.8, 4.6, 4.4, 4.0], "ulr": [4.2, 4.2, 4.2, 4.3, 4.3]}, index=_quarters(5))
    r = policy_rules(Dataset.from_frame(frame), rate="rate", inflation="infl", unemployment="u", long_run_unemployment="ulr",
                     neutral_rate=1.0, rules=["taylor", "balanced_approach", "first_difference"])
    q = pd.Period("2021Q1", "Q")
    p = r.prescriptions.loc[q]
    assert p["Taylor (1993)"] == pytest.approx(1.0 + 3.0 + 0.5 * 1.0 + (4.3 - 4.0), abs=1e-12)           # R^T93 of Table A
    assert p["Balanced approach"] == pytest.approx(1.0 + 3.0 + 0.5 * 1.0 + 2 * (4.3 - 4.0), abs=1e-12)   # R^BA
    assert p["First difference"] == pytest.approx(1.75 + 0.5 * 1.0 - (4.0 - 5.0), abs=1e-12)           # R^FD: u's own change
    assert r.inputs.loc[q, "gap"] == pytest.approx(2 * (4.3 - 4.0))
    assert "okun=2" in r.rules.loc["Taylor (1993)", "parameters"]
    half = policy_rules(Dataset.from_frame(frame), rate="rate", inflation="infl", unemployment="u", long_run_unemployment=4.2,
                        neutral_rate=1.0, okun=1.0, rules=["taylor"])
    assert half.prescriptions.loc[q].iloc[0] == pytest.approx(1.0 + 3.0 + 0.5 + 0.5 * 1.0 * (4.2 - 4.0), abs=1e-12)


def test_real_time_prescriptions_use_the_vintages():
    periods = _quarters(6, "2010Q1")
    data = Dataset.from_frame(pd.DataFrame({"rate": [1.0] * 6, "infl": [2.0] * 6, "gap": [9.0] * 6}, index=periods))
    # the gap as published: each quarter first appears a month after it ends, and every figure is revised up by 1 the
    # next quarter
    columns = {}
    for k in range(6):
        day = (periods[k].end_time + pd.Timedelta(days=30)).normalize()
        col = pd.Series(np.nan, index=periods)
        col.iloc[:k + 1] = [float(j) + (1.0 if j < k else 0.0) for j in range(k + 1)]  # first release j, later j + 1
        columns[day] = col
    vint = VintageTable("gap", pd.DataFrame(columns))
    rt = policy_rules(data, rate="rate", inflation="infl", gap="gap", neutral_rate=1.0, vintages=vint,
                      rules=["taylor", "first_difference"])
    taylor = rt.prescriptions["Taylor (1993)"]
    assert taylor.tolist() == pytest.approx([3.0 + 0.5 * j for j in range(6)])  # each gap as first published, j
    fd = rt.prescriptions["First difference"]
    # in the vintage that first has quarter 5 (gap 5), quarter 1's gap reads 2 (revised): 1 + 0 + 0.5 (5 - 2)
    assert fd.iloc[5] == pytest.approx(1.0 + 0.5 * (5.0 - 2.0))
    assert rt.provenance.resolved["vintages_used"]["gap"]["2010Q3"] == str((periods[2].end_time + pd.Timedelta(days=30)).date())
    assert "first published" in rt.real_time
    # 130 days after each quarter's end the next quarter's release is out (121 days): the figure revised once
    later = policy_rules(data, rate="rate", inflation="infl", gap="gap", neutral_rate=1.0, vintages=vint, vintage_lag=130, rules=["taylor"])
    assert later.prescriptions.iloc[:5, 0].tolist() == pytest.approx([3.0 + 0.5 * (j + 1) for j in range(5)])
    assert later.prescriptions.iloc[5, 0] == pytest.approx(5.5)  # the last quarter: no later vintage, its first release stands
    final = policy_rules(data, rate="rate", inflation="infl", gap="gap", neutral_rate=1.0, rules=["taylor"])
    assert final.prescriptions.iloc[:, 0].tolist() == pytest.approx([7.5] * 6)  # the dataset's own (latest) gap, 9


def test_the_qpm_recipe():
    from pymetrix import templates

    filtered = templates.qpm().system().filter(Dataset.example("sample_open_economy"))
    r = policy_rules(filtered, rate="rs", inflation="pi4", gap="y_gap", inflation_target="pi_tar", neutral_rate="rr_bar")
    q = pd.Period("2024Q4", "Q")
    f = filtered.frame.loc[q]
    assert r.prescriptions.loc[q, "Taylor (1993)"] == pytest.approx(f["rr_bar"] + f["pi4"] + 0.5 * (f["pi4"] - f["pi_tar"]) + 0.5 * f["y_gap"])
    assert r.last == q and r.provenance.method["neutral_rate"] == "series rr_bar"
    assert r.provenance.method["inflation_target"] == "series pi_tar"


def test_the_views_and_the_result():
    from pymetrix.views import sections

    r = policy_rules(_small(), rate="rate", inflation="infl", gap="gap", neutral_rate=0.5)
    titles = [t for t, _ in sections(r)]
    assert titles[:1] == ["Summary"] and {"Prescriptions", "Deviations", "Inputs", "Rules", "Provenance"} <= set(titles)
    assert r.summary().rows and "Policy rule prescriptions, 2021Q2" == r.summary().title
    assert len(r.plot().panels[0].layers) == 1 + 5 + 1 + 1  # the range, five rules, the actual rate and zero
    assert len(r.plot(kind="range").panels[0].layers) == 3
    assert repr(r).startswith("<PolicyRules: 5 rules, 2021Q2")
    assert r.provenance.resolved == {"per_year": 4}
    assert set(r.rules["source"]) >= {"Federal Reserve, Monetary Policy Report, July 2026, Box 4, Table A"}
    assert isinstance(r.to_frame("Rules"), pd.DataFrame)


@pytest.mark.parametrize("kwargs, match", [
    ({"gap": "gap", "unemployment": "infl"}, "either gap"),
    ({}, "either gap"),
    ({"unemployment": "gap"}, "long_run_unemployment"),
    ({"gap": "gap", "rules": ["taylor", "mccallum"]}, "unknown rule"),
    ({"gap": "gap", "custom": {"taylor": {}}}, "name of a standard rule"),
    ({"gap": "gap", "custom": {"x": {"beta": 1}}}, "unknown beta"),
    ({"gap": "gap", "smoothing": 1.0}, "smoothing"),
    ({"gap": "nothing"}, "no series 'nothing'"),
    ({"gap": "gap", "vintage_lag": 30}, "vintages too"),
])
def test_mistakes_are_explained(kwargs, match):
    with pytest.raises(SpecificationError, match=match):
        policy_rules(_small(), rate="rate", inflation="infl", **kwargs)


def test_the_dialog_records_and_replays_the_call():
    from pymetrix.commands import COMMANDS, PolicyRuleBenchmarks, Session
    from pymetrix.commands.menus import menu_order

    s = Session()
    s.objects["data"] = _small()
    s.run(PolicyRuleBenchmarks("rate", "infl", gap="gap", neutral_rate="rstar", name="rules"))
    assert s.history[-1].code == "rules = policy_rules(data, 'rate', 'infl', gap='gap', neutral_rate='rstar')"
    direct = policy_rules(s["data"], rate="rate", inflation="infl", gap="gap", neutral_rate="rstar")
    pd.testing.assert_frame_equal(s["rules"].prescriptions, direct.prescriptions)
    s.run(PolicyRuleBenchmarks("rate", "infl", slack="unemployment", unemployment="gap", long_run_unemployment="0.5", inertial=False,
                               custom_name="hawk", custom_inflation=1.0, elb=0.0, name="other"))
    code = s.history[-1].code
    assert "unemployment='gap'" in code and "long_run_unemployment=0.5" in code and "elb=0.0" in code and "'hawk'" in code
    assert "Inertial" not in s["other"].prescriptions.columns and "hawk" in s["other"].prescriptions.columns
    ns = {**s.initial, "data": _small()}
    exec(s.script(), ns)  # noqa: S102 - the recorded script replays
    pd.testing.assert_frame_equal(ns["rules"].prescriptions, s["rules"].prescriptions)
    pd.testing.assert_frame_equal(ns["other"].prescriptions, s["other"].prescriptions)
    assert PolicyRuleBenchmarks("rate", "infl", data="data").validate(s)  # no gap chosen
    assert PolicyRuleBenchmarks("rate", "infl", gap="gap", neutral_rate="nothing").validate(s)
    assert PolicyRuleBenchmarks("rate", "infl", gap="gap", taylor=False, balanced_approach=False, adjusted_taylor=False, inertial=False,
                                first_difference=False).validate(s)
    assert not PolicyRuleBenchmarks("rate", "infl", gap="gap", neutral_rate="1.5").validate(s)
    places = {info.cls.__name__: path for info, path in menu_order(list(COMMANDS.values()))}
    assert places["PolicyRuleBenchmarks"] == "Model → Policy → Policy rule benchmarks…"
