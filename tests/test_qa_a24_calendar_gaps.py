"""Calendar gaps in the a24 price and policy tools (independent QA of 0.1.0a24, December 2026).

Contributions to growth of chained Fisher and Laspeyres indices took the period before as the row before: with
2024Q2 missing, the year-on-year change to 2024Q4 was measured from 2023Q3 (56.25% instead of 25%). A gap now
blanks the changes that need a link across it; annual-overlap volumes, which are linked through the year before's
prices rather than period to period, are unaffected.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix.indexnumbers import contributions_to_growth

QUARTERS = pd.period_range("2023Q1", "2024Q4", freq="Q")
Q = pd.DataFrame({"a": [40, 40, 40, 50, 55, 57, 60, 62.5], "b": [40, 40, 40, 50, 55, 57, 60, 62.5]}, index=QUARTERS)
P = pd.DataFrame(1.0, index=QUARTERS, columns=["a", "b"])  # constant prices: total volume 80 in 2023Q3, 100 in 2023Q4, 125 in 2024Q4
GAP = pd.Period("2024Q2")


def _blank(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out.loc[GAP] = np.nan
    return out


@pytest.mark.parametrize("method", ["fisher", "laspeyres"])
@pytest.mark.parametrize("how", ["missing date", "dated blank"])
def test_a_chained_index_needs_every_link_of_the_year(method, how):
    full = contributions_to_growth(quantities=Q, prices=P, method=method, change="year")
    assert full.loc["2024Q4"].tolist() == pytest.approx([12.5, 12.5, 25.0])
    q, p = (Q.drop(GAP), P.drop(GAP)) if how == "missing date" else (_blank(Q), P)
    out = contributions_to_growth(quantities=q, prices=p, method=method, change="year")
    assert list(out.index) == list(q.index)  # the periods given, no rows added
    assert out.loc["2024Q4"].isna().all()  # not 56.25, the change from 2023Q3
    assert out.loc["2024Q1"].tolist() == pytest.approx(full.loc["2024Q1"].tolist())  # a year whose links are all there


@pytest.mark.parametrize("method", ["fisher", "laspeyres"])
def test_the_period_change_after_a_gap_is_blank(method):
    out = contributions_to_growth(quantities=Q.drop(GAP), prices=P.drop(GAP), method=method)
    assert out.loc["2024Q3"].isna().all()  # not the change from 2024Q1
    assert out.loc["2024Q4", "total"] == pytest.approx(100 * (125 / 120 - 1))


def test_annual_overlap_links_through_the_year_before():
    full = contributions_to_growth(quantities=Q, prices=P, method="annual-overlap", change="year")
    gap = contributions_to_growth(quantities=Q.drop(GAP), prices=P.drop(GAP), method="annual-overlap", change="year")
    assert full.loc["2024Q4"].tolist() == pytest.approx([12.5, 12.5, 25.0])
    assert gap.loc["2024Q4"].tolist() == pytest.approx(full.loc["2024Q4"].tolist())


# The inertial policy rule took the rate of the row before as last period's: with 2024Q2 missing, 2024Q3's
# prescription used 2024Q1's 1% (1.45%) instead of none; with 2024Q2's 3% it is 3.15%.
RATES = pd.DataFrame({"r": [1.0, 3.0, 2.0, 2.0], "pi": [2.0] * 4, "gap": [0.0, 0.0, 0.0, 0.0]},
                     index=pd.period_range("2024Q1", "2024Q4", freq="Q"))


def _rules(frame):
    from pymetrix.policy_rules import policy_rules

    return policy_rules(frame, "r", "pi", gap="gap", rules=["inertial", "first_difference", "balanced_approach"],
                        inflation_target=2.0, neutral_rate=2.0).prescriptions


def test_the_inertial_rule_needs_last_periods_rate():
    full = _rules(RATES)
    assert full.loc["2024Q3", "Inertial"] == pytest.approx(3.15)  # 0.85 x 3 + 0.15 x 4
    gap = _rules(RATES.drop(GAP))
    assert list(gap.index) == [p for p in RATES.index if p != GAP]
    assert np.isnan(gap.loc["2024Q3", "Inertial"])  # not 0.85 x 1 + 0.15 x 4 = 1.45
    assert gap.loc["2024Q4", "Inertial"] == pytest.approx(full.loc["2024Q4", "Inertial"])
    assert gap.loc["2024Q3", "Balanced approach"] == pytest.approx(4.0)  # rules without a lag are unaffected


def test_the_first_difference_rule_needs_the_year_before():
    quarters = pd.period_range("2023Q1", "2024Q4", freq="Q")
    frame = pd.DataFrame({"r": np.linspace(1, 4.5, 8), "pi": [2.0] * 8, "gap": np.arange(8.0)}, index=quarters)
    full = _rules(frame)
    assert full.loc["2024Q2", "First difference"] == pytest.approx(frame.loc["2024Q1", "r"] + 0.5 * (5.0 - 1.0))
    gap = _rules(frame.drop(pd.Period("2023Q3")))  # the year-ago slack of 2024Q3 is missing
    assert np.isnan(gap.loc["2024Q3", "First difference"])
    assert gap.loc["2024Q4", "First difference"] == pytest.approx(full.loc["2024Q4", "First difference"])


@pytest.mark.parametrize("freq,start", [("M", "2023-01"), ("Y", "2015")])
def test_the_same_at_monthly_and_annual_frequencies(freq, start):
    periods = pd.period_range(start, periods=30 if freq == "M" else 8, freq=freq)
    rng = np.random.default_rng(1)
    q = pd.DataFrame(rng.uniform(40, 60, (len(periods), 2)), index=periods, columns=["a", "b"])
    p = pd.DataFrame(1.0, index=periods, columns=["a", "b"])
    gone = periods[-3]
    out = contributions_to_growth(quantities=q.drop(gone), prices=p.drop(gone), method="fisher", change="year")
    assert out.loc[periods[-2]].isna().all()  # its year runs through the missing period (annual: its year before is it)
    assert out.loc[periods[-4]].tolist() == pytest.approx(
        contributions_to_growth(quantities=q, prices=p, method="fisher", change="year").loc[periods[-4]].tolist())
    rates = pd.DataFrame({"r": np.linspace(1, 3, len(periods)), "pi": 2.0, "gap": 0.0}, index=periods)
    rules = _rules(rates.drop(gone))
    assert np.isnan(rules.loc[periods[-2], "Inertial"])  # the period after the gap has no last-period rate
    assert rules.loc[periods[-1], "Inertial"] == pytest.approx(_rules(rates).loc[periods[-1], "Inertial"])


# Correlograms paired each value with the row k rows before: a blank (dropped first) or an omitted row put values
# side by side that are not k periods apart. A gap inside the series is now refused, at every frequency; missing
# values before the first observation and after the last are fine.
@pytest.mark.parametrize("freq", ["D", "W", "M", "Q", "Y"])
@pytest.mark.parametrize("how", ["missing date", "dated blank"])
def test_a_correlogram_refuses_a_gap(freq, how):
    from pymetrix import Dataset
    from pymetrix.errors import DataError

    periods = pd.period_range("2000-01-01", periods=60, freq=freq)
    y = pd.Series(np.random.default_rng(3).standard_normal(60), index=periods)
    y.iloc[:2] = np.nan  # leading and trailing blanks are no gap
    y.iloc[-1] = np.nan
    assert len(Dataset.from_frame(y.to_frame("y")).correlogram("y", lags=4).rows) == 4
    broken = y.drop(periods[30]) if how == "missing date" else y.where(y.index != periods[30])
    with pytest.raises(DataError, match=f"1 missing period inside it \\({periods[30]}\\)"):
        Dataset.from_frame(broken.to_frame("y")).correlogram("y", lags=4)


def test_a_residual_correlogram_refuses_a_gap():
    from pymetrix import Dataset, Equation
    from pymetrix.errors import DataError

    periods = pd.period_range("2000Q1", periods=60, freq="Q")
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"y": rng.standard_normal(60), "x": rng.standard_normal(60)}, index=periods)
    fit = Equation("y ~ x").fit(Dataset.from_frame(frame))
    assert len(fit.correlogram(lags=4).rows) == 4
    gappy = Equation("y ~ x").fit(Dataset.from_frame(frame.drop(periods[30])))
    with pytest.raises(DataError, match="residuals has 1 missing period"):
        gappy.correlogram(lags=4)


# Staggered DiD counted event time by position among the periods present: with April missing for every unit, May
# was event month +1 instead of +2. A period missing for every unit is now refused, as an unbalanced panel is.
def _adoptions():
    months = pd.period_range("2020-01", periods=8, freq="M")
    rows = []
    for i in range(6):
        adopt = 2 if i < 2 else (4 if i < 4 else 99)  # March, May, or never
        for t, m in enumerate(months):
            d = int(t >= adopt)
            rows.append((f"u{i}", m, i * 0.1 + t * 0.05 + d * (1 + (t - adopt)), d))
    return pd.DataFrame(rows, columns=["id", "month", "y", "d"])


@pytest.mark.parametrize("estimator", ["staggered_did", "bacon_decomposition"])
def test_staggered_did_refuses_a_period_missing_for_every_unit(estimator):
    import warnings

    import pymetrix.staggered as st
    from pymetrix import Dataset
    from pymetrix.errors import SpecificationError

    frame = _adoptions()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = getattr(st, estimator)(Dataset.from_frame(frame, entity="id", time="month", freq="M"), "y", "d")
    if estimator == "staggered_did":
        assert full.event.loc[2, "estimate"] == pytest.approx(3.0)  # two months after adoption
    gappy = Dataset.from_frame(frame[frame.month != pd.Period("2020-04", "M")], entity="id", time="month", freq="M")
    with pytest.raises(SpecificationError, match="2020-04 is missing for every unit"):
        getattr(st, estimator)(gappy, "y", "d")
