"""Regression tests from the external QA review of seasonal adjustment, historical snapshots and reconciliation.

The fixtures are the review's own: a monthly sales series with a known multiplicative pattern (2010-01, 144
months), and the how-to's 12 quarters of consumption, investment, government spending and GDP with annual sums.
"""

import numpy as np
import pandas as pd
import pytest

from pymetrix import STL, Dataset, reconcile
from pymetrix.errors import SpecificationError
from pymetrix.metadata import Variable

pytest.importorskip("statsmodels")

NON_ROBUST = STL(seasonal=7, robust=False)


def _sales():
    step = np.arange(144)
    trend = 100 * np.exp(0.004 * step)
    pattern = 0.12 * np.cos(2 * np.pi * step / 12) + 0.05 * np.sin(2 * np.pi * step / 12)
    index = pd.period_range("2010-01", periods=len(step), freq="M", name="time")
    return pd.DataFrame({"sales": trend * np.exp(pattern)}, index=index)


# --- seasonal adjustment: a month with no row is a gap, as a blank value is ---------------------------------------


@pytest.mark.parametrize("derived", [True, False])
def test_an_omitted_month_is_refused_like_a_missing_value(derived):
    frame = _sales()
    missing = frame.index[70]  # November 2015
    blank = frame.copy()
    blank.loc[missing, "sales"] = np.nan
    omitted = frame.drop(index=missing)
    message = "Sales is missing November 2015. Seasonal adjustment requires consecutive monthly observations."
    for data in (blank, omitted):
        for method in (NON_ROBUST, STL()):
            with pytest.raises(ValueError) as caught:  # SpecificationError; DataError as a derived series
                Dataset.from_frame(data).seasonal_adjust("sales", method, derived=derived)
            assert message in str(caught.value)


def test_missing_values_before_and_after_the_sample_are_still_fine():
    frame = _sales()
    frame.iloc[:3, 0] = np.nan
    frame.iloc[-2:, 0] = np.nan
    out = Dataset.from_frame(frame).seasonal_adjust("sales", NON_ROBUST)
    assert out["sales_sa"].iloc[3:-2].notna().all() and out["sales_sa"].iloc[[0, -1]].isna().all()


def test_an_omitted_quarter_in_a_panel_is_named_with_its_entity():
    periods = pd.period_range("2010Q1", periods=24, freq="Q")
    rows = [(e, p, 100 + i + (5 if p.quarter == 4 else 0)) for e in ("north", "south") for i, p in enumerate(periods)]
    frame = pd.DataFrame(rows, columns=["region", "quarter", "y"]).set_index(["region", "quarter"])
    data = Dataset.from_frame(frame.drop(index=("south", pd.Period("2013Q2", "Q"))).reset_index(), time="quarter", entity="region")
    with pytest.raises(ValueError, match=r"Y \(south\) is missing 2013Q2\. Seasonal adjustment requires consecutive quarterly"):
        data.seasonal_adjust("y", NON_ROBUST)


# --- the adjustment scale actually used is recorded -----------------------------------------------------------------


def test_the_resolved_scale_is_recorded_and_shown():
    from pymetrix.views import sections

    data = Dataset.from_frame(_sales())
    automatic = data.seasonal_adjust("sales", NON_ROBUST)  # log=None: positive, so multiplicative
    additive = data.seasonal_adjust("sales", STL(seasonal=7, robust=False, log=False))
    frozen = data.seasonal_adjust("sales", NON_ROBUST, derived=False)
    for out, scale in ((automatic, "Multiplicative (log)"), (additive, "Additive (levels)"), (frozen, "Multiplicative (log)")):
        for part in ("sales_sa", "sales_seasonal"):
            assert out.variables[part].extra["seasonal_scale"] == scale
    variables = dict(sections(additive))["Variables"]
    assert "Additive (levels)" in str(variables)
    # kept with the series when it is recomputed
    assert automatic.edit({"sales": {"2021-12": 500.0}}).variables["sales_sa"].extra["seasonal_scale"] == "Multiplicative (log)"


def test_the_resolved_scale_survives_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    out = Dataset.from_frame(_sales()).seasonal_adjust("sales", NON_ROBUST)
    out.write(str(tmp_path / "sa.parquet"))
    assert Dataset.read(str(tmp_path / "sa.parquet")).variables["sales_sa"].extra["seasonal_scale"] == "Multiplicative (log)"


# --- historical snapshots: a kept-up-to-date adjustment is redone from what was known ---------------------------------


def _future_releases():
    frame = _sales()
    end = frame.index[107]  # December 2018
    stress = frame.copy()
    future = stress.index > end
    pulse = np.where(stress.index.month == 12, 1.8, 1.0)
    stress.loc[future, "sales"] *= pulse[future]  # only later Decembers change
    return frame, stress, end


def test_a_snapshot_recomputes_a_live_adjustment_from_the_masked_data():
    from statsmodels.tsa.seasonal import STL as Reference

    frame, stress, end = _future_releases()
    data = Dataset.from_frame(stress)
    adjusted_then_masked = data.seasonal_adjust("sales", NON_ROBUST).as_of("2018-12-31")
    masked_then_adjusted = data.as_of("2018-12-31").seasonal_adjust("sales", NON_ROBUST)
    truncated = frame.loc[:end, "sales"]
    reference = truncated / np.exp(Reference(np.log(truncated), period=12, seasonal=7, robust=False).fit().seasonal)
    early = adjusted_then_masked["sales_sa"].loc[:end]
    np.testing.assert_allclose(early, reference, atol=1e-10, rtol=0)
    np.testing.assert_allclose(early, masked_then_adjusted["sales_sa"].loc[:end], atol=1e-12, rtol=0)
    assert round(float(early.loc[end]), 2) == 153.42  # 126.61 before: later Decembers leaked into it
    assert adjusted_then_masked["sales_sa"].loc[end + 1:].isna().all()
    assert adjusted_then_masked.variables["sales_sa"].recipe is not None  # still kept up to date


def test_a_snapshot_too_short_to_adjust_leaves_the_adjusted_series_empty_and_says_why():
    data = Dataset.from_frame(_sales()).seasonal_adjust("sales", NON_ROBUST).derive(double="sales * 2")
    early = data.as_of("2011-06-30")  # 18 months: too short for seasonal adjustment
    assert early["sales_sa"].isna().all() and early["sales_seasonal"].isna().all()
    assert "too short" in early.variables["sales_sa"].extra["as_of"]
    np.testing.assert_allclose(early["double"].dropna(), 2 * early["sales"].dropna())  # the others are still recomputed


def test_the_snapshot_command_recomputes_too():
    from pymetrix.commands import DataAsOf, SeasonalAdjust, Session

    _, stress, end = _future_releases()
    s = Session()
    s.objects["data"] = Dataset.from_frame(stress)
    s.run(SeasonalAdjust("sales", settings="seasonal=7, robust=False", name="adjusted"))
    known = s.run(DataAsOf("2018-12-31", data="adjusted"))
    assert round(float(known["sales_sa"].loc[end]), 2) == 153.42
    assert "Apply the as-of date to the raw data before adjusting" in (DataAsOf.__doc__ or "")


# --- reconciliation: a locked component must meet its own benchmarks ---------------------------------------------------


def _accounts():
    quarters = pd.period_range("2021Q1", periods=12, freq="Q", name="quarter")
    years = pd.period_range("2021", periods=3, freq="Y", name="year")
    quarterly = pd.DataFrame([
        (152.4, 39.1, 30.0, 220.0), (148.9, 42.4, 30.3, 223.7), (147.5, 43.1, 30.6, 225.8), (158.4, 42.2, 30.9, 226.3),
        (153.4, 40.2, 31.2, 226.5), (154.4, 40.8, 31.5, 228.1), (158.1, 42.3, 31.8, 231.4), (160.5, 45.0, 32.1, 235.3),
        (159.6, 46.3, 32.4, 238.0), (160.6, 45.2, 32.7, 238.8), (160.6, 43.7, 33.0, 238.9), (164.8, 43.5, 33.3, 240.0),
    ], index=quarters, columns=["cons", "inv", "gov", "gdp"])
    annual = pd.DataFrame([(607.2, 166.8, 121.8), (626.4, 168.3, 126.6), (645.6, 178.7, 131.4)], index=years,
                          columns=["cons", "inv", "gov"])
    return quarterly, annual


def test_a_contradictory_locked_benchmark_is_refused():
    quarterly, annual = _accounts()
    annual.loc[annual.index[0], "gov"] += 8
    data = Dataset.from_frame(quarterly, variables={"gov": Variable("gov", label="government spending")})
    with pytest.raises(SpecificationError, match=r"^Government spending in 2021 is locked\. Its quarters sum to 121\.8, "
                                                 r"but the annual benchmark is 129\.8\."):
        reconcile(data, ["cons", "inv", "gov"], "gdp", Dataset.from_frame(annual), fixed=["gov"])


def test_a_compatible_locked_benchmark_passes_and_the_check_includes_it():
    quarterly, annual = _accounts()
    rec = reconcile(Dataset.from_frame(quarterly), ["cons", "inv", "gov"], "gdp", Dataset.from_frame(annual), fixed=["gov"])
    assert rec.check < 1e-9
    assert float(np.max(np.abs(rec.low_gaps("gov")))) < 1e-9
    pd.testing.assert_series_equal(rec.series["gov"], quarterly["gov"])


# --- reconciliation: replacing the components keeps the quarters it skipped ---------------------------------------------


def test_skipped_quarters_keep_their_values_through_the_command_and_replay(tmp_path):
    from pymetrix.commands import Reconcile, Session, load_project, save_project

    quarterly, annual = _accounts()
    quarterly.iloc[-1, quarterly.columns.get_loc("gdp")] = np.nan  # 2023Q4's total is missing
    s = Session()
    s.objects.update(data=Dataset.from_frame(quarterly), annual=Dataset.from_frame(annual))
    rec = s.run(Reconcile("cons, inv, gov", "gdp", low="annual", fixed="gov"))
    assert str(rec.series.index[-1]) == "2023Q3"
    assert rec.skipped == ("2023Q4 skipped because gdp is missing.", "The 2023 annual benchmarks were not applied.")
    assert "2023Q4 skipped because gdp is missing. The 2023 annual benchmarks were not applied." in rec.summary().notes

    def last_quarter(data):
        return data.frame.iloc[-1][["cons", "inv", "gov"]].to_dict()

    expected = {"cons": 164.8, "inv": 43.5, "gov": 33.3}
    assert last_quarter(s["data"]) == expected
    pd.testing.assert_series_equal(s["data"]["cons"].iloc[:-1], rec.series["cons"], check_names=False, check_freq=False)
    # the session's script
    ns = {"data": Dataset.from_frame(quarterly), "annual": Dataset.from_frame(annual)}
    exec(s.script(), ns)  # noqa: S102 - the session's own script
    assert last_quarter(ns["data"]) == expected
    np.testing.assert_allclose(ns["data"]["cons"].iloc[:-1], rec.series["cons"], atol=1e-12, rtol=0)
    # the saved project, reopened
    reopened = load_project(save_project(s, tmp_path / "rec.pymx"), trust=True)
    if any(record.deferred for record in reopened.history):
        reopened.compute()
    assert last_quarter(reopened["data"]) == expected
    np.testing.assert_allclose(reopened["data"]["cons"].iloc[:-1], rec.series["cons"], atol=1e-12, rtol=0)
