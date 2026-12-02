"""Weekly and daily series made monthly up to the ragged edge (pymetrix.nowcast_weekly), and in the nowcast backtest.

Independent checks: complete months' means and the month-to-date means against a hand computation from the weekly
values published by the day (each week's end plus its lag); values published after the day are not used; the backtest
hands the model, on each day, the monthly data as known then beside the weekly data made monthly as known then."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, DynamicFactor, nowcast_backtest
from pymetrix.errors import PyMetrixError
from pymetrix.metadata import Variable
from pymetrix.nowcast import as_of
from pymetrix.nowcast_weekly import join_monthly, weekly_to_monthly

pytestmark = pytest.mark.filterwarnings("ignore:EM reached maximum number of iterations")
LAG = 5


def _weekly(start="2000-01-08", end="2025-03-29", seed=2):
    index = pd.period_range(start, end, freq="W-SAT")
    rng = np.random.default_rng(seed)
    values = 300 + np.cumsum(rng.normal(0, 3, len(index)))
    frame = pd.DataFrame({"claims": values}, index=index)
    frame.index.name = "time"
    return Dataset.from_frame(frame, variables={"claims": Variable("claims", release_lag=LAG)})


def _by_hand(weekly: Dataset, day: str) -> tuple[pd.Series, pd.Series]:
    s = weekly.frame["claims"]
    ends = pd.Series(s.to_numpy(), index=s.index.to_timestamp(how="end").normalize())
    known = ends[ends.index + pd.Timedelta(days=LAG) <= pd.Timestamp(day)]
    last = known.index[-1]
    full = known.groupby(known.index.to_period("M")).mean()
    if (last + pd.Timedelta(days=7)).to_period("M") == last.to_period("M"):  # the month is still going: no full mean
        full = full.iloc[:-1]
    early = known[known.index.day <= last.day]
    mtd = early.groupby(early.index.to_period("M")).mean()
    return full, mtd


@pytest.mark.parametrize("day", ["2025-02-15", "2025-02-14", "2025-03-05", "2024-12-31", "2025-01-06"])
@pytest.mark.reference("weekly_to_monthly", ref="hand calculation", what="month-to-date means", tol="1e-12")
def test_month_to_date_means_by_hand(day):
    weekly = _weekly()
    out = weekly_to_monthly(weekly, when=day)
    full, mtd = _by_hand(weekly, day)
    got = out.frame["claims"].dropna()
    assert got.index.equals(full.index) and np.allclose(got.to_numpy(), full.to_numpy(), rtol=1e-12)
    got = out.frame["claims_mtd"].dropna()
    assert got.index.equals(mtd.index) and np.allclose(got.to_numpy(), mtd.to_numpy(), rtol=1e-12)
    assert out.frame.index.freqstr == "M" and out.variables["claims"].release_lag == LAG


def test_as_of_is_respected():
    weekly = _weekly()
    # 1 February 2025 is a Saturday: the week ending then is February's first. The week ending Saturday 8 February is
    # published on the 13th: known on the 13th, not on the 12th
    on_12 = weekly_to_monthly(weekly, when="2025-02-12").frame
    on_13 = weekly_to_monthly(weekly, when="2025-02-13").frame
    s = weekly.frame["claims"]
    first, second = s[pd.Period("2025-02-01", freq="W-SAT")], s[pd.Period("2025-02-08", freq="W-SAT")]
    assert on_12.loc["2025-02", "claims_mtd"] == pytest.approx(first)
    assert on_13.loc["2025-02", "claims_mtd"] == pytest.approx((first + second) / 2)
    assert pd.isna(on_13.loc["2025-02", "claims"])  # February is not complete
    jan = s[[p for p in s.index if p.end_time.to_period("M") == pd.Period("2025-01", "M")]]
    assert on_13.loc["2025-01", "claims_mtd"] == pytest.approx(jan[jan.index.end_time.day <= 8].mean())  # 4 January only
    january = s[[p for p in s.index if p.end_time.to_period("M") == pd.Period("2025-01", "M")]].mean()
    assert on_12.loc["2025-01", "claims"] == pytest.approx(january)  # the week ending 1 February belongs to February
    later = weekly.frame.copy()
    later.loc[pd.Period("2025-02-15", freq="W-SAT"):, "claims"] = 1e9  # values published after the day change nothing
    changed = Dataset.from_frame(later, variables=weekly.variables)
    assert weekly_to_monthly(changed, when="2025-02-15").frame.equals(weekly_to_monthly(weekly, when="2025-02-15").frame)


def test_partial_modes_and_daily_data():
    weekly = _weekly()
    sep = weekly_to_monthly(weekly, when="2025-02-15").frame
    fill = weekly_to_monthly(weekly, when="2025-02-15", partial="fill").frame
    drop = weekly_to_monthly(weekly, when="2025-02-15", partial="drop").frame
    assert list(fill.columns) == ["claims"] == list(drop.columns)
    assert fill.loc["2025-02", "claims"] == sep.loc["2025-02", "claims_mtd"] and pd.isna(drop.loc["2025-02", "claims"])
    assert fill["claims"].iloc[:-1].equals(sep["claims"].iloc[:-1])
    index = pd.period_range("2024-01-01", "2024-03-20", freq="D")
    daily = Dataset.from_frame(pd.DataFrame({"spread": np.arange(len(index), dtype=float)}, index=index))
    out = weekly_to_monthly(daily, how="last").frame
    assert out.loc["2024-01", "spread"] == float(np.flatnonzero(index.month == 1)[-1])
    assert pd.isna(out.loc["2024-03", "spread"]) and out.loc["2024-03", "spread_mtd"] == float(len(index) - 1)
    with pytest.raises(PyMetrixError, match="weekly or daily"):
        weekly_to_monthly(Dataset.example("sample_monthly"))
    with pytest.raises(PyMetrixError, match="partial"):
        weekly_to_monthly(weekly, partial="keep")


def test_the_backtest_makes_weekly_data_monthly_each_day():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)")
    weekly = _weekly()
    seen = {}

    def model(low, high):
        day = high.frame["claims_mtd"].last_valid_index()
        seen[len(seen)] = high
        return pd.Series({low.frame["gy"].last_valid_index() + 1: float(high.frame["claims_mtd"].loc[day])})

    bt = nowcast_backtest(model, quarterly, monthly, "gy", ("2024Q3", "2024Q4"), days=(-30, 0), step=30, benchmark=None,
                          weekly=weekly)
    days = sorted(bt.nowcasts["date"].unique())
    assert len(seen) == len(days)
    for k, day in enumerate(days):
        expected = join_monthly(as_of(monthly, day, {"gr": 15}), weekly_to_monthly(weekly, when=day))  # gr: retail's lag
        assert seen[k].frame.equals(expected.frame)
    assert "weekly" in bt.provenance.spec


def test_a_factor_model_takes_the_monthly_and_month_to_date_series():
    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)")
    weekly = _weekly()
    day = "2025-02-15"
    high = join_monthly(as_of(monthly, day), weekly_to_monthly(weekly, when=day))
    high = high.with_series(dclaims="claims - claims[-1]", dclaims_mtd="claims_mtd - claims_mtd[-1]")
    fit = DynamicFactor(monthly=["gr", "pmi", "dclaims", "dclaims_mtd"], quarterly=["gy"]).fit(as_of(quarterly, day), high)
    assert list(fit.nowcast("gy").index.astype(str)) == ["2025Q1"]


@pytest.mark.reference("nowcast_tracking", ref="hand calculation (the data made monthly as of each day)",
                       what="tracked nowcasts", tol="exact")
def test_tracking_makes_weekly_data_monthly_each_day():
    """nowcast_tracking(weekly=) hands the model, each day, the monthly data as known then beside weekly_to_monthly
    of the weekly data on that day, as the backtest does."""
    from pymetrix import nowcast_tracking

    quarterly = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)")
    weekly = _weekly()
    seen = []

    def model(low, high):
        seen.append(high)
        day = high.frame["claims_mtd"].last_valid_index()
        return pd.Series({low.frame["gy"].last_valid_index() + 1: float(high.frame["claims_mtd"].loc[day])})

    track = nowcast_tracking(model, quarterly, monthly, "gy", "2024Q4", days=(-60, 20), step=20, weekly=weekly)
    days = [p.to_timestamp() for p in track.path.index]
    assert len(seen) == len(days) >= 4
    for high, day in zip(seen, days):
        expected = join_monthly(as_of(monthly, day, {"gr": 15}), weekly_to_monthly(weekly, when=day))
        assert high.frame.equals(expected.frame)
    assert "weekly" in track.provenance.spec
    plain = nowcast_tracking(lambda lo, hi: pd.Series({lo.frame["gy"].last_valid_index() + 1: 0.0}), quarterly, monthly, "gy", "2024Q4",
                             days=(-60, 20), step=20)
    assert "weekly" not in plain.provenance.spec
