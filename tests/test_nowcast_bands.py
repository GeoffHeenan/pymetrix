"""Nowcast bands from past errors (``NowcastDensity.with_past_errors``): the split-conformal ranks of each tail, checked
by hand; the backtest's errors at a horizon; the scores of the errors' empirical distribution; and the method said
in the summary, provenance and repr. The normal band stays the default."""

import math

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, NowcastDensity, nowcast_backtest
from pymetrix.errors import SpecificationError
from pymetrix.nowcast import error_band, error_ranks

# 19 errors (actual less nowcast), fat-tailed: two large misses
ERRORS = [-6.0, -1.2, -0.9, -0.7, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 1.0, 1.3, 4.5]


def _density(forecast=2.0, se=0.5, periods=("2025Q1",)):
    index = pd.PeriodIndex(list(periods), freq="Q")
    return NowcastDensity("gy", pd.Series(forecast, index=index), pd.Series(se, index=index), 0.9, "test")


def test_the_ranks_by_hand():
    # n = 19: k_hi = ceil(20 x 0.95) = 19 for 90% (the largest), k_lo = 20 - 19 = 1 (the smallest)
    assert error_ranks(19, 0.9) == (1, 19)
    # 80%: k_hi = ceil(20 x 0.9) = 18, k_lo = 2; 50%: ceil(20 x 0.75) = 15, k_lo = 5
    assert error_ranks(19, 0.8) == (2, 18) and error_ranks(19, 0.5) == (5, 15)
    # n = 43, 90%: ceil(44 x 0.95) = ceil(41.8) = 42, k_lo = 2
    assert error_ranks(43, 0.9) == (2, 42)
    s = sorted(ERRORS)
    assert error_band(ERRORS, 0.9) == (s[0], s[18]) == (-6.0, 4.5)
    assert error_band(ERRORS, 0.8) == (s[1], s[17]) == (-1.2, 1.3)
    assert error_band(ERRORS, 0.5) == (s[4], s[14]) == (-0.5, 0.5)
    # too few errors for the tails: 18 for 90% (k_hi = ceil(19 x 0.95) = 19 > 18)
    with pytest.raises(SpecificationError, match="needs at least 19 errors"):
        error_band(ERRORS[:18], 0.9)
    assert error_band(ERRORS[:9], 0.8)[1] == max(ERRORS[:9])  # 80% needs 9: ceil(10 x 0.9) = 9


def test_the_band_from_given_errors():
    normal = _density()
    assert normal.bands == "normal" and normal.past_errors == {}  # the default unchanged
    z = 1.6448536269514722
    np.testing.assert_allclose(normal.to_frame()[["lower", "upper"]].iloc[0], [2.0 - z * 0.5, 2.0 + z * 0.5])
    assert normal.summary().notes[0].startswith("Normal density; 90% interval")
    wide = normal.with_past_errors(ERRORS)
    assert wide.bands == "past errors" and normal.bands == "normal"  # a new density, the old one kept
    frame = wide.to_frame()
    np.testing.assert_allclose(frame[["lower", "upper"]].iloc[0], [2.0 - 6.0, 2.0 + 4.5])  # the nowcast plus the 1st and 19th
    np.testing.assert_allclose(frame["se"], normal.se)  # the model's standard error is kept
    np.testing.assert_allclose(wide.interval(0.8).iloc[0], [2.0 - 1.2, 2.0 + 1.3])
    note = wide.summary().notes[0]
    assert note.startswith("90% band from past nowcast errors (no normal assumption)")
    assert "the 1st and 19th smallest of 19 errors" in note and "19 errors given" in note
    assert "from past errors" in repr(wide)
    # wider than the normal band in the tail with the large miss: the point of it
    assert frame["lower"].iloc[0] < normal.to_frame()["lower"].iloc[0]
    with pytest.raises(SpecificationError, match="needs at least 19 errors"):
        normal.with_past_errors(ERRORS[:10])
    figure = wide.plot()
    assert "bands from past errors" in figure.panels[0].title


def test_the_scores_use_the_errors_distribution():
    wide = _density().with_past_errors(ERRORS)
    draws = 2.0 + np.array(ERRORS)
    y = 3.0
    # CRPS of the empirical distribution by hand: mean |x - y| - mean over all pairs |x_i - x_j| / 2
    crps = np.mean(np.abs(draws - y)) - 0.5 * np.mean(np.abs(draws[:, None] - draws[None, :]))
    np.testing.assert_allclose(wide.crps(y).iloc[0], crps, rtol=1e-12)
    # PIT: the share of the nowcast plus each error below the outturn (3 - 2 = 1.0: 16 below, one tie counted half)
    assert wide.pit(y).iloc[0] == pytest.approx((16 + 0.5) / 19)
    assert np.isfinite(wide.log_score(y).iloc[0]) and list(wide.scores(y).columns) == ["outturn", "error", "log score", "CRPS", "PIT"]


def test_errors_by_period():
    two = _density(periods=("2025Q1", "2025Q2"))
    later = [2 * e for e in ERRORS]
    wide = two.with_past_errors({"2025Q1": ERRORS, "2025Q2": later})
    np.testing.assert_allclose(wide.to_frame()["upper"], [2.0 + 4.5, 2.0 + 9.0])
    with pytest.raises(SpecificationError, match="no errors given for 2025Q2"):
        two.with_past_errors({"2025Q1": ERRORS})


@pytest.fixture(scope="module")
def backtest():
    q = Dataset.example("sample_macro").with_series(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)")
    bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), q, m, "gy", quarters=("2017Q1", "2024Q3"), days=(-30, 0), step=30, reestimate="once")
    return q, m, bt


def test_the_band_from_a_backtest(backtest):
    q, m, bt = backtest
    errors = bt.errors(-30)
    rows = bt.nowcasts[(bt.nowcasts["days"] == -30) & bt.nowcasts["error"].notna()]
    np.testing.assert_allclose(errors.to_numpy(), rows["error"].to_numpy())
    assert errors.attrs["days"] == -30 and bt.errors(-20).attrs["days"] == -30 and bt.errors(-10).attrs["days"] == 0
    n = len(errors)
    assert n >= 19
    fit = Bridge("gy ~ gr + pmi").fit(q.as_of("2025-03-01"), m.as_of("2025-03-01"))
    density = fit.nowcast_density(q.as_of("2025-03-01"), m.as_of("2025-03-01"))
    with pytest.raises(SpecificationError, match="say which horizon"):
        density.with_past_errors(bt)
    wide = density.with_past_errors(bt, days=-30)
    k_hi = math.ceil((n + 1) * 0.95)
    s = np.sort(errors.to_numpy())
    forecast = float(density.forecast.iloc[0])
    np.testing.assert_allclose(wide.to_frame()[["lower", "upper"]].iloc[0], [forecast + s[n - k_hi], forecast + s[k_hi - 1]])
    assert f"{n} errors of the backtest (gy) at -30 days from the quarter's end (2017Q1 to " in wide.errors_source
    assert wide.provenance.method["bands"]["method"].startswith("past errors")
    assert "nearest to -25" in density.with_past_errors(bt, days=-25).errors_source
    from pymetrix.views import titles

    assert titles(wide)[0] == "Nowcast"
