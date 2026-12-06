"""Calendar gaps in the panel estimators: lags and differences count calendar periods, and an omitted period gives
the same result as a dated blank, or is refused clearly.

- ``pooled_mean_group`` differenced each unit's rows after dropping blanks (``np.diff``), so Delta y across a gap
  joined the periods either side: with 1920 omitted for every unit (or blank) the long run was 1.95914754, the
  number of the panel with the gap closed up. It is now 1.96720492, each unit's error-correction regression on its
  calendar with the rows that need a value across the gap left out (checked by hand and, for one unit, against
  statsmodels' least squares).
- ``mean_group(trend=True)`` used the row number as the trend; it now counts calendar periods.
- linearmodels' kernel (HAC / Driscoll-Kraay) covariance, Fama-MacBeth's HAC, IV-GMM's kernel weights and the
  first-difference estimator count lags in the periods present: a period missing for every unit (or from a single
  series) is refused; a period missing for one unit only is handled by linearmodels on the panel's own periods.
"""

import numpy as np
import pandas as pd
import pytest

import pymetrix as pm
from pymetrix import Dataset, Equation, mean_group, pooled_mean_group
from pymetrix.errors import SpecificationError

sm = pytest.importorskip("statsmodels.api")

GAP = 1920
START, T = 1900, 40


def _panel(N=6, seed=4):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(N):
        x = rng.normal(size=T).cumsum()
        y = np.zeros(T)
        for t in range(1, T):
            y[t] = y[t - 1] - 0.4 * (y[t - 1] - 2 * x[t - 1]) + 0.3 * (x[t] - x[t - 1]) + rng.normal() * 0.5
        rows += [(i, START + t, y[t], x[t]) for t in range(T)]
    return pd.DataFrame(rows, columns=["u", "t", "y", "x"])


def _data(frame):
    return Dataset.from_frame(frame, entity="u", time="t", freq="Y")


def _omitted(frame, units=None):
    hit = (frame.t == GAP) & (frame.u.isin(units) if units is not None else True)
    return frame[~hit]


def _blank(frame, units=None):
    out = frame.copy()
    hit = (out.t == GAP) & (out.u.isin(units) if units is not None else True)
    out.loc[hit, ["y", "x"]] = np.nan
    return out


def _closed(frame):
    """The gap closed up: the periods either side made adjacent (what the row-based code computed)."""
    out = _omitted(frame)
    out.loc[out.t > GAP, "t"] -= 1
    return out


def _calendar_blocks(frame, lags=1):
    """Each unit's (dy, ylag, xlag, W) by hand on its calendar: a lag or difference across a gap is missing."""
    out = []
    for _, g in frame.groupby("u"):
        h = g.set_index("t")[["y", "x"]].reindex(range(START, START + T))
        dy, dx = h.y.diff(), h.x.diff()
        cols = {"ylag": h.y.shift(1), "xlag": h.x.shift(1), "const": pd.Series(1.0, index=h.index)}
        for j in range(1, lags):
            cols[f"dy{j}"] = dy.shift(j)
        for j in range(lags):
            cols[f"dx{j}"] = dx.shift(j)
        block = pd.DataFrame({"dy": dy, **cols})
        block = block.iloc[lags + 1:].dropna()  # the first lags + 1 periods are presample
        out.append(block)
    return out


@pytest.mark.parametrize("units", [None, [2]], ids=["every unit", "one unit"])
def test_pmg_omitted_period_equals_dated_blank_and_the_calendar_by_hand(units):
    frame = _panel()
    omitted = pooled_mean_group(_data(_omitted(frame, units)), "y", ["x"])
    blank = pooled_mean_group(_data(_blank(frame, units)), "y", ["x"])
    assert omitted.theta == pytest.approx(blank.theta, abs=1e-12)
    assert omitted.loglike == pytest.approx(blank.loglike, rel=1e-12)
    assert omitted.nobs == blank.nobs
    blocks = _calendar_blocks(_omitted(frame, units))
    assert omitted.nobs == sum(len(b) for b in blocks)
    ll = 0.0  # the concentrated likelihood at the estimate, by hand on the calendar
    for b in blocks:
        Z = np.column_stack([b.ylag - omitted.theta[0] * b.xlag, b.const, b.dx0])
        e = b.dy.to_numpy() - Z @ np.linalg.lstsq(Z, b.dy.to_numpy(), rcond=None)[0]
        ll += -len(e) / 2 * (np.log(2 * np.pi) + np.log(e @ e / len(e)) + 1)
    assert omitted.loglike == pytest.approx(ll, rel=1e-10)
    if units is None:
        closed = pooled_mean_group(_data(_closed(frame)), "y", ["x"])
        assert abs(closed.theta[0] - omitted.theta[0]) > 1e-3  # the row-based answer (1.95914754) differs
        assert omitted.theta[0] == pytest.approx(1.96720492, abs=1e-7)
        assert closed.theta[0] == pytest.approx(1.95914754, abs=1e-7)
    assert omitted.provenance.nobs == omitted.nobs


@pytest.mark.parametrize("lags", [1, 2])
def test_pmg_one_unit_with_a_gap_is_its_own_calendar_ardl(lags):
    frame = _panel(N=1, seed=9)
    frame = frame[frame.u == 0]
    fit = pooled_mean_group(_data(_omitted(frame)), "y", ["x"], lags=lags)
    b = _calendar_blocks(_omitted(frame), lags)[0]
    ref = sm.OLS(b.dy, b.drop(columns="dy")).fit().params
    assert fit.theta[0] == pytest.approx(-ref["xlag"] / ref["ylag"], rel=1e-6)
    assert fit.nobs == len(b)


def test_pmg_without_gaps_is_unchanged():
    frame = _panel()
    fit = pooled_mean_group(_data(frame), "y", ["x"])
    blocks = _calendar_blocks(frame)
    assert fit.nobs == sum(len(b) for b in blocks) == 6 * (T - 2)


@pytest.mark.parametrize("units", [None, [2]], ids=["every unit", "one unit"])
def test_mean_group_trend_counts_calendar_periods(units):
    frame = _panel()
    omitted = mean_group(_data(_omitted(frame, units)), "y", ["x"], trend=True)
    blank = mean_group(_data(_blank(frame, units)), "y", ["x"], trend=True)
    np.testing.assert_allclose(omitted.params, blank.params, rtol=1e-12, atol=1e-14)
    by_hand = []
    for _, g in _omitted(frame, units).groupby("u"):
        X = np.column_stack([np.ones(len(g)), g.t - g.t.min(), g.x])
        by_hand.append(sm.OLS(g.y.to_numpy(), X).fit().params)
    np.testing.assert_allclose(omitted.params, np.mean(by_hand, axis=0), rtol=1e-10, atol=1e-12)
    if units is None:
        closed = mean_group(_data(_closed(frame)), "y", ["x"], trend=True)
        assert abs(closed.params[1] - omitted.params[1]) > 1e-4


pytest.importorskip("linearmodels")


@pytest.mark.parametrize("method", [
    lambda: pm.FamaMacBeth(cov="hac", hac_lags=3),
    lambda: pm.RandomEffects(cov="hac"),
    lambda: pm.Between(cov="hac"),
    lambda: pm.FirstDifference(cov="hac"),
], ids=["fama-macbeth", "random-effects", "between", "first-difference"])
@pytest.mark.parametrize("make", [_omitted, _blank], ids=["omitted", "dated blank"])
def test_panel_hac_refuses_a_period_missing_for_every_unit(method, make):
    with pytest.raises(SpecificationError, match=r"counts lags in observed periods.*1920"):
        Equation("y ~ x").fit(_data(make(_panel())), method=method())


def test_panel_hac_with_one_unit_missing_a_period_still_runs():
    panel = _panel()
    first = panel.t == START  # every unit starts at y = 0: a cross-section older linearmodels cannot fit (R2 = 0/0)
    panel.loc[first, "y"] = np.random.default_rng(9).normal(size=int(first.sum()))
    fit = Equation("y ~ x").fit(_data(_omitted(panel, [2])), method=pm.FamaMacBeth(cov="hac", hac_lags=3))
    assert np.all(np.isfinite(fit.params.se))


@pytest.mark.parametrize("make", [_omitted, _blank], ids=["omitted", "dated blank"])
def test_first_difference_across_a_period_missing_for_every_unit_is_on_the_calendar(make):
    """linearmodels differenced 1921 against 1919, as on the closed-up panel; each entity is now split at the gap, so
    no difference crosses it, as differencing on the calendar by hand gives."""
    frame = make(_panel())
    fit = Equation("y ~ x").fit(_data(frame), method=pm.FirstDifference())
    dy, dx = [], []
    for _, g in frame.groupby("u"):
        h = g.set_index("t").reindex(range(START, START + T))
        dy.append(h.y.diff()), dx.append(h.x.diff())
    dy, dx = pd.concat(dy), pd.concat(dx)
    ok = dy.notna() & dx.notna()
    assert fit.params.values[0] == pytest.approx(float(sm.OLS(dy[ok], dx[ok]).fit().params.iloc[0]), rel=1e-10)


def test_first_difference_with_one_unit_missing_a_period_is_on_the_calendar():
    frame = _omitted(_panel(), [2])
    fit = Equation("y ~ x").fit(_data(frame), method=pm.FirstDifference())
    dy, dx = [], []
    for _, g in frame.groupby("u"):
        h = g.set_index("t").reindex(range(START, START + T))
        dy.append(h.y.diff()), dx.append(h.x.diff())
    dy, dx = pd.concat(dy), pd.concat(dx)
    ok = dy.notna() & dx.notna()
    assert fit.params.values[0] == pytest.approx(float(sm.OLS(dy[ok], dx[ok]).fit().params.iloc[0]), rel=1e-10)


def test_liml_hac_refuses_a_gap_in_a_single_series():
    rng = np.random.default_rng(1)
    n = 80
    z, u, v = rng.normal(size=(3, n))
    x = z + v
    frame = pd.DataFrame({"y": 1 + x + u, "x": x, "z": z}, index=pd.period_range("2000Q1", periods=n, freq="Q"))
    data = Dataset.from_frame(frame.drop(pd.Period("2005Q3")))
    with pytest.raises(SpecificationError, match=r"counts lags in observed periods.*2005Q3"):
        Equation("y ~ x").fit(data, method=pm.LIML(["x"], ["z"], cov="hac", hac_lags=2))
    with pytest.raises(SpecificationError, match=r"kernel weighting matrix.*2005Q3"):
        Equation("y ~ x").fit(data, method=pm.IVGMM(["x"], ["z"], weight_type="kernel"))
    assert Equation("y ~ x").fit(data, method=pm.LIML(["x"], ["z"], cov="white")).params.values[1] == pytest.approx(1, abs=0.3)
