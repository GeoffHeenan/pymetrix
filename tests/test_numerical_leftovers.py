"""What the numerical sweep's fixes (weighted forecasts in the target's units, HAC lags in calendar periods) left:

1. stochastic simulation of weighted least-squares equations: each period's error sd s / sqrt(w_t) in the target's
   units, residuals standardised as sqrt(w_t) u_t / s for the correlations and the bootstrap (a hand calculation
   with the same seed; Monte Carlo against the analytic forecast standard errors);
2. the fit chart's ±2 s.e. band of a weighted fit: 2 s / sqrt(w_t), read back from the drawn artists;
3. Durbin-Watson, Breusch-Godfrey, Ljung-Box and ARCH LM on a sample with a gap: pairs of consecutive calendar
   periods only (by hand), unchanged without a gap (statsmodels);
4. ``toolkit.covariance`` and ``toolkit.sandwich`` HAC with ``time=``: lags in calendar periods, as ``OLS(cov="hac")``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose

from pymetrix import OLS, Dataset, Equation, Model, toolkit
from pymetrix.errors import SpecificationError

SPAN = ("2018Q1", "2019Q4")


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(2031)
    index = pd.period_range("1990Q1", periods=120, freq="Q", name="time")
    x = rng.normal(size=len(index))
    w1 = np.exp(0.9 * x + 0.3 * rng.normal(size=len(index)))
    w2 = np.exp(-0.6 * x + 0.4 * rng.normal(size=len(index)))
    e = rng.normal(size=(2, len(index)))
    e[1] = 0.6 * e[0] + 0.8 * e[1]  # correlated innovations
    y1 = 0.5 + 1.2 * x + e[0] / np.sqrt(w1)
    y2 = -0.3 + 0.7 * x + e[1] / np.sqrt(w2)
    return pd.DataFrame({"y1": y1, "y2": y2, "x": x, "w1": w1, "w2": w2}, index=index)


def _fits(frame, factor=1.0, weighted=True):
    data = Dataset.from_frame(frame.assign(w1=factor * frame.w1, w2=frame.w2))
    a = Equation("y1 ~ x").fit(data, span=(None, "2017Q4"), weights="w1" if weighted else None)
    b = Equation("y2 ~ x").fit(data, span=(None, "2017Q4"), weights="w2" if weighted else None)
    return data, a, b


def _normal_draws(seed, draws, periods, corr):
    k = corr.shape[0]
    rng = np.random.default_rng(seed)
    return rng.standard_normal((draws, periods, k)) @ np.linalg.cholesky(corr + 1e-12 * np.eye(k)).T


# 1. stochastic simulation of weighted equations


@pytest.mark.reference("Model", ref="hand calculation with the same seed", what="a weighted equation's simulated errors, s / sqrt(w_t)", tol="1e-10")
@pytest.mark.parametrize("factor", [1.0, 100.0])
def test_weighted_equation_draws_errors_with_each_periods_own_sd(frame, factor):
    """By hand with the same seed: z_t s / sqrt(w_t); rescaling the weights leaves the errors (target units) alone."""
    data, fit, _ = _fits(frame, factor)
    sol = Model([fit]).solve(data, SPAN, draws=300, seed=5)
    drawn = sol.simulation.error(fit.equation.label).to_numpy()  # periods by draws
    w = factor * frame.w1.loc[SPAN[0]:SPAN[1]].to_numpy()
    s = fit.stats["se_regression"]
    z = _normal_draws(5, 300, len(w), np.ones((1, 1)))[:, :, 0]
    assert_allclose(drawn.T, z * s / np.sqrt(w), rtol=1e-10)
    base = _fits(frame, 1.0)[1]
    assert_allclose(sol.simulation.info["weighted"][fit.equation.label]["sd by period"][SPAN[0]],
                    base.stats["se_regression"] / np.sqrt(frame.w1.loc[SPAN[0]]), rtol=1e-10)


@pytest.mark.reference("Model", ref="recovery from simulation", what="weighted simulation sd against s / sqrt(w_t)", tol="5%")
def test_weighted_simulation_matches_the_analytic_forecast_se(frame):
    """Monte Carlo: the simulated paths' sd per period against the static forecast's s / sqrt(w_t) (no coefficient
    uncertainty in either)."""
    data, fit, _ = _fits(frame)
    sol = Model([fit]).solve(data, SPAN, draws=6000, seed=11)
    sd = sol.simulation["y1"].std(axis=1, ddof=1).to_numpy()
    analytic = fit.forecast(data, SPAN, coefficients=False).frame["se"].to_numpy()
    assert_allclose(sd, analytic, rtol=0.05)
    assert np.ptp(analytic) / analytic.mean() > 0.5  # the weights do vary: a constant sd would not pass


def test_weighted_dynamic_forecast_by_simulation_matches_the_analytic_one(frame):
    """A weighted dynamic forecast with uncertainty='simulation' was refused; it now draws s / sqrt(w_t)."""
    data, fit, _ = _fits(frame)
    span = SPAN
    sim = fit.forecast(data, span, dynamic=True, uncertainty="simulation", draws=6000, seed=3, coefficients=False).frame
    analytic = fit.forecast(data, span, dynamic=True, coefficients=False).frame
    assert_allclose(sim["se"], analytic["se"], rtol=0.05)


@pytest.mark.reference("Model", ref="hand calculation with the same seed", what="correlated weighted errors, rho s1 s2 / sqrt(w1 w2)", tol="1e-10")
def test_correlated_weighted_equations_covariance_in_target_units(frame):
    """Two weighted equations: correlation from sqrt(w) u / s, each period's covariance rho s1 s2 / sqrt(w1 w2)."""
    data, a, b = _fits(frame)
    std = pd.concat({"a": a.resid * np.sqrt(frame.w1.reindex(a.resid.index)) / a.stats["se_regression"],
                     "b": b.resid * np.sqrt(frame.w2.reindex(b.resid.index)) / b.stats["se_regression"]}, axis=1).dropna()
    corr = std.corr().to_numpy()
    D = 4000
    sol = Model([a, b]).solve(data, SPAN, draws=D, seed=17)
    E = sol.simulation.errors
    names = list(sol.simulation.error_names)
    w1, w2 = (frame[c].loc[SPAN[0]:SPAN[1]].to_numpy() for c in ("w1", "w2"))
    z = _normal_draws(17, D, len(w1), corr)
    sd = {a.equation.label: a.stats["se_regression"] / np.sqrt(w1), b.equation.label: b.stats["se_regression"] / np.sqrt(w2)}
    for j, n in enumerate(names):
        assert_allclose(E[:, :, j], z[:, :, j] * sd[n][None, :], rtol=1e-10)
    target = corr[0, 1] * a.stats["se_regression"] * b.stats["se_regression"] / np.sqrt(w1 * w2)
    cov = np.mean(E[:, :, 0] * E[:, :, 1], axis=0)
    assert_allclose(cov, target, rtol=0.15, atol=0.02 * np.abs(target).max())
    assert abs(corr[0, 1]) > 0.3


@pytest.mark.reference("Model", ref="hand calculation with the same seed", what="weighted bootstrap errors", tol="1e-10")
def test_weighted_bootstrap_resamples_standardised_residuals(frame):
    data, fit, _ = _fits(frame)
    D = 200
    sol = Model([fit]).solve(data, SPAN, draws=D, seed=23, errors="bootstrap")
    s = fit.stats["se_regression"]
    std = (fit.resid * np.sqrt(frame.w1.reindex(fit.resid.index)) / s).to_numpy()
    w = frame.w1.loc[SPAN[0]:SPAN[1]].to_numpy()
    picks = np.random.default_rng(23).integers(0, len(std), size=(D, len(w)))
    assert_allclose(sol.simulation.error(fit.equation.label).to_numpy().T, std[picks] * s / np.sqrt(w), rtol=1e-10)


def test_weighted_simulation_without_weights_in_the_span_is_refused(frame):
    _, fit, _ = _fits(frame)
    gapped = Dataset.from_frame(frame.assign(w1=frame.w1.where(frame.index != pd.Period("2018Q3", "Q"))))
    with pytest.raises(SpecificationError, match=r"positive w1 in every period of the span.*2018Q3"):
        Model([fit]).solve(gapped, SPAN, draws=10, seed=1)
    with pytest.raises(SpecificationError, match="not positive in 2019Q1"):
        Model([fit]).solve(Dataset.from_frame(frame.assign(w1=frame.w1.where(frame.index != pd.Period("2019Q1", "Q"), 0.0))),
                           SPAN, draws=10, seed=1)
    with pytest.raises(SpecificationError, match="not in the data"):
        Model([fit]).solve(Dataset.from_frame(frame.drop(columns="w1")), SPAN, draws=10, seed=1)
    # a shock_sd replaces the sd with a constant one: no weights needed in the span
    sol = Model([fit]).solve(gapped, SPAN, draws=50, seed=1, shock_sd={fit.equation.label: 0.5})
    assert_allclose(sol.simulation.error(fit.equation.label).to_numpy().T, _normal_draws(1, 50, 8, np.ones((1, 1)))[:, :, 0] * 0.5,
                    rtol=1e-10)


def test_unweighted_simulation_unchanged(frame):
    """Control: an unweighted equation's errors are z s, as before."""
    data, fit, _ = _fits(frame, weighted=False)
    sol = Model([fit]).solve(data, SPAN, draws=300, seed=5)
    z = _normal_draws(5, 300, 8, np.ones((1, 1)))[:, :, 0]
    assert_allclose(sol.simulation.error(fit.equation.label).to_numpy().T, z * fit.stats["se_regression"], rtol=1e-10)
    assert "weighted" not in sol.simulation.info


# 2. the fit chart's band


def _band_upper(fit):
    """The upper edge of the drawn ±2 s.e. band in the residuals panel, by x position."""
    from matplotlib.collections import PolyCollection

    drawn = fit.plot().draw()
    drawn.canvas.draw()
    ax = drawn.axes[1]
    polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert len(polys) == 1
    v = np.concatenate([p.vertices for p in polys[0].get_paths()])
    upper = pd.Series(v[:, 1]).groupby(np.round(v[:, 0], 6)).max()
    return upper.to_numpy()


def test_fit_chart_band_of_a_weighted_fit_is_per_period_in_target_units(frame):
    _, fit, _ = _fits(frame, 100.0)
    w = 100.0 * frame.w1.reindex(fit.resid.index).to_numpy()
    expected = 2 * fit.stats["se_regression"] / np.sqrt(w)
    assert_allclose(np.sort(_band_upper(fit)), np.sort(expected), rtol=1e-9)
    band = next(layer for layer in fit.plot().panels[1].layers if type(layer).__name__ == "Band")
    assert_allclose(band.upper.to_numpy(), expected, rtol=1e-12)
    assert "w1" in band.label


def test_fit_chart_band_unweighted_unchanged(frame):
    _, fit, _ = _fits(frame, weighted=False)
    assert_allclose(_band_upper(fit), 2 * fit.stats["se_regression"], rtol=1e-9)


# 3. serial-correlation statistics on a gapped sample


@pytest.fixture(scope="module")
def ar_frame():
    rng = np.random.default_rng(99)
    n = 100
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + rng.normal()
    x = rng.normal(size=n)
    return pd.DataFrame({"y": 1 + 0.8 * x + e, "x": x}, index=pd.period_range("2000Q1", periods=n, freq="Q", name="time"))


GAP = [pd.Period("2010Q2", "Q"), pd.Period("2010Q3", "Q"), pd.Period("2015Q1", "Q")]


def _gapped(ar_frame, how):
    if how == "omitted":
        return Dataset.from_frame(ar_frame.drop(index=GAP))
    if how == "blank":
        return Dataset.from_frame(ar_frame.assign(y=ar_frame.y.where(~ar_frame.index.isin(GAP))))
    raise AssertionError(how)


def _pairs(resid, k=1):
    """Residual pairs k calendar periods apart."""
    full = resid.reindex(pd.period_range(resid.index[0], resid.index[-1], freq=resid.index.freq))
    lagged = full.shift(k).reindex(resid.index)
    return resid.to_numpy(), lagged.to_numpy()


@pytest.mark.reference("OLS", "Equation", ref="hand calculation", what="Durbin-Watson on a gapped sample", tol="1e-12")
@pytest.mark.parametrize("how", ["omitted", "blank"])
def test_durbin_watson_counts_consecutive_calendar_periods(ar_frame, how):
    fit = Equation("y ~ x").fit(_gapped(ar_frame, how))
    u, lag = _pairs(fit.resid)
    ok = np.isfinite(lag)
    expected = np.sum((u[ok] - lag[ok]) ** 2) / np.sum(u**2)
    assert_allclose(fit.stats["durbin_watson"], expected, rtol=1e-12)
    rows = np.sum(np.diff(u) ** 2) / np.sum(u**2)  # the row-order number it was
    assert abs(rows - expected) > 1e-3


def test_durbin_watson_where_filter_is_a_gap_too(ar_frame):
    data = Dataset.from_frame(ar_frame.assign(keep=(~ar_frame.index.isin(GAP)).astype(float)))
    fit = Equation("y ~ x").fit(data, where="keep == 1")
    assert_allclose(fit.stats["durbin_watson"], Equation("y ~ x").fit(_gapped(ar_frame, "omitted")).stats["durbin_watson"],
                    rtol=1e-12)


@pytest.mark.reference("OLS", "Equation", ref="statsmodels durbin_watson", what="Durbin-Watson without gaps", tol="1e-12")
def test_durbin_watson_without_gaps_matches_statsmodels(ar_frame):
    from statsmodels.stats.stattools import durbin_watson

    fit = Equation("y ~ x").fit(Dataset.from_frame(ar_frame))
    ref = sm.OLS(ar_frame.y, sm.add_constant(ar_frame.x)).fit()
    assert_allclose(fit.stats["durbin_watson"], durbin_watson(ref.resid), rtol=1e-12)


@pytest.mark.reference("OLS", "Equation", ref="hand calculation", what="Breusch-Godfrey LM on a gapped sample", tol="1e-10")
def test_breusch_godfrey_lags_are_calendar_periods(ar_frame):
    fit = Equation("y ~ x").fit(_gapped(ar_frame, "omitted"))
    u = fit.resid
    lags = np.column_stack([_pairs(u, k)[1] for k in (1, 2)])
    X = fit.design.to_numpy()
    for presample in ("zero", "drop"):
        got = fit.test("breusch_godfrey", lags=2, presample=presample)
        keep = np.isfinite(lags).all(axis=1) if presample == "drop" else np.ones(len(u), bool)
        Z = np.column_stack([X, np.nan_to_num(lags)])[keep]
        uu = u.to_numpy()[keep]
        e = uu - Z @ np.linalg.lstsq(Z, uu, rcond=None)[0]
        expected = len(uu) * (1 - e @ e / np.sum((uu - uu.mean()) ** 2))
        assert_allclose(got.statistic, expected, rtol=1e-10)
        assert got.details["observations"] == len(uu)


@pytest.mark.reference("OLS", "Equation", ref="hand calculation", what="Ljung-Box Q and ARCH LM on a gapped sample", tol="1e-10")
def test_ljung_box_and_arch_pair_calendar_periods(ar_frame):
    fit = Equation("y ~ x").fit(_gapped(ar_frame, "omitted"))
    x = (fit.resid - fit.resid.mean())
    n = len(x)
    rho = []
    for k in (1, 2, 3):
        a, b = _pairs(x, k)
        ok = np.isfinite(b)
        rho.append(np.sum(a[ok] * b[ok]) / np.sum(x.to_numpy() ** 2))
    q = n * (n + 2) * sum(r**2 / (n - k) for k, r in zip((1, 2, 3), rho))
    assert_allclose(fit.test("ljung_box", lags=3).statistic, q, rtol=1e-10)
    e2 = fit.resid**2
    lags = np.column_stack([_pairs(e2, k)[1] for k in (1, 2)])
    keep = np.isfinite(lags).all(axis=1)
    Z = np.column_stack([np.ones(keep.sum()), lags[keep]])
    yy = e2.to_numpy()[keep]
    r = yy - Z @ np.linalg.lstsq(Z, yy, rcond=None)[0]
    assert_allclose(fit.test("arch", lags=2).statistic, keep.sum() * (1 - r @ r / np.sum((yy - yy.mean()) ** 2)), rtol=1e-10)


@pytest.mark.reference("OLS", "Equation", ref="statsmodels acorr_breusch_godfrey, acorr_ljungbox, het_arch", what="serial-correlation tests without gaps", tol="1e-10")
def test_serial_correlation_tests_without_gaps_match_statsmodels(ar_frame):
    from statsmodels.stats.diagnostic import (
        acorr_breusch_godfrey,
        acorr_ljungbox,
        het_arch,
    )

    fit = Equation("y ~ x").fit(Dataset.from_frame(ar_frame))
    ref = sm.OLS(ar_frame.y.to_numpy(), sm.add_constant(ar_frame.x.to_numpy())).fit()
    assert_allclose(fit.test("breusch_godfrey", lags=2).statistic, acorr_breusch_godfrey(ref, nlags=2)[0], rtol=1e-10)
    assert_allclose(fit.test("ljung_box", lags=3).statistic, acorr_ljungbox(ref.resid, lags=[3])["lb_stat"].iloc[0], rtol=1e-10)
    assert_allclose(fit.test("arch", lags=2).statistic, het_arch(ref.resid, nlags=2)[0], rtol=1e-10)


# 4. toolkit HAC with time=


def test_toolkit_hac_with_time_counts_calendar_periods(ar_frame):
    data = _gapped(ar_frame, "omitted")
    d = toolkit.design("y ~ x", data)
    _, u = toolkit.least_squares(d.y, d.X)
    builtin = Equation("y ~ x").fit(data, method=OLS(cov="hac", hac_lags=3)).params.cov
    by_period = toolkit.covariance("hac", d.X, u, d.df_resid, hac_lags=3, time=d.index)
    assert_allclose(by_period, builtin, rtol=1e-12)
    positions = (d.index.asi8 - d.index.asi8.min()) + 7  # integer positions: any origin
    assert_allclose(toolkit.covariance("hac", d.X, u, d.df_resid, hac_lags=3, time=positions), builtin, rtol=1e-12)
    rows = toolkit.covariance("hac", d.X, u, d.df_resid, hac_lags=3)  # without time=: rows, documented
    assert not np.allclose(rows, builtin, rtol=1e-6)
    # automatic lag from the calendar span, as the estimator's
    auto = Equation("y ~ x").fit(data, method=OLS(cov="hac")).params.cov
    assert_allclose(toolkit.covariance("hac", d.X, u, d.df_resid, time=d.index), auto, rtol=1e-12)
    # sandwich: the least-squares scores with H = X'X give the same meat
    scores = d.X * u[:, None]
    H = d.X.T @ d.X
    n, k = d.X.shape
    assert_allclose(toolkit.sandwich(H, scores, kind="hac", hac_lags=3, time=d.index) * n / (n - k), builtin, rtol=1e-12)
    with pytest.raises(SpecificationError, match="time="):
        toolkit.covariance("hac", d.X, u, time=np.zeros(len(u)))


def test_toolkit_without_gaps_unchanged(ar_frame):
    data = Dataset.from_frame(ar_frame)
    d = toolkit.design("y ~ x", data)
    _, u = toolkit.least_squares(d.y, d.X)
    assert_allclose(toolkit.covariance("hac", d.X, u, hac_lags=4, time=d.index), toolkit.covariance("hac", d.X, u, hac_lags=4),
                    rtol=1e-14)
    ref = sm.OLS(d.y, d.X).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True})
    assert_allclose(toolkit.covariance("hac", d.X, u, hac_lags=4, time=d.index), ref.cov_params(), rtol=1e-10)


def test_toolkit_fit_stats_durbin_watson_with_time(ar_frame):
    data = _gapped(ar_frame, "omitted")
    d = toolkit.design("y ~ x", data)
    _, u = toolkit.least_squares(d.y, d.X)
    fit = Equation("y ~ x").fit(data)
    assert_allclose(toolkit.fit_stats(d.y, u, d.k, time=d.index)["durbin_watson"], fit.stats["durbin_watson"], rtol=1e-12)
    assert_allclose(toolkit.fit_stats(d.y, u, d.k)["durbin_watson"], np.sum(np.diff(u) ** 2) / np.sum(u**2), rtol=1e-12)


# 5. weighted fits: serial-correlation statistics of the transformed model, sqrt(w) u (statsmodels WLS wresid)


@pytest.fixture(scope="module")
def weighted_frame(ar_frame):
    rng = np.random.default_rng(5)
    w = np.exp(0.8 * rng.normal(size=len(ar_frame)))
    return ar_frame.assign(y=ar_frame.y + 0.5 * rng.normal(size=len(ar_frame)) / np.sqrt(w), w=w)


def _wls(df):
    return sm.WLS(df.y.to_numpy(), sm.add_constant(df.x.to_numpy()), weights=df.w.to_numpy()).fit()


@pytest.mark.reference("OLS", "Equation", ref="statsmodels WLS durbin_watson(wresid), acorr_ljungbox, het_arch; "
                       "acorr_breusch_godfrey on OLS of sqrt(w) y on sqrt(w) X",
                       what="serial-correlation statistics of a weighted fit", tol="1e-10")
def test_weighted_fit_serial_correlation_of_the_transformed_model_matches_statsmodels(weighted_frame):
    from statsmodels.stats.diagnostic import (
        acorr_breusch_godfrey,
        acorr_ljungbox,
        het_arch,
    )
    from statsmodels.stats.stattools import durbin_watson

    df = weighted_frame
    fit = Equation("y ~ x").fit(Dataset.from_frame(df), weights="w")
    ref = _wls(df)
    assert_allclose(fit.params.values, ref.params, rtol=1e-10)
    assert_allclose(fit.stats["durbin_watson"], durbin_watson(ref.wresid), rtol=1e-12)
    assert_allclose(fit.test("ljung_box", lags=3).statistic, acorr_ljungbox(ref.wresid, lags=[3])["lb_stat"].iloc[0], rtol=1e-10)
    assert_allclose(fit.test("arch", lags=2).statistic, het_arch(ref.wresid, nlags=2)[0], rtol=1e-10)
    sw = np.sqrt(df.w.to_numpy())
    transformed = sm.OLS(df.y.to_numpy() * sw, sm.add_constant(df.x.to_numpy()) * sw[:, None]).fit()
    assert_allclose(fit.test("breusch_godfrey", lags=2, auxiliary_constant=True).statistic,
                    acorr_breusch_godfrey(transformed, nlags=2)[0], rtol=1e-10)


@pytest.mark.reference("OLS", "Equation", ref="statsmodels WLS wresid, pairs of consecutive periods by hand",
                       what="weighted Durbin-Watson, Ljung-Box and ARCH LM on a gapped sample", tol="1e-10")
def test_weighted_fit_on_a_gapped_sample_pairs_calendar_periods(weighted_frame):
    df = weighted_frame.drop(index=GAP)
    fit = Equation("y ~ x").fit(Dataset.from_frame(df), weights="w")
    e = pd.Series(_wls(df).wresid, index=df.index)
    a, b = _pairs(e)
    ok = np.isfinite(b)
    assert_allclose(fit.stats["durbin_watson"], np.sum((a[ok] - b[ok]) ** 2) / np.sum(a**2), rtol=1e-10)
    x = e - e.mean()
    n = len(x)
    rho = [np.nansum(x.to_numpy() * _pairs(x, k)[1]) / np.sum(x.to_numpy() ** 2) for k in (1, 2)]
    assert_allclose(fit.test("ljung_box", lags=2).statistic, n * (n + 2) * sum(r**2 / (n - k) for k, r in zip((1, 2), rho)),
                    rtol=1e-10)
    e2 = e**2
    lags = np.column_stack([_pairs(e2, k)[1] for k in (1, 2)])
    keep = np.isfinite(lags).all(axis=1)
    Z = np.column_stack([np.ones(keep.sum()), lags[keep]])
    yy = e2.to_numpy()[keep]
    r = yy - Z @ np.linalg.lstsq(Z, yy, rcond=None)[0]
    assert_allclose(fit.test("arch", lags=2).statistic, keep.sum() * (1 - r @ r / np.sum((yy - yy.mean()) ** 2)), rtol=1e-10)


def test_weighted_fit_zero_weight_rows_are_left_out_as_gaps(weighted_frame):
    zero = weighted_frame.assign(w=weighted_frame.w.where(~weighted_frame.index.isin(GAP), 0.0))
    fit = Equation("y ~ x").fit(Dataset.from_frame(zero), weights="w")
    omitted = Equation("y ~ x").fit(Dataset.from_frame(weighted_frame.drop(index=GAP)), weights="w")
    assert_allclose(fit.stats["durbin_watson"], omitted.stats["durbin_watson"], rtol=1e-10)
    for name, options in (("ljung_box", {"lags": 3}), ("arch", {"lags": 2}), ("breusch_godfrey", {"lags": 2})):
        assert_allclose(fit.test(name, **options).statistic, omitted.test(name, **options).statistic, rtol=1e-9)


# 6. zero weights: the row carries no information and is left out of the sample (statsmodels WLS on the positive rows)


@pytest.fixture(scope="module")
def zero_frame():
    rng = np.random.default_rng(8)
    n = 80
    x, z = rng.normal(size=(2, n))
    w = np.exp(0.7 * rng.normal(size=n))
    w[[5, 20, 21, 60]] = 0.0
    y = 1 + 0.5 * x + rng.normal(size=n) / np.sqrt(np.where(w > 0, w, 1))
    return pd.DataFrame({"y": y, "x": x, "z": z + 0.7 * x, "w": w},
                        index=pd.period_range("2000Q1", periods=n, freq="Q", name="time"))


@pytest.mark.reference("OLS", "Equation", ref="statsmodels WLS on the rows with a positive weight",
                       what="zero weights: coefficients, standard errors (classic, HC1), statistics", tol="1e-10")
def test_zero_weight_rows_are_left_out_as_statsmodels_wls_on_the_positive_rows(zero_frame):
    import warnings

    df = zero_frame
    pos = df[df.w > 0]
    ref = sm.WLS(pos.y, sm.add_constant(pos.x), weights=pos.w).fit()
    data = Dataset.from_frame(df)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no 0 / 0
        fit = Equation("y ~ x").fit(data, weights="w")
    assert_allclose(fit.params.values, ref.params, rtol=1e-10)
    assert_allclose(fit.params.se, ref.bse, rtol=1e-10)
    for key, value in (("nobs", ref.nobs), ("df_resid", ref.df_resid), ("ssr", ref.ssr), ("se_regression", np.sqrt(ref.scale)),
                       ("loglike", ref.llf), ("aic", ref.aic), ("bic", ref.bic), ("r2", ref.rsquared), ("r2_adj", ref.rsquared_adj)):
        assert_allclose(fit.stats[key], value, rtol=1e-10, err_msg=key)
    assert np.isfinite(fit.resid).all() and len(fit.resid) == len(pos)
    white = Equation("y ~ x").fit(data, weights="w", method=OLS(cov="white"))
    assert_allclose(white.params.se, sm.WLS(pos.y, sm.add_constant(pos.x), weights=pos.w).fit(cov_type="HC1").bse, rtol=1e-10)
    prov = fit.provenance
    assert prov.nobs == 76 and prov.dropped_rows["by_reason"] == {"zero weight": 4}


def test_zero_weights_on_every_weighted_path_equal_leaving_the_rows_out(zero_frame):
    """NLS, IV, HAC (calendar lags: the rows left out are gaps), pymetrix.ols and toolkit.fit_stats: the same numbers as
    without those rows."""
    import pymetrix as px
    from pymetrix import IV

    df = zero_frame
    data, omitted = Dataset.from_frame(df), Dataset.from_frame(df[df.w > 0])
    cases = [("y ~ x", {}), ("y ~ a + b*x", {"params": ["a", "b"]}), ("y ~ x", {"method": IV(["x"], ["z"])}),
             ("y ~ x", {"method": OLS(cov="hac", hac_lags=2)})]
    for formula, options in cases:
        method = options.pop("method", None)
        eq = Equation(formula, **options)
        got = eq.fit(data, weights="w", method=method)
        want = eq.fit(omitted, weights="w", method=method)
        assert_allclose(got.params.values, want.params.values, rtol=1e-9)
        assert_allclose(got.params.se, want.params.se, rtol=1e-9)
        for key in ("nobs", "df_resid", "ssr", "se_regression", "loglike", "durbin_watson"):
            assert_allclose(got.stats[key], want.stats[key], rtol=1e-9, err_msg=f"{formula} {key}")
    direct = px.ols(df.y, df[["x"]], weights=df.w)
    want = Equation("y ~ x").fit(omitted, weights="w")
    assert_allclose(direct.params.se, want.params.se, rtol=1e-10)
    assert direct.provenance.dropped_rows["by_reason"] == {"zero weight": 4}
    d = toolkit.design("y ~ x", data, weights="w")
    assert d.n == 76
    _, u = toolkit.least_squares(df.y.to_numpy(), sm.add_constant(df.x.to_numpy()), df.w.to_numpy())
    stats = toolkit.fit_stats(df.y.to_numpy(), u, 2, w=df.w.to_numpy(), time=df.index)
    for key in ("nobs", "df_resid", "ssr", "se_regression", "loglike", "durbin_watson"):
        assert_allclose(stats[key], want.stats[key], rtol=1e-9, err_msg=key)


def test_negative_weights_are_refused(zero_frame):
    import pymetrix as px

    bad = zero_frame.assign(w=zero_frame.w.where(zero_frame.index != zero_frame.index[3], -1.0))
    with pytest.raises(SpecificationError, match="weights must be 0 or more"):
        Equation("y ~ x").fit(Dataset.from_frame(bad), weights="w")
    with pytest.raises(SpecificationError, match="weights must be 0 or more"):
        px.ols(bad.y, bad[["x"]], weights=bad.w)
