"""Numerical contracts from an independent QA sweep of 0.1.0a24, each against a reference built outside pymetrix:

1. weighted least-squares forecast uncertainty in the target's units (each forecast period's own weight), whatever
   the units of the weights (statsmodels WLS ``get_prediction`` with future weights; a hand recursion for an AR);
2. the weighted Gaussian likelihood in observation units, + 1/2 sum(log w) (statsmodels WLS ``llf``, AIC, BIC);
3. a dynamic forecast from an equation with its own lags and ARMA errors after a gap in the past (statsmodels
   SARIMAX on the equivalent ARMA for y, which skips missing observations in its Kalman filter; a hand recursion);
4. HAC lags in calendar periods when the sample has holes (a Bartlett sandwich on dated pairs, by hand), unchanged
   without holes (statsmodels);
5. two-way clusters invariant to relabelling the groups (statsmodels ``cov_cluster_2groups``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from numpy.testing import assert_allclose

from pymetrix import ARMA, GARCH, IV, OLS, Cluster, Dataset, Equation
from pymetrix.errors import SpecificationError


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(2024)
    index = pd.period_range("1990Q1", periods=120, freq="Q", name="time")
    x, z = rng.normal(size=(2, len(index)))
    w = np.exp(0.8 * x + 0.3 * rng.normal(size=len(index)))
    e = rng.normal(size=len(index)) / np.sqrt(w)
    u = np.r_[e[0], e[1:] + 0.5 * e[:-1]]
    y = 0.7 + 1.2 * x - 0.4 * z + u
    return pd.DataFrame({"y": y, "x": x, "z": z, "w": w, "iv": x + 0.5 * rng.normal(size=len(index))}, index=index)


# 1. weighted forecasts


@pytest.mark.reference("OLS", "Equation", ref="statsmodels WLS get_prediction with future weights",
                       what="weighted forecast standard errors, static and dynamic", tol="1e-10")
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("factor", [1.0, 0.01, 250.0])
def test_wls_forecast_se_uses_future_weights_in_target_units(frame, dynamic, factor):
    train, future = frame.iloc[:-10], frame.iloc[-10:]
    reference = sm.WLS(train.y, sm.add_constant(train[["x", "z"]]), weights=train.w).fit()
    expected = reference.get_prediction(sm.add_constant(future[["x", "z"]]), weights=future.w)
    data = Dataset.from_frame(frame.assign(w=factor * frame.w))
    fit = Equation("y ~ x + z").fit(data, span=(None, str(train.index[-1])), weights="w")
    span = (str(future.index[0]), str(future.index[-1]))
    shocks = fit.forecast(data, span, dynamic=dynamic, coefficients=False).frame
    assert_allclose(shocks["forecast"], expected.predicted_mean, rtol=1e-10)
    assert_allclose(shocks["se"], np.sqrt(expected.var_resid), rtol=1e-10)
    if not dynamic:  # with the coefficients' uncertainty: statsmodels' observation interval
        full = fit.forecast(data, span, coefficients=True).frame
        assert_allclose(full["se"] ** 2, expected.var_pred_mean + expected.var_resid, rtol=1e-10)


@pytest.mark.reference("OLS", "Equation", ref="hand recursion", what="weighted AR dynamic forecast variance", tol="1e-10")
def test_weighted_autoregression_propagates_each_period_variance_with_its_own_weight(frame):
    rng = np.random.default_rng(7)
    n = len(frame)
    w = frame.w.to_numpy()
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.3 + 0.6 * y[t - 1] + rng.normal() / np.sqrt(w[t])
    df = pd.DataFrame({"y": y, "w": w}, index=frame.index)
    first = 110
    span = (str(frame.index[first]), str(frame.index[-1]))
    outs = []
    for factor in (1.0, 40.0):
        data = Dataset.from_frame(df.assign(w=factor * df.w))
        fit = Equation("y ~ y[-1]").fit(data, span=(str(frame.index[1]), str(frame.index[first - 1])), weights="w")
        outs.append(fit.forecast(data, span, dynamic=True, coefficients=False).frame)
        # by hand: e_h = sum_j b^(h-j) u_j, Var(u_j) = s^2 / w_j, s^2 the weighted residual variance
        b = fit.params.as_dict()["y[-1]"]
        s2 = fit.stats["se_regression"] ** 2
        wf = factor * w[first:]
        var = [sum(b ** (2 * (h - j)) * s2 / wf[j] for j in range(h + 1)) for h in range(n - first)]
        assert_allclose(outs[-1]["se"], np.sqrt(var), rtol=1e-10)
    assert_allclose(outs[0]["se"], outs[1]["se"], rtol=1e-10)


def test_weighted_forecast_without_future_weights_is_refused(frame):
    data = Dataset.from_frame(frame)
    fit = Equation("y ~ x + z").fit(data, span=(None, str(frame.index[-11])), weights="w")
    gapped = Dataset.from_frame(frame.assign(w=frame.w.where(frame.index != frame.index[-3])))
    span = (str(frame.index[-10]), str(frame.index[-1]))
    for dynamic in (False, True):
        with pytest.raises(SpecificationError, match="forecast standard errors need a positive w"):
            fit.forecast(gapped, span, dynamic=dynamic)
        with pytest.raises(SpecificationError, match="not in the data"):
            fit.forecast(Dataset.from_frame(frame.drop(columns="w")), span, dynamic=dynamic)


# 2. weighted likelihood


@pytest.mark.reference("OLS", "Equation", ref="statsmodels WLS", what="log likelihood, AIC, BIC under rescaled weights",
                       tol="1e-10")
def test_weighted_likelihood_is_in_observation_units(frame):
    reference = sm.WLS(frame.y, sm.add_constant(frame[["x", "z"]]), weights=frame.w).fit()
    fits = [Equation("y ~ x + z").fit(Dataset.from_frame(frame.assign(w=f * frame.w)), weights="w") for f in (1.0, 100.0, 1e-3)]
    for fit in fits:
        assert [fit.stats[k] for k in ("loglike", "aic", "bic")] == pytest.approx(
            [reference.llf, reference.aic, reference.bic], rel=1e-10)
        n, k = fit.stats["nobs"], fit.stats["k"]
        assert fit.stats["hq"] == pytest.approx(-2 * reference.llf + 2 * k * np.log(np.log(n)), rel=1e-10)
    assert fits[1].stats["se_regression"] == pytest.approx(10 * fits[0].stats["se_regression"])  # the scale may move
    from pymetrix.estimation.criteria import definitions

    assert definitions(fits[0])["loglike"] == "loglike.gaussian_weighted"
    assert definitions(Equation("y ~ x + z").fit(Dataset.from_frame(frame)))["loglike"] == "loglike.gaussian"


def test_weighted_iv_and_nonlinear_likelihoods_add_the_weight_term(frame):
    """The same convention on every least-squares fit that reports a weighted Gaussian likelihood: by hand."""
    for factor in (1.0, 50.0):
        data = Dataset.from_frame(frame.assign(w=factor * frame.w))
        w = factor * frame.w.to_numpy()
        for fit in (Equation("y ~ x + z").fit(data, weights="w", method=IV(instruments=["iv"], endog=["x"])),
                    Equation("y ~ a + b * x + c * z", params=["a", "b", "c"]).fit(data, weights="w")):
            ssr, n = float(np.sum(w * fit.resid.to_numpy() ** 2)), len(w)
            hand = -n / 2 * (np.log(2 * np.pi) + np.log(ssr / n) + 1) + 0.5 * np.sum(np.log(w))
            assert fit.stats["loglike"] == pytest.approx(hand, rel=1e-12)
            assert fit.stats["aic"] == pytest.approx(-2 * hand + 2 * 3, rel=1e-12)


# 3. a gap before the forecast origin, equation with its own lags and ARMA errors


def _ar_ar(seed=121, n=400, ma=0.0):
    rng = np.random.default_rng(seed)
    dates = pd.period_range("1940Q1", periods=n, freq="Q", name="time")
    e = rng.normal(size=n)
    u, y = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        u[t] = 0.46 * u[t - 1] + e[t] + ma * e[t - 1]
        y[t] = 0.2 + 0.57 * y[t - 1] + u[t]
    return dates, pd.DataFrame({"y": y}, index=dates)


@pytest.mark.reference("ARMA", "Equation", ref="hand recursion", what="dynamic forecast after a past gap", tol="1e-10")
def test_an_old_gap_followed_by_complete_data_does_not_change_the_forecast():
    dates, frame = _ar_ar()
    y = frame.y.to_numpy()
    fit = Equation("y ~ y[-1]", errors=ARMA(ar=1)).fit(Dataset.from_frame(frame), span=(str(dates[1]), str(dates[-20])))
    origin = len(dates) - 6
    span = (str(dates[origin]), str(dates[-1]))
    v = fit.params.as_dict()
    c, b, phi, s2 = v["const"], v["y[-1]"], v["ar[1]"], v["sigma2"]
    # by hand: AR(1) with AR(1) errors is Markov in the last two observations
    mean, shock, means = y[origin - 1], y[origin - 1] - c - b * y[origin - 2], []
    for _ in range(6):
        shock *= phi
        mean = c + b * mean + shock
        means.append(mean)
    psi = [sum(b**j * phi ** (h - j) for j in range(h + 1)) for h in range(6)]
    for gap in (-12, -10, -9):  # four, two and one period(s) before the origin's two lags
        altered = frame.copy()
        altered.iloc[gap, 0] = np.nan
        out = fit.forecast(Dataset.from_frame(altered), span, dynamic=True).frame
        assert_allclose(out["forecast"], means, atol=1e-10)
        assert_allclose(out["se"], np.sqrt(s2 * np.cumsum(np.square(psi))), atol=1e-10)


@pytest.mark.reference("ARMA", "Equation", ref="hand recursion", what="dynamic forecast with an unknown last lag", tol="1e-10")
def test_a_truly_unknown_last_lag_is_forecast_through():
    dates, frame = _ar_ar()
    data = Dataset.from_frame(frame)
    fit = Equation("y ~ y[-1]", errors=ARMA(ar=1)).fit(data, span=(str(dates[1]), str(dates[-20])))
    origin = len(dates) - 6
    altered = frame.copy()
    altered.iloc[origin - 1, 0] = np.nan  # the last lag is not known: the forecast is the 2- to 7-step one from origin - 1
    out = fit.forecast(Dataset.from_frame(altered), (str(dates[origin]), str(dates[-1])), dynamic=True).frame
    longer = fit.forecast(data, (str(dates[origin - 1]), str(dates[-1])), dynamic=True).frame
    assert np.isfinite(out["forecast"]).all()
    assert_allclose(out[["forecast", "se"]].to_numpy(), longer[["forecast", "se"]].to_numpy()[1:], atol=1e-10)


@pytest.mark.reference("ARMA", "Equation", ref="statsmodels SARIMAX (equivalent ARMA(2,1) for y, missing data)",
                       what="dynamic forecast mean and s.e. with ARMA(1,1) errors after gaps", tol="1e-8")
def test_own_lag_with_arma_errors_and_gaps_matches_sarimax():
    dates, frame = _ar_ar(seed=5, ma=0.4)
    fit = Equation("y ~ y[-1]", errors=ARMA(ar=1, ma=1)).fit(Dataset.from_frame(frame), span=(str(dates[1]), str(dates[-30])))
    v = fit.params.as_dict()
    c, b, phi, theta, s2 = v["const"], v["y[-1]"], v["ar[1]"], v["ma[1]"], v["sigma2"]
    origin = len(dates) - 8
    altered = frame.copy()
    altered.iloc[[origin - 9, origin - 5, origin - 4], 0] = np.nan  # gaps in the past, complete data after them
    span = (str(dates[origin]), str(dates[-1]))
    out = fit.forecast(Dataset.from_frame(altered), span, dynamic=True).frame
    # (1 - bL)(1 - phi L) y_t = c (1 - phi) + (1 + theta L) e_t; SARIMAX's Kalman filter skips missing observations
    endog = altered.y.to_numpy().copy()
    endog[origin:] = np.nan
    model = sm.tsa.SARIMAX(endog[1:], order=(2, 0, 1), trend="c")
    result = model.filter(np.array([c * (1 - phi), b + phi, -b * phi, theta, s2]))
    pred = result.get_prediction(start=origin - 1, end=len(dates) - 2)
    assert_allclose(out["forecast"], pred.predicted_mean, rtol=1e-8)
    assert_allclose(out["se"], pred.se_mean, rtol=1e-8)


def test_garch_dynamic_forecast_with_a_past_gap_is_refused_clearly():
    dates, frame = _ar_ar(seed=9)
    data = Dataset.from_frame(frame)
    fit = Equation("y ~ y[-1]", variance=GARCH()).fit(data, span=(str(dates[1]), str(dates[-20])))
    altered = frame.copy()
    altered.iloc[-12, 0] = np.nan
    with pytest.raises(SpecificationError, match="needs complete data"):
        fit.forecast(Dataset.from_frame(altered), (str(dates[-6]), str(dates[-1])), dynamic=True)


# 4. HAC in calendar periods


def _calendar_hac(frame: pd.DataFrame, drop: pd.Index, lags: int, x_cols=("x", "z")) -> tuple[np.ndarray, np.ndarray]:
    clean = frame.drop(drop)
    X = sm.add_constant(clean[list(x_cols)]).to_numpy()
    y = clean.y.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    grid = pd.DataFrame(X * (y - X @ beta)[:, None], index=clean.index).reindex(frame.index, fill_value=0.0).to_numpy()
    middle = grid.T @ grid
    for lag in range(1, lags + 1):
        cross = grid[lag:].T @ grid[:-lag]
        middle += (1 - lag / (lags + 1)) * (cross + cross.T)
    bread = np.linalg.inv(X.T @ X)
    return beta, bread @ middle @ bread


@pytest.mark.reference("OLS", "Equation", ref="Bartlett sandwich on dated pairs (by hand)",
                       what="HAC covariance with calendar holes", tol="1e-10")
@pytest.mark.parametrize("form", ["omitted", "dated blank", "filter"])
def test_hac_lags_count_calendar_periods(frame, form):
    gaps = frame.index[[11, 12, 31, 47, 62, 63, 64]]
    if form == "omitted":
        altered, where = frame.drop(gaps), None
    elif form == "dated blank":
        altered, where = frame.assign(y=frame.y.where(~frame.index.isin(gaps))), None
    else:
        altered, where = frame.assign(use=np.where(frame.index.isin(gaps), 0, 1)), "use == 1"
    for lags in (1, 3):
        fit = Equation("y ~ x + z").fit(Dataset.from_frame(altered), where=where,
                                        method=OLS(cov="hac", hac_lags=lags, hac_correction=False))
        beta, expected = _calendar_hac(frame, gaps, lags)
        assert_allclose(fit.params.values, beta, rtol=1e-10)
        assert_allclose(fit.params.cov, expected, rtol=1e-10)
    assert fit.provenance.resolved["hac_lag_unit"] == "calendar periods"


@pytest.mark.reference("OLS", "Equation", ref="statsmodels HAC", what="HAC without holes unchanged", tol="1e-10")
def test_hac_without_holes_still_matches_statsmodels(frame):
    reference = sm.OLS(frame.y, sm.add_constant(frame[["x", "z"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True})
    fit = Equation("y ~ x + z").fit(Dataset.from_frame(frame), method=OLS(cov="hac", hac_lags=4))
    assert_allclose(fit.params.cov, reference.cov_params(), rtol=1e-10)


def test_automatic_hac_lag_counts_the_calendar_span(frame):
    short = frame.iloc[:100].drop(frame.index[40:50])  # 90 rows over 100 quarters: the rule gives 4 (calendar), 3 (rows)
    fit = Equation("y ~ x + z").fit(Dataset.from_frame(short), method=OLS(cov="hac", hac_correction=False))
    assert fit.stats["hac_lags"] == 4 == int(np.floor(4 * (100 / 100) ** (2 / 9)))
    _, expected = _calendar_hac(frame.iloc[:100], frame.index[40:50], 4)
    assert_allclose(fit.params.cov, expected, rtol=1e-10)


@pytest.mark.reference("IV", "Equation", ref="Bartlett sandwich on dated pairs (by hand)", what="IV HAC with holes", tol="1e-10")
def test_iv_hac_uses_calendar_lags(frame):
    gaps = frame.index[[5, 6, 50, 90]]
    fit = Equation("y ~ x + z").fit(Dataset.from_frame(frame.drop(gaps)),
                                    method=IV(instruments=["iv"], endog=["x"], cov="hac", hac_lags=2, hac_correction=False))
    clean = frame.drop(gaps)
    X = sm.add_constant(clean[["x", "z"]]).to_numpy()
    Z = sm.add_constant(clean[["iv", "z"]]).to_numpy()
    Xhat = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    beta = np.linalg.lstsq(Xhat, clean.y.to_numpy(), rcond=None)[0]
    u = clean.y.to_numpy() - X @ beta
    grid = pd.DataFrame(Xhat * u[:, None], index=clean.index).reindex(frame.index, fill_value=0.0).to_numpy()
    middle = grid.T @ grid
    for lag in (1, 2):
        cross = grid[lag:].T @ grid[:-lag]
        middle += (1 - lag / 3) * (cross + cross.T)
    bread = np.linalg.inv(Xhat.T @ Xhat)
    assert_allclose(fit.params.cov, bread @ middle @ bread, rtol=1e-10)


# 5. two-way clusters


def _clustered(seed=413):
    rng = np.random.default_rng(seed)
    pairs = [("A|B", "C"), ("A", "B|C"), ("A|B", "B|C"), ("D", "C"), ("E", "F"), ("A", "C"), ("A", "F"), ("D", "B|C"),
             ("E", "C"), ("D", "F")]
    rows = pd.DataFrame(pairs * 14, columns=["left", "right"])
    rows.index = pd.RangeIndex(len(rows), name="obs")
    rows["x"] = rng.normal(size=len(rows))
    cell = pd.factorize(pd.MultiIndex.from_frame(rows[["left", "right"]]))[0]
    rows["y"] = 1.0 + 1.5 * rows.x + rng.normal(scale=2, size=len(pairs))[cell] + rng.normal(size=len(rows))
    return rows


@pytest.mark.reference("OLS", "Equation", ref="statsmodels cov_cluster_2groups",
                       what="two-way clusters with labels containing the separator", tol="1e-12")
def test_two_way_clusters_keep_distinct_intersections_and_survive_relabelling():
    from statsmodels.stats.sandwich_covariance import cov_cluster_2groups

    rows = _clustered()
    ref = sm.OLS(rows.y, sm.add_constant(rows[["x"]])).fit()
    expected = cov_cluster_2groups(ref, pd.factorize(rows.left)[0], pd.factorize(rows.right)[0])[0]
    fit = Equation("y ~ x").fit(Dataset.from_frame(rows.reset_index(), entity="obs"), method=OLS(cov=Cluster("left", "right")))
    assert_allclose(fit.params.cov, expected, atol=1e-12)
    rng = np.random.default_rng(1)
    for _ in range(3):  # bijective relabelling of each variable, including labels that collide when joined
        left_map = dict(zip(sorted(rows.left.unique()), rng.permutation(["p|", "|q", "p", "q|r", "r"])))
        right_map = dict(zip(sorted(rows.right.unique()), rng.permutation(["|", "||", "x"])[:3]))
        relabelled = rows.assign(left=rows.left.map(left_map), right=rows.right.map(right_map))
        again = Equation("y ~ x").fit(Dataset.from_frame(relabelled.reset_index(), entity="obs"),
                                      method=OLS(cov=Cluster("left", "right")))
        assert_allclose(again.params.cov, expected, atol=1e-12)


@pytest.mark.reference("GMM", "Equation", ref="Bartlett sandwich on dated pairs (by hand)",
                       what="exactly identified GMM with HAC weighting and calendar holes", tol="1e-8")
def test_gmm_hac_uses_calendar_lags(frame):
    from pymetrix import GMM

    gaps = frame.index[[5, 6, 50, 90]]
    fit = Equation("y ~ x + z").fit(Dataset.from_frame(frame.drop(gaps)),
                                    method=GMM(instruments=["iv", "z"], cov="hac", hac_lags=2))
    clean = frame.drop(gaps)
    X = sm.add_constant(clean[["x", "z"]]).to_numpy()
    Z = np.column_stack([np.ones(len(clean)), clean.z, clean.iv])
    beta = np.linalg.solve(Z.T @ X, Z.T @ clean.y.to_numpy())
    u = clean.y.to_numpy() - X @ beta
    grid = pd.DataFrame(Z * u[:, None], index=clean.index).reindex(frame.index, fill_value=0.0).to_numpy()
    middle = grid.T @ grid
    for lag in (1, 2):
        cross = grid[lag:].T @ grid[:-lag]
        middle += (1 - lag / 3) * (cross + cross.T)
    inv = np.linalg.inv(Z.T @ X)
    assert_allclose(fit.params.values, beta, rtol=1e-8)
    assert_allclose(fit.params.cov, inv @ middle @ inv.T, rtol=1e-8)
