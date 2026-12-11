"""Weak-instrument diagnostics for every IV-type estimator: the Cragg-Donald and Kleibergen-Paap rk Wald F's against
linearmodels' ``cragg_donald_f`` and ``kleibergen_paap_f`` (robust, clustered, kernel) and against hand calculations
(the first-stage F, the robust Wald statistic with ivreg2's small-sample factors); Stock and Yogo's published critical
values; and the caution each estimator carries when its instruments look weak (2SLS, LIML, IV-GMM, GMM, LP-IV,
shift-share IV, proxy SVAR), saying which statistic, which threshold and which standard errors."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from pymetrix import IV, LIML, VAR, Dataset, Equation, LocalProjection, shift_share
from pymetrix.estimation import GMM
from pymetrix.estimation.covariance import Cluster
from pymetrix.estimation.fitted import WEAK_INSTRUMENTS
from pymetrix.estimation.weak_iv import (
    MONTIEL_OLEA_PFLUEGER,
    cragg_donald_f,
    kleibergen_paap_f,
    stock_yogo,
    threshold,
)
from pymetrix.metadata import result_cautions


def _design(seed=3, n=240):
    """Two endogenous regressors, three excluded instruments, heteroskedastic first-stage errors."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    w = rng.normal(size=n)
    v = rng.normal(size=(n, 2)) * (1 + np.abs(z[:, 0]))[:, None]
    x1 = 0.35 * z[:, 0] + 0.1 * z[:, 1] + 0.3 * w + v[:, 0]
    x2 = 0.05 * z[:, 1] + 0.25 * z[:, 2] + v[:, 1]
    return z, np.column_stack([np.ones(n), w]), np.column_stack([x1, x2])


# values from linearmodels 7.1's cragg_donald_f and kleibergen_paap_f on _design() (robust; clustered by 24 groups of
# 10; Bartlett kernel with bandwidth 3), so the check runs where that linearmodels is not installed
RECORDED = {"cd": 0.6840768451654533, "robust": 0.499661337086202, "cluster": 0.3588930066629163, "hac": 0.45326208607096347}


@pytest.mark.reference("IV", ref="linearmodels 7.1 cragg_donald_f and kleibergen_paap_f (recorded; live where installed)",
                       what="Cragg-Donald and Kleibergen-Paap rk Wald F, robust, clustered and kernel", tol="1e-10")
def test_cragg_donald_and_kleibergen_paap_against_linearmodels():
    z, w, x = _design()
    groups = np.repeat(np.arange(24), 10)
    ours = {"cd": cragg_donald_f(x, z, w), "robust": kleibergen_paap_f(x, z, w, "white"),
            "cluster": kleibergen_paap_f(x, z, w, Cluster("g"), groups=[groups]),
            "hac": kleibergen_paap_f(x, z, w, "hac", hac_lags=3)}
    for key, value in RECORDED.items():
        assert ours[key] == pytest.approx(value, rel=1e-10)
    common = pytest.importorskip("linearmodels.iv.common")
    if not hasattr(common, "kleibergen_paap_f"):
        pytest.skip("this linearmodels has no kleibergen_paap_f")
    assert ours["cd"] == pytest.approx(common.cragg_donald_f(x, z, w), rel=1e-10)
    assert ours["robust"] == pytest.approx(common.kleibergen_paap_f(x, z, w, "robust"), rel=1e-10)
    assert ours["cluster"] == pytest.approx(common.kleibergen_paap_f(x, z, w, "clustered", {"clusters": groups}), rel=1e-10)
    assert ours["hac"] == pytest.approx(common.kleibergen_paap_f(x, z, w, "kernel", {"bandwidth": 3}), rel=1e-10)


@pytest.mark.reference("IV", ref="hand calculation (statsmodels first-stage F and HC0 / clustered Wald statistics)",
                       what="Cragg-Donald F as the first-stage F, Kleibergen-Paap F as the robust Wald F with ivreg2's factors "
                            "(one endogenous regressor)", tol="1e-10")
def test_with_one_endogenous_regressor_they_are_the_first_stage_f_and_the_robust_wald_f():
    z, w, x = _design()
    n, k, L = len(x), 3, 5
    first = sm.OLS(x[:, 0], np.column_stack([w, z])).fit()
    restricted = sm.OLS(x[:, 0], w).fit()
    classic = ((restricted.ssr - first.ssr) / k) / (first.ssr / first.df_resid)
    assert cragg_donald_f(x[:, 0], z, w) == pytest.approx(classic, rel=1e-10)
    R = np.column_stack([np.zeros((k, 2)), np.eye(k)])
    hc0 = sm.OLS(x[:, 0], np.column_stack([w, z])).fit(cov_type="HC0")
    wald = float(hc0.wald_test(R, scalar=True).statistic)
    assert kleibergen_paap_f(x[:, 0], z, w, "white") == pytest.approx(wald * (n - L) / n / k, rel=1e-10)
    groups = np.repeat(np.arange(24), 10)
    cl = sm.OLS(x[:, 0], np.column_stack([w, z])).fit(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": False})
    wald_cl = float(cl.wald_test(R, scalar=True).statistic)
    G = 24
    assert kleibergen_paap_f(x[:, 0], z, w, Cluster("g"), groups=[groups]) == pytest.approx(
        wald_cl * (n - L) * (G - 1) / (G * (n - 1)) / k, rel=1e-10)
    assert kleibergen_paap_f(x, z, w, "classic") is None  # homoskedastic: the Cragg-Donald F is the statistic
    assert kleibergen_paap_f(x, z, w, Cluster("a", "b"), groups=[groups, groups]) is None  # two-way: not computed


@pytest.mark.reference("IV", ref="Stock and Yogo (2005), Tables 5.1, 5.2 and 5.4", what="critical values", tol="exact")
def test_stock_yogo_critical_values():
    assert stock_yogo(1, 1)["size"] == {"10%": 16.38, "15%": 8.96, "20%": 6.66, "25%": 5.53}
    assert stock_yogo(1, 2)["size"]["10%"] == 19.93 and stock_yogo(2, 2)["size"]["10%"] == 7.03
    assert stock_yogo(1, 3)["bias"] == {"5%": 13.91, "10%": 9.08, "20%": 6.46, "30%": 5.39}
    assert stock_yogo(3, 5)["bias"]["10%"] == 6.61 and stock_yogo(3, 5)["size"] is None
    assert stock_yogo(1, 2, "LIML")["size"]["10%"] == 8.68 and stock_yogo(1, 2, "LIML")["bias"] is None
    assert stock_yogo(1, 30)["size"]["10%"] == 86.17 and stock_yogo(1, 31) == {"estimator": "2SLS", "size": None, "bias": None}
    assert threshold(stock_yogo(1, 1))[0] == 16.38
    assert threshold(stock_yogo(3, 5))[0] == 6.61  # no size table for three endogenous regressors: 10% bias
    assert threshold(stock_yogo(4, 6))[0] == 10.0  # neither: Staiger and Stock's rule of thumb


def _iv_data(seed=5, N=400, strength=0.1):
    rng = np.random.default_rng(seed)
    z, z2, z3 = rng.normal(size=(3, N))
    u = rng.normal(size=N)
    v = 0.8 * u + 0.6 * rng.normal(size=N)
    x = strength * z + v
    x2 = 0.04 * z2 + 0.5 * u + 0.8 * rng.normal(size=N)
    frame = pd.DataFrame({"y": 1 + 2 * x + u, "x": x, "z": z, "z2": z2, "z3": z3, "x2": x2, "y2": 1 + x + x2 + u,
                          "g": np.repeat(np.arange(40), N // 40)},
                         index=pd.period_range("1900Q1", periods=N, freq="Q"))
    return Dataset.from_frame(frame)


def _weak(fit):
    return [c for c in result_cautions(fit) if c.startswith(WEAK_INSTRUMENTS)]


def test_a_2sls_fit_reports_the_diagnostics_and_a_classic_fit_is_judged_by_stock_yogo():
    data = _iv_data()
    fit = Equation("y ~ x").fit(data, method=IV(endog=["x"], instruments=["z"]))
    F = fit.extra["first_stage_F"]["x"]
    assert 10 < F < 16.38  # strong by the old rule of thumb, weak by Stock and Yogo's 10% maximal size
    assert fit.extra["cragg_donald_F"] == pytest.approx(F, rel=1e-10) and fit.stats["cragg_donald_f"] == pytest.approx(F)
    notes = fit.summary().notes
    assert f"Cragg-Donald Wald F: {F:.2f}" in notes
    assert "Stock-Yogo critical values (2SLS maximal size 10%/15%/20%/25%): 16.38 / 8.96 / 6.66 / 5.53" in notes
    (caution,) = _weak(fit)
    assert f"Cragg-Donald Wald F is {F:.2f}, below 16.38" in caution and "10% maximal 2SLS size" in caution
    assert "classic (homoskedastic) standard errors" in caution and "anderson_rubin" in caution
    assert notes[0] == caution


def test_a_clustered_fit_with_two_endogenous_regressors_is_judged_by_kleibergen_paap():
    data = _iv_data(strength=0.6)
    fit = Equation("y2 ~ x + x2").fit(data, method=IV(endog=["x", "x2"], instruments=["z", "z2", "z3"], cov=Cluster("g")))
    f = data.frame
    w = np.ones((len(f), 1))
    kp = kleibergen_paap_f(f[["x", "x2"]].to_numpy(), f[["z", "z2", "z3"]].to_numpy(), w, Cluster("g"), groups=[f["g"].to_numpy()])
    assert fit.extra["kleibergen_paap_F"] == pytest.approx(kp, rel=1e-10) and fit.stats["kleibergen_paap_f"] == pytest.approx(kp)
    assert "effective_first_stage_F" not in fit.extra  # two endogenous regressors: no effective F
    (caution,) = _weak(fit)
    assert f"Kleibergen-Paap rk Wald F is {kp:.2f}, below 13.43" in caution  # 2 endogenous, 3 instruments, 10% size
    assert "2 endogenous regressors and 3 excluded instruments" in caution
    assert "clustered standard errors" in caution and "indicative" in caution
    details = fit.test("first_stage").details
    assert details["Kleibergen-Paap rk Wald F"] == pytest.approx(kp) and details["Stock-Yogo 10% maximal 2SLS size"] == 13.43


def test_liml_iv_gmm_and_gmm_report_the_diagnostics():
    pytest.importorskip("linearmodels")
    from pymetrix.ext.linearmodels import IVGMM

    data = _iv_data()
    tsls = Equation("y ~ x").fit(data, method=IV(endog=["x"], instruments=["z", "z2"], cov="white"))
    liml = Equation("y ~ x").fit(data, method=LIML(["x"], ["z", "z2"], cov="white"))
    ivgmm = Equation("y ~ x").fit(data, method=IVGMM(["x"], ["z", "z2"]))
    gmm = Equation("y ~ x").fit(data, method=GMM(instruments=["z", "z2"]))
    for fit in (liml, ivgmm, gmm):
        for key in ("cragg_donald_F", "kleibergen_paap_F"):
            assert fit.extra[key] == pytest.approx(tsls.extra[key], rel=1e-10)
        assert fit.extra["effective_first_stage_F"]["x"] == pytest.approx(tsls.extra["effective_first_stage_F"]["x"], rel=1e-10)
        assert _weak(fit) and "Montiel Olea-Pflueger" in _weak(fit)[0]
    assert liml.extra["stock_yogo"]["estimator"] == "LIML" and liml.extra["stock_yogo"]["size"]["10%"] == 8.68
    assert gmm.extra["endog"] == ["x"] and gmm.extra["first_stage_F"]["x"] == pytest.approx(tsls.extra["first_stage_F"]["x"])
    classic = Equation("y ~ x").fit(data, method=LIML(["x"], ["z", "z2"]))
    (caution,) = _weak(classic)
    assert "below 8.68" in caution and "10% maximal LIML size" in caution  # LIML's own table
    exog_only = Equation("y ~ z").fit(data, method=GMM(instruments=["z", "z2"]))
    assert "cragg_donald_F" not in exog_only.extra and not _weak(exog_only)  # no endogenous regressor: nothing to judge


def _lp_data(T=600, seed=0, strength=1.0):
    rng = np.random.default_rng(seed)
    e, u = rng.normal(size=T), rng.normal(size=T)
    x = e + u
    y = np.convolve(e, [1.0, 0.5, 0.2])[:T] + 0.8 * u + rng.normal(0, 0.5, T)
    z = strength * e + rng.normal(0, 1.0, T)
    return Dataset.from_frame(pd.DataFrame({"y": y, "x": x, "z": z}, index=pd.period_range("1800-01", periods=T, freq="M")))


@pytest.mark.reference("LocalProjection", ref="statsmodels OLS with HAC covariance (Newey-West, h+1 lags, small-sample correction)",
                       what="LP-IV effective first-stage F by horizon (one instrument: the robust Wald F)", tol="1e-8")
def test_lp_iv_reports_each_horizons_diagnostics_and_names_weak_horizons():
    data = _lp_data(strength=0.12)
    lp = LocalProjection("y", "x", horizons=2, lags=1, instruments=["z"]).fit(data)
    assert {"first-stage F", "effective F", "Kleibergen-Paap F"} <= set(lp.irf.columns)
    f = data.frame
    for h in (0, 2):
        frame = pd.DataFrame({"x": f["x"], "z": f["z"], "y1": f["y"].shift(1), "x1": f["x"].shift(1), "lhs": f["y"].shift(-h)}).dropna()
        first = sm.OLS(frame["x"], sm.add_constant(frame[["y1", "x1", "z"]])).fit(cov_type="HAC", cov_kwds={"maxlags": h + 1, "use_correction": True})
        assert lp.irf.loc[h, "effective F"] == pytest.approx(first.tvalues["z"] ** 2, rel=1e-8)
    (caution,) = _weak(lp)
    assert "LP-IV first stage" in caution and "horizons 0-2 of 3" in caution and "HAC" in caution
    assert caution in lp.table().notes
    strong = LocalProjection("y", "x", horizons=2, lags=1, instruments=["z"]).fit(_lp_data())
    assert not _weak(strong) and strong.irf["effective F"].min() > MONTIEL_OLEA_PFLUEGER


def _regions(n=300, K=12, seed=0, strength=1.0):
    rng = np.random.default_rng(seed)
    S = rng.dirichlet(np.full(K, 0.5), size=n)
    g = rng.normal(size=K)
    u = rng.normal(size=n)
    x = strength * (S @ g) + 0.5 * u + rng.normal(size=n)
    names = [f"s{k}" for k in range(K)]
    frame = pd.DataFrame(S, columns=names).assign(y=2 * x + u, x=x, id=range(n), state=np.arange(n) % 25)
    return Dataset.from_frame(frame, entity="id"), names, dict(zip(names, g))


@pytest.mark.reference("shift_share", ref="statsmodels first-stage F and HC0 Wald statistic (hand calculation)",
                       what="classic (Cragg-Donald) and Kleibergen-Paap first-stage F's of the Bartik instrument", tol="1e-10")
def test_shift_share_first_stage_diagnostics_and_caution():
    data, names, shocks = _regions()
    fit = shift_share(data, "y", "x", names, shocks)
    f = data.frame
    B = f[names].to_numpy() @ np.array([shocks[k] for k in names])
    first = sm.OLS(f["x"].to_numpy(), sm.add_constant(B)).fit()
    assert fit.first_stage_f_classic == pytest.approx(first.fvalue, rel=1e-10)
    hc0 = sm.OLS(f["x"].to_numpy(), sm.add_constant(B)).fit(cov_type="HC0")
    assert fit.first_stage_f == pytest.approx(hc0.tvalues[1] ** 2, rel=1e-10)
    n = len(f)
    assert fit.kleibergen_paap_f == pytest.approx(hc0.tvalues[1] ** 2 * (n - 2) / n, rel=1e-10)
    assert fit.stats["cragg_donald_f"] == fit.first_stage_f_classic and np.isfinite(fit.first_stage_f_exposure)
    assert not _weak(fit) and "Stock-Yogo critical values" in " ".join(fit.summary().notes)
    data, names, shocks = _regions(strength=0.08)
    weak = shift_share(data, "y", "x", names, shocks)
    (caution,) = _weak(weak)
    assert "exposure-robust (AKM) first-stage F" in caution and f"{weak.first_stage_f_exposure:.2f}" in caution
    assert "below 23.1" in caution and "akm standard errors" in caution and "AKM0" in caution
    assert weak.summary().notes[0] == caution
    clustered = shift_share(data, "y", "x", names, shocks, region_clusters="state", se="cluster")
    assert "Kleibergen-Paap rk Wald F clustered by region (25 clusters)" in _weak(clustered)[0]


def _proxy_data(T=400, seed=0, strength=1.0):
    rng = np.random.default_rng(seed)
    eps = rng.normal(size=(T, 2))
    y = np.zeros((T, 2))
    for t in range(1, T):
        y[t] = 0.5 * y[t - 1] + eps[t] @ np.array([[1.0, 0.3], [0.2, 1.0]])
    z = strength * eps[:, 0] + rng.normal(size=T)
    return Dataset.from_frame(pd.DataFrame({"a": y[:, 0], "b": y[:, 1], "z": z}, index=pd.period_range("1950-01", periods=T, freq="M")))


@pytest.mark.reference("VAR", ref="statsmodels OLS with HAC covariance (Newey-West, small-sample correction)",
                       what="proxy SVAR's robust first-stage F of the target residual on the proxy", tol="1e-10")
def test_proxy_svar_robust_first_stage_and_weak_proxy_caution():
    data = _proxy_data(strength=0.12)
    var = VAR(["a", "b"], lags=1).fit(data)
    ps = var.proxy_svar(data, "z", normalise_on="a", draws=0)
    u = var.estimate.U[:, 0]
    z = data["z"].reindex(var.arrays.index).to_numpy()
    ref = sm.OLS(u, sm.add_constant(z)).fit(cov_type="HAC", cov_kwds={"maxlags": ps.first_stage_lags, "use_correction": True})
    assert ps.first_stage_robust == pytest.approx(ref.tvalues[1] ** 2, rel=1e-10)
    (caution,) = _weak(ps)
    assert "proxy z may be weak" in caution and "below 23.1" in caution and "Montiel Olea, Stock and Watson" in caution
    assert ps.summary().notes[0] == caution
    strong = _proxy_data()
    ps = VAR(["a", "b"], lags=1).fit(strong).proxy_svar(strong, "z", normalise_on="a", draws=0)
    assert ps.first_stage_robust > MONTIEL_OLEA_PFLUEGER and not _weak(ps)
