"""The fixture scripts' numbers: each estimation line of the translation, run as steps on the fixture data, against
what R computes, through its equivalent in statsmodels or by hand (docs/design/r-translator.md, section 7). No R
runs here: R's recorded numbers and the live R workflow are later work. Where R and pymetrix differ on purpose
(fixest's small-sample adjustment), the test pins the difference, so the report's note cannot outlive it.

- lm: statsmodels OLS, classic standard errors (R's summary.lm).
- sandwich's vcovHC types HC0, HC1 and HC3: statsmodels' cov_type HC0, HC1, HC3 (the same formulas).
- vcovCL(cluster = ~firm), type HC1: statsmodels' cluster covariance, adjusted by G/(G-1) and (n-1)/(n-k), as vcovCL.
- relevel(factor(region), ref = "west"): patsy's Treatment(reference="west").
- glm binomial and poisson: statsmodels Logit and Poisson (canonical links: observed = expected information).
- bptest: statsmodels' het_breuschpagan(robust=True), Koenker's statistic.
- plm within and twoways, feols with vcov = "iid": least squares with the fixed effects as dummies.
- feols clustered by firm: fixest's formula by hand, with K = the slopes (the firm effects nested in the cluster).
- tseries' adf.test and urca's ur.df: tseries' own regression, written out with NumPy.
- tseries' kpss.test: the KPSS statistic by its formula, with Bartlett weights and l = trunc(4 (n/100)^(1/4)).
- vars' VAR, irf (orthogonalised) and fevd: statsmodels' VAR, whose residual covariance is degrees-of-freedom
  adjusted as vars' is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from pymetrix_r import translate_r

FIXTURES = Path(__file__).parent / "fixtures"
DATA = {name: str(FIXTURES / name) for name in ("wages.csv", "firms.csv", "macro.csv")}


@pytest.fixture(scope="module")
def wages() -> dict:
    return translate_r(FIXTURES / "wages.R", DATA).run()["session"].objects


@pytest.fixture(scope="module")
def firms() -> dict:
    return translate_r(FIXTURES / "firms.R", DATA).run()["session"].objects


@pytest.fixture(scope="module")
def macro() -> dict:
    return translate_r(FIXTURES / "macro.R", DATA).run()["session"].objects


def _wage_frame() -> pd.DataFrame:
    d = pd.read_csv(FIXTURES / "wages.csv")
    d["lwage"] = np.log(d["wage"])
    d["exper2"] = d["exper"] ** 2
    return d[d["wage"].notna()]  # filter(!is.na(wage))


def _coefs(fit) -> dict[str, float]:
    return dict(zip(fit.params.names, np.asarray(fit.params.values, dtype=float)))


def _ses(fit) -> dict[str, float]:
    return dict(zip(fit.params.names, np.sqrt(np.diag(np.asarray(fit.params.cov, dtype=float)))))


def _sm(names: pd.Index) -> list[str]:
    return ["const" if n == "Intercept" else n for n in names]


def _check(fit, reference, rename=None, tol: float = 1e-8) -> None:
    rename = rename or (lambda n: n)
    ours, se = _coefs(fit), _ses(fit)
    for name, value, err in zip(_sm(reference.params.index), reference.params, reference.bse):
        key = rename(name)
        assert ours[key] == pytest.approx(value, abs=tol, rel=tol), key
        assert se[key] == pytest.approx(err, abs=tol, rel=tol), key


@pytest.mark.parametrize("var, cov", [("m1", "nonrobust"), ("m1_hc1", "HC1"), ("m1_hc3", "HC3"), ("m1_hc0", "HC0")])
def test_lm_and_vcovHC(wages: dict, var: str, cov: str) -> None:
    ref = smf.ols("lwage ~ educ + exper + exper2 + female", _wage_frame()).fit(cov_type=cov)
    _check(wages[var], ref)


def test_vcovCL_by_firm(wages: dict) -> None:
    d = _wage_frame()
    ref = smf.ols("lwage ~ educ + exper + exper2 + female", d).fit(cov_type="cluster", cov_kwds={"groups": d["firm"]})
    _check(wages["m1_cl"], ref)


def test_relevel_is_the_reference_level(wages: dict) -> None:
    d = _wage_frame()
    ref = smf.ols("lwage ~ educ + exper + I(exper**2) + C(region, Treatment(reference='west'))", d).fit()

    def rename(n: str) -> str:
        if n.startswith("C(region"):
            return f"C(region)[{n.split('[T.')[1][:-1]}]"
        return "exper^2" if n == "I(exper ** 2)" else n
    _check(wages["m2"], ref, rename)


def test_glm_binomial_and_poisson(wages: dict) -> None:
    d = _wage_frame()
    _check(wages["logit"], smf.logit("union ~ educ + female", d).fit(disp=0), tol=1e-6)
    _check(wages["pois"], smf.poisson("kids ~ educ + female", d).fit(disp=0), tol=1e-6)


def test_bptest_is_koenkers(wages: dict) -> None:
    from statsmodels.stats.diagnostic import het_breuschpagan

    d = _wage_frame()
    ref = smf.ols("lwage ~ educ + exper + exper2 + female", d).fit()
    lm, p, _, _ = het_breuschpagan(ref.resid, ref.model.exog, robust=True)
    assert wages["m1_bp"].statistic == pytest.approx(lm, rel=1e-8)
    assert wages["m1_bp"].p_value == pytest.approx(p, rel=1e-6)


def test_group_by_summarise(wages: dict) -> None:
    d = pd.read_csv(FIXTURES / "wages.csv")
    expected = d.groupby("region")["wage"].mean()
    got = wages["by_region"].frame["wage"]
    got.index = got.index.get_level_values(0) if got.index.nlevels > 1 else got.index
    for region, value in expected.items():
        assert float(got.loc[region]) == pytest.approx(value, rel=1e-12)


def test_plm_within_twoways_pooling_and_feols_iid(firms: dict) -> None:
    f = pd.read_csv(FIXTURES / "firms.csv")
    within = smf.ols("y ~ x1 + x2 + C(firm)", f).fit()
    twoway = smf.ols("y ~ x1 + x2 + C(firm) + C(year)", f).fit()
    pooled = smf.ols("y ~ x1 + x2", f).fit()
    for var, ref in (("within", within), ("fe3", within), ("twoway", twoway), ("pooled", pooled)):
        ours, se = _coefs(firms[var]), _ses(firms[var])
        for name in ("x1", "x2"):
            assert ours[name] == pytest.approx(ref.params[name], rel=1e-8), (var, name)
            assert se[name] == pytest.approx(ref.bse[name], rel=1e-8), (var, name)


def _fixest_cluster_se(f: pd.DataFrame, k: int) -> np.ndarray:
    """fixest's clustered standard errors by firm for y ~ x1 + x2 | firm: the within regression's sandwich, times
    G/(G-1) (n-1)/(n-k) with k the slopes only (ssc(fixef.K = "nested"): the firm effects are nested in the cluster)."""
    demean = f.groupby("firm")[["y", "x1", "x2"]].transform(lambda s: s - s.mean())
    X, y = demean[["x1", "x2"]].to_numpy(), demean["y"].to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    e = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    meat = sum(np.outer(X[g].T @ e[g], X[g].T @ e[g]) for g in (f["firm"] == v for v in f["firm"].unique()))
    n, G = len(y), f["firm"].nunique()
    return np.sqrt(np.diag(G / (G - 1) * (n - 1) / (n - k) * bread @ meat @ bread))


def test_feols_clustered_differs_from_fixest_only_by_the_count_of_coefficients(firms: dict) -> None:
    """The note on fe1's line: pymetrix's clustered standard errors are fixest's with the absorbed firm effects
    counted in K. Pinned, so that if pymetrix's adjustment changes the note must change too."""
    f = pd.read_csv(FIXTURES / "firms.csv")
    fixest = _fixest_cluster_se(f, k=2)
    ours = np.array([_ses(firms["fe1"])[n] for n in ("x1", "x2")])
    assert not np.allclose(ours, fixest, rtol=1e-6, atol=0)  # the difference the note names exists
    n, G = len(f), f["firm"].nunique()
    for k_ours in (2 + G, 2 + G - 1, 3 + G):
        if np.allclose(ours, fixest * np.sqrt((n - 2) / (n - k_ours)), rtol=1e-8, atol=0):
            break
    else:
        pytest.fail(f"pymetrix's clustered standard errors {ours} are not fixest's {fixest} with the effects in K")
    assert _coefs(firms["fe1"])["x1"] == pytest.approx(_coefs(firms["within"])["x1"], rel=1e-10)


def _tseries_adf(x: np.ndarray, k: int) -> float:
    """tseries::adf.test's statistic: diff(x) on the lagged level, a constant, a trend and k lagged differences."""
    y = np.diff(x)
    n = len(y)
    k1 = k + 1
    z = np.column_stack([y[k1 - 1 - j:n - j] for j in range(k1)])  # embed(y, k + 1)
    yt = z[:, 0]
    xt1 = x[k1 - 1:n]
    tt = np.arange(k1, n + 1, dtype=float)
    X = np.column_stack([xt1, np.ones_like(tt), tt, z[:, 1:]])
    fit = sm.OLS(yt, X).fit()
    return float(fit.tvalues[0])


def test_adf_statistics_equal_tseries_and_urca(macro: dict) -> None:
    gdp = pd.read_csv(FIXTURES / "macro.csv")["gdp"].to_numpy()
    k = int((len(gdp) - 1) ** (1 / 3))
    assert k == 4
    first = macro["gdp_adf"]  # the second adf.test line (k = 2) made the last value of gdp_adf
    assert first.statistic == pytest.approx(_tseries_adf(gdp, 2), rel=1e-10)
    assert macro["u"].statistic == pytest.approx(_tseries_adf(gdp, 4), rel=1e-10)  # ur.df(type = "trend", lags = 4)


def test_kpss_statistic(macro: dict) -> None:
    x = pd.read_csv(FIXTURES / "macro.csv")["growth"].to_numpy()
    n = len(x)
    e = x - x.mean()
    s = np.cumsum(e)
    lags = int(12 * (n / 100) ** 0.25)  # the last kpss line: ur.kpss(lags = "long")
    var = e @ e / n + 2 / n * sum((1 - j / (lags + 1)) * (e[j:] @ e[:-j]) for j in range(1, lags + 1))
    assert macro["growth_kpss"].statistic == pytest.approx(s @ s / (n**2 * var), rel=1e-10)


def test_var_irf_and_fevd_equal_statsmodels(macro: dict) -> None:
    from statsmodels.tsa.api import VAR as SMVAR

    y = pd.read_csv(FIXTURES / "macro.csv")[["growth", "inflation"]]
    ref = SMVAR(y.to_numpy()).fit(2, trend="c")
    ours = macro["v"]
    np.testing.assert_allclose(np.asarray(ours.sigma), ref.sigma_u, rtol=1e-10)
    responses = macro["r"].to_frame()
    orth = ref.orth_ma_rep(12)
    names = ["growth", "inflation"]
    for i, response in enumerate(names):
        for j, shock in enumerate(names):
            np.testing.assert_allclose(responses[f"{response} <- {shock}"].to_numpy(), orth[:, i, j], rtol=1e-8, atol=1e-12)
    shares = macro["f"].to_frame()
    decomp = ref.fevd(8).decomp  # (variable, horizon, shock)
    for i, variable in enumerate(names):
        for j, shock in enumerate(names):
            column = shares[f"{variable}: {shock}"]  # by horizon (1 = the impact period), some horizons shown
            horizons = np.asarray(column.index, dtype=int)
            np.testing.assert_allclose(column.to_numpy() / 100, decomp[i, horizons - 1, j], rtol=1e-8)


def test_neweywest_and_bgtest() -> None:
    """NeweyWest(m, lag = 3, prewhite = FALSE) (Bartlett weights, adjust = FALSE): statsmodels' HAC with maxlags=3 and
    no small-sample correction; bgtest(m, order = 2) (residual lags filled with 0): statsmodels'
    acorr_breusch_godfrey, which fills them the same way."""
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey

    script = ('library(sandwich)\nlibrary(lmtest)\nd <- read.csv("macro.csv")\nq <- ts(d, start = c(1990, 1), frequency = 4)\n'
              "m <- lm(growth ~ inflation, data = d)\nnw <- coeftest(m, vcov = NeweyWest(m, lag = 3, prewhite = FALSE))\n"
              "bg <- bgtest(m, order = 2)\n")
    objects = translate_r(script, DATA).run()["session"].objects
    d = pd.read_csv(FIXTURES / "macro.csv")
    ref = smf.ols("growth ~ inflation", d).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": False})
    _check(objects["nw"], ref)
    lm, p, _, _ = acorr_breusch_godfrey(smf.ols("growth ~ inflation", d).fit(), nlags=2)
    assert objects["bg"].statistic == pytest.approx(lm, rel=1e-8)
