"""The test of the restrictions reported with a restricted fit: the Wald test of R b = r on the unrestricted fit,
with the fit's covariance. Checked against statsmodels' ``f_test`` and ``wald_test`` on the unrestricted OLS (classic,
HC1, HC3, to 1e-10), and for IV against pymetrix's own Wald test on the unrestricted 2SLS fit."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402

from pymetrix import IV, OLS, Dataset, Equation  # noqa: E402


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    n = 200
    w, v, x2, x3 = rng.normal(size=(4, n))
    u = rng.normal(size=n) * (1 + 0.5 * np.abs(x3))
    x1 = 0.8 * w + 0.5 * v + 0.6 * u + rng.normal(size=n)
    y = 1 + 0.35 * x1 + 0.7 * x2 + 0.45 * x3 + u
    frame = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "w": w, "v": v},
                         index=pd.period_range("1960Q1", periods=n, freq="Q"))
    return Dataset.from_frame(frame)


RESTRICTIONS = ["x1 + x2 = 1", "x3 = 0.5"]
R = np.array([[0.0, 1, 1, 0], [0, 0, 0, 1]])
r = np.array([1.0, 0.5])


@pytest.mark.parametrize("cov, sm_cov", [("classic", "nonrobust"), ("white", "HC1"), ("hc3", "HC3")])
def test_ols_matches_statsmodels_f_test(data, cov, sm_cov):
    fit = Equation("y ~ x1 + x2 + x3").fit(data, method=OLS(cov=cov, restrictions=RESTRICTIONS))
    ref = sm.OLS(data["y"], sm.add_constant(data.frame[["x1", "x2", "x3"]])).fit(cov_type=sm_cov)
    f = ref.f_test((R, r))
    wald = ref.wald_test((R, r), use_f=False, scalar=True)
    s = fit.stats
    assert s["restrictions_f"] == pytest.approx(float(f.fvalue), rel=1e-10)
    assert s["restrictions_f_pvalue"] == pytest.approx(float(f.pvalue), rel=1e-8)
    assert s["restrictions_wald"] == pytest.approx(float(wald.statistic), rel=1e-10)
    assert s["restrictions_wald_pvalue"] == pytest.approx(float(wald.pvalue), rel=1e-8)
    assert s["restrictions_q"] == 2 and s["restrictions_df"] == 196
    assert "Test of the restrictions (Wald, on the unrestricted fit): F(2, 196)" in str(fit.summary())


def test_ols_equals_the_wald_test_of_the_unrestricted_fit(data):
    fit = Equation("y ~ x1 + x2 + x3").fit(data, method=OLS(restrictions=RESTRICTIONS))
    unrestricted = Equation("y ~ x1 + x2 + x3").fit(data)
    test = unrestricted.test("wald", restriction=", ".join(RESTRICTIONS))
    assert fit.stats["restrictions_wald"] == pytest.approx(test.statistic, rel=1e-10)
    assert fit.stats["restrictions_wald_pvalue"] == pytest.approx(test.p_value, rel=1e-8)


def test_classic_f_is_the_ssr_comparison(data):
    """With the conventional covariance, F = ((SSR_r - SSR_u) / q) / (SSR_u / (n - k))."""
    fit = Equation("y ~ x1 + x2 + x3").fit(data, method=OLS(restrictions=RESTRICTIONS))
    unrestricted = Equation("y ~ x1 + x2 + x3").fit(data)
    ssr_r, ssr_u = float(fit.resid @ fit.resid), float(unrestricted.resid @ unrestricted.resid)
    assert fit.stats["restrictions_f"] == pytest.approx((ssr_r - ssr_u) / 2 / (ssr_u / 196), rel=1e-10)


def test_iv_uses_the_unrestricted_2sls_fit(data):
    method = IV(endog=["x1"], instruments=["w", "v"], cov="white")
    fit = Equation("y ~ x1 + x2 + x3").fit(data, method=IV(endog=["x1"], instruments=["w", "v"], cov="white",
                                                         restrictions=RESTRICTIONS))
    unrestricted = Equation("y ~ x1 + x2 + x3").fit(data, method=method)
    b = unrestricted.params.values
    gap = R @ b - r
    wald = gap @ np.linalg.solve(R @ unrestricted.params.cov @ R.T, gap)
    assert fit.stats["restrictions_wald"] == pytest.approx(wald, rel=1e-10)


def test_no_test_without_restrictions(data):
    fit = Equation("y ~ x1 + x2 + x3").fit(data)
    assert not any(k.startswith("restrictions_") for k in fit.stats)
