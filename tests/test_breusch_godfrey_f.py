"""The Breusch-Godfrey test's F form and its drop-the-first-lags variant.

Checks: statsmodels' ``acorr_breusch_godfrey`` (LM and F, both values and p-values, to 1e-10) with a constant, and
without one with ``auxiliary_constant=True``; the drop variant against the auxiliary regression written out by hand
on observations lags+1..n (n R-squared and the F test of the lags' coefficients).
"""

import numpy as np
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402
from statsmodels.stats.diagnostic import acorr_breusch_godfrey  # noqa: E402

from pymetrix import Equation  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402


def _reference(fit, lags):
    X = fit.design.to_numpy(float)
    y = X @ fit.params.values + fit.resid.to_numpy()
    return acorr_breusch_godfrey(sm.OLS(y, X).fit(), nlags=lags)


@pytest.mark.parametrize("lags", [1, 4])
def test_lm_and_f_match_statsmodels(ts, lags):
    fit = Equation("y ~ x + z").fit(ts)
    lm, lm_p, f, f_p = _reference(fit, lags)
    res = fit.test("breusch_godfrey", lags=lags)
    assert res.statistic == pytest.approx(lm, rel=1e-10) and res.p_value == pytest.approx(lm_p, rel=1e-8)
    assert res.details["F"] == pytest.approx(f, rel=1e-10) and res.details["F p-value"] == pytest.approx(f_p, rel=1e-8)
    assert res.details["F df"] == f"({lags}, {100 - 3 - lags})"


def test_without_a_constant_with_the_auxiliary_constant(ts):
    fit = Equation("y ~ 0 + x + z").fit(ts)
    lm, _, f, f_p = _reference(fit, 2)
    res = fit.test("breusch_godfrey", lags=2, auxiliary_constant=True)
    assert res.statistic == pytest.approx(lm, rel=1e-10)
    assert res.details["F"] == pytest.approx(f, rel=1e-10) and res.details["F p-value"] == pytest.approx(f_p, rel=1e-8)


def test_drop_presample_by_hand(ts):
    fit = Equation("y ~ x + z[-1]").fit(ts)
    p = 3
    X = fit.design.to_numpy(float)
    u = fit.resid.to_numpy()
    lagged = np.column_stack([u[p - k: len(u) - k] for k in range(1, p + 1)])
    uu, XX = u[p:], X[p:]
    Z = np.column_stack([XX, lagged])
    aux = sm.OLS(uu, Z).fit()
    res = fit.test("breusch_godfrey", lags=p, presample="drop")
    assert res.details["observations"] == len(uu)
    assert res.statistic == pytest.approx(len(uu) * aux.rsquared, rel=1e-10)
    restricted = sm.OLS(uu, XX).fit().ssr
    F = ((restricted - aux.ssr) / p) / (aux.ssr / aux.df_resid)
    assert res.details["F"] == pytest.approx(F, rel=1e-10)
    assert res.statistic != pytest.approx(fit.test("breusch_godfrey", lags=p).statistic, rel=1e-6)


def test_default_unchanged_and_bad_presample(ts):
    fit = Equation("y ~ x + z").fit(ts)
    assert fit.test("breusch_godfrey").statistic == fit.test("breusch_godfrey", presample="zero").statistic
    with pytest.raises(SpecificationError, match="presample"):
        fit.test("breusch_godfrey", presample="nope")
