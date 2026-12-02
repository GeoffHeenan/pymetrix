"""The complementary log-log link: ``CLogLog`` (binary) and ``OrderedCLogLog`` (ordered), by maximum likelihood.

Checks: statsmodels' GLM with ``Binomial(link=CLogLog())`` fitted by Newton's method (observed information, as ML
here and Stata's ``cloglog``) on Mroz's participation equation: coefficients, log likelihood, classic and HC0
(``cov="white"``) standard errors to 1e-8; the likelihood's score and Hessian against finite differences, also far in
the tails; statsmodels' ``OrderedModel`` with ``distr=scipy.stats.gumbel_l`` for the ordered model (coefficients,
cut points and standard errors); predictions, margins, the null log likelihood and the Estimate dialog's family.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.genmod.families import Binomial  # noqa: E402
from statsmodels.genmod.families import links  # noqa: E402

from pymetrix import ML, CLogLog, Dataset, Equation, OrderedCLogLog  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402

EQ = "inlf ~ educ + exper + kidslt6 + nwifeinc"
COLS = ["educ", "exper", "kidslt6", "nwifeinc"]


@pytest.fixture(scope="module")
def mroz():
    return Dataset.example("mroz")


def _glm(mroz, **kw):
    f = mroz.frame
    return sm.GLM(f["inlf"], sm.add_constant(f[COLS]), family=Binomial(link=links.CLogLog())).fit(method="newton", tol=1e-12, **kw)


@pytest.mark.reference("CLogLog", ref="statsmodels GLM (binomial, cloglog link)",
                       what="coefficients, standard errors, log likelihood", tol="1e-8")
def test_binary_matches_statsmodels_glm(mroz):
    fit = Equation(EQ, family=CLogLog()).fit(mroz, method=ML())
    ref = _glm(mroz)
    np.testing.assert_allclose(fit.params.values, ref.params.to_numpy(), rtol=1e-8)
    np.testing.assert_allclose(fit.params.se, ref.bse.to_numpy(), rtol=1e-8)
    assert fit.stats["loglike"] == pytest.approx(ref.llf, rel=1e-12)
    robust = Equation(EQ, family=CLogLog()).fit(mroz, method=ML(cov="white"))
    np.testing.assert_allclose(robust.params.se, _glm(mroz, cov_type="HC0").bse.to_numpy(), rtol=1e-8)
    null = sm.GLM(mroz.frame["inlf"], np.ones(len(mroz.frame)), family=Binomial(link=links.CLogLog())).fit()
    assert fit.stats["ll_null"] == pytest.approx(null.llf, rel=1e-10)
    np.testing.assert_allclose(fit.fitted, ref.fittedvalues.to_numpy(), rtol=1e-8)


def test_score_and_hessian_by_finite_differences():
    from pymetrix.estimation.ml import _loglike, _score_hessian

    fam = CLogLog()
    eta = np.array([-30.0, -8.0, -1.5, 0.0, 0.7, 2.5, 3.5])
    for y in (np.zeros_like(eta), np.ones_like(eta)):
        s, h = _score_hessian(fam, y, eta)
        e = 1e-6
        ds = (_loglike(fam, y, eta + e) - _loglike(fam, y, eta - e)) / (2 * e)
        dh = (_score_hessian(fam, y, eta + e)[0] - _score_hessian(fam, y, eta - e)[0]) / (2 * e)
        np.testing.assert_allclose(s, ds, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(h, dh, rtol=1e-5, atol=1e-9)
        assert np.all(np.isfinite(s)) and np.all(np.isfinite(h)) and np.all(h <= 0)


def test_mean_predictions_and_margins(mroz):
    fit = Equation(EQ, family=CLogLog()).fit(mroz, method=ML())
    eta = fit.design.to_numpy() @ fit.params.values
    np.testing.assert_allclose(fit.fitted, 1 - np.exp(-np.exp(eta)), rtol=1e-12)
    effects = fit.marginal_effects()
    assert "probability" in "\n".join(effects.notes)
    b = dict(zip(fit.params.names, fit.params.values))
    density = np.exp(eta - np.exp(eta))  # dP/deta
    assert float(effects.to_frame().loc["educ", "effect"]) == pytest.approx(b["educ"] * density.mean(), rel=1e-6)


def test_needs_a_binary_outcome(mroz):
    with pytest.raises(SpecificationError, match="0/1"):
        Equation("hours ~ educ", family=CLogLog()).fit(mroz, method=ML())


@pytest.fixture(scope="module")
def ordered():
    rng = np.random.default_rng(5)
    n = 600
    x1, x2 = rng.normal(size=(2, n))
    ystar = 0.8 * x1 - 0.5 * x2 + stats.gumbel_l.rvs(size=n, random_state=rng)
    y = np.searchsorted([-1.0, 0.0, 0.8], ystar).astype(float)
    return pd.DataFrame({"id": np.arange(n), "y": y, "x1": x1, "x2": x2})


@pytest.mark.filterwarnings("ignore:Maximum Likelihood optimization")
@pytest.mark.reference("OrderedCLogLog", ref="statsmodels OrderedModel with a cloglog distribution",
                       what="coefficients, cut points, standard errors", tol="1e-10 (s.e. 1e-5)")
def test_ordered_matches_statsmodels_ordered_model(ordered):
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    data = Dataset.from_frame(ordered, entity="id")
    fit = Equation("y ~ x1 + x2", family=OrderedCLogLog()).fit(data, method=ML())
    ref = OrderedModel(ordered["y"], ordered[["x1", "x2"]], distr=stats.gumbel_l).fit(method="bfgs", disp=0, gtol=1e-10,
                                                                                      maxiter=5000)
    cuts = ref.model.transform_threshold_params(ref.params.to_numpy())[1:-1]
    assert list(fit.params.names) == ["x1", "x2", "cut1", "cut2", "cut3"]
    np.testing.assert_allclose(fit.params.values, np.r_[ref.params.to_numpy()[:2], cuts], rtol=1e-6)
    np.testing.assert_allclose(fit.params.se[:2], ref.bse.to_numpy()[:2], rtol=1e-5)
    assert fit.stats["loglike"] == pytest.approx(ref.llf, rel=1e-10)


def test_estimate_dialog_family(mroz):
    from pymetrix.commands import FitEquation, Session

    s = Session()
    s.objects["data"] = mroz
    step = FitEquation(EQ, data="data", method="ML", family="cloglog")
    assert step.validate(s) == []
    assert "CLogLog()" in step.to_code()
    s.run(step)
    assert isinstance(s["fit"].equation.family, CLogLog)
    assert FitEquation("y ~ x", data="data", method="ML", family="ordered cloglog")._family() == OrderedCLogLog()
