"""From the fit-reliability QA sweep: fits with no finite maximum, fit status in printed summaries, forecast options
an error-model fit cannot honour, the approximation in multi-step GARCH bands and the meaning of a back-transformed
level forecast.

References are independent of PyMetrix: statsmodels (Logit, MarkovRegression, OLS), the likelihood along a ray
written out by hand, Monte Carlo simulation of the fitted model with its own seed, and lognormal closed forms."""

import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.special import expit
from scipy.stats import norm
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from pymetrix import Dataset, Equation, Logit, MarkovSwitching, ML, Probit
from pymetrix.commands import ExportReport, Session
from pymetrix.errors import SpecificationError
from pymetrix.metadata import NOT_CONVERGED
from pymetrix.ui.render import view_sections


def _quarterly(**columns):
    n = len(next(iter(columns.values())))
    return Dataset.from_frame(pd.DataFrame(columns, index=pd.period_range("1950Q1", periods=n, freq="Q")))


# N1: complete and quasi-complete separation in explicit-form ML


def _separated(scale=1.0):
    x = scale * np.r_[np.linspace(-2, -0.1, 50), np.linspace(0.1, 2, 50)]
    return x, (x > 0).astype(float)


def _quasi_separated():
    rng = np.random.default_rng(1)
    x = np.r_[np.linspace(-2, 0, 50), np.zeros(10), np.linspace(0.1, 2, 40)]
    y = np.r_[np.zeros(50), rng.binomial(1, 0.5, 10), np.ones(40)].astype(float)
    return x, y


@pytest.mark.parametrize("scale", [1.0, 10.0])
@pytest.mark.parametrize("family", [Logit(), Probit()], ids=["logit", "probit"])
def test_complete_separation_is_refused_on_the_explicit_path_as_on_the_formula_path(scale, family):
    x, y = _separated(scale)
    # independently: the logit likelihood rises strictly along the ray b * x, so there is no finite maximum
    loglike = [-np.logaddexp(0, -(2 * y - 1) * b * x).sum() for b in (0.0, 0.1, 1.0, 10.0, 50.0, 250.0)]
    assert np.all(np.diff(loglike) > 0) and loglike[-1] > -1e-6
    data = _quarterly(y=y, x=x)
    with pytest.raises(SpecificationError, match="complete separation"):
        Equation("y ~ a + b*x", params=["a", "b"], family=family).fit(data, method=ML())
    with pytest.raises(SpecificationError, match="complete separation"):  # the formula path, with the same words
        Equation("y ~ x", family=family).fit(data, method=ML())


def test_quasi_complete_separation_is_refused_for_a_linear_index():
    x, y = _quasi_separated()
    data = _quarterly(y=y, x=x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = sm.Logit(y, sm.add_constant(x)).fit(disp=False, maxiter=200)
    assert not reference.mle_retvals["converged"] or abs(reference.params[1]) > 50  # no finite slope
    for eq in (Equation("y ~ a + b*x", params=["a", "b"], family=Logit()), Equation("y ~ x", family=Logit())):
        with pytest.raises(SpecificationError, match="quasi-complete separation"):
            eq.fit(data, method=ML())


def test_a_nonlinear_index_that_predicts_every_observation_is_refused():
    x, y = _separated()
    with pytest.raises(SpecificationError, match="perfectly predicted"):
        Equation("y ~ a + exp(b)*x", params=["a", "b"], family=Logit()).fit(_quarterly(y=y, x=x), method=ML())


def test_a_nonlinear_index_that_predicts_some_observations_exactly_is_not_called_converged():
    x, y = _quasi_separated()
    with pytest.warns(RuntimeWarning, match="quasi-separation"):
        fit = Equation("y ~ a + exp(b)*x", params=["a", "b"], family=Logit()).fit(_quarterly(y=y, x=x), method=ML())
    assert fit.extra["converged"] is False and fit.provenance.converged is False
    assert any("quasi-separation" in w for w in fit.provenance.warnings)
    notes = fit.summary().notes
    assert NOT_CONVERGED in notes and any("quasi-separation" in n for n in notes)


@pytest.mark.parametrize("start", [{"a": -3.0, "b": -2.0}, {"a": 1.0, "b": 2.0}, {"a": 4.0, "b": -0.5}])
def test_a_regular_explicit_logit_still_matches_statsmodels_and_converges(start):
    rng = np.random.default_rng(216)
    x = rng.normal(size=240)
    y = rng.binomial(1, expit(0.3 + 0.8 * x)).astype(float)
    reference = sm.Logit(y, sm.add_constant(x)).fit(disp=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no separation warning on ordinary data
        fit = Equation("y ~ a + b*x", params=["a", "b"], family=Logit()).fit(_quarterly(y=y, x=x), method=ML(start=start))
    np.testing.assert_allclose(fit.params.values, reference.params, rtol=0, atol=2e-7)
    assert fit.stats["loglike"] == pytest.approx(reference.llf, abs=1e-8)
    assert fit.extra["converged"] and fit.provenance.converged
    assert NOT_CONVERGED not in fit.summary().notes


def test_the_separation_check_finds_no_separation_in_overlapping_data():
    from pymetrix.estimation.ml import separation

    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(200), rng.normal(size=200)])
    y = rng.binomial(1, expit(X[:, 1])).astype(float)
    assert separation(Logit(), y, X) is None
    x, y = _separated()
    assert separation(Logit(), y, np.column_stack([np.ones(100), x])) == "complete"
    assert separation(Logit(), y, np.column_stack([np.ones(100), x]), w=np.r_[np.ones(99), 0.0]) == "complete"
    x, y = _quasi_separated()
    assert separation(Probit(), y, np.column_stack([np.ones(100), x])) == "quasi"


# N2: fit status in printed summaries


def test_a_markov_fit_that_did_not_converge_says_so_in_its_summary_window_and_report(tmp_path):
    rng = np.random.default_rng(227)
    y = np.r_[rng.normal(0.05, 1, 100), rng.normal(-0.05, 1, 100)]
    fit = MarkovSwitching("y ~ 1", search=0, backend_options={"fit.maxiter": 1, "fit.em_iter": 0}).fit(_quarterly(y=y))
    reference = MarkovRegression(y, 2).fit(disp=False, maxiter=1, em_iter=0)
    assert not reference.mle_retvals["converged"] and fit.provenance.converged is False
    assert fit.stats["loglike"] == pytest.approx(reference.llf, abs=1e-9)
    session = Session()
    session.objects["markov"] = fit
    path = tmp_path / "markov.md"
    session.run(ExportReport("markov", path=str(path)))
    window = "\n".join(str(tuple(item)) for item in view_sections(fit) if item[0] == "Summary")
    notes = fit.summary().notes
    assert NOT_CONVERGED in notes and any(n.startswith("Warnings: ") and "converge" in n for n in notes)
    for text in (str(fit.summary()), window, path.read_text()):
        assert "did not converge" in text.lower()
    assert window.count(NOT_CONVERGED) == 1  # the window adds the caution only where the summary lacks it


def test_a_converged_markov_summary_has_no_status_note():
    rng = np.random.default_rng(411)
    y = rng.normal(size=220)
    y[80:160] += 3.0
    fit = MarkovSwitching("y ~ 1", seed=1, search=2).fit(_quarterly(y=y))
    assert fit.provenance.converged is True
    assert NOT_CONVERGED not in fit.summary().notes
