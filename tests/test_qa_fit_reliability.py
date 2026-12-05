"""From the fit-reliability QA sweep: fits with no finite maximum, fit status in printed summaries, forecast options
an error-model fit cannot honour, the approximation in multi-step GARCH bands and the meaning of a back-transformed
level forecast.

References are independent of PyMetrix: statsmodels (Logit, MarkovRegression, OLS), the likelihood along a ray
written out by hand, Monte Carlo simulation of the fitted model with its own seed, and lognormal closed forms."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from pymetrix import Dataset, MarkovSwitching
from pymetrix.commands import ExportReport, Session
from pymetrix.metadata import NOT_CONVERGED
from pymetrix.ui.render import view_sections


def _quarterly(**columns):
    n = len(next(iter(columns.values())))
    return Dataset.from_frame(pd.DataFrame(columns, index=pd.period_range("1950Q1", periods=n, freq="Q")))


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
