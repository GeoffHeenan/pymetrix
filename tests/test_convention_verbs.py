"""The verbs docs/notes/api-conventions.md adds (section 6), additively: ``summary()`` on the derived results that had
only ``table()``, and real ``params`` where the stub stood. Nothing else about these results changes."""

import warnings

import numpy as np
import pytest

from pymetrix.estimation.params import PointEstimate
from pymetrix.output import Table

import _gallery


def _build(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _gallery.build(name)


@pytest.mark.macro  # the whole product's lists, the DSGE layer's dialogs and results among them
@pytest.mark.parametrize("name", ["IRF", "FEVD", "SteadyState", "ParameterSet", "ModelCheck", "MeasurementMap"])
def test_summary_is_the_default_table(name):
    obj = _build(name)
    assert isinstance(obj.summary(), Table) and str(obj.summary()) == str(obj.table())


def test_summary_of_a_backtest_is_its_evaluation():
    bt = _build("Backtest")
    assert str(bt.summary()) == str(bt.evaluation())


def test_summary_of_a_decomposition_and_a_forecast_round():
    import pandas as pd

    from pymetrix import demo, templates

    nk = templates.new_keynesian()
    sol = nk.solve()
    path = sol.simulate(12, nk.shock_sd, seed=0)
    path.index = pd.period_range("2000Q1", periods=12, freq="Q", name="time")
    d = sol.decompose(path)
    first = next(iter(d.contributions))
    assert str(d.summary()) == str(d.table(first))
    last = list(d.contributions)[-1]
    assert str(d.summary(last)) == str(d.table(last))
    rounds = [o for o in demo("forecast_round").objects.values() if type(o).__name__ == "ForecastRound"]
    assert rounds and str(rounds[0].summary()) == str(rounds[0].table())


@pytest.mark.parametrize("name, covariance", [("FittedVARMA", True), ("FittedPanelVAR", True), ("FittedThresholdAR", True),
                                              ("FittedSmoothTransitionAR", True), ("FittedThresholdVAR", False), ("FittedMSVAR", False)])
def test_params_replace_the_stub(name, covariance):
    fit = _build(name)
    p = fit.params
    assert isinstance(p, PointEstimate) and len(p.names) == len(p.values) == len(set(p.names)) > 0
    assert np.all(np.isfinite(p.values)) and (p.cov is not None) == covariance
    if covariance:
        assert p.cov.shape == (len(p.values), len(p.values))


def test_params_agree_with_the_summaries():
    varma = _build("FittedVARMA")
    rows = varma.summary().to_frame()
    assert np.allclose(varma.params.values, rows["estimate"].to_numpy())
    tar = _build("FittedThresholdAR")
    frame = tar.summary().to_frame()
    k = len(frame)
    assert np.allclose(tar.params.values[:k], frame["low regime"]) and np.allclose(tar.params.values[k:], frame["high regime"])
    pvar = _build("FittedPanelVAR")
    eq = pvar.variables[0]
    assert np.allclose([pvar.params.values[pvar.params.names.index(f"{eq}: {r}")] for r in pvar.regressors],
                       pvar.summary().to_frame()[eq])
