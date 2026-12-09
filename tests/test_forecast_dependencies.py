"""What a forecast depends on, from the stale-result sweep of 0.1.0a26.

A forecast reads the series its fit's kind says it uses (an equation's series, a VAR's variables and exogenous terms,
an ARIMA's series and regressors), so an edit to another series of the same dataset leaves it current. And a result
made from a frozen fit whose inputs have changed says so: on the step that made it, in the session's cautions and at
the top of a report that shows it, also when a held report is run again after the project is reopened."""

import json

import numpy as np
import pandas as pd
import pytest
from pymetrix import Dataset
from pymetrix.commands import FitEquation, LoadData, Session, load_project, save_project
from pymetrix.commands.arima import FitSARIMA, FitTheta
from pymetrix.commands.builtin import FitVAR, Forecast
from pymetrix.commands.data_edit import EditData
from pymetrix.commands.report import ExportReport

INDEX = pd.period_range("2000Q1", periods=44, freq="Q", name="time")
END = str(INDEX[39])  # the fits' last period
SPAN = (str(INDEX[40]), str(INDEX[-1]))  # the four forecast periods after it
FROZEN = "Forecast fa uses frozen fit a, whose inputs have changed"


def _frame():
    x, z, u = np.random.default_rng(81943).normal(size=(3, len(INDEX)))
    return pd.DataFrame({"x": x, "z": z, "y": 2 + .65 * x - .45 * z + .2 * u, "w": 1 + .2 * x + u}, index=INDEX)


def _ols(frame, target):
    """Least squares of target on a constant and x over the fits' periods, and its forecast of the four after them."""
    X = np.c_[np.ones(len(frame)), frame["x"]]
    beta = np.linalg.lstsq(X[:40], frame[target].iloc[:40], rcond=None)[0]
    return beta, X[40:] @ beta


def _session(tmp_path, mode):
    """Fits a (y ~ x) and b (w ~ x) on the same loaded data, each with a dynamic forecast (fa, fb)."""
    source = tmp_path / "macro.parquet"
    Dataset.from_frame(_frame()).write(str(source))
    s = Session()
    s.set_mode(mode)
    s.run(LoadData(str(source)))
    for fit, target, forecast in (("a", "y", "fa"), ("b", "w", "fb")):
        s.run(FitEquation(f"{target} ~ x", end=END, name=fit))
        s.run(Forecast(fit, *SPAN, name=forecast, dynamic=True))
    return s


def _edit(s, series, row, value):
    s.run(EditData("data", json.dumps([[series, [str(INDEX[row])], float(value)]])))


def _path(s, name):
    return s[name].frame["forecast"].to_numpy()


def _report(s, path, names):
    """A workbook of the report outline with only ``names`` in it, as the Report panel exports it."""
    outline = [{"kind": "item", "source": n, "tab": "Data", "caption": n} for n in names]
    s.run(ExportReport("", path=str(path), date="2026-12-09", use_outline=True, outline=json.dumps(outline)))
    return _workbook_cautions(path)


def _workbook_cautions(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return [str(row[0]) for row in book["Contents"].values if str(row[0]).startswith("Caution:")]
    finally:
        book.close()


# -- a result made from a frozen fit whose inputs have changed ---------------------------------------------------------


def test_a_forecast_from_a_frozen_fit_whose_inputs_changed_says_so(tmp_path):
    pytest.importorskip("openpyxl")  # the workbooks
    s = _session(tmp_path, "automatic")
    frame = _frame()
    beta, before = _ols(frame, "y")
    s.freeze("a")
    frame.iloc[35, frame.columns.get_loc("y")] += 18  # a training observation of the fit's target
    _edit(s, "y", 35, frame.y.iloc[35])
    assert "a" in s.stale(frozen=True) and "fa" not in s.stale()
    np.testing.assert_allclose(_path(s, "fa"), before, rtol=0, atol=1e-10)  # the frozen coefficients, as before
    assert FROZEN in s.cautions(["fa"])  # said at once, before anything downstream is recomputed

    frame.iloc[40, frame.columns.get_loc("x")] += 4  # the first forecast period's regressor
    _edit(s, "x", 40, frame.x.iloc[40])
    wanted = np.c_[np.ones(4), frame.x.iloc[40:]] @ beta  # the frozen coefficients on the revised regressor
    np.testing.assert_allclose(_path(s, "fa"), wanted, rtol=0, atol=1e-10)
    assert _path(s, "fa")[0] == pytest.approx(5.084936885057, abs=1e-9)
    assert "a" in s.frozen and "a" in s.stale(frozen=True) and "fa" not in s.stale()  # freezing works as before

    assert FROZEN in s.producer("fa").cautions  # the recomputed forecast's step (History, Problems)
    assert s.cautions(["fa"]) == [FROZEN]
    assert f"Caution: {FROZEN}" in _report(s, tmp_path / "forecast-only.xlsx", ["fa"])

    reopened = load_project(save_project(s, tmp_path / "frozen-fit.pymx"), trust=False)
    assert "a" in reopened.frozen and reopened.cautions(["fa"]) == [FROZEN]
    np.testing.assert_allclose(_path(reopened, "fa"), wanted, rtol=0, atol=1e-10)
    held, = [r for r in reopened.held() if isinstance(r.command, ExportReport)]
    reopened.run_held(held, path=str(tmp_path / "reopened-forecast-only.xlsx"))
    assert f"Caution: {FROZEN}" in _workbook_cautions(tmp_path / "reopened-forecast-only.xlsx")

    reopened.unfreeze("a")  # automatic: refitted at once, with the forecast after it
    _, fresh = _ols(frame, "y")
    np.testing.assert_allclose(_path(reopened, "fa"), fresh, rtol=0, atol=1e-10)
    assert _path(reopened, "fa")[0] == pytest.approx(5.430760522248, abs=1e-9)
    assert reopened.cautions(["fa"]) == [] and FROZEN not in reopened.producer("fa").cautions
    assert _report(reopened, tmp_path / "unfrozen.xlsx", ["fa"]) == []


def test_a_clean_frozen_fit_gives_no_caution(tmp_path):
    pytest.importorskip("openpyxl")
    s = _session(tmp_path, "automatic")
    s.freeze("a")
    _edit(s, "w", 35, 9.0)  # a series fit a does not read: it stays clean
    assert s.stale(frozen=True) == {} and s.cautions(["fa"]) == []
    assert _report(s, tmp_path / "clean.xlsx", ["fa"]) == []
    assert s.history[-1].cautions == ()


def test_results_further_from_a_frozen_fit_say_so_in_manual_mode_too(tmp_path):
    from pymetrix.commands.forecasting import MakeRound

    s = _session(tmp_path, "manual")
    s.run(MakeRound("fa", "Round", as_name="y", name="round", made="2026-12-09"))
    s.freeze("a")
    _edit(s, "y", 42, 30.0)  # an actual value beside the forecast: fa reads it, so fa and the round are out of date
    assert set(s.stale()) == {"fa", "round"} and set(s.stale(frozen=True)) == {"a"}
    assert s.cautions(["fa"]) == ["fa is out of date: y in data has changed since fa was computed"]  # that first
    s.recompute()
    assert s.stale() == {}
    caution = "round uses frozen fit a, whose inputs have changed"
    assert s.cautions(["fa", "round", "fb"]) == [FROZEN, caution]
    assert FROZEN in s.producer("fa").cautions and caution in s.producer("round").cautions


# -- a forecast reads the series its fit uses ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["manual", "automatic"])
def test_a_forecast_is_not_invalidated_by_a_series_it_does_not_read(tmp_path, mode):
    s = _session(tmp_path, mode)
    assert s.producer("fb").series == {"data": frozenset({"w", "x"})}
    versions = {n: s.versions[n] for n in ("b", "fb")}
    values = _path(s, "fb").copy()
    _edit(s, "y", 35, 30.0)  # fit a's target, which neither b nor fb reads
    assert "a" in s.stale() if mode == "manual" else "fa" not in s.stale()
    assert not {"b", "fb"} & set(s.stale())
    assert {n: s.versions[n] for n in versions} == versions  # not recomputed either
    np.testing.assert_array_equal(_path(s, "fb"), values)
    assert s.cautions(["fb"]) == []


@pytest.mark.parametrize("mode", ["manual", "automatic"])
@pytest.mark.parametrize(("series", "row"), [("w", 42), ("x", 40)])  # the actual values beside it; a regressor it uses
def test_a_forecast_still_follows_the_series_it_reads(tmp_path, mode, series, row):
    s = _session(tmp_path, mode)
    version = s.versions["fb"]
    _edit(s, series, row, 7.5)  # in a forecast period only: outside fit b's sample, so its values do not change
    if mode == "manual":
        assert "fb" in s.stale()
        s.recompute(["fb"])
    assert "fb" not in s.stale() and s.versions["fb"] != version
    frame = _frame()
    frame.iloc[row, frame.columns.get_loc(series)] = 7.5
    _, wanted = _ols(_frame(), "w")
    if series == "x":
        wanted = np.c_[np.ones(4), frame.x.iloc[40:]] @ _ols(_frame(), "w")[0]
    np.testing.assert_allclose(_path(s, "fb"), wanted, rtol=0, atol=1e-10)
    np.testing.assert_allclose(s["fb"].frame["actual"].to_numpy(), frame.w.iloc[40:], rtol=0, atol=0)


def test_a_reopened_project_keeps_the_forecasts_reads(tmp_path):
    s = _session(tmp_path, "manual")
    reopened = load_project(save_project(s, tmp_path / "reads.pymx"), trust=False)
    assert reopened.producer("fb").series == {"data": frozenset({"w", "x"})}
    _edit(reopened, "y", 35, 30.0)
    assert set(reopened.stale()) == {"a", "fa"}


def test_var_and_arima_forecasts_read_their_own_series(tmp_path):
    pytest.importorskip("statsmodels")  # the ARIMA and Theta fits
    s = _session(tmp_path, "manual")
    s.run(FitVAR("w, x", lags="1", exog="z[-1]", end=END, name="var"))
    s.run(Forecast("var", *SPAN, name="fvar"))
    s.run(FitSARIMA("w", exog="x", end=END, name="arima"))
    s.run(Forecast("arima", *SPAN, name="farima"))
    s.run(FitTheta("x", end=END, name="theta"))
    s.run(Forecast("theta", *SPAN, name="ftheta"))
    assert s.producer("fvar").series == {"data": frozenset({"w", "x", "z"})}
    assert s.producer("farima").series == {"data": frozenset({"w", "x"})}
    assert s.producer("ftheta").series == {"data": frozenset({"x"})}
    assert s.producer("arima").series == {"data": frozenset({"w", "x"})}  # the fits too
    assert s.producer("theta").series == {"data": frozenset({"x"})}
    _edit(s, "y", 35, 30.0)
    assert set(s.stale()) == {"a", "fa"}
    _edit(s, "z", 42, 1.0)  # the VAR's exogenous term, in a forecast period
    assert set(s.stale()) == {"a", "fa", "var", "fvar"}
    _edit(s, "w", 43, 1.0)  # the ARIMA's series: the actual value beside its forecast
    assert {"arima", "farima"} <= set(s.stale()) and "ftheta" not in s.stale()


def test_forecasts_whose_reads_are_not_known_stay_broad(tmp_path):
    s = _session(tmp_path, "manual")
    s.run(FitEquation("w ~ x", end=END, name="arma", method="ml", ar="1"))  # ARMA errors: left broad, deliberately
    s.run(Forecast("arma", *SPAN, name="farma"))
    assert s.producer("farma").series == {}
    _edit(s, "y", 35, 30.0)
    assert s.stale()["farma"] == "y in data has changed since farma was computed"
