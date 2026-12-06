"""Forecast lineage: a forecast keeps the fit's provenance, and a round made from it keeps it through a store.

The case found (QA review, December 2026): a VAR estimated on 2000Q1-2019Q4 and forecast for 2023Q1-2024Q4 from data
to 2022Q4 gave a forecast with no provenance, so its round recorded the data's rows (2000Q1-2022Q4) as its sample and
"forecast round" as its method, losing the fit's sample (2000Q3-2019Q4, after two lags) and OLS. A round read back
from a store had neither. The fit's sample, the forecast periods and the input data's cutoff are now kept apart.
"""

import json
import warnings

import pytest

pytest.importorskip("statsmodels")

from pymetrix import VAR, VECM, Dataset, Equation  # noqa: E402
from pymetrix.forecasting import Forecast, ForecastRound, ForecastStore  # noqa: E402
from pymetrix.views import sample_text  # noqa: E402

FIT = ("2000Q1", "2019Q4")
AHEAD = ("2023Q1", "2024Q4")


@pytest.fixture(scope="module")
def data():
    return Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")


@pytest.fixture(scope="module")
def var(data):
    return VAR(["ly", "lc"], lags=2).fit(data, span=FIT)


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kw)


def test_a_var_forecast_keeps_the_fits_provenance(data, var):
    fc = var.forecast(data, AHEAD)
    assert isinstance(fc, Forecast) and isinstance(fc, Dataset)
    assert fc.fit_sample == ("2000Q3", "2019Q4") == var.provenance.sample
    assert fc.provenance.method["type"] == var.provenance.method["type"]
    rec = fc.record
    assert rec["by"] == "FittedVAR.forecast" and rec["periods"] == list(AHEAD) and rec["data_end"] == "2022Q4"
    assert rec["data"]["fingerprint"] and rec["data"]["vintage_request"]["policy"] == "example"
    assert fc.frame.equals(Dataset(fc.frame, fc.axes).frame)  # the paths are unchanged


def test_the_case_found_through_a_round_and_a_store(data, var, tmp_path):
    rnd = ForecastRound.from_forecast("r", var.forecast(data, AHEAD), data=data).adjust("ly", {"2023Q1": -0.5}, reason="port strike")
    assert rnd.provenance.sample == ("2000Q3", "2019Q4")  # not the data's 2000Q1-2022Q4
    assert rnd.provenance.method["type"] == "OLS"
    assert sample_text(rnd.provenance) == "estimated on 2000Q3 to 2019Q4; forecast 2023Q1 to 2024Q4 from data to 2022Q4"
    store = ForecastStore(tmp_path)
    store.save(rnd)
    back = store.load("r")
    assert back.provenance.sample == rnd.provenance.sample and back.provenance.nobs == rnd.provenance.nobs
    for key in ("type", "forecast", "round", "judgement"):
        assert back.provenance.method[key] == rnd.provenance.method[key], key
    assert back.provenance.method["read_from"]["round"] == "r"
    store.save(back)  # the same round again: accepted, its lineage unchanged
    assert store.load("r").provenance.method["forecast"] == rnd.provenance.method["forecast"]


def test_the_provenance_table_labels_the_three_apart(data, var):
    rnd = ForecastRound.from_forecast("r", var.forecast(data, AHEAD), data=data)
    rows = {str(r[0]): str(r[1]) for r in rnd.provenance.table().rows}
    assert rows["fit sample"] == "2000Q3 to 2019Q4"
    assert rows["forecast periods"] == "2023Q1 to 2024Q4"
    assert rows["forecast data to"] == "2022Q4"
    assert "sample" not in rows


def test_a_round_saved_before_lineage_still_loads(data, var, tmp_path):
    store = ForecastStore(tmp_path)
    path = store.save(ForecastRound.from_forecast("old", var.forecast(data, AHEAD), data=data))
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["provenance"]  # as pymetrix 0.1.0a24 and before wrote it
    path.write_text(json.dumps(record), encoding="utf-8")
    back = store.load("old")
    assert back.provenance.method["type"] == "forecast round read from a store"
    assert back.provenance.spec["data_end"] == "2022Q4"


def test_a_conditional_forecast_records_its_conditions(data, var):
    fc = _quiet(var.conditional_forecast, data, ("2023Q1", "2023Q4"), {"lc": 470.0})
    assert fc.fit_sample == var.provenance.sample
    assert fc.record["conditioned_on"] == ["lc"] and fc.record["by"] == "FittedVAR.conditional_forecast"
    assert "conditions" in fc.meta.extra  # what ForecastRound reads its conditions from is kept


def test_an_equations_forecast_and_a_vecms(data):
    eq = Equation("ly ~ ly[-1]").fit(data, span=("2000Q1", "2018Q4"))
    fc = eq.forecast(data, ("2023Q1", "2023Q4"))
    assert fc.fit_sample == ("2000Q2", "2018Q4") and fc.record["data_end"] == "2022Q4"
    vecm = _quiet(VECM(["ly", "lc"], lags=2, rank=1).fit, data, span=FIT)
    fc = _quiet(vecm.forecast, data, ("2020Q1", "2020Q4"))
    assert fc.fit_sample == vecm.provenance.sample and fc.record["periods"] == ["2020Q1", "2020Q4"]
    assert fc.record["data_end"] == "2019Q4"


@pytest.mark.parametrize("make", ["SARIMA", "Theta", "ExponentialSmoothing"])
def test_a_univariate_models_forecast_without_data(data, make):
    """Forecast from the fit's own series (no data given): the cutoff is where that series ends."""
    from pymetrix.arima import SARIMA, Theta
    from pymetrix.ets import ExponentialSmoothing

    spec = {"SARIMA": lambda: SARIMA("ly", (1, 1, 0)), "Theta": lambda: Theta("ly"),
            "ExponentialSmoothing": lambda: ExponentialSmoothing("ly", trend="add")}[make]()
    fit = _quiet(spec.fit, data, span=("2000Q1", "2019Q4"))
    fc = _quiet(fit.forecast, horizon=4)
    assert isinstance(fc, Forecast) and fc.fit_sample == fit.provenance.sample
    assert fc.record["periods"] == ["2020Q1", "2020Q4"] and fc.record["data_end"] == "2019Q4"
    assert "data" not in fc.record  # no data was given to the forecast
    assert fc.record["inputs"] == {}  # and the model reads no other series


def test_the_inputs_read_over_the_forecast_periods_are_recorded_apart(data, var):
    """An equation's exogenous series over the forecast periods (QA review, December 2026, R1), apart from the data
    up to the cutoff; a VAR's variables are all forecast, so it reads none."""
    eq = Equation("ly ~ ly[-1] + lc").fit(data, span=("2000Q1", "2018Q4"))
    fc = eq.forecast(data, ("2019Q1", "2019Q4"))
    assert list(fc.record["inputs"]) == ["lc"]
    assert fc.record["inputs"]["lc"]["periods"] == ["2019Q1", "2019Q4"] and fc.record["inputs"]["lc"]["fingerprint"]
    assert fc.record["data"]["fingerprint"] != fc.record["inputs"]["lc"]["fingerprint"]
    rows = {str(r[0]): str(r[1]) for r in ForecastRound.from_forecast("r", fc, data=data, as_name="ly").provenance.table().rows}
    assert rows["forecast inputs"].startswith("lc 2019Q1 to 2019Q4 (fingerprint ")
    assert var.forecast(data, AHEAD).record["inputs"] == {}
