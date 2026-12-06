"""Tests on a dataset use its active sample: the same numbers as the data trimmed to the sample's rows.

The case found: every test run on a dataset (``data.test(...)``, ``run_test(data, ...)``, the Run test dialog) took
every row, while its provenance recorded the active sample. On a series stationary to 2009 and trending after it,
with the sample 2000Q1-2009Q4, ADF gave 3.13 (p = 1.00, a unit root) from all 80 quarters, labelled 2000Q1-2009Q4,
against -3.51 (p = 0.008) from the 40 quarters of the sample.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from pymetrix import Dataset  # noqa: E402
from pymetrix.stats import available_tests, run_test  # noqa: E402

SPAN = ("2000Q1", "2009Q4")


def _quiet(f, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kw)


@pytest.fixture(scope="module")
def series() -> Dataset:
    """Stationary for 40 quarters, then trending for 40: the sample's answer differs from all the data's."""
    rng = np.random.default_rng(0)
    y = np.r_[rng.normal(0, 1, 40), rng.normal(0, 1, 40) + np.arange(40) * 0.5]
    x = np.cumsum(rng.standard_normal(80))
    frame = pd.DataFrame({"y": y + 0.3 * x, "x": x}, index=pd.period_range("2000Q1", periods=80, freq="Q"))
    return Dataset.from_frame(frame)


@pytest.fixture(scope="module")
def panel() -> Dataset:
    rng = np.random.default_rng(2)
    rows = []
    for i in range(8):
        x = np.cumsum(rng.standard_normal(80))
        y = 0.7 * x + rng.standard_normal(80) + np.r_[np.zeros(40), np.arange(40) * 0.4]
        rows += [(f"e{i}", p, y[t], x[t]) for t, p in enumerate(pd.period_range("2000Q1", periods=80, freq="Q"))]
    return Dataset.from_frame(pd.DataFrame(rows, columns=["id", "quarter", "y", "x"]), entity="id", time="quarter", freq="Q")


SERIES_TESTS = {
    "adf": ("y",), "kpss": ("y",), "dfgls": ("y",), "ers_point_optimal": ("y",), "ng_perron": ("y",),
    "perron_break": ("y",), "phillips_perron": ("y",), "variance_ratio": ("y",), "zivot_andrews": ("y",),
    "engle_granger": ("y, x",), "phillips_ouliaris": ("y, x",),
}
PANEL_TESTS = {
    "breitung": ("y",), "cips": ("y",), "fisher_adf": ("y",), "hadri": ("y",), "im_pesaran_shin": ("y",),
    "levin_lin_chu": ("y",), "kao": ("y, x",), "pedroni": ("y, x",), "westerlund": ("y, x",),
}
NEEDS_ARCH = {"dfgls", "phillips_ouliaris", "phillips_perron", "variance_ratio", "zivot_andrews"}  # arch's implementations
OPTIONS = {"pedroni": {"draws": 200}, "westerlund": {"draws": 50}, "zivot_andrews": {"lags": 2}, "perron_break": {"date": "2005Q1"}}


def test_every_dataset_test_is_covered(series, panel):
    assert set(available_tests(series)) | set(available_tests(panel)) == set(SERIES_TESTS) | set(PANEL_TESTS)


def _same(sampled, trimmed, name):
    assert sampled.statistic == trimmed.statistic, name
    assert sampled.p_value == trimmed.p_value or (np.isnan(sampled.p_value) and np.isnan(trimmed.p_value)), name
    assert sampled.critical_values == trimmed.critical_values, name


@pytest.mark.parametrize("name", sorted(SERIES_TESTS))
def test_a_series_test_uses_the_sample(series, name):
    if name in NEEDS_ARCH:
        pytest.importorskip("arch")
    args, opts = SERIES_TESTS[name], OPTIONS.get(name, {})
    sampled = _quiet(run_test, series.with_sample(SPAN), name, *args, **opts)
    trimmed = _quiet(run_test, series.select(span=SPAN), name, *args, **opts)
    _same(sampled, trimmed, name)
    assert sampled.provenance.nobs == 40 and sampled.provenance.sample_definition is not None


@pytest.mark.parametrize("name", sorted(PANEL_TESTS))
def test_a_panel_test_uses_the_sample(panel, name):
    args, opts = PANEL_TESTS[name], OPTIONS.get(name, {})
    sampled = _quiet(run_test, panel.with_sample(SPAN), name, *args, **opts)
    trimmed = _quiet(run_test, panel.select(span=SPAN), name, *args, **opts)
    _same(sampled, trimmed, name)


def test_the_case_found(series):
    """ADF over 2000Q1-2009Q4 is the 40 quarters', not the 80's, and the method on the dataset agrees."""
    full = series.test("adf", "y")
    sampled = series.with_sample(SPAN).test("adf", "y")
    assert sampled.statistic != full.statistic
    assert sampled.statistic == series.select(span=SPAN).test("adf", "y").statistic
    assert str(sampled.provenance.sample[0]) == "2000Q1" and str(sampled.provenance.sample[-1]) == "2009Q4"


def test_without_a_sample_nothing_changes(series):
    assert run_test(series, "adf", "y").statistic == run_test(series.with_sample(None), "adf", "y").statistic


def test_a_tvp_var_uses_the_sample():
    """TVPVAR.fit took every row too: on a sample it is now the trimmed data's fit, draw for draw."""
    from pymetrix import TVPVAR

    rng = np.random.default_rng(4)
    frame = pd.DataFrame(rng.standard_normal((140, 2)).cumsum(axis=0) * 0.1 + rng.standard_normal((140, 2)),
                         columns=["a", "b"], index=pd.period_range("1990Q1", periods=140, freq="Q"))
    data = Dataset.from_frame(frame)
    span = ("1990Q1", "2014Q4")
    model = TVPVAR(["a", "b"], lags=1)
    sampled = _quiet(model.fit, data.with_sample(span), draws=20, burn=10, training=20)
    trimmed = _quiet(model.fit, data.select(span=span), draws=20, burn=10, training=20)
    everything = _quiet(model.fit, data, draws=20, burn=10, training=20)
    assert list(sampled.index) == list(trimmed.index) and str(sampled.index[-1]) == "2014Q4"
    np.testing.assert_array_equal(sampled.beta, trimmed.beta)
    assert len(everything.index) > len(sampled.index)
