"""Judgement on a conditioned forecast round, and the boundary between a round and the rounds made from it.

An exact branch fixes the 2025Q1 policy rate at 2.20; Adjust round adds 0.50, so the issued path is 2.70 with the
zero standard error of the condition. The round's views, its store and its Excel export say the conditions are the
model forecast's before judgement and flag the cell the judgement overrode. A round made from another (judgement, a
reload) owns its frames and records: editing one in a notebook cannot rewrite the other's."""

import json

import numpy as np
import pandas as pd
import pytest

from pymetrix import VAR, Dataset, Report
from pymetrix.forecasting import ForecastRound, ForecastStore

SPAN = ("2025Q1", "2025Q4")
Q1 = pd.Period("2025Q1", "Q")


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(81471)
    period = pd.period_range("1995Q1", "2024Q4", freq="Q", name="time")
    shock = rng.standard_normal((len(period), 2)) @ np.array([[.25, .16], [0, .23]])
    rows = np.zeros_like(shock)
    for t in range(1, len(period)):
        rows[t] = np.array([.48, .47]) + np.array([[.58, -.20], [.23, .67]]) @ rows[t - 1] + shock[t]
    return Dataset.from_frame(pd.DataFrame(rows, index=period, columns=["output_gap", "rate"]))


@pytest.fixture(scope="module")
def exact(data):
    fit = VAR(["output_gap", "rate"], lags=1).fit(data)
    fc = fit.conditional_forecast(data, SPAN, {"rate": {"2025Q1": 2.2}}, coverage=0.9)
    return ForecastRound.from_forecast("issued policy path", fc, data=data)


@pytest.fixture(scope="module")
def adjusted(exact):
    return exact.adjust("rate", {"2025Q1": 0.5}, reason="Policy committee raised the assumed policy path")


def test_an_override_of_an_exact_condition_is_flagged_not_reconditioned(exact, adjusted):
    assert exact.paths.loc[Q1, "rate"] == 2.2 and adjusted.paths.loc[Q1, "rate"] == pytest.approx(2.7)
    assert adjusted.paths.loc[Q1, "rate_se"] == 0.0  # kept from the condition, and said so
    pd.testing.assert_series_equal(adjusted.paths["output_gap"], exact.paths["output_gap"])  # not reconditioned
    assert exact.condition_overrides() == []
    (over,) = adjusted.condition_overrides()
    assert over == {"variable": "rate", "period": "2025Q1", "condition": "= 2.2", "issued": pytest.approx(2.7), "se": 0.0}
    cond = adjusted.conditions_table()
    assert cond.columns == ["variable", "period", "condition", "met by shocks", "after judgement"]
    assert cond.rows == [["rate", "2025Q1", "= 2.2", "all", "overridden: issued 2.7 in 2025Q1"]]
    assert "conditions of the model forecast before judgement" in cond.notes[0]
    assert "is issued at 2.7, not = 2.2" in cond.notes[1] and "zero because the condition fixed the value" in cond.notes[1]
    assert "not reconditioned" in cond.notes[1]
    assert exact.conditions_table().columns == ["variable", "period", "condition", "met by shocks"]  # no judgement, as before
    notes = " ".join(adjusted.table().notes)
    assert "on the model forecast before judgement" in notes and "Judgement overrides a condition" in notes
    assert "Judgement overrides a condition" in " ".join(adjusted.judgement().notes)
    kept = exact.adjust("output_gap", {"2025Q1": 0.35}, reason="activity")
    assert kept.condition_overrides() == [] and kept.conditions_table().rows[0][-1] == "kept"


def test_the_store_and_the_excel_export_keep_the_flag(adjusted, tmp_path):
    load_workbook = pytest.importorskip("openpyxl").load_workbook
    store = ForecastStore(tmp_path / "store")
    store.save(adjusted)
    record = json.loads((tmp_path / "store" / "issued_policy_path.json").read_text())
    assert record["condition_overrides"][0]["condition"] == "= 2.2"
    back = store.load(adjusted.name)
    assert back.condition_overrides() == adjusted.condition_overrides()
    path = Report("Audit", date="2025-02-17").add(back, "Branch", sections=["Paths", "Conditions", "Judgement"]).save(tmp_path / "b.xlsx")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        cells = {sheet.title: [list(r) for r in sheet.values] for sheet in book}
    finally:
        book.close()
    conditions = cells["2 Branch Conditions"]
    assert conditions[3][2] == "= 2.2" and conditions[3][4] == "overridden: issued 2.7 in 2025Q1"
    text = json.dumps(cells, default=str)
    assert "conditions of the model forecast before judgement" in text and "is issued at 2.7, not = 2.2" in text


def test_editing_a_childs_frames_cannot_rewrite_the_parents_record(exact):
    child = exact.adjust("rate", {"2025Q1": 0.5}, reason="x")
    assert child.base is not exact.base and child.history is not exact.history
    assert child.conditions[0] is not exact.conditions[0]
    child.base.at[Q1, "rate"] = -42.0
    child.history.iloc[-1, 0] = -42.0
    child.conditions[0]["value"] = -42.0
    child.paths.at[Q1, "rate"] = -42.0
    child.adjustments[0]["reason"] = "rewritten"
    assert exact.base.loc[Q1, "rate"] == 2.2 and exact.paths.loc[Q1, "rate"] == 2.2
    assert exact.history.iloc[-1, 0] != -42.0 and exact.conditions[0]["value"] == 2.2
    again = exact.adjust("rate", {"2025Q1": 0.5}, reason="x")
    assert again.adjustments[0]["reason"] == "x"


def test_a_round_copies_what_it_is_given(data):
    paths = pd.DataFrame({"y": [1.0, 2.0], "y_se": [0.1, 0.2]}, index=pd.period_range("2025Q1", periods=2, freq="Q"))
    base = paths[["y"]].copy()
    cond = {"variable": "y", "period": "2025Q1", "value": 1.0}
    rnd = ForecastRound("r", paths, base=base, conditions=(cond,), source={"forecast": "f"})
    paths.iloc[0, 0], base.iloc[0, 0], cond["value"] = -42.0, -42.0, -42.0
    assert rnd.paths.iloc[0, 0] == 1.0 and rnd.base.iloc[0, 0] == 1.0 and rnd.conditions[0]["value"] == 1.0
