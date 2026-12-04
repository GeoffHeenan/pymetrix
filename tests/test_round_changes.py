"""What changed between two forecast rounds, beyond the numbers (independent QA, December 2026: "extend
ForecastStore.compare() with changes in inputs, fit settings, conditions, and judgement")."""

import json
import warnings
from dataclasses import replace

import pytest

pytest.importorskip("statsmodels")

from pymetrix import VAR, Dataset  # noqa: E402
from pymetrix.forecasting import ForecastRound, ForecastStore  # noqa: E402


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    data = Dataset.example("sample_macro").with_series(ly="100*log(y)", lc="100*log(c)")
    early = data.select(span=(None, "2022Q4"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v1 = VAR(["ly", "lc"], lags=2).fit(early, span=("2000Q1", "2019Q4"))
        v2 = VAR(["ly", "lc"], lags=3).fit(data, span=("2000Q1", "2022Q4"))
        r1 = ForecastRound.from_forecast("Q1", v1.forecast(early, ("2023Q1", "2024Q4")), data=early, notes="baseline")
        r1 = r1.adjust("ly", {"2023Q1": -0.5}, reason="port strike")
        r2 = ForecastRound.from_forecast("Q2", v2.forecast(data, ("2023Q2", "2025Q1"), coverage=0.8), data=data, notes="new data")
        r2 = r2.adjust("ly", {"2023Q2": -0.3}, reason="strike fading")
        same = replace(r1, name="Q1 again")
    s = ForecastStore(tmp_path_factory.mktemp("rounds"))
    for r in (r1, r2, same):
        s.save(r)
    return s


def _rows(table):
    return {(r[0], r[1]): (r[2], r[3]) for r in table.rows}


def test_what_changed_item_by_item(store):
    rows = _rows(store.changes("Q1", "Q2"))
    assert rows[("data", "data to")] == ("2022Q4", "2023Q1")
    assert ("data", "data used (fingerprint)") in rows
    assert rows[("model", "specification: lags")] == ("2", "3")
    assert rows[("model", "estimated on")] == ("2000Q3 to 2019Q4", "2000Q4 to 2022Q4")
    assert rows[("forecast", "setting: coverage")] == ("0.95", "0.8")
    assert rows[("forecast", "periods")] == ("2023Q1 to 2024Q4", "2023Q2 to 2025Q1")
    assert "port strike" in rows[("judgement", "ly 2023Q1 removed")][0]
    assert "strike fading" in rows[("judgement", "ly 2023Q2 added")][1]
    assert rows[("notes", "notes")] == ("baseline", "new data")
    assert ("model", "specification: variables") not in rows  # unchanged items are not listed


def test_compare_keeps_its_table_and_says_what_changed(store):
    table = store.compare("Q1", "Q2", ["ly"])
    assert "ly revision" in table.to_frame().columns
    assert table.notes[0] == "What changed: data, model, forecast, judgement, notes (see changes())."
    assert any("specification: lags: 2 → 3" in n for n in table.notes)


def test_identical_rounds(store):
    table = store.changes("Q1", "Q1 again")
    assert table.rows == [["unchanged", "", "", ""]]
    assert store.compare("Q1", "Q1 again").notes[0] == "Nothing recorded changed between the rounds but the paths."


def test_a_condition_changed(store, tmp_path):
    a = store.load("Q1")
    s = ForecastStore(tmp_path)
    s.save(replace(a, name="held", conditions=({"variable": "lc", "period": "2023Q1", "value": 1.0},)))
    s.save(replace(a, name="held more", conditions=({"variable": "lc", "period": "2023Q1", "value": 1.5},)))
    assert _rows(s.changes("held", "held more"))[("conditions", "lc 2023Q1 value")] == ("1", "1.5")


def test_rounds_saved_before_lineage_say_not_recorded(store, tmp_path):
    s = ForecastStore(tmp_path)
    for name in ("Q1", "Q2"):
        s.save(replace(store.load(name), name=name))
        record = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
        record.pop("provenance")
        (tmp_path / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    rows = _rows(s.changes("Q1", "Q2"))
    assert rows[("data", "data to")] == ("2022Q4", "2023Q1")
    assert ("model", "estimated on") not in rows  # not recorded on either side: nothing to compare
