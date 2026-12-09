"""Measures on irregular dates as regular series (docs/design/text-plugin.md, section 6): each period's documents
aggregated by hand, with their counts, empty periods missing or carried, and the series added to a dataset."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.errors import SpecificationError
from pymetrix_text import TextMeasures, to_series


@pytest.fixture
def measures():
    frame = pd.DataFrame({"date": [date(2024, 1, 5), date(2024, 1, 20), date(2024, 3, 2)], "x": [1.0, 3.0, 5.0],
                          "y": [0.0, 1.0, np.nan], "words": [10.0, 30.0, 10.0]}, index=pd.Index(["a", "b", "c"], name="document"))
    return TextMeasures(frame, ("x", "y"), "test", descriptions={"x": "x: a measure"})


def test_means_counts_and_empty_periods(measures):
    m = to_series(measures, freq="M").frame
    assert [str(p) for p in m.index] == ["2024-01", "2024-02", "2024-03"]
    np.testing.assert_array_equal(m["x"], [2.0, np.nan, 5.0])
    np.testing.assert_array_equal(m["y"], [0.5, np.nan, np.nan])
    np.testing.assert_array_equal(m["n_docs"], [2, 0, 1])
    np.testing.assert_array_equal(to_series(measures, weights="words").frame["x"], [(10 + 90) / 40, np.nan, 5.0])
    np.testing.assert_array_equal(to_series(measures, how="last").frame["x"], [3.0, np.nan, 5.0])
    np.testing.assert_array_equal(to_series(measures, how="sum").frame["x"], [4.0, np.nan, 5.0])
    carried = to_series(measures, fill="carry").frame
    np.testing.assert_array_equal(carried["x"], [2.0, 2.0, 5.0])
    np.testing.assert_array_equal(carried["n_docs"], [2, 0, 1])  # the count is not carried
    q = to_series(measures, freq="Q", columns=("x",), prefix="tone_").frame
    assert list(q.columns) == ["tone_x", "tone_n_docs"] and q["tone_x"].iloc[0] == 3.0
    d = to_series(measures, freq="D", how="last", fill="carry")
    assert len(d.frame) == 27 + 29 + 2 and d.frame["x"].iloc[-2] == 3.0
    assert "mean of the documents in each month" in to_series(measures).variables["x"].description


def test_onto_a_dataset(measures):
    macro = Dataset.from_frame(pd.DataFrame({"rate": [1.0, 2.0, 3.0, 4.0, 5.0]},
                                            index=pd.period_range("2023-12", periods=5, freq="M", name="time")))
    data = to_series(measures, onto=macro)
    assert data.names == ["rate", "x", "y", "n_docs"]
    np.testing.assert_array_equal(data.frame["x"], [np.nan, 2.0, np.nan, 5.0, np.nan])
    np.testing.assert_array_equal(data.frame["n_docs"], [0, 2, 0, 1, 0])
    with pytest.raises(SpecificationError, match="frequency Q"):
        to_series(measures, freq="Q", onto=macro)
    # carried: January's tone holds through February; a statement before the dataset's first month carries into it
    early = TextMeasures(pd.concat([pd.DataFrame({"date": [date(2023, 11, 5)], "x": [7.0], "y": [0.0], "words": [5.0]},
                                                 index=pd.Index(["z"], name="document")), measures.frame]), ("x", "y"))
    carried = to_series(early, onto=macro, fill="carry")
    np.testing.assert_array_equal(carried.frame["x"], [7.0, 2.0, 2.0, 5.0, 5.0])
    np.testing.assert_array_equal(carried.frame["n_docs"], [0, 2, 0, 1, 0])


def test_onto_keeps_the_datasets_anchor(measures):
    """Weeks ending on Wednesday stay weeks ending on Wednesday: each document falls in the dataset's own week."""
    weekly = Dataset.from_frame(pd.DataFrame({"r": np.arange(12.0)},
                                             index=pd.period_range("2024-01-04", periods=12, freq="W-WED", name="time")))
    data = to_series(measures, freq="W", onto=weekly)
    x = data.frame["x"].dropna()
    assert [str(p) for p in x.index] == ["2024-01-04/2024-01-10", "2024-01-18/2024-01-24", "2024-02-29/2024-03-06"]
    np.testing.assert_array_equal(x, [1.0, 3.0, 5.0])


def test_settings_are_checked(measures):
    for bad in ({"freq": "H"}, {"how": "mode"}, {"weights": "chars"}, {"fill": "zero"}, {"columns": ("z",)},
                {"how": "last", "weights": "words"}):
        with pytest.raises(SpecificationError):
            to_series(measures, **bad)
    undated = TextMeasures(measures.frame.assign(date=None), ("x",))
    with pytest.raises(SpecificationError, match="undated"):
        to_series(undated)
    with pytest.raises(SpecificationError, match="not int"):
        to_series(3)


def test_the_measures_as_a_dataset(measures):
    data = measures.data
    assert data.names == ["x", "y", "words"] and [a.name for a in data.axes] == ["document", "date"]
    assert data.variables["x"].description == "x: a measure" and data.variables["x"].source.startswith("pymetrix-text")
    again = to_series(data)  # a dataset of documents works too
    np.testing.assert_array_equal(again.frame["x"], [2.0, np.nan, 5.0])
