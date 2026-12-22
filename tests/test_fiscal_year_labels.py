"""Fiscal years read from files: labels written by the two calendar years a year spans (``2022-23``, ``2022/23``,
``2022-2023``, ``FY2022/23``), and plain years named by the year each fiscal year ends (pandas, the default) or starts
(``fiscal_label="start"``, the IMF's rule for years ending by June). Checked against the months each period covers,
written out by hand, at Y-JUN, Y-MAR and Y-SEP."""

import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.data.dataset import fiscal_label, to_periods
from pymetrix.errors import DataError

# the first labelled year, 2021-22, at each frequency: its first and last day
SPANS = {"Y-JUN": ("2021-07-01", "2022-06-30"), "Y-MAR": ("2021-04-01", "2022-03-31"), "Y-SEP": ("2021-10-01", "2022-09-30")}


def _csv(tmp_path, years, name="data.csv"):
    path = tmp_path / name
    path.write_text("year,y\n" + "".join(f"{year},{k}\n" for k, year in enumerate(years)))
    return str(path)


@pytest.mark.parametrize("freq", sorted(SPANS))
@pytest.mark.parametrize("labels", [
    ["2021-22", "2022-23"], ["2021/22", "2022/23"], ["2021-2022", "2022-2023"], ["2021/2022", "2022/2023"],
    ["FY2021/22", "FY2022/23"], ["fy 2021-22", "fy 2022-23"],
])
def test_each_label_form_names_the_year_from_the_first_into_the_second(tmp_path, freq, labels):
    data = Dataset.read(_csv(tmp_path, labels), time="year", freq=freq)
    index = data.frame.index
    first, last = SPANS[freq]
    assert index.freqstr == freq
    assert index[0].start_time == pd.Timestamp(first)
    assert index[0].end_time.normalize() == pd.Timestamp(last)
    assert index[1] == index[0] + 1


def test_a_label_across_a_century():
    assert fiscal_label("1999-00")[:2] == (1999, 2000)
    assert list(to_periods(pd.Series(["1998-99", "1999-00"]), "Y-JUN")) == [pd.Period("1999", "Y-JUN"),
                                                                           pd.Period("2000", "Y-JUN")]


def test_labels_that_could_be_months_are_read_as_fiscal_years_at_a_fiscal_frequency():
    # 2005-06 could be June 2005 (fiscal 2005 at Y-JUN), but in a column of consecutive spans it is the year 2005-06
    periods = to_periods(pd.Series(["2005-06", "2006-07", "2007-08"]), "Y-JUN")
    assert list(periods.year) == [2006, 2007, 2008]


def test_months_are_still_months():
    periods = to_periods(pd.Series(["2011-01", "2011-07", "2011-12"]), "Y-JUN")
    assert list(periods.year) == [2011, 2012, 2012]  # pandas' reading, unchanged


@pytest.mark.parametrize("bad", ["2022-24", "2022/21", "FY2022/2024"])
def test_a_label_whose_years_do_not_follow_is_refused_by_name(tmp_path, bad):
    with pytest.raises(DataError, match=f"'{bad}' in row 3 of data.csv"):
        Dataset.read(_csv(tmp_path, ["2021-22", bad]), time="year", freq="Y-JUN")


def test_labels_need_a_fiscal_frequency(tmp_path):
    path = _csv(tmp_path, ["2021-22", "2022-23"])
    with pytest.raises(DataError, match="give freq= with the month they end"):
        Dataset.read(path, time="year")
    with pytest.raises(DataError, match="Y is not such a frequency"):
        Dataset.read(path, time="year", freq="Y")
    with pytest.raises(DataError, match="Q is not such a frequency"):
        Dataset.read(path, time="year", freq="Q")


@pytest.mark.parametrize("freq", sorted(SPANS))
def test_plain_years_start_and_end_differ_by_one_year(tmp_path, freq):
    path = _csv(tmp_path, [2022, 2023])
    default = Dataset.read(path, time="year", freq=freq).frame.index
    end = Dataset.read(path, time="year", freq=freq, fiscal_label="end").frame.index
    start = Dataset.read(path, time="year", freq=freq, fiscal_label="start").frame.index
    assert list(default) == list(end) == [pd.Period("2022", freq), pd.Period("2023", freq)]  # pandas' rule, as before
    assert list(start) == [p + 1 for p in end]
    assert start[0].start_time.year == 2022  # the year 2022 starts in 2022
    assert end[0].end_time.year == 2022  # ... or ends in it


def test_the_choice_is_kept_in_the_metadata_and_the_load_notes(tmp_path):
    path = _csv(tmp_path, [2022, 2023])
    data = Dataset.read(path, time="year", freq="Y-MAR", fiscal_label="start")
    assert data.meta.extra["fiscal_label"] == "start"
    load = data.meta.extra["loads"][-1]
    assert load["options"]["fiscal_label"] == "start"
    assert any("2022 = April 2022 to March 2023" in note for note in load["notes"])
    plain = Dataset.read(path, time="year", freq="Y-MAR")
    assert "fiscal_label" not in plain.meta.extra
    assert any("2022 = April 2021 to March 2022" in note and "fiscal_label='start'" in note
               for note in plain.meta.extra["loads"][-1]["notes"])


def test_fiscal_label_is_refused_where_it_means_nothing(tmp_path):
    with pytest.raises(DataError, match="with a fiscal frequency"):
        Dataset.read(_csv(tmp_path, [2022, 2023]), time="year", freq="Y", fiscal_label="start")
    with pytest.raises(DataError, match="for a column of plain years"):
        Dataset.read(_csv(tmp_path, ["2022-03-31", "2023-03-31"]), time="year", freq="Y-MAR", fiscal_label="start")
    with pytest.raises(DataError, match="'end'.*'start'"):
        Dataset.read(_csv(tmp_path, [2022, 2023]), time="year", freq="Y-JUN", fiscal_label="begin")


def test_labelled_years_are_read_the_same_with_either_fiscal_label(tmp_path):
    path = _csv(tmp_path, ["2021-22", "2022-23"])
    base = list(Dataset.read(path, time="year", freq="Y-JUN").frame.index)
    for label in ("start", "end"):
        assert list(Dataset.read(path, time="year", freq="Y-JUN", fiscal_label=label).frame.index) == base


def test_the_load_dialog_records_and_replays_the_choice(tmp_path):
    from pymetrix.commands import LoadData, Session

    path = _csv(tmp_path, [2022, 2023])
    cmd = LoadData(path, time="year", freq="Y-MAR", fiscal_label="start", name="fy")
    assert "fiscal_label='start'" in cmd.to_code()
    s = Session()
    s.run(cmd)
    first = list(s["fy"].frame.index)
    assert first == [pd.Period("2023", "Y-MAR"), pd.Period("2024", "Y-MAR")]
    s.refresh("fy")  # the recorded load step, run again
    assert list(s["fy"].frame.index) == first
    namespace: dict = {}
    exec("from pymetrix import *\n" + cmd.to_code(), namespace)  # the generated script reads the same
    assert list(namespace["fy"].frame.index) == first
    assert LoadData(path, time="year", freq="Y", fiscal_label="start").validate(s)
    assert "fiscal_label" not in LoadData(path, time="year", freq="Y-MAR").to_code()


def test_chain_linking_references_share_the_parser():
    from pymetrix.indexnumbers import _year_of

    class Vol:
        start = 4

    assert _year_of(Vol, "2020/21") == _year_of(Vol, "2020-21") == _year_of(Vol, "FY2020/21") == 2021
    with pytest.raises(Exception, match="not a year"):
        _year_of(Vol, "2020/22")
