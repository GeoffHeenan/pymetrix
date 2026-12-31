"""Reading CSV and Excel files, from the independent data-input review of integrate/a25.

The review found that a file could say one thing and the dataset another, with no notice: panel codes 001 and 01
merged as the number 1 (in the preview and the load), a CSV row with one field too many shifted every column, a row
with no date became an observation at no date, 03/04/2024 was read month first without asking, an Excel formula with no
saved result became a missing value, a header naming gdp twice became gdp and gdp.1, and reopening a project whose
source file had changed used the saved copy without saying so.
"""

import os
import warnings

import pandas as pd
import pytest

from pymetrix import Dataset, Equation
from pymetrix.commands import LoadData, Session
from pymetrix.commands.project import load_project, save_project
from pymetrix.errors import DataError
from pymetrix.io.registry import sniff


def csv_file(tmp_path, text, name="input.csv"):
    file = tmp_path / name
    file.write_bytes(text.encode("utf-8"))  # as written: no \r\n for \n on Windows
    return file


# panel codes


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
def test_panel_codes_with_leading_zeros_stay_distinct_in_preview_and_load(tmp_path, extension):
    if extension == "xlsx":
        pytest.importorskip("openpyxl")
    raw = pd.DataFrame({"id": ["001", "01", "002"], "t": ["2024Q1", "2024Q1", "2024Q2"], "y": [2, 8, 25]})
    file = tmp_path / f"panel.{extension}"
    raw.to_csv(file, index=False) if extension == "csv" else raw.to_excel(file, index=False)
    preview = sniff(str(file))
    assert preview.head["id"].tolist() == ["001", "01", "002"]
    data = Session().run(LoadData(str(file), entity="id", time="t", freq="Q"))
    assert {(i, str(t)): y for (i, t), y in data["y"].items()} == {("001", "2024Q1"): 2, ("01", "2024Q1"): 8, ("002", "2024Q2"): 25}
    assert any("kept as text" in n for n in data.meta.extra["loads"][-1]["notes"])


def test_plain_numeric_codes_stay_numbers(tmp_path):
    file = csv_file(tmp_path, "id,t,y\n1,2024Q1,2\n2,2024Q1,8\n")
    data = Dataset.read(str(file), entity="id", time="t", freq="Q")
    assert pd.api.types.is_integer_dtype(data.frame.index.get_level_values("id"))


def test_excel_numbers_stay_numbers_and_text_codes_stay_text(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    file = tmp_path / "ids.xlsx"
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["code", "num", "t", "y"])
    sheet.append(["007", 7, "2024Q1", 1])
    sheet.append(["7", 8, "2024Q2", 2])
    book.save(file)
    data = Dataset.read(str(file), time="t", freq="Q")
    assert data["code"].tolist() == ["007", "7"]
    assert data["num"].tolist() == [7, 8]


@pytest.mark.parametrize("extension", ["csv", "xlsx"])
@pytest.mark.parametrize("ids", [("NA", "NULL", "UK"), ("1", "1.0", "2"), ("9007199254740992", "9007199254740993", "0.5")])
def test_import_does_not_join_lags_across_entities(tmp_path, extension, ids):
    if extension == "xlsx":
        pytest.importorskip("openpyxl")
    # The second panel starts immediately after the first ends. Merging their keys creates a spurious tenth lag.
    rows = [(code, start + t, t, slope * t + offset)
            for code, start, slope, offset in zip(ids, [2000, 2010, 2000], [7, 1, 1], [0, 150, 0])
            for t in range(10)]
    axes = dict(entity="id", time="year", freq="Y")
    original = Dataset.from_frame(pd.DataFrame(rows, columns=["id", "year", "x", "y"]), **axes)
    path = str(tmp_path / f"panel.{extension}")
    original.write(path)
    loaded = Dataset.read(path, **axes)
    assert loaded.frame.index.equals(original.frame.index)
    assert loaded.derive(lag="x[-1]").frame["lag"].count() == 27
    fitted = Equation("y ~ x[-1]").fit(loaded)
    assert len(fitted.fitted) == 27
    assert fitted.params.values[-1] == pytest.approx(3, abs=1e-12)


def test_entity_markers_are_literal_only_in_keys(tmp_path):
    file = csv_file(tmp_path, "country,group,t,x\nNA,1,2020,NA\nUK,1,2020,3\n")
    data = Dataset.read(str(file), entity=["country", "group"], time="t", freq="Y")
    assert data.frame.index.get_level_values("country").tolist() == ["NA", "UK"]
    assert data.frame.index.get_level_values("group").tolist() == [1, 1]
    assert data.frame.x.isna().tolist() == [True, False]


@pytest.mark.parametrize("missing", [None, "", "  "])
def test_panel_rejects_missing_entity_even_when_dates_are_unique(missing):
    frame = pd.DataFrame({"id": ["A", missing], "t": [2020, 2021], "x": [1, 2]})
    with pytest.raises(DataError, match="id"):
        Dataset.from_frame(frame, entity="id", time="t", freq="Y")


def test_panel_refuses_empty_identifier_in_file(tmp_path):
    file = csv_file(tmp_path, "id,t,x\nA,2020,1\n,2021,2\n")
    with pytest.raises(DataError, match="id"):
        Dataset.read(str(file), entity="id", time="t", freq="Y")


def test_explicit_entity_converter_is_respected(tmp_path):
    file = csv_file(tmp_path, "id,t,x\n1,2020,1\n1.0,2021,2\n")
    data = Dataset.read(str(file), entity="id", time="t", freq="Y", converters={"id": float})
    assert data.frame.index.get_level_values("id").tolist() == [1., 1.]


def test_custom_missing_entity_marker_is_rejected(tmp_path):
    file = csv_file(tmp_path, "id,t,x\nA,2020,1\nunknown,2021,2\n")
    with pytest.raises(DataError, match="id"):
        Dataset.read(str(file), entity="id", time="t", freq="Y", na_values={"id": ["unknown"]})


# row width and headers


def test_csv_row_wider_than_header_is_refused_naming_the_row_in_preview_and_load(tmp_path):
    file = csv_file(tmp_path, 'time,y,z\n2024Q1,1,2\n"a,b",2024Q1,9,40\n')
    with pytest.raises(DataError, match=r"row 3 has 4 fields but the header \(row 1\) has 3"):
        Dataset.read(str(file), time="time", freq="Q")
    assert "row 3" in " ".join(sniff(str(file)).notes)


def test_quoted_delimiters_and_line_breaks_are_one_field(tmp_path):
    file = csv_file(tmp_path, 'time,y,label\n2024Q1,1,"a, b"\n2024Q2,2,"two\nlines"\n')
    data = Dataset.read(str(file), time="time", freq="Q")
    assert data["label"].tolist() == ["a, b", "two\nlines"]


def test_trailing_delimiter_is_refused(tmp_path):
    file = csv_file(tmp_path, "time,y\n2024Q1,1,\n")
    with pytest.raises(DataError, match="row 2 ends with an extra delimiter"):
        Dataset.read(str(file), time="time", freq="Q")


def test_duplicate_csv_headers_are_refused_naming_them(tmp_path):
    file = csv_file(tmp_path, "t,gdp,gdp\n2024Q1,10,90\n")
    with pytest.raises(DataError, match=r"'gdp' \(columns 2, 3\)"):
        Dataset.read(str(file), time="t", freq="Q")
    assert "'gdp' (columns 2, 3)" in " ".join(sniff(str(file)).notes)


# time keys


def test_blank_time_key_is_refused_naming_row_and_column(tmp_path):
    file = csv_file(tmp_path, "t,y\n2024Q1,9\n,77\n2024Q3,8\n")
    with pytest.raises(DataError, match=r"'t' is empty in row 3 of input.csv"):
        Dataset.read(str(file), time="t", freq="Q")


def test_blank_line_before_the_row_counts_in_its_number(tmp_path):
    file = csv_file(tmp_path, "t,y\n2024Q1,9\n\n2024Q2,8\n,77\n")
    with pytest.raises(DataError, match="row 5"):
        Dataset.read(str(file), time="t", freq="Q")


def test_invalid_time_key_is_refused_naming_its_row(tmp_path):
    file = csv_file(tmp_path, "t,y\n2024Q1,9\nsoon,77\n")
    with pytest.raises(DataError, match=r"'soon' in row 3 of input.csv"):
        Dataset.read(str(file), time="t", freq="Q")


def test_from_frame_refuses_a_missing_time_key():
    frame = pd.DataFrame({"t": ["2024Q1", None], "y": [1, 2]})
    with pytest.raises(DataError, match="row 2 of the data"):
        Dataset.from_frame(frame, time="t", freq="Q")


# day and month


def test_ambiguous_slash_dates_require_a_rule(tmp_path):
    file = csv_file(tmp_path, "day,y\n03/04/2024,5\n04/05/2024,7\n")
    with pytest.raises(DataError, match="ambiguous.*dayfirst"):
        Dataset.read(str(file), time="day", freq="D")
    assert "ambiguous" in " ".join(sniff(str(file)).notes)
    day = Dataset.read(str(file), time="day", freq="D", dayfirst=True)
    assert list(map(str, day.frame.index)) == ["2024-04-03", "2024-05-04"]
    assert day.meta.extra["loads"][-1]["options"]["dayfirst"] == "True"
    month = Dataset.read(str(file), time="day", freq="D", dayfirst=False)
    assert list(map(str, month.frame.index)) == ["2024-03-04", "2024-04-05"]


def test_unambiguous_slash_dates_say_which_rule_was_used(tmp_path):
    file = csv_file(tmp_path, "day,y\n03/04/2024,5\n13/04/2024,7\n")
    data = Dataset.read(str(file), time="day", freq="D")
    assert list(map(str, data.frame.index)) == ["2024-04-03", "2024-04-13"]
    assert any("day/month/year" in n and "13/04/2024" in n for n in data.meta.extra["loads"][-1]["notes"])
    notes = " ".join(sniff(str(file)).notes)
    assert "day/month/year" in notes and "2024-04-03" in notes


def test_a_rule_that_cannot_read_the_dates_is_refused(tmp_path):
    file = csv_file(tmp_path, "day,y\n03/04/2024,5\n13/04/2024,7\n")
    with pytest.raises(DataError, match="13/04/2024"):
        Dataset.read(str(file), time="day", freq="D", dayfirst=False)


def test_load_data_date_order_is_recorded_in_the_python_call(tmp_path):
    file = csv_file(tmp_path, "day,y\n03/04/2024,5\n04/05/2024,7\n")
    session = Session()
    data = session.run(LoadData(str(file), time="day", freq="D", date_order="day/month/year"))
    assert list(map(str, data.frame.index)) == ["2024-04-03", "2024-05-04"]
    assert "dayfirst=True" in session.script()
    replay = Session()
    replay.run_code(session.script())
    assert list(map(str, replay["data"].frame.index)) == ["2024-04-03", "2024-05-04"]


# Excel formulas


def _formula_book(path):
    openpyxl = pytest.importorskip("openpyxl")
    book = openpyxl.Workbook()
    book.active.append(["t", "amount", "double"])
    book.active.append(["2024Q1", 9, "=B2*2"])
    book.save(path)


def test_uncached_excel_formula_is_reported_by_sheet_and_cell(tmp_path):
    file = tmp_path / "formula.xlsx"
    _formula_book(file)
    with pytest.warns(UserWarning, match=r"Sheet!C2 \(=B2\*2\)"):
        data = Dataset.read(str(file), time="t", freq="Q")
    assert data["double"].isna().all()
    assert any("Sheet!C2" in n for n in data.meta.extra["loads"][-1]["notes"])
    assert any("Sheet!C2" in n for n in sniff(str(file)).notes)


# reopening


def test_reopening_with_a_changed_source_says_the_saved_copy_is_used(tmp_path):
    file = csv_file(tmp_path, "time,y\n2024Q1,5\n")
    session = Session()
    session.run(LoadData(str(file), time="time", freq="Q"))
    project = save_project(session, tmp_path / "copy.pymx")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_project(project)  # unchanged: no notice
    file.write_text("time,y\n2024Q1,97\n")
    stamp = file.stat().st_mtime + 60
    os.utime(file, (stamp, stamp))
    with pytest.warns(UserWarning, match="Using the saved copy: the source file has changed since import"):
        reopened = load_project(project)
    assert reopened["data"]["y"].tolist() == [5]
    assert any("Using the saved copy" in c for step in reopened.history for c in step.cautions)


def test_a_touched_but_unchanged_source_gives_no_notice(tmp_path):
    file = csv_file(tmp_path, "time,y\n2024Q1,5\n")
    session = Session()
    session.run(LoadData(str(file), time="time", freq="Q"))
    project = save_project(session, tmp_path / "copy.pymx")
    stamp = file.stat().st_mtime + 60
    os.utime(file, (stamp, stamp))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_project(project)


def test_reopening_with_a_changed_vintage_file_says_the_saved_copy_is_used(tmp_path):
    """An Import vintages step replays from the project's copy of the file, as a load does from its copy of the data;
    when the file has changed since, it says so (it said nothing), and an unchanged or deleted file gives no notice."""
    from pymetrix.commands.nowcast_tools import ImportVintages

    file = csv_file(tmp_path, "series,period,released,value\ngdp,2024Q1,2024-05-01,1.0\n", name="vintages.csv")
    session = Session()
    session.run(ImportVintages(str(file), name="v", when="2024-06-01", dataset="known"))
    project = save_project(session, tmp_path / "copy.pymx")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_project(project)  # unchanged: no notice
    file.write_text("series,period,released,value\ngdp,2024Q1,2024-05-01,7.0\n", encoding="utf-8")
    with pytest.warns(UserWarning, match=r"known, v: Using the saved copy: the source file has changed since import \(vintages.csv\)"):
        reopened = load_project(project)
    assert reopened["known"]["gdp"].tolist() == [1.0]
    assert any("Using the saved copy" in c for step in reopened.history for c in step.cautions)
    file.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_project(project)["known"]["gdp"].tolist() == [1.0]  # the copy, without the file: no notice
