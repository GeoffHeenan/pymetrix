"""The spreadsheet editor after the QA pass on 0.1.0a24: familiar actions affect the cells the user expects.

Copying separate blocks is refused (as Excel does) rather than merged; a paste that does not all fit says which
cells it would skip before it changes anything; an overflowing or infinite value is refused naming the cell; the
cell being edited (entity · period · series) and Apply beside Discard stay in view in a 760-pixel window.
"""

import os

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.commands import Session, load_project, save_project

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def session():
    idx = pd.period_range("2000Q1", periods=6, freq="Q", name="time")
    data = Dataset.from_frame(pd.DataFrame({"a": np.arange(6.0), "b": np.arange(6.0) * 10, "c": np.arange(6.0) + 100}, index=idx))
    s = Session()
    s.objects["data"] = data
    return s


@pytest.fixture
def panel_session():
    rows = [{"id": k, "t": p, "y": float(i + (10 if k == "b" else 0))} for k in "ab"
            for i, p in enumerate(pd.period_range("2000Q1", periods=6, freq="Q"))]
    s = Session()
    s.objects["data"] = Dataset.from_frame(pd.DataFrame(rows), time="t", entity="id").derive(dy="y - y[-1]")
    return s


def _sheet(session, name="data"):
    from pymetrix.ui.sheet_qt import SheetWindow

    def run(cmd):
        try:
            session.run(cmd)
        except Exception:
            return False
        sheet.sync()
        return True

    sheet = SheetWindow(name, lambda: session[name], run)
    return sheet


def _select_columns(sheet, *columns):
    from PySide6.QtCore import QItemSelectionModel

    flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Columns
    for col in columns:  # Ctrl-click on each heading
        sheet.table.selectionModel().select(sheet.model.index(0, col), flags)


# -- 1. copying separate columns --------------------------------------------------------------------


def test_copying_separate_columns_is_refused_not_merged(app, session):
    sheet = _sheet(session)
    clipboard = QtWidgets.QApplication.clipboard()
    clipboard.setText("left alone")
    _select_columns(sheet, 0, 2)  # a and c, with b between them
    assert sheet.copy() == ""
    assert clipboard.text() == "left alone"  # nothing side by side on the clipboard
    assert "Not copied" in sheet.notice and "a and c are not next to each other" in sheet.notice
    assert "Not copied" in sheet.status.text()
    sheet.table.clearSelection()
    _select_columns(sheet, 0, 1)  # next to each other: one block, copied as ever
    text = sheet.copy()
    assert text.splitlines()[1] == "1.0\t10.0" and len(text.splitlines()) == 6
    assert clipboard.text() == text


def test_copying_cells_that_are_not_one_block_is_refused(app, session):
    sheet = _sheet(session)
    sm, m = sheet.table.selectionModel(), sheet.model
    for cell in ((0, 0), (1, 1)):  # Ctrl-click two cells on a diagonal
        sm.select(m.index(*cell), sm.SelectionFlag.Select)
    assert sheet.copy() == "" and "Not copied" in sheet.notice
    sheet.table.clearSelection()
    for row in (0, 2):  # one series, rows apart
        sm.select(m.index(row, 0), sm.SelectionFlag.Select)
    assert sheet.copy() == "" and "rows selected are not next to each other" in sheet.notice


# -- 2. pasting past the last row -------------------------------------------------------------------


def test_a_paste_past_the_last_row_says_what_it_would_skip(app, session, monkeypatch):
    sheet = _sheet(session)
    m = sheet.model
    sheet.table.setCurrentIndex(m.index(3, 0))  # 2000Q4: three rows left, four values
    asked = []

    def cancel(summary, problems, fit):
        asked.append((summary, problems, fit))
        return False

    monkeypatch.setattr(sheet, "confirm_paste", cancel)
    skipped = sheet.paste("7\n8\n9\n10")
    assert asked == [("3 of 4 values fit; 1 will be skipped.", ["1 value below the last row (2001Q2)"], 3)]
    assert skipped == ["1 value below the last row (2001Q2)"]
    assert not m.pending and sheet.undo.count() == 0  # Cancel: nothing changed
    monkeypatch.setattr(sheet, "confirm_paste", lambda summary, problems, fit: True)
    sheet.paste("7\n8\n9\n10")  # paste the three that fit
    assert [m.pending[("a", m.label(r))] for r in (3, 4, 5)] == [7.0, 8.0, 9.0] and len(m.pending) == 3


def test_a_paste_past_the_last_column_says_so_too(app, session, monkeypatch):
    sheet = _sheet(session)
    m = sheet.model
    sheet.table.setCurrentIndex(m.index(0, 2))  # c, the last column
    asked = []
    monkeypatch.setattr(sheet, "confirm_paste", lambda summary, problems, fit: asked.append(problems) or False)
    sheet.paste("1\t2\t3")
    assert asked == [["2 values right of the last column (c)"]] and not m.pending


def test_the_paste_preview_names_the_skipped_cells_and_cancels_by_default(app, session):
    from PySide6.QtCore import QTimer

    sheet = _sheet(session)
    m = sheet.model
    sheet.table.setCurrentIndex(m.index(3, 0))
    seen = {}

    def look():
        box = QtWidgets.QApplication.activeModalWidget()
        seen["text"], seen["more"] = box.text(), box.informativeText()
        seen["buttons"] = [b.text().replace("&", "") for b in box.buttons()]
        seen["default"] = box.defaultButton().text().replace("&", "")
        box.reject()  # Esc: Cancel

    QTimer.singleShot(0, look)
    sheet.paste("7\n8\n9\n10")
    assert seen["text"] == "3 of 4 values fit; 1 will be skipped."
    assert "1 value below the last row (2001Q2)" in seen["more"]
    assert "Paste 3 values" in seen["buttons"] and seen["default"] == "Cancel"
    assert not m.pending


def test_a_paste_that_fits_asks_nothing(app, session, monkeypatch):
    sheet = _sheet(session)
    m = sheet.model
    monkeypatch.setattr(sheet, "confirm_paste", lambda *a: pytest.fail("no preview for a paste that fits"))
    sheet.table.setCurrentIndex(m.index(2, 0))
    assert sheet.paste("7\n8\n9\n10") == [] and len(m.pending) == 4


# -- 3. values that are not finite -------------------------------------------------------------------


def test_overflowing_and_infinite_values_are_refused_naming_the_cell(app, session, monkeypatch):
    from pymetrix.ui.sheet_qt import parse_cell

    assert parse_cell("NaN") is None and parse_cell("") is None and parse_cell("-nan") is None  # missing, as before
    sheet = _sheet(session)
    m = sheet.model
    problems = sheet.set_cells({(1, 0): "1e309"}, "Edit cell")
    assert problems == ["2000Q2 · a: '1e309' is too large or infinite (not a finite number)"] and not m.pending
    asked = []
    monkeypatch.setattr(sheet, "confirm_paste", lambda summary, problems, fit: asked.append((summary, problems)) or True)
    sheet.table.setCurrentIndex(m.index(0, 0))
    sheet.paste("5\n-inf\nInfinity\nNA")
    assert asked == [("2 of 4 values fit; 2 will be skipped.",
                      ["2000Q2 · a: '-inf' is too large or infinite (not a finite number)",
                       "2000Q3 · a: 'Infinity' is too large or infinite (not a finite number)"])]
    assert m.pending == {("a", m.label(0)): 5.0, ("a", m.label(3)): None}  # NA stays missing
    assert all(v is None or np.isfinite(v) for v in m.pending.values())
    line = sheet.edit_line
    sheet.table.setCurrentIndex(m.index(4, 1))
    line.line.setText("1e400")
    line.line.textEdited.emit("1e400")
    assert not line.accept() and line.line.toolTip().startswith("2001Q1 · b: '1e400' is too large or infinite")
    assert ("b", m.label(4)) not in m.pending
    assert not sheet.apply()  # Apply takes the line's value too: refused, left for correcting
    line.cancel()
    assert sheet.apply() and np.isfinite(session["data"].frame.to_numpy()).sum() == 17  # 18 cells, one made missing


# -- 4. the editing context stays in view -------------------------------------------------------------


def test_the_cell_name_says_entity_period_and_series_and_stays_in_view_at_760_pixels(app, panel_session):
    sheet = _sheet(panel_session)
    host = QtWidgets.QMainWindow()
    host.setCentralWidget(sheet)
    host.resize(760, 420)
    host.show()
    try:
        m, line = sheet.model, sheet.edit_line
        sheet.table.setCurrentIndex(m.index(7, 0))  # all rows: b's 2000Q2
        assert line.where.text() == "Entity b · 2000Q2 · y"
        sheet.entity_box.setCurrentText("b")  # one entity: the rows say only the period
        sheet.table.setCurrentIndex(m.index(2, m.columns.index("dy")))
        assert m.headerData(2, __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.Orientation.Vertical) == "2000Q3"
        assert line.where.text() == "Entity b · 2000Q3 · dy"
        app.processEvents()
        assert line.where.isVisible() and line.where.parentWidget() is line  # on the edit line, not in the toolbar
        assert line.where.width() >= line.where.fontMetrics().horizontalAdvance(line.where.text())  # not cut short
        assert line.where.geometry().right() < line.line.geometry().left()  # beside the value
    finally:
        host.close()


def test_apply_sits_beside_discard_and_counts_the_edits(app, panel_session):
    sheet = _sheet(panel_session)
    host = QtWidgets.QMainWindow()
    host.setCentralWidget(sheet)
    host.resize(760, 420)
    host.show()
    try:
        apply, discard = sheet.apply_button, sheet.discard_button
        assert apply.text() == "Apply" and not apply.isEnabled() and not discard.isEnabled()
        assert discard.text() == "Discard pending edits"
        sheet.set_cells({(0, 0): "5", (1, 0): "6"}, "Edit cell")
        app.processEvents()
        assert apply.text() == "Apply 2 edits" and apply.isEnabled() and discard.isEnabled()
        assert apply.isVisible() and discard.isVisible() and apply.parentWidget() is discard.parentWidget() is sheet.edit_line
        gap = apply.geometry().left() - discard.geometry().right()
        assert 0 < gap < 20 and apply.geometry().top() == discard.geometry().top()  # side by side, Apply last
        assert apply.geometry().right() <= sheet.edit_line.width()  # inside a 760-pixel window
        assert all(a.text() not in ("Apply", "Revert") for a in sheet.findChild(QtWidgets.QToolBar).actions())
        discard.click()
        assert not sheet.model.pending and apply.text() == "Apply"
        sheet.set_cells({(0, 0): "5"}, "Edit cell")
        assert apply.text() == "Apply 1 edit"
        apply.click()
        assert not sheet.model.pending and panel_session["data"]["y"].iloc[0] == 5.0
    finally:
        host.close()


# -- the core behaviour the review found right: kept --------------------------------------------------


def test_a_paste_into_one_entity_changes_only_it_and_survives_undo_and_reopening(app, panel_session, tmp_path):
    s = panel_session
    sheet = _sheet(s)
    m = sheet.model
    sheet.entity_box.setCurrentText("b")
    sheet.table.setCurrentIndex(m.index(2, m.columns.index("y")))
    assert sheet.paste("50\n51") == []
    assert m.pending == {("y", ("b", pd.Period("2000Q3", "Q"))): 50.0, ("y", ("b", pd.Period("2000Q4", "Q"))): 51.0}
    assert m.data(m.index(2, m.columns.index("dy"))) == f"{50 - 11:.4f}"  # derived values follow
    sheet.undo.undo()
    assert not m.pending
    sheet.undo.redo()
    sheet.apply_button.click()
    frame = s["data"].frame
    b3, b4 = ("b", pd.Period("2000Q3", "Q")), ("b", pd.Period("2000Q4", "Q"))
    assert (frame.loc[b3, "y"], frame.loc[b4, "y"], frame.loc[b3, "dy"]) == (50.0, 51.0, 39.0)
    assert list(frame.xs("a", level=0)["y"]) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]  # the other entity untouched
    s.undo()  # the step undone in the session, then done again
    assert s["data"].frame.loc[b3, "y"] == 12.0
    s.redo()
    assert s["data"].frame.loc[b3, "y"] == 50.0
    reopened = load_project(save_project(s, tmp_path / "panel.pymx"))
    again = reopened["data"].frame
    assert (again.loc[b3, "y"], again.loc[b4, "y"], again.loc[b3, "dy"]) == (50.0, 51.0, 39.0)
    assert list(again.xs("a", level=0)["y"]) == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


# -- a copied blank at the end of a block (QA on 0.1.0a26) -----------------------------------------------


def test_a_copied_trailing_blank_clears_the_cell_it_is_pasted_over(app):
    from pymetrix.commands import FitEquation

    idx = pd.period_range("2000Q1", periods=8, freq="Q", name="time")
    x = np.array([1.5, np.nan, 0.3, -0.8, 2.1, 0.9, -1.2, 0.4])
    s = Session()
    s.objects["data"] = Dataset.from_frame(pd.DataFrame({"y": 2 * np.nan_to_num(x) + np.arange(8.0) / 10, "x": x}, index=idx))
    s.set_mode("automatic")
    s.run(FitEquation("y ~ x", name="fit"))
    assert len(s["fit"].resid) == 7  # 2000Q2 has no x
    sheet = _sheet(s)
    m, sm = sheet.model, sheet.table.selectionModel()
    col = m.columns.index("x")
    for row in (0, 1):  # a number, then the blank below it
        sm.select(m.index(row, col), sm.SelectionFlag.Select)
    text = sheet.copy()
    assert text == "1.5\n\n"  # the blank row is there, then the line break that ends it
    sheet.table.setCurrentIndex(m.index(5, col))  # over 2001Q2 and 2001Q3, both holding values
    assert sheet.paste(text) == []
    assert m.pending == {("x", m.label(5)): 1.5, ("x", m.label(6)): None}
    sheet.undo.undo()
    assert not m.pending
    sheet.undo.redo()
    assert len(m.pending) == 2
    assert sheet.apply()
    frame = s["data"].frame
    assert frame["x"].iloc[5] == 1.5 and np.isnan(frame["x"].iloc[6])
    assert len(s["fit"].resid) == 6  # automatic: refitted without 2001Q3
    s.undo()
    assert s["data"].frame["x"].iloc[6] == -1.2 and len(s["fit"].resid) == 7
    s.redo()
    assert np.isnan(s["data"].frame["x"].iloc[6]) and len(s["fit"].resid) == 6


def test_pasted_text_from_elsewhere_keeps_a_blank_last_row_too(app, session):
    sheet = _sheet(session)
    m = sheet.model
    sheet.table.setCurrentIndex(m.index(1, 0))
    assert sheet.paste("7\r\n\r\n") == []  # as Excel copies a number and a blank below it
    assert m.pending == {("a", m.label(1)): 7.0, ("a", m.label(2)): None}
    sheet.undo.undo()
    sheet.table.setCurrentIndex(m.index(1, 0))
    assert not m.pending and sheet.paste("7\n8") == [] and len(m.pending) == 2  # no line break at the end: both rows, as before
