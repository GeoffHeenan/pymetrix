"""A palette query and a fresh equation must not silently remove a result."""

import os

import pytest

from pymetrix.commands import FitEquation, LoadExample, Session
from pymetrix.ui.palette import rank

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def fitted(app):
    s = Session()
    s.run(LoadExample())
    s.run(FitEquation("c ~ y"))
    return s


def test_only_explicit_history_queries_can_undo_or_redo(fitted):
    from pymetrix.ui.qt import main_window

    window = main_window(fitted)
    try:
        for verb, action in (("Undo", window.undo_action), ("Redo", window.redo_action)):
            entries = window.palette_entries()
            assert "c ~ y" in action.text()
            for query in ("", "edit", verb[:2], "c ~ y", "equation ols", "fit data", "ols"):
                assert not any(e.title.startswith(f"Edit → {verb}") for e in rank(entries, query))
            hit = rank(entries, verb.lower())[0]
            assert hit.title == f"Edit → {verb}"
            assert rank(entries, f"edit {verb}")[0].title == hit.title
            hit.run()
            assert ("fit" in window.state["session"].objects) == (verb == "Redo")
    finally:
        window.state["session"].dirty = False
        window.close()


def _submit(dialog):
    box = dialog.findChild(QtWidgets.QDialogButtonBox)
    button = box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
    assert button.isEnabled()
    button.click()


def test_new_equations_keep_the_default_and_skip_taken_names(fitted):
    from pymetrix.ui.qt import command_dialog

    assert command_dialog(FitEquation, Session()).editors["name"].get() == "fit"
    first = fitted["fit"]
    dialog = command_dialog(FitEquation, fitted)
    assert dialog.editors["name"].get() == "fit2"
    dialog.editors["formula"].set("c ~ y + c[-1]")
    assert dialog.code_text().startswith("fit2 = ")
    _submit(dialog)
    assert fitted["fit"] is first and fitted["fit2"] is dialog.result_value
    assert command_dialog(FitEquation, fitted).editors["name"].get() == "fit3"
    assert "fit2 = Equation" in fitted.script()


def test_collision_requires_confirmation_and_cancel_preserves_history(fitted, monkeypatch):
    from pymetrix.ui.qt import command_dialog

    first = fitted["fit"]
    dialog = command_dialog(FitEquation, fitted, initial=FitEquation("c ~ y + c[-1]"))
    assert dialog.editors["name"].get() == "fit"
    choices = QtWidgets.QMessageBox.StandardButton
    answers = iter((choices.Cancel, choices.Yes))
    questions = []

    def confirm(parent, title, text, buttons, default):
        questions.append((text, default))
        return next(answers)

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", confirm)
    _submit(dialog)
    assert questions and "fit" in questions[0][0] and questions[0][1] == choices.Cancel
    assert fitted["fit"] is first and len(fitted.history) == 2
    assert not dialog.result()
    _submit(dialog)
    assert len(questions) == 2 and fitted["fit"] is not first and len(fitted.history) == 3
    fitted.undo()
    assert fitted["fit"] is first

def test_typed_collision_in_a_new_dialog_can_be_renamed_in_place(fitted, monkeypatch):
    from pymetrix.ui.qt import command_dialog

    original = fitted["fit"]
    dialog = command_dialog(FitEquation, fitted)
    dialog.editors["formula"].set("c ~ y + c[-1]")
    dialog.editors["name"].set("fit")
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", lambda *args: QtWidgets.QMessageBox.StandardButton.Cancel)
    _submit(dialog)
    assert dialog.editors["name"].widget.selectedText() == "fit"
    assert fitted["fit"] is original and len(fitted.history) == 2
    dialog.editors["name"].set("alternative")
    _submit(dialog)
    assert fitted["fit"] is original and fitted["alternative"] is dialog.result_value
