"""The editor's completion and help work when Jedi's cache folder cannot be written (a read-only home folder, a
sandbox): Jedi failed on every request, which the editor showed as no completions at all. Found by an independent
QA run whose default cache path was read-only (December 2026)."""

import pytest

pytest.importorskip("jedi")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")


@pytest.fixture
def unwritable_cache(tmp_path, monkeypatch):
    import jedi.settings

    import pymetrix.ui.editor_qt as editor_qt

    blocker = tmp_path / "not-a-folder"
    blocker.write_text("a file where the cache folder would be")
    monkeypatch.setattr(jedi.settings, "cache_directory", str(blocker / "jedi"))  # cannot be created or written
    monkeypatch.setattr(editor_qt, "_JEDI_CACHE_CHECKED", False, raising=False)
    return blocker


def test_completion_works_with_an_unwritable_cache(unwritable_cache):
    import jedi.settings

    from pymetrix.ui.editor_qt import CodeEditor

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    editor = CodeEditor()
    editor.namespace = lambda: {"items": {"a": 1}}
    editor.setPlainText("import json\njson.")
    cursor = editor.textCursor()
    cursor.movePosition(cursor.MoveOperation.End)
    editor.setTextCursor(cursor)
    assert "dumps" in editor.completions()
    assert not str(jedi.settings.cache_directory).startswith(str(unwritable_cache))  # moved to a temporary folder
