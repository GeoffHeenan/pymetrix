"""Form fields whose order means something: tick lists that keep the order of their picks (``Widget(ordered=True)``)
and tables of rows ("table" fields, such as a yield curve's series and maturities, paired row by row).

A tick list otherwise lists its picks in the dataset's order, which is right where the order is of no consequence
(regressors, controls) but not for a VAR's recursive ordering, weights given in the assets' order, or maturities given
in the yields' order: reopening a step re-sorted its picks, and accepting the form changed the step. Here the picks
come first, in their saved (or ticked) order, with Move up and Move down; a table keeps its rows in order and each
row's cells together.
"""

from __future__ import annotations

from typing import Any

from ..forms import table_rows, table_text


# -- tick lists that keep their order -------------------------------------------------------------------------------

def arranged(picked: Any, options: list[str], keep_missing: bool) -> list[str]:
    """The list's names: the picks first, in their order (those not among ``options`` too when ``keep_missing``), then
    the other options in theirs."""
    chosen = [p for p in picked if p in options or keep_missing]
    taken = set(chosen)
    return [*chosen, *(o for o in options if o not in taken)]


def order_tools(editor: Any, Qt: Any) -> None:
    """Move up and Move down under an ordered tick list, for its ticked entries (which stay at the top)."""
    outer = Qt.QWidget()
    box = Qt.QVBoxLayout(outer)
    box.setContentsMargins(0, 0, 0, 0)
    box.addWidget(editor.outer)
    row = Qt.QHBoxLayout()
    editor.move_up = Qt.QPushButton("Move up")
    editor.move_down = Qt.QPushButton("Move down")
    for button, step in ((editor.move_up, -1), (editor.move_down, 1)):
        button.setToolTip("the order of the ticked entries is the order used")
        button.clicked.connect(lambda *_, s=step: move(editor, s))
        row.addWidget(button)
    note = Qt.QLabel("in this order")
    from . import theme

    note.setStyleSheet(theme.muted_css())
    row.addWidget(note)
    row.addStretch()
    box.addLayout(row)
    editor.outer = outer


def move(editor: Any, step: int) -> None:
    """Move the current ticked entry one place up (-1) or down (1) among the ticked ones."""
    w = editor.widget
    checked = editor.Qt_checked()
    row = w.currentRow()
    ticked = [i for i in range(w.count()) if w.item(i).checkState() == checked]
    if row not in ticked or row + step not in ticked:
        return
    names = [w.item(i).text() for i in range(w.count())]
    names[row], names[row + step] = names[row + step], names[row]
    picks = [names[i] for i in ticked]
    editor.picked = dict.fromkeys(picks)
    fill(editor, names)
    w.setCurrentRow(row + step)
    editor.ticked()


def fill(editor: Any, names: list[str]) -> None:
    """The list's items, ticked as ``editor.picked`` says, without a change signal per item."""
    from PySide6.QtCore import Qt as QtNS

    w = editor.widget
    w.blockSignals(True)
    w.clear()
    for name in names:
        item = editor.Qt.QListWidgetItem(name)
        item.setFlags(item.flags() | QtNS.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(QtNS.CheckState.Checked if name in editor.picked else QtNS.CheckState.Unchecked)
        w.addItem(item)
    w.blockSignals(False)


# -- tables: rows of paired cells ---------------------------------------------------------------------------------------

def _columns(spec: Any) -> list[tuple[str, Any, Any]]:
    return [(c[0], c[1] if len(c) > 1 else "text", c[2] if len(c) > 2 else "") for c in spec.columns]


def build_table(editor: Any, Qt: Any) -> None:
    """A "table" field: a row per entry, its cells side by side, with Add row, Remove row, Move up and Move down."""
    spec = editor.spec
    columns = _columns(spec)
    editor.table_options = []
    editor.table_handlers = []
    table = Qt.QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels([c[0] for c in columns])
    table.horizontalHeader().setStretchLastSection(True)
    table.verticalHeader().setVisible(True)
    table.setSelectionBehavior(Qt.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(Qt.QAbstractItemView.SelectionMode.SingleSelection)
    table.setMinimumHeight(140)
    table.itemChanged.connect(lambda *_: changed(editor))
    editor.widget = table
    outer = Qt.QWidget()
    box = Qt.QVBoxLayout(outer)
    box.setContentsMargins(0, 0, 0, 0)
    box.addWidget(table)
    row = Qt.QHBoxLayout()
    editor.add_row = Qt.QPushButton("Add row")
    editor.remove_row = Qt.QPushButton("Remove row")
    editor.row_up = Qt.QPushButton("Move up")
    editor.row_down = Qt.QPushButton("Move down")
    editor.add_row.clicked.connect(lambda *_: _edit(editor, "add"))
    editor.remove_row.clicked.connect(lambda *_: _edit(editor, "remove"))
    editor.row_up.clicked.connect(lambda *_: _edit(editor, -1))
    editor.row_down.clicked.connect(lambda *_: _edit(editor, 1))
    for button in (editor.add_row, editor.remove_row, editor.row_up, editor.row_down):
        row.addWidget(button)
    row.addStretch()
    box.addLayout(row)
    editor.table_outer = outer
    set_table(editor, spec.default)


def rows(editor: Any) -> list[list[str]]:
    """The table's cells as text, row by row (empty rows too)."""
    table = editor.widget
    out = []
    for r in range(table.rowCount()):
        cells = []
        for c, (_, kind, _) in enumerate(_columns(editor.spec)):
            widget = table.cellWidget(r, c)
            if widget is not None:
                cells.append(str(widget.currentData() if isinstance(kind, tuple) else widget.currentText()).strip())
            else:
                item = table.item(r, c)
                cells.append(item.text().strip() if item is not None else "")
        out.append(cells)
    return out


def get_table(editor: Any) -> str:
    """The field's value: the rows with a first cell, in order (``pymetrix.forms.table_text``)."""
    return table_text(r for r in rows(editor) if r and r[0])


def set_table(editor: Any, value: Any) -> None:
    fill_table(editor, table_rows(value, len(editor.spec.columns)))
    changed(editor)  # as typing would: the form follows (OK's hold, the code)


def fill_table(editor: Any, cells: list[list[str]]) -> None:
    Qt = editor.Qt
    table = editor.widget
    columns = _columns(editor.spec)
    table.blockSignals(True)
    table.setRowCount(0)
    for r, values in enumerate(cells):
        table.insertRow(r)
        for c, (label, kind, default) in enumerate(columns):
            text = values[c] if c < len(values) else ""
            if kind == "series" or isinstance(kind, tuple):
                box = Qt.QComboBox()
                if kind == "series":
                    box.setEditable(True)
                    box.setInsertPolicy(Qt.QComboBox.InsertPolicy.NoInsert)
                    box.addItems(editor.table_options)
                    box.setCurrentText(text)
                    box.currentTextChanged.connect(lambda *_: changed(editor))
                else:
                    for choice in kind:  # a value, or (value, the words shown)
                        value, words = choice if isinstance(choice, tuple) else (choice, str(choice).replace("_", " ").capitalize())
                        box.addItem(words, value)
                    index = box.findData(text or default)
                    box.setCurrentIndex(max(0, index))
                    box.currentIndexChanged.connect(lambda *_: changed(editor))
                box.setToolTip(label)
                table.setCellWidget(r, c, box)
            else:
                table.setItem(r, c, Qt.QTableWidgetItem(text))
    table.blockSignals(False)


def table_series(editor: Any, options: list[str]) -> None:
    """The series the table's series cells offer (a series saved that is not among them stays as typed)."""
    editor.table_options = list(options)
    table = editor.widget
    for r in range(table.rowCount()):
        for c, (_, kind, _) in enumerate(_columns(editor.spec)):
            box = table.cellWidget(r, c)
            if kind != "series" or box is None or [box.itemText(i) for i in range(box.count())] == editor.table_options:
                continue  # the same list: left as it is, a name being typed too
            current = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(options)
            box.setCurrentText(current)
            box.blockSignals(False)


def changed(editor: Any) -> None:
    for handler in list(editor.table_handlers):
        handler()


def _edit(editor: Any, what: Any) -> None:
    table = editor.widget
    cells = rows(editor)
    row = table.currentRow()
    if what == "add":
        cells.append([str(c[2]) for c in _columns(editor.spec)])
        target = len(cells) - 1
    elif what == "remove":
        if not 0 <= row < len(cells):
            return
        del cells[row]
        target = min(row, len(cells) - 1)
    else:
        if not 0 <= row < len(cells) or not 0 <= row + what < len(cells):
            return
        cells[row], cells[row + what] = cells[row + what], cells[row]
        target = row + what
    fill_table(editor, cells)
    if target >= 0:
        table.setCurrentCell(target, 0)
    changed(editor)
