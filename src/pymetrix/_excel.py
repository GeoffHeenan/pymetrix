"""Writing held text to Excel as text. openpyxl stores a string that starts with ``=`` as a formula, so a label
such as ``=3+4`` would open as 7; every Excel file PyMetrix writes marks its strings as text instead (and quote-
prefixed, so editing the cell in Excel keeps it text). Numbers stay numbers; data values are never changed."""

from __future__ import annotations

from typing import Any

import pandas as pd

_TRIGGERS = ("=", "+", "-", "@")  # what Excel reads as the start of a formula when the text is typed in


def text(cell: Any) -> Any:
    """``cell`` (an openpyxl cell) kept as the text it holds, when it holds a string."""
    if isinstance(cell.value, str):
        cell.data_type = "s"
        if cell.value.startswith(_TRIGGERS):
            cell.quotePrefix = True
    return cell


def put(ws: Any, row: int, column: int, value: Any) -> Any:
    """``ws.cell(row, column, value)``, a string kept as text."""
    return text(ws.cell(row, column, value))


def keep_text(book: Any) -> None:
    """Every string cell of an openpyxl workbook kept as text (none written as a formula)."""
    for ws in book.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                text(cell)


def write_frame(frame: pd.DataFrame, path: Any, **kw: Any) -> None:
    """``frame.to_excel(path, **kw)``, its strings (values, headers and index labels) kept as text."""
    kw.pop("engine", None)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, **kw)
        keep_text(writer.book)
