"""Help → Usage summary…: the counts ``pymetrix.usage`` keeps on this computer, as a table, with **Clear** and the
**Count usage** setting (kept with the app's preferences, ``QSettings("pymetrix", "desktop")``, key ``usage/count``).

Nothing is sent: the counts go only in a problem report whose **Usage summary** box the reviewer ticks.
"""

from __future__ import annotations

import contextlib
from typing import Any

from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import usage

MENU_LABEL = "Usage summary…"
MENU_TIP = ("How often you used each command, counted on this computer only (no data, names or paths); view it, clear "
            "it or switch counting off. It is never sent: it goes in a problem report only if you tick it")
SETTINGS_KEY = "usage/count"  # in QSettings("pymetrix", "desktop"): whether the app counts usage (true by default)
COLUMNS = ("Command or dialog", "Runs", "Succeeded", "Failed", "Cancelled", "Errors (by type)", "Seconds in all", "Longest")


def _settings() -> Any:
    from PySide6.QtCore import QSettings

    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop")


def saved_choice() -> bool:
    """Whether the app is to count usage (the Count usage setting; on unless switched off)."""
    try:
        value = _settings().value(SETTINGS_KEY, True)
    except Exception:  # noqa: BLE001 - a setting that cannot be read: the default
        return True
    return value not in (False, "false", "0", 0)


def save_choice(on: bool) -> None:
    with contextlib.suppress(Exception):
        settings = _settings()
        settings.setValue(SETTINGS_KEY, bool(on))
        settings.sync()


def start(app: Any = None) -> bool:
    """At the app's start: count usage unless switched off; written when the app quits as well as on the way."""
    on = usage.start_app(saved_choice())
    if on and app is not None:
        app.aboutToQuit.connect(usage.flush)
    return on


def _counts(data: dict[str, Any], key: str) -> str:
    items = sorted((data.get(key) or {}).items(), key=lambda kv: (-kv[1] if isinstance(kv[1], (int, float)) else 0, kv[0]))
    return ", ".join(f"{k} {v}" for k, v in items) or "none"


class UsageDialog(QtWidgets.QDialog):
    """The usage summary as a table, the totals beside it, Clear and Count usage."""

    def __init__(self, parent: Any = None):
        super().__init__(parent)
        self.setObjectName("usage-summary")
        self.setWindowTitle("Usage summary")
        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "How often you used each command and dialog, counted on this computer only: its ID, how often it succeeded, "
            "failed (by the error's type) or was cancelled, and how long it took. <b>No data, names of series, files or "
            "objects, formulas, paths or text are recorded, and nothing is sent.</b> It goes to the maintainers only if "
            "you tick <i>Usage summary</i> in Help → Report a problem and email that report yourself.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.totals = QtWidgets.QLabel()
        self.totals.setWordWrap(True)
        self.totals.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.totals)
        self.table = QtWidgets.QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        layout.addWidget(self.table, 1)
        self.where = QtWidgets.QLabel()
        self.where.setWordWrap(True)
        self.where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.where)

        row = QtWidgets.QHBoxLayout()
        self.count_box = QtWidgets.QCheckBox("&Count usage")
        self.count_box.setToolTip("Keep counting which commands you use, on this computer only (kept for the next start)")
        self.count_box.setChecked(usage.counting())
        self.count_box.toggled.connect(self.set_counting)
        row.addWidget(self.count_box)
        row.addStretch(1)
        self.clear_button = QtWidgets.QPushButton("C&lear")
        self.clear_button.setToolTip("Forget the counts kept so far (counting goes on if it is on)")
        self.clear_button.clicked.connect(self.clear)
        row.addWidget(self.clear_button)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self.refresh()
        self.resize(820, 520)

    def refresh(self) -> None:
        data = usage.usage_summary()
        self.summary = data
        rows = usage.usage_rows(data)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for r, values in enumerate(rows):
            for c, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem()
                if isinstance(value, (int, float)):
                    item.setData(Qt.ItemDataRole.DisplayRole, value)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                else:
                    item.setText(str(value))
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        days = (f"from {data['first_day']} to {data['last_day']}" if data.get("first_day") else "no days yet")
        plugins = ", ".join(f"{name} {'/'.join(sorted(v))}" for name, v in sorted((data.get("plugins") or {}).items())) or "none"
        self.totals.setText(
            f"<b>{data.get('sessions', 0)}</b> session{'s' if data.get('sessions', 0) != 1 else ''} counted, {days}; "
            f"interfaces: {_counts(data, 'interfaces')}; versions: {_counts(data, 'versions')}.<br>"
            f"Data frequencies: {_counts(data, 'frequencies')}. Windows opened: {_counts(data, 'views')}. "
            f"Undo, open, save: {_counts(data, 'events')}.<br>Plugins: {plugins}.")
        state = "Counting is on." if usage.counting() else "Counting is off."
        self.where.setText(f"{state} Kept in {usage.usage_file()} (Python: pymetrix.usage_summary(), "
                           "pymetrix.clear_usage(), pymetrix.count_usage(False)).")

    def set_counting(self, on: bool) -> None:
        usage.count_usage(on, interface="app")
        save_choice(on)
        self.refresh()

    def clear(self) -> None:
        usage.clear_usage()
        self.refresh()


def usage_dialog(parent: Any = None) -> UsageDialog:
    return UsageDialog(parent)


def install(window: Any, help_menu: Any) -> Any:
    """Help → Usage summary…, and ``window.usage_summary()``, which opens the dialog (one at a time)."""
    dialogs: list[UsageDialog] = []

    def show() -> UsageDialog:
        if dialogs and dialogs[0].isVisible():
            dialogs[0].refresh()
            dialogs[0].raise_()
            dialogs[0].activateWindow()
            return dialogs[0]
        dialog = usage_dialog(window)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _=0, d=dialog: d in dialogs and dialogs.remove(d))
        dialogs.insert(0, dialog)
        dialog.show()
        return dialog

    action = help_menu.addAction(MENU_LABEL)
    action.setToolTip(MENU_TIP)
    action.setStatusTip(MENU_TIP)
    action.triggered.connect(lambda: show())
    window.usage_summary = show
    return action
