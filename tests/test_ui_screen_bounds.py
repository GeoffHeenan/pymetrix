"""Regression checks for command expansion and stacked forecast charts on scaled laptops."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QRect, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def settle(app):
    # The advanced section adjusts its size after two passes through the event loop.
    for _ in range(10):
        app.processEvents()


@pytest.mark.parametrize("section", ["code", "help"])
def test_expanding_an_open_equation_keeps_the_frame_and_buttons_on_screen(app, monkeypatch, section):
    from pymetrix import Dataset
    from pymetrix.commands import FitEquation, Session
    from pymetrix.ui import fit
    from pymetrix.ui.qt import command_dialog

    # A non-zero origin catches clamping against screen size instead of the available rectangle.
    area = QRect(23, 31, 911, 512)
    monkeypatch.setattr(fit, "_available", lambda widget: area)
    session = Session()
    session.objects["data"] = Dataset.example("sample_macro")
    dialog = command_dialog(FitEquation, session)
    advanced, code = dialog.advanced_toggle, dialog.code_toggle
    was_advanced, was_code = advanced.isChecked(), code.isChecked()
    try:
        advanced.setChecked(False)
        code.setChecked(False)
        dialog.show()
        settle(app)
        buttons = {b.text().replace("&", ""): b for b in dialog.findChildren(QtWidgets.QPushButton)}
        dialog.move(area.left() + 175, area.top() + 25)
        for control in ([advanced, code] if section == "code" else [buttons["Help"]]):
            QTest.mouseClick(control, Qt.LeftButton)
            settle(app)
        if section == "code":
            assert advanced.isChecked() and dialog.code_box.isVisible()
            assert dialog.form_scroll.verticalScrollBar().isVisible()
        else:
            assert dialog.help_pane.isVisible()
            assert dialog.form_scroll.width() >= 320
        assert area.contains(dialog.frameGeometry()), dialog.frameGeometry()
        for text in ("OK", "Cancel", "Help"):
            button = buttons[text]
            assert button.isVisible()
            assert area.contains(QRect(button.mapToGlobal(button.rect().topLeft()), button.size()))
    finally:
        dialog.close()
        advanced.setChecked(was_advanced)
        code.setChecked(was_code)
        dialog.deleteLater()


def test_forecast_panels_remain_readable_in_a_short_workspace(app):
    from pymetrix import demo
    from pymetrix.ui.qt import figure_view

    figure = demo("forecast_round").objects["outlook"]
    page = figure_view(figure)
    try:
        page.resize(540, 310)
        page.show()
        settle(app)
        canvas = page.canvas
        canvas.draw()
        renderer = canvas.get_renderer()
        chart = canvas.figure
        assert len(chart.axes) == 3
        for ax in chart.axes:
            assert ax.bbox.height / canvas.devicePixelRatioF() >= 60
            lo, hi = sorted(ax.get_ylim())
            ticks = [t.get_window_extent(renderer) for t in ax.get_yticklabels()
                     if t.get_visible() and t.get_text() and lo <= t.get_position()[1] <= hi]
            assert not any(a.overlaps(b) for a, b in zip(ticks, ticks[1:]))
        for text in chart.texts:
            box = text.get_window_extent(renderer)
            assert box.x0 >= 0 and box.x1 <= chart.bbox.width
        assert page.scroll.verticalScrollBar().isVisible()
    finally:
        page.close()
        page.deleteLater()
