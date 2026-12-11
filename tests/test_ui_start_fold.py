"""The Start window puts the ways to start and the tour's first task above the fold on a small, scaled screen
(1366×768 at 125%: 1093×614), with how the window works folded."""

import os

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRect  # noqa: E402

from pymetrix.commands import Session  # noqa: E402


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _settle(app, sub):
    """Until the Start window has its place: it is fitted to the workspace on a later turn of the event loop (after
    the window's resize reaches the workspace), so a busy machine can need more turns than an idle one."""
    import time

    last, steady = None, 0
    for _ in range(200):
        app.processEvents()
        now = (sub.geometry().getRect(), sub.widget().viewport().size().toTuple())
        steady = steady + 1 if now == last else 0
        if steady >= 4:
            return
        last = now
        time.sleep(0.005)


def test_the_start_window_shows_the_first_task_above_the_fold_on_a_scaled_laptop(app, first_run):
    """As a first run opens on that screen (first_run, tests/conftest.py): with the panels' sizes restored from a larger
    window closed earlier in the same test process, the workspace was shorter and the first demo below the fold. The
    project actions and the tour's chooser and first task's title are in view."""
    from pymetrix.ui.qt import main_window

    window = main_window(Session())
    try:
        window.resize(1093, 614)  # 1366×768 at 125%
        window.show()
        sub = window.start_page
        _settle(app, sub)
        scroll = sub.widget()
        view = scroll.viewport().rect()
        tour = sub.welcome
        header = [b for b in sub.buttons.values() if sub.header.isAncestorOf(b)]  # not More ways to start's
        for widget in (*header, *tour.tasks, tour.title):  # the project actions, the tasks and the first task's title
            corner = widget.mapTo(scroll.viewport(), widget.rect().topLeft())
            assert view.contains(QRect(corner, widget.size())), widget.text()
        assert not sub.about_text.isVisible() and "workspace" in sub.about_text.text()  # how the window works, folded
        sub.about.click()
        assert sub.about_text.isVisibleTo(sub)
    finally:
        window.close()
