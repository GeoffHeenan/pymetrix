"""Drill-down from a surveillance heatmap's cell to its series in the app: a double-click on a cell of its tables or
of its chart runs ``<name>_drill = <name>.drill(row, date)`` as a step (the row by its name, the date the cell's, or
the row's latest for a Latest table's cell) and shows the figure."""

import os

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pymetrix import Dataset  # noqa: E402
from pymetrix.commands import MakeSurveillanceHeatmap, Session  # noqa: E402
from pymetrix.figures import Figure  # noqa: E402


@pytest.fixture
def window():
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.ui.qt import main_window

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(MakeSurveillanceHeatmap("c, i, g, y", data="data", labels="c: Consumption", name="hm"))
    w = main_window(s)
    w.show()
    yield w
    s.dirty = False
    w.close()


def _view(window, name="hm"):
    window.show_object(name)
    return window.mdi.activeSubWindow().widget()


def test_a_table_cell_drills_down_to_its_series(window):
    session = window.state["session"]
    view = _view(window)
    grid = view.grids["Normalised"]
    hm = session["hm"]
    column = len(hm.values.columns) - 2
    grid.drilled(grid.model().index(0, column))  # Consumption, at the next-to-last date shown
    date = str(hm.values.columns[column])
    assert session.history[-1].ok and session.history[-1].code == f"hm_drill = hm.drill('c', date='{date}')"
    assert isinstance(session["hm_drill"], Figure) and session["hm_drill"].title == f"Consumption at {date}"
    assert window.mdi.activeSubWindow().windowTitle().startswith("hm_drill")
    latest = _view(window).grids["Latest"]
    latest.drilled(latest.model().index(1, 1))  # a Latest cell (its value): the row's latest date
    assert session.history[-1].code == f"hm_drill = hm.drill('i', date='{hm.latest.loc['i', 'date']}')"


def test_a_chart_cell_drills_down_to_its_series(window):
    from matplotlib.backend_bases import MouseEvent

    from pymetrix.ui.qt import figure_view

    session = window.state["session"]
    hm = session["hm"]
    seen = []
    page = figure_view(hm.plot(), "Graph", on_cell=lambda row, column: seen.append((row, column)))
    canvas = page.canvas
    canvas.draw()
    ax = next(a for a in canvas.figure.axes if getattr(a, "pymetrix_panel", None) == 0)
    x, y = ax.transData.transform((3, 1))  # the cell of row 1, column 3
    canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", canvas, x, y, button=1, dblclick=True))
    assert seen == [(hm._shown([hm.values.index[1]])[0], str(hm.values.columns[3]))]
    canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", canvas, x, y, button=1))  # one click
    assert len(seen) == 1
    window.drill_heatmap("hm", *seen[0])
    assert session.history[-1].code == f"hm_drill = hm.drill('{hm.values.index[1]}', date='{hm.values.columns[3]}')"


def test_only_a_surveillance_heatmap_drills(window, monkeypatch):
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a, **k: said.append(a[1:]))
    session = window.state["session"]
    view = _view(window, "data")
    assert not any(hasattr(g, "drilled") for g in getattr(view, "grids", {}).values())
    steps = len(session.history)
    window.drill_heatmap("hm", "no such row", None)  # refused, said, and nothing recorded
    assert len(session.history) == steps
    assert said and said[0][0] == "Could not drill down to the series" and "no row 'no such row'" in said[0][1]
