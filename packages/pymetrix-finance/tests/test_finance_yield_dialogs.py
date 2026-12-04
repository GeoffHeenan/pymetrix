"""The yield-curve dialogs keep each series with its maturity: the series and maturities are rows of pairs, so reopening
a saved step and accepting it without edits gives the same call and fit, moving a row moves its maturity with it, and
a step saved with separate lists of series and maturities is paired in the order it was saved. Svensson's second decay
can be estimated or fixed on its own. The weights of Risk contributions and Black-Litterman keep the assets' order."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from pymetrix import Dataset  # noqa: E402
from pymetrix.commands import Session, load_project, save_project  # noqa: E402
from pymetrix.commands.registry import COMMANDS, from_json  # noqa: E402
from pymetrix.plugins import load  # noqa: E402
from pymetrix.ui import ordered_fields  # noqa: E402
from pymetrix.ui.qt import command_dialog  # noqa: E402
from pymetrix_finance import yield_curve  # noqa: E402
from pymetrix_finance.yields import loadings  # noqa: E402

NAMES = ["a", "b", "c", "d", "e", "f"]
MATURITIES = [0.25, 1, 2, 5, 10, 20]


@pytest.fixture(scope="module")
def app():
    load("commands")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(app):
    opened = []

    def open_form(command, session):
        form = command_dialog(type(command), session, initial=command)
        opened.append(form)
        return form

    yield open_form
    for form in opened:
        form.close()
        form.deleteLater()
    app.processEvents()


def _values(form):
    return {name: editor.get() for name, editor in form.editors.items()}


def _session():
    """The audit's fixture: Svensson curves with decays 0.7 and 0.18, two periods."""
    factors = np.array([[3.0, -0.5, 1.0, 0.6], [3.4, -0.7, 0.5, 1.0]])
    yields = factors @ loadings(np.array(MATURITIES), 0.7, 0.18).T
    data = Dataset.from_frame(pd.DataFrame(yields, columns=NAMES, index=pd.period_range("2025-01", periods=2, freq="M")))
    session = Session()
    session.objects["data"] = data
    return session


def _reversed_rows():
    return "; ".join(f"{n}: {m}" for n, m in zip(reversed(NAMES), reversed(MATURITIES)))


def test_reopening_a_saved_curve_gives_the_same_call_and_fit(dialog, tmp_path):
    cls = COMMANDS["FitYieldCurve"].cls
    session = _session()
    step = cls(_reversed_rows(), model="svensson", lam=0.7)  # longest maturity first: not the dataset's order
    expected = yield_curve(session["data"], list(reversed(NAMES)), list(reversed(MATURITIES)), model="svensson", lam=0.7)
    session.run(step)
    session = load_project(save_project(session, tmp_path / "yield.pymx"), trust=False)
    pd.testing.assert_frame_equal(session["curve"].factors, expected.factors)
    form = dialog(session.history[-1].command, session)
    assert ordered_fields.rows(form.editors["yields"]) == [[n, str(m)] for n, m in zip(reversed(NAMES), reversed(MATURITIES))]
    again = cls(**_values(form))
    assert again.to_call().to_code() == step.to_call().to_code()
    assert "['f', 'e', 'd', 'c', 'b', 'a'], [20.0, 10.0, 5.0, 2.0, 1.0, 0.25]" in form.code_text()
    got = again.to_call().run(session)
    pd.testing.assert_frame_equal(got.factors, expected.factors)
    assert got.lam2 == pytest.approx(expected.lam2) == pytest.approx(0.18, abs=1e-4)


def test_moving_a_row_keeps_its_maturity(dialog):
    cls = COMMANDS["FitYieldCurve"].cls
    session = _session()
    form = dialog(cls(_reversed_rows(), model="svensson", lam=0.7), session)
    editor = form.editors["yields"]
    editor.widget.setCurrentCell(0, 0)
    editor.row_down.click()  # f (20 years) after e (10 years)
    assert editor.get().startswith("e: 10; f: 20; d: 5")
    for _ in range(5):  # sorted shortest first, a row at a time
        rows = ordered_fields.rows(editor)
        for k in range(len(rows) - 1):
            if float(rows[k][1]) > float(rows[k + 1][1]):
                editor.widget.setCurrentCell(k, 0)
                editor.row_down.click()
                rows = ordered_fields.rows(editor)
    assert editor.get() == "; ".join(f"{n}: {m}" for n, m in zip(NAMES, MATURITIES))
    expected = yield_curve(session["data"], NAMES, MATURITIES, model="svensson", lam=0.7)
    got = cls(**_values(form)).to_call().run(session)
    pd.testing.assert_frame_equal(got.factors, expected.factors)
    editor.widget.setCurrentCell(5, 0)
    editor.remove_row.click()
    editor.add_row.click()
    rows = ordered_fields.rows(editor)
    assert len(rows) == 6 and rows[-1] == ["", ""] and "f:" not in editor.get()  # an empty row is left out


def test_series_cells_offer_the_datasets_series(dialog):
    cls = COMMANDS["FitYieldCurve"].cls
    session = _session()
    form = dialog(cls("a: 0.25"), session)
    box = form.editors["yields"].widget.cellWidget(0, 0)
    assert [box.itemText(i) for i in range(box.count())] == NAMES and box.currentText() == "a"


def _legacy(cid, fields):
    """A step as saved before schema 2: separate lists of series and maturities."""
    return from_json({"kind": "command", "id": cid, "version": 1, "fields": fields})


def test_a_step_saved_with_two_lists_is_paired_in_its_saved_order(dialog):
    cls = COMMANDS["FitYieldCurve"].cls
    session = _session()
    series, maturities = ", ".join(reversed(NAMES)), ", ".join(map(str, reversed(MATURITIES)))
    old = _legacy("finance:fit_yield_curve", {"series": series, "maturities": maturities, "data": "data",
                                              "model": "svensson", "lam": 0.7, "name": "curve"})
    assert old.yields == "f: 20; e: 10; d: 5; c: 2; b: 1; a: 0.25"  # zipped as saved, never re-sorted
    expected = yield_curve(session["data"], list(reversed(NAMES)), list(reversed(MATURITIES)), model="svensson", lam=0.7)
    session.run(old)
    pd.testing.assert_frame_equal(session["curve"].factors, expected.factors)
    assert session.history[-1].code == ("curve = yield_curve(data, ['f', 'e', 'd', 'c', 'b', 'a'], "
                                        "[20.0, 10.0, 5.0, 2.0, 1.0, 0.25], model='svensson', lam=0.7)")
    form = dialog(old, session)
    assert cls(**_values(form)) == old
    short = _legacy("finance:fit_yield_curve", {"series": "a, b", "maturities": "0.25", "data": "data"})
    with pytest.raises(Exception, match="must be a number of years"):  # a list longer than the other: reported
        short.to_call()


def test_a_saved_project_of_schema_1_replays_as_it_ran(tmp_path):
    import json
    import zipfile

    cls = COMMANDS["FitYieldCurve"].cls
    session = _session()
    session.run(cls(_reversed_rows(), model="svensson", lam=0.7))
    path = save_project(session, tmp_path / "now.pymx")
    old_path = tmp_path / "old.pymx"
    rewritten = []
    with zipfile.ZipFile(path) as source, zipfile.ZipFile(old_path, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            if item.filename.endswith(".json"):
                tree = json.loads(data.decode())
                if _rewrite(tree):
                    rewritten.append(item.filename)
                    data = json.dumps(tree).encode()
            target.writestr(item, data)
    assert rewritten  # the step is in the project as schema 1 now
    replayed = load_project(old_path, trust=False)
    step = replayed.history[-1].command
    assert step.yields == _reversed_rows()
    expected = yield_curve(replayed["data"], list(reversed(NAMES)), list(reversed(MATURITIES)), model="svensson", lam=0.7)
    pd.testing.assert_frame_equal(replayed["curve"].factors, expected.factors)


def _rewrite(node) -> int:
    """Turn every saved FitYieldCurve step in a project's JSON back into schema 1; how many there were."""
    done = 0
    if isinstance(node, dict):
        if node.get("id") == "finance:fit_yield_curve" and "fields" in node:
            fields = node["fields"]
            rows = [r.split(":") for r in fields.pop("yields").split(";")]
            fields["series"] = ", ".join(r[0].strip() for r in rows)
            fields["maturities"] = ", ".join(r[1].strip() for r in rows)
            for key in ("second_decay", "lam2"):
                fields.pop(key, None)
            node["version"] = 1
            done += 1
        for value in node.values():
            done += _rewrite(value)
    elif isinstance(node, list):
        for value in node:
            done += _rewrite(value)
    return done


def test_svensson_second_decay_is_estimated_or_fixed(dialog):
    cls = COMMANDS["FitYieldCurve"].cls
    session = _session()
    rows = "; ".join(f"{n}: {m}" for n, m in zip(NAMES, MATURITIES))
    form = dialog(cls(rows, model="svensson", lam=0.7), session)
    form.show_advanced(True)
    assert form.in_advanced("second_decay") and form.row_visible("second_decay") and not form.row_visible("lam2")
    assert "lam2=" not in form.code_text()
    form.editors["second_decay"].set("fix")
    form.editors["lam2"].set(0.32)
    assert form.row_visible("lam2") and "lam2=0.32" in form.code_text()
    step = cls(**_values(form))
    session.run(step)
    direct = yield_curve(session["data"], NAMES, MATURITIES, model="svensson", lam=0.7, lam2=0.32)
    assert session["curve"].lam2 == direct.lam2 == 0.32
    pd.testing.assert_frame_equal(session["curve"].factors, direct.factors)
    estimated = cls(rows, model="svensson")  # both decays estimated, or the first fixed and the second estimated
    assert "lam2" not in estimated.to_call().to_code()
    only_second = cls(rows, model="svensson", second_decay="fix", lam2=0.18)
    session.run(only_second)
    assert session["curve"].lam2 == 0.18 and session["curve"].lam == pytest.approx(0.7, abs=1e-4)
    form.editors["model"].set("nelson_siegel")  # Nelson-Siegel has no second decay: neither control shows
    assert not form.row_visible("second_decay") and not form.row_visible("lam2")
    assert "lam2" not in cls(**_values(form)).to_call().to_code()
    reopened = dialog(step, session)
    assert cls(**_values(reopened)) == step


def test_dynamic_nelson_siegel_saved_with_two_lists():
    old = _legacy("finance:fit_dynamic_nelson_siegel", {"series": "y10, y1, y3m", "maturities": "10; 1; 0.25", "data": "data"})
    assert old.yields == "y10: 10; y1: 1; y3m: 0.25"
    call = old.to_call()
    assert call.arguments["series"] == ["y10", "y1", "y3m"] and call.arguments["maturities"] == [10.0, 1.0, 0.25]


def test_black_litterman_assets_keep_the_weights_order(dialog):
    cls = COMMANDS["BlackLitterman"].cls
    rng = np.random.default_rng(5)
    index = pd.period_range("2015-01", periods=120, freq="M")
    data = Dataset.from_frame(pd.DataFrame(rng.normal(0.005, [0.02, 0.04, 0.06], (120, 3)), columns=["a", "b", "c"], index=index))
    session = Session()
    session.objects["data"] = data
    step = cls("c, a, b", "c - a = 0.002", market_weights="0.5, 0.3, 0.2")
    session.run(step)
    form = dialog(session.history[-1].command, session)
    assert form.editors["assets"].get() == "c, a, b"
    assert cls(**_values(form)) == step
