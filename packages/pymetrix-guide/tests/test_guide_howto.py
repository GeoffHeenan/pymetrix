"""The task pages as walkthroughs in the Guide panel: every page that is one builds (its steps' dialogs from their
settings, its checks in the grammar), the others are the listed skips; the panel lists them under "How do I";
Walk me through this opens one; and two run end to end through Show me, each step ticking, with the same history as
the How do I test's run of the page's steps (tests/test_how_do_i.py), as each runs the same table."""

import os
import warnings

import pytest

QtWidgets = pytest.importorskip("PySide6.QtWidgets")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pymetrix_guide import build_command, register, walkthroughs
from pymetrix_guide.app import create_panel
from pymetrix_guide.casestudy import CaseStudyError
from pymetrix_guide.howto import COURSE, TOPIC, skipped
from PySide6.QtCore import Qt

from pymetrix import howto
from pymetrix.commands import Session
from pymetrix.extension import AppInterface
from pymetrix.howto import steps
from pymetrix.plugins import load

register()
load("commands")  # the plugins' dialogs, as the app loads them: pymetrix-macro's DSGE ones among them


def _needs_macro() -> set[str]:
    """The walkthroughs' pages with a step in a dialog of the pymetrix-macro plugin (the DSGE layer), where the plugin
    is not installed (the installed-wheel job): the panel lists each with its problem, naming the plugin. None where
    it is installed, or with a pymetrix from before the plugin (the plugin-floors job)."""
    import importlib.util

    try:
        from pymetrix import _macro
    except ImportError:
        return set()
    from pymetrix.plugins import is_disabled

    if importlib.util.find_spec("pymetrix_macro") is not None and not is_disabled("pymetrix-macro"):
        return set()

    def dialog(name: str) -> str:  # a step's dialog: its own, or a raw step's ("@model_editor": Model editor…)
        raw = steps.RAW.get(name)
        return name if raw is None else raw.command or ""

    return {stem for stem, rows in steps.STEPS.items() if any(dialog(n) in _macro.DIALOG_NAMES for n, _, _ in rows)}


NEEDS_MACRO = _needs_macro()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """The pages' files go to a home of the test's own, and the steps write (a store, a report) in its folder."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path / "home"


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _panel(session):
    def run(cmd):
        result = session.run(cmd)
        interface._changed()
        return result

    messages, opened = [], []
    interface = AppInterface(lambda: session, lambda: None, lambda cls, initial: opened.append((cls, initial)), run,
                             messages.append)
    panel = create_panel(interface)
    panel.messages, panel.opened = messages, opened
    return panel


def _ticks(panel):
    return [panel.steps.item(i).checkState() == Qt.CheckState.Checked for i in range(panel.steps.count())]


def test_every_task_page_is_a_walkthrough_or_a_listed_skip():
    studies = {s.meta[TOPIC]: s for s in walkthroughs()}
    pages = howto.pages()
    assert set(studies) | {p.id for p in pages if p.title in skipped()} == {p.id for p in pages}
    assert sorted(skipped()) == sorted(p.title for p in pages if p.path.stem in steps.SKIPPED)
    assert len(studies) == len(pages) - len(steps.SKIPPED) >= 18  # 18 in pymetrix 0.1.0a24, 19 since
    for p in pages:
        if p.id not in studies:
            continue
        study = studies[p.id]
        if p.path.stem in NEEDS_MACRO:  # its DSGE dialogs are missing: the walkthrough's problem names the plugin,
            from pymetrix._macro import DIALOG_NAMES  # or the step's dialog is not there to open

            if study.problems:
                assert len(study.problems) == 1 and "pymetrix-macro plugin" in study.problems[0], (p.id, study.problems)
            dsge = [st for st in study.steps if st.command in DIALOG_NAMES]
            assert study.problems or dsge, p.id
            for st in dsge:
                with pytest.raises(CaseStudyError, match=f"no dialog '{st.command}'"):
                    build_command(st.command, st.settings)
            continue
        assert study.problems == () and study.course == COURSE and study.title == p.title, p.id
        assert [i.title for i in study.intro] == ["What you will do", "Before you start"]
        assert study.closing.startswith("## Check the result") and study.steps
        for st in study.steps:
            if st.command:
                build_command(st.command, st.settings)  # the dialog builds from the settings, as Open… and Show me do
                assert st.check is not None, (p.id, st.title)
            assert st.text, (p.id, st.title)
        # every command of the page's steps in the app is a step of the walkthrough, in order
        dialogs = []
        for n, _, _ in steps.STEPS[p.path.stem]:
            raw = steps.RAW.get(n)
            dialogs += [n] if raw is None else [raw.command] if raw.command else ["RunCode"] * len(raw.code())
        assert [st.command for st in study.steps if st.command] == dialogs, p.id


def test_the_walkthroughs_take_the_pages_words():
    study = next(s for s in walkthroughs() if s.meta[TOPIC] == "howto-estimate-and-test-an-equation")
    assert [s.title for s in study.steps][:2] == ["Load example data: data", "Equation: fit"]
    fit = study.steps[1]
    assert fit.command == "FitEquation" and fit.settings == {"formula": "dlog(c) ~ dlog(y) + dlog(c)[-1]", "method": "OLS", "name": "fit"}
    assert fit.check.text == "object fit exists"
    assert study.steps[2].command == "" and "choose Diagnostics" in study.steps[2].text  # a step that reads the result
    ecm = study.steps[4]
    assert ecm.why.startswith("Breusch-Godfrey rejects") and "error-correction" in ecm.look
    assert "Sample line" in ecm.look  # the page's Check the result, on what the step made
    assert study.summary.startswith("Fit one equation")
    nowcast = next(s for s in walkthroughs() if s.meta[TOPIC] == "howto-nowcast-gdp")
    typed = [s for s in nowcast.steps if s.command == "RunCode"]
    assert [s.settings["code"] for s in typed] == ["april = dfm.update(data, apr)", 'news = april.news(dfm, "gy")']
    iris = next(s for s in walkthroughs() if s.meta[TOPIC] == "howto-bring-in-an-iris-or-dynare-model")
    if "bring-in-an-iris-or-dynare-model" in NEEDS_MACRO:
        pytest.skip("its dialogs are the pymetrix-macro plugin's, not installed here")
    assert [p.name for p, _ in iris.files] == ["nk.model", "nk.mod"]


def test_the_panel_lists_them_under_how_do_i_and_walk_me_through_opens_one(app):
    panel = _panel(Session())
    rows = [panel.choice.itemText(i) for i in range(panel.choice.count())]
    head = rows.index(COURSE)
    assert not panel.choice.model().item(head).isEnabled()  # a heading, not a choice
    assert rows[head + 1:head + 4] == [p.title + (" (with problems)" if p.path.stem in NEEDS_MACRO else "")
                                       for p in steps.walkthrough_pages()[:3]]
    assert "Lab 3, guided. A quarterly forecast round · introductory" in rows[:head]
    assert panel.walk_through("howto-estimate-a-var")
    title = next(p.title for p in steps.walkthrough_pages() if p.id == "howto-estimate-a-var")
    assert panel.study.title == title and panel.choice.currentText() == title
    assert (panel.page, panel.index) == (0, 0) and panel.text.toPlainText().startswith("What you will do")
    assert not panel.walk_through("howto-load-data-with-browse-series") and not panel.walk_through("no-such-page")


def _show_all(panel):
    """Next through the introduction, then Show me on each step that has one; the ticks after each."""
    while panel.page is not None:
        panel.next_button.click()
    for i, st in enumerate(panel.study.steps):
        panel.go(i)
        if st.command:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                panel.show_button.click()
            assert "did not run" not in panel.check_label.text(), (st.title, panel.messages)
        if st.check is not None:
            assert _ticks(panel)[i], (st.title, panel.check_label.text())
            assert panel.check_label.text().startswith("✓ Done")


def _history_of_the_steps(stem, folder):
    """The How do I test's run: each of the page's steps as its command (or its typed code), in a session."""
    s = Session()
    for name, fields, sub in steps.STEPS[stem]:
        if name.startswith("@"):
            steps.run_raw(name, s, folder)
        else:
            s.run(steps.command(name, fields, sub, folder))
    return s



def _undated(command):
    """The command without the time it first ran (Make forecast round records ``made``), which two runs never share."""
    import dataclasses

    if dataclasses.is_dataclass(command) and any(f.name == "made" for f in dataclasses.fields(command)):
        return dataclasses.replace(command, made="")
    return command

@pytest.mark.parametrize("stem", ["estimate-and-test-an-equation", "run-a-forecast-round", "save-and-share-a-project",
                                  "bring-in-an-iris-or-dynare-model"])
def test_show_me_through_a_walkthrough_ticks_each_step_and_makes_the_how_do_i_history(app, stem, home):
    if stem in NEEDS_MACRO:
        pytest.skip("its dialogs are the pymetrix-macro plugin's, not installed here")
    session = Session()
    panel = _panel(session)
    assert panel.walk_through(f"howto-{stem}")
    _show_all(panel)
    assert all(t for t, st in zip(_ticks(panel), panel.study.steps) if st.check is not None)
    panel.next_button.click()
    assert panel.progress.text().endswith(f"finished · {sum(_ticks(panel))} of {len(panel.study.steps)} steps done")
    for path, _ in panel.study.files:  # the page's files, written where the steps read them
        assert path.is_file() and path.parent == home / "howto" / stem
    expected = _history_of_the_steps(stem, home / "howto" / stem)
    assert [_undated(r.command) for r in session.history] == [_undated(r.command) for r in expected.history]
    assert all(r.ok for r in session.history) and set(session.objects) == set(expected.objects)


def test_undo_takes_a_walkthroughs_tick_back(app):
    session = Session()
    panel = _panel(session)
    panel.walk_through("howto-estimate-and-test-an-equation")
    panel.go(0)
    panel.show_button.click()
    assert _ticks(panel)[0]
    session.undo()
    panel.refresh()
    assert not _ticks(panel)[0]


def test_typed_code_has_no_dialog_to_open(app):
    session = Session()
    panel = _panel(session)
    panel.walk_through("howto-save-and-share-a-project")
    typed = next(i for i, s in enumerate(panel.study.steps) if s.command == "RunCode")
    panel.go(typed)
    assert not panel.open_button.isEnabled() and panel.show_button.isEnabled()
    assert "speed = -float(ecm.params['log(c[-1])'])" in panel.text.toPlainText()
    panel.go(1)
    panel.open_button.click()
    (cls, initial), = panel.opened
    assert cls.__name__ == "FitEquation" and initial.name == "ecm"
