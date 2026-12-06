"""Failed, cancelled and retried steps (the operation-recovery QA sweep).

R1: a step that does not finish (a cancellation raised inside it, a late cancellation caught by the session's last
check, or an ordinary error) after it has already assigned its results leaves the session as the last successful step
left it: the same result objects, versions and history, so the live session, the saved project and the generated
Python agree. A failed step keeps its (failed) record, which writes nothing.

R2: a step that is aborted without changing anything keeps what Undo took back, ready to Redo; only a step that
commits clears it.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from pymetrix.commands import (
    FitEquation,
    LoadData,
    MatrixFrom,
    Session,
    load_project,
    save_project,
)
from pymetrix.commands.registry import COMMAND_IDS, COMMANDS, Command, command
from pymetrix.progress import Cancelled, current, report, task

sm = pytest.importorskip("statsmodels.api")

FAILURES = ["early-cancel", "late-cancel", "raised-cancel", "backend-failure"]


@pytest.fixture
def prepared(tmp_path):
    rng = np.random.default_rng(815)
    x, z, u = rng.normal(size=(3, 60))
    frame = pd.DataFrame({"date": pd.period_range("1990Q1", periods=60, freq="Q").astype(str),
                          "y": 1.1 + .6 * x - .4 * z + u, "x": x, "z": z})
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    s = Session()
    s.run(LoadData(str(path), time="date", freq="Q"))
    s.run(FitEquation("y ~ x", name="fit"))
    return s, frame


def check_state(s, frame, predictor):
    """The fit is ``y ~ predictor``, with statsmodels' OLS coefficients."""
    reference = sm.OLS(frame.y, sm.add_constant(frame[[predictor]])).fit()
    fit = s["fit"]
    np.testing.assert_allclose(fit.params.values, reference.params.values, atol=1e-10, rtol=1e-10)
    assert fit.equation.text == f"y ~ {predictor}"
    return fit


def interrupting(failure):
    """FitEquation.run, interrupted as ``failure`` says: before it assigns its result, or after."""
    normal_run = FitEquation.run

    def run(self, session):
        report(.5, "a fit boundary")
        if failure == "early-cancel":
            current().cancel()
            report(.6, "cancelled before the new result")
        output = normal_run(self, session)
        assert session[self.name] is output  # the replacement has been assigned
        if failure == "backend-failure":
            raise RuntimeError("backend failure after assigning the result")
        current().cancel()
        if failure == "raised-cancel":
            report(.9, "cancelled after assigning the replacement")
        return output  # late-cancel: returns normally, to the session's last check

    return run


def reopened(s, path):
    return load_project(save_project(s, path), trust=False)


def replayed(s):
    other = Session()
    other.run_code(s.script())
    return other


@pytest.mark.parametrize("failure", FAILURES)
def test_an_interrupted_refit_keeps_the_last_successful_fit_everywhere(prepared, tmp_path, monkeypatch, failure):
    s, frame = prepared
    previous = check_state(s, frame, "x")
    assert previous.params["x"] == pytest.approx(0.7065327780, abs=1e-10)
    versions, records, script, made = dict(s.versions), list(s.history), s.script(), set(s.made)
    redo, undo = len(s._redo), len(s._undo)

    with monkeypatch.context() as patch:
        patch.setattr(FitEquation, "run", interrupting(failure))
        with task(), pytest.raises(RuntimeError if failure == "backend-failure" else Cancelled):
            s.run(FitEquation("y ~ z", name="fit"))

    assert s["fit"] is previous and s.namespace["fit"] is previous
    assert s.versions == versions and s.made == made
    assert len(s._undo) == undo and len(s._redo) == redo
    assert all(a is b for a, b in zip(s.history, records))
    if failure == "backend-failure":  # its record stays, for diagnosis: failed, and writing nothing
        assert len(s.history) == len(records) + 1
        failed = s.history[-1]
        assert not failed.ok and failed.writes == {} and failed.outputs == ()
        assert "backend failure" in failed.error
    else:  # a cancelled step leaves no trace
        assert len(s.history) == len(records)
    assert s.script() == script
    assert s.producer("fit") is records[-1]
    check_state(s, frame, "x")
    check_state(reopened(s, tmp_path / "stopped.pymx"), frame, "x")
    check_state(replayed(s), frame, "x")

    retried = s.run(FitEquation("y ~ z", name="fit"))  # an ordinary retry commits
    assert s["fit"] is retried and s.history[-1].ok and s.history[-1].writes == {"fit": s.versions["fit"]}
    assert s.versions["fit"] != versions["fit"]
    assert check_state(s, frame, "z").params["z"] == pytest.approx(-0.3139541452, abs=1e-10)
    check_state(reopened(s, tmp_path / "retried.pymx"), frame, "z")
    check_state(replayed(s), frame, "z")


@pytest.mark.parametrize("failure", FAILURES)
def test_an_interrupted_first_fit_leaves_no_result(prepared, tmp_path, monkeypatch, failure):
    """A new name, not a replacement: the step that does not finish leaves no object of that name, nor a version."""
    s, _ = prepared
    versions = dict(s.versions)
    with monkeypatch.context() as patch:
        patch.setattr(FitEquation, "run", interrupting(failure))
        with task(), pytest.raises(RuntimeError if failure == "backend-failure" else Cancelled):
            s.run(FitEquation("y ~ z", name="other"))
    assert "other" not in s.objects and "other" not in s.namespace and s.versions == versions
    assert "other" not in reopened(s, tmp_path / "p.pymx").objects


def test_a_cancelled_step_keeps_the_existing_redo(prepared, monkeypatch):
    s, frame = prepared
    redone = s.run(FitEquation("y ~ z", name="fit"))
    s.undo()
    check_state(s, frame, "x")
    assert s.redo_blocked() is None

    def cancel(self, session):
        current().cancel()
        report(.1, "cancelled before any change")

    with monkeypatch.context() as patch:
        patch.setattr(FitEquation, "run", cancel)
        with task(), pytest.raises(Cancelled):
            s.run(FitEquation("y ~ z", name="fit"))
    assert s.redo_blocked() is None and len(s._redo) == 1
    s.redo()
    np.testing.assert_array_equal(check_state(s, frame, "z").params.values, redone.params.values)


@pytest.mark.parametrize("failure", FAILURES)
def test_an_interrupted_step_after_undo_keeps_the_redo(prepared, monkeypatch, failure):
    """Interrupted after assigning, too: rolled back, so the redo still applies. A failed step's record stays in the
    history, and the redo follows it."""
    s, frame = prepared
    s.run(FitEquation("y ~ z", name="fit"))
    s.undo()
    with monkeypatch.context() as patch:
        patch.setattr(FitEquation, "run", interrupting(failure))
        with task(), pytest.raises(RuntimeError if failure == "backend-failure" else Cancelled):
            s.run(FitEquation("y ~ z", name="other"))
    assert s.redo_blocked() is None, s.redo_blocked()
    steps = len(s.history)
    s.redo()
    check_state(s, frame, "z")
    assert len(s.history) == steps + 1 and s.history[-1].ok
    s.undo()  # and undo again takes the redone step back, the failed record staying
    check_state(s, frame, "x")
    assert len(s.history) == steps


def test_a_step_that_is_refused_keeps_the_redo(prepared):
    s, frame = prepared
    s.run(FitEquation("y ~ z", name="fit"))
    s.undo()
    with pytest.raises(Exception, match="nothing_here"):
        s.run(FitEquation("y ~ nothing_here", name="fit"))
    assert s.redo_blocked() is None
    s.redo()
    check_state(s, frame, "z")


def test_a_new_step_that_commits_clears_the_redo(prepared):
    s, _ = prepared
    s.run(FitEquation("y ~ z", name="fit"))
    s.undo()
    s.run(FitEquation("y ~ x + z", name="both"))
    assert s.redo_blocked() is not None and not s._redo


@pytest.fixture
def two_outputs():
    """A plugin's step that writes two results, the second of which can fail (or be cancelled) after the first."""

    @dataclass(frozen=True)
    class TwoOutputs(Command):
        stop: ClassVar[str] = ""
        name: str = "first"
        other: str = "second"
        value: float = 1.0

        def run(self, session):
            session.objects[self.name] = pd.Series([self.value], name=self.name)
            session.attachments.setdefault("testing", {})["note"] = b"partial"
            report(.5, "first written")
            if TwoOutputs.stop == "error":
                raise ValueError("the second result cannot be made")
            if TwoOutputs.stop == "cancel":
                current().cancel()
                report(.6, "cancelled between the two")
            session.objects[self.other] = pd.Series([2 * self.value], name=self.other)
            if TwoOutputs.stop == "late":
                current().cancel()
            return session.objects[self.name]

        def to_code(self):
            return (f"{self.name} = pd.Series([{self.value!r}], name={self.name!r})\n"
                    f"{self.other} = pd.Series([{2 * self.value!r}], name={self.other!r})")

    command(None, id="testing:two_outputs")(TwoOutputs)
    yield TwoOutputs
    COMMAND_IDS.pop("testing:two_outputs")
    COMMANDS.pop("TwoOutputs", None)  # or the dialog checks find a step with no help


@pytest.mark.parametrize("stop", ["error", "cancel", "late"])
def test_a_step_writing_two_results_is_all_or_nothing(two_outputs, stop):
    s = Session()
    s.run(two_outputs(value=1.0))
    first, second, versions, steps = s["first"], s["second"], dict(s.versions), len(s.history)
    s.attachments.pop("testing", None)  # so that the interrupted step's note would show
    attachments = {k: dict(v) for k, v in s.attachments.items()}
    two_outputs.stop = stop
    try:
        with task(), pytest.raises(ValueError if stop == "error" else Cancelled):
            s.run(two_outputs(value=5.0))
    finally:
        two_outputs.stop = ""
    assert s["first"] is first and s["second"] is second and s.versions == versions
    assert s.attachments == attachments
    assert len(s.history) == steps + (stop == "error")
    if stop == "error":
        assert s.history[-1].writes == {} and not s.history[-1].ok
    s.run(two_outputs(value=5.0))  # the retry writes both
    assert s["first"].iloc[0] == 5.0 and s["second"].iloc[0] == 10.0
    assert set(s.history[-1].writes) == {"first", "second"}


class _FailsOn(dict):
    """The session's objects, refusing one name: a step that fails between its two writes."""

    def __init__(self, items, refused):
        super().__init__(items)
        self.refused = refused

    def __setitem__(self, key, value):
        if key == self.refused:
            raise RuntimeError(f"cannot store {key}")
        super().__setitem__(key, value)


def test_the_design_matrices_are_both_kept_when_the_second_cannot_be_stored(prepared, tmp_path):
    """Matrix from > design writes X, then the dependent vector: failing in between leaves both as they were."""
    s, _ = prepared
    s.run(MatrixFrom("design", formula="y ~ x", data="data", name="X", dependent="yy"))
    X, yy, versions = s["X"], s["yy"], dict(s.versions)
    s.objects = _FailsOn(s.objects, "yy")
    with pytest.raises(RuntimeError, match="cannot store yy"):
        s.run(MatrixFrom("design", formula="y ~ z", data="data", name="X", dependent="yy"))
    assert s["X"] is X and s["yy"] is yy and s.versions == versions
    assert s.history[-1].writes == {} and not s.history[-1].ok
    s.objects = dict(s.objects)
    np.testing.assert_array_equal(np.asarray(reopened(s, tmp_path / "m.pymx")["X"]), np.asarray(X))


def test_typed_code_keeps_what_it_did_before_it_failed():
    """Typed code is Python: what it assigned before an error stays (as in the Immediate window), and it starts afresh
    for Undo and Redo, as before."""
    s = Session()
    with pytest.raises(ZeroDivisionError):
        s.run_code("a = 1\nb = 1 / 0")
    assert s["a"] == 1 and "b" not in s.objects


# -- the app: a dialog step runs on the worker thread (pymetrix.ui.qt.run_blocking) --------------------------------


@pytest.fixture(scope="module")
def app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize("failure", ["raised-cancel", "late-cancel"])
def test_cancel_from_the_app_after_the_replacement_keeps_the_last_fit(app, prepared, tmp_path, monkeypatch, failure):
    from PySide6.QtCore import QTimer

    from pymetrix.ui import qt

    s, frame = prepared
    previous, versions, steps = s["fit"], dict(s.versions), len(s.history)
    normal_run = FitEquation.run
    assigned = threading.Event()

    def run(self, session):
        report(.1, "fitting")
        output = normal_run(self, session)
        assert threading.current_thread() is not threading.main_thread()  # on the worker
        assigned.set()
        deadline = time.monotonic() + 20  # until Cancel is pressed in the window (a lost Cancel fails, not hangs)
        while not current().cancelled and time.monotonic() < deadline:
            if failure == "raised-cancel":
                report(None, "waiting")
            time.sleep(0.02)
        if failure == "raised-cancel":
            report(.9, "cancelled after assigning the replacement")
        return output

    def press_cancel():
        if assigned.is_set() and qt._BUSY.get("task") is not None:
            qt._BUSY["task"].cancel()
        else:
            QTimer.singleShot(20, press_cancel)

    monkeypatch.setattr(FitEquation, "run", run)
    QTimer.singleShot(20, press_cancel)
    with pytest.raises(Cancelled):
        qt.run_blocking(lambda: s.run(FitEquation("y ~ z", name="fit")), "Fit equation")
    monkeypatch.undo()
    assert assigned.is_set()
    assert s["fit"] is previous and s.versions == versions and len(s.history) == steps
    check_state(s, frame, "x")
    check_state(reopened(s, tmp_path / "app.pymx"), frame, "x")
    check_state(replayed(s), frame, "x")
