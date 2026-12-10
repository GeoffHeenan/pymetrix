"""Two sessions on one project file: a session that has fallen behind the file (another session or process saved it
since this one opened or saved it) is refused an ordinary Save, through the API (``ProjectChangedOnDisk``) and the
desktop (Save a copy… / Reopen the latest version…), and the file it would have replaced stays byte for byte as it was.
Its unsaved work is kept, and can be saved to another file. Sessions that are not behind save as before: one session
saving again and again, a new project, Save As to a new file, a file deleted meanwhile, autosave copies and recovery."""

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest

from pymetrix import Dataset, recovery
from pymetrix._atomic import lock_path
from pymetrix.commands import GenerateSeries, Session, load_project, save_project
from pymetrix.errors import ProjectChangedOnDisk, PyMetrixError


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    return tmp_path


@pytest.fixture
def project(tmp_path):
    """A saved project both authors open."""
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(GenerateSeries("shared", "y * 2"))
    return save_project(s, tmp_path / "study.pymx")


def _edit(session, label):
    """An author's own work: a new series, author_<label> the first time (then author_<label>_2, ...)."""
    names, name, n = session.objects["data"].names, f"author_{label}", 1
    while name in names:
        n += 1
        name = f"author_{label}_{n}"
    session.run(GenerateSeries(name, "y * 3" if label == "a" else "y * 4"))
    assert session.dirty


def _names(path):
    return set(load_project(path).objects["data"].names)


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_a_stale_save_is_refused_and_the_first_save_is_kept_byte_for_byte(project, tmp_path, order):
    sessions = {"a": load_project(project), "b": load_project(project)}  # both open the same revision
    for label, s in sessions.items():
        _edit(s, label)
    first, second = (sessions[k] for k in order)
    assert save_project(first, project) == project and not first.dirty
    saved = project.read_bytes()
    with pytest.raises(ProjectChangedOnDisk, match="changed on disk") as caught:
        save_project(second, project)
    assert isinstance(caught.value, PyMetrixError) and caught.value.path == project
    assert project.read_bytes() == saved  # not replaced, not touched
    assert not lock_path(project).exists()  # the lock is released
    assert second.dirty and second.path == project and f"author_{order[1]}" in second.objects["data"].names  # work kept
    assert {f"author_{order[0]}", "shared"} <= _names(project) and f"author_{order[1]}" not in _names(project)
    with pytest.raises(ProjectChangedOnDisk):  # and again: refusing does not make the session current
        save_project(second, project)
    copy = save_project(second, tmp_path / "mine.pymx")  # saving to another file goes through
    assert not second.dirty and second.path == copy and f"author_{order[1]}" in _names(copy)
    assert project.read_bytes() == saved
    save_project(second, copy)  # and that file is now its own: saved again without fuss
    _edit(first, order[0])
    save_project(first, project)  # the first author is still current with the file


def test_reopening_the_latest_version_then_saving_keeps_both(project):
    a = load_project(project)
    _edit(a, "a")
    save_project(a, project)
    b = load_project(project)  # opened after A's save
    _edit(b, "b")
    save_project(b, project)
    assert {"shared", "author_a", "author_b"} <= _names(project)
    log = json.loads(__import__("zipfile").ZipFile(project).read("manifest.json"))["save_log"]
    assert len(log) == 3  # the first save, A's and B's


def test_one_session_saves_again_and_again(project):
    s = load_project(project)
    for i in range(4):
        s.run(GenerateSeries(f"z{i}", "y + 1"))
        save_project(s, project)
    assert {"z0", "z1", "z2", "z3"} <= _names(project)
    fresh = Session()
    fresh.objects["data"] = Dataset.example("sample_macro")
    target = project.with_name("new.pymx")
    for _ in range(3):
        save_project(fresh, target)  # a new project, saved and saved again


def test_untracked_sessions_and_a_deleted_file_simply_save(project, tmp_path):
    other = load_project(project)
    _edit(other, "a")
    save_project(other, project)  # the file has moved on
    new = Session()
    new.objects["data"] = Dataset.example("sample_macro")
    save_project(new, project)  # a new session saving over a file (Save As onto it, which asked first): replaced
    old = load_project(project)
    save_project(other, tmp_path / "elsewhere.pymx")
    save_project(new, project)
    del old._revision  # a session from before pymetrix tracked revisions: saves as it always did
    save_project(old, project)
    stale = load_project(project)
    _edit(stale, "b")
    project.unlink()  # deleted meanwhile: nothing to keep, so it is written
    save_project(stale, project)
    assert "author_b" in _names(project)


def test_overwrite_replaces_regardless(project):
    a, b = load_project(project), load_project(project)
    _edit(a, "a")
    _edit(b, "b")
    save_project(a, project)
    save_project(b, project, overwrite=True)
    assert "author_b" in _names(project) and "author_a" not in _names(project)
    _edit(b, "b")
    save_project(b, project)  # current again after its save


def test_the_save_lock_is_waited_for_and_a_stale_one_taken_over(project, monkeypatch):
    from pymetrix import _atomic

    s = load_project(project)
    lock = lock_path(project)
    lock.write_text("someone")  # another process is saving right now
    monkeypatch.setattr(_atomic, "LOCK_WAIT", 0.2)
    before = project.read_bytes()
    with pytest.raises(ProjectChangedOnDisk, match="being saved by another session"):
        save_project(s, project)
    assert project.read_bytes() == before and lock.exists()  # its lock is left to its owner
    old = time.time() - _atomic.STALE_LOCK - 5
    os.utime(lock, (old, old))  # left by a process that stopped while saving
    save_project(s, project)
    assert not lock.exists()


def test_the_check_is_made_again_under_the_lock(project, monkeypatch):
    """Another session's save between the first check and the replacement is still caught."""
    from pymetrix.commands import project as project_module

    a, b = load_project(project), load_project(project)
    _edit(a, "a")
    _edit(b, "b")
    real = project_module._write_archive

    def write_and_let_a_save_meanwhile(*args, **kwargs):
        real(*args, **kwargs)
        monkeypatch.setattr(project_module, "_write_archive", real)
        save_project(a, project)

    monkeypatch.setattr(project_module, "_write_archive", write_and_let_a_save_meanwhile)
    with pytest.raises(ProjectChangedOnDisk):
        save_project(b, project)
    assert "author_a" in _names(project) and "author_b" not in _names(project)
    assert not list(project.parent.glob(".study.pymx.*"))  # no temporary file or lock left behind


def test_autosave_copies_do_not_move_the_revision_and_recovery_keeps_it(project):
    s = load_project(project)
    _edit(s, "a")
    recovery.write(s, "k1", title=project.name)  # an autosave: a copy elsewhere
    save_project(s, project.with_name("feedback-copy.pymx"), as_copy=True)
    save_project(s, project)  # neither made the session stale
    other = load_project(project)
    _edit(other, "b")
    recovery.write(other, "k2", title=project.name)
    (recovery.recovery_dir() / "k2.alive").unlink()  # its app stopped
    found = {r.key: r for r in recovery.orphans()}
    assert found["k2"].revision == other._revision and found["k2"].original == str(project)
    restored = load_project(found["k2"].path)
    restored.path, restored._revision = project, found["k2"].revision  # as the app recovers it
    save_project(restored, project)  # nobody saved meanwhile: saved to the project
    assert "author_b" in _names(project)
    _edit(s, "a")
    with pytest.raises(ProjectChangedOnDisk):  # s fell behind when the recovered work was saved
        save_project(s, project)


def test_a_recovered_copy_is_refused_when_the_project_moved_on(project, tmp_path):
    pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from pymetrix.ui.qt import main_window

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    crashed = load_project(project)
    _edit(crashed, "b")
    recovery.write(crashed, "crashed", title=project.name)
    (recovery.recovery_dir() / "crashed.alive").unlink()
    meanwhile = load_project(project)
    _edit(meanwhile, "a")
    save_project(meanwhile, project)  # someone saved after the crash
    saved = project.read_bytes()
    window = main_window(Session())
    try:
        assert window.offer_recovery(answer=lambda rec: "recover") == 1
        restored = window.state["session"]
        assert restored.path == project and restored.dirty
        with pytest.raises(ProjectChangedOnDisk):
            save_project(restored, project)
        assert project.read_bytes() == saved
        meta = recovery.recovery_dir() / "legacy.json"  # a copy written before revisions were kept
        recovery.write(crashed, "legacy", title=project.name)
        info = json.loads(meta.read_text())
        info.pop("revision")
        meta.write_text(json.dumps(info))
        (recovery.recovery_dir() / "legacy.alive").unlink()
        restored.dirty = False
        assert window.offer_recovery(answer=lambda rec: "recover") == 1
        save_project(window.state["session"], project)  # not known: saved as before
    finally:
        window.state["session"].dirty = False
        window.close()


_AUTHOR = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    from pymetrix.commands import GenerateSeries, load_project, save_project
    from pymetrix.errors import ProjectChangedOnDisk

    project, channel = Path(sys.argv[1]), Path(sys.argv[2])
    s = load_project(project)
    s.run(GenerateSeries("author_child", "y * 5"))
    (channel / "ready").touch()
    deadline = time.monotonic() + 120
    while not (channel / "go").exists():
        if time.monotonic() > deadline:
            sys.exit("no go")
        time.sleep(0.02)
    try:
        save_project(s, project)
        outcome = "saved"
    except ProjectChangedOnDisk:
        outcome = "refused"
    (channel / "result.json").write_text(json.dumps({"outcome": outcome, "dirty": s.dirty}))
""")


def _wait(path, process):
    deadline = time.monotonic() + 120
    while not path.exists():
        if process.poll() is not None:
            raise AssertionError(f"the other process stopped: {process.communicate()}")
        assert time.monotonic() < deadline, f"timed out waiting for {path.name}"
        time.sleep(0.02)


@pytest.mark.parametrize("child_first", [True, False])
def test_two_processes(project, tmp_path, child_first):
    """Another process opens the same revision, then one of the two saves first: the other is refused."""
    channel = tmp_path / "channel"
    channel.mkdir()
    script = tmp_path / "author.py"
    script.write_text(_AUTHOR)
    child = subprocess.Popen([sys.executable, str(script), str(project), str(channel)], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, env=os.environ.copy())
    try:
        _wait(channel / "ready", child)
        mine = load_project(project)
        _edit(mine, "a")
        if child_first:
            (channel / "go").touch()
            _wait(channel / "result.json", child)
            assert json.loads((channel / "result.json").read_text()) == {"outcome": "saved", "dirty": False}
            saved = project.read_bytes()
            with pytest.raises(ProjectChangedOnDisk):
                save_project(mine, project)
            assert project.read_bytes() == saved and mine.dirty
            assert "author_child" in _names(project) and "author_a" not in _names(project)
        else:
            save_project(mine, project)
            saved = project.read_bytes()
            (channel / "go").touch()
            _wait(channel / "result.json", child)
            assert json.loads((channel / "result.json").read_text()) == {"outcome": "refused", "dirty": True}
            assert project.read_bytes() == saved
            assert "author_a" in _names(project) and "author_child" not in _names(project)
        assert child.wait(timeout=60) == 0
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


# the desktop: the real Open and Save handlers, two windows on one file

@pytest.fixture
def qt_app():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def windows(qt_app):
    from pymetrix.ui.qt import main_window

    made = []

    def make():
        w = main_window(Session())
        made.append(w)
        return w

    yield make
    for w in made:
        w.state["session"].dirty = False
        w.close()


@pytest.fixture
def conflict_box(monkeypatch):
    """Answer the changed-on-disk box by clicking the button named in ``answers`` (one per box, in turn); each box's
    text and buttons are kept in ``shown``."""
    from PySide6 import QtWidgets

    state = {"answers": [], "shown": []}

    def exec_(box):
        buttons = [b.text() for b in box.buttons()]
        state["shown"].append({"title": box.windowTitle(), "text": box.text(), "buttons": sorted(buttons)})
        wanted = state["answers"].pop(0)
        next(b for b in box.buttons() if b.text() == wanted).click()
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec", exec_)
    return state


def _open(window, path, label):
    window.open_project(str(path))
    s = window.state["session"]
    assert s.path == path and not s.dirty
    _edit(s, label)
    return s


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_the_desktop_refuses_a_stale_save(project, windows, conflict_box, order):
    w = {"a": windows(), "b": windows()}
    sessions = {label: _open(w[label], project, label) for label in "ab"}
    first, second = order
    assert w[first].save_project(False) is True
    saved = project.read_bytes()
    conflict_box["answers"] = ["Cancel"]
    assert w[second].save_project(False) is False
    if sys.platform != "darwin":  # a Mac's message boxes have no title
        assert [box.pop("title") for box in conflict_box["shown"]] == ["Workfile changed on disk"]
    else:
        conflict_box["shown"][0].pop("title")
    assert conflict_box["shown"] == [{
        "text": "This workfile changed on disk. Save your changes to a copy or reopen the latest version.",
        "buttons": ["Cancel", "Reopen the latest version…", "Save a copy…"]}]
    assert project.read_bytes() == saved
    assert w[second].state["session"] is sessions[second] and sessions[second].dirty  # the work is still there
    assert "changed on disk" in w[second].statusBar().currentMessage()


def test_the_desktop_saves_a_copy(project, windows, conflict_box, monkeypatch, tmp_path):
    from PySide6 import QtWidgets

    a, b = windows(), windows()
    _open(a, project, "a")
    sb = _open(b, project, "b")
    assert a.save_project(False)
    saved = project.read_bytes()
    suggested = []
    copy = tmp_path / "b-copy.pymx"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda _w, _t, name, _f: suggested.append(name) or (str(copy), "")))
    conflict_box["answers"] = ["Save a copy…"]
    assert b.save_project(False) is True
    assert suggested == [str(project.with_name("study copy.pymx"))]
    assert project.read_bytes() == saved and sb.path == copy and not sb.dirty and "author_b" in _names(copy)


def test_the_desktop_reopens_the_latest_version_after_asking(project, windows, conflict_box, monkeypatch, tmp_path):
    from PySide6 import QtWidgets

    a, b = windows(), windows()
    _open(a, project, "a")
    sb = _open(b, project, "b")
    assert a.save_project(False)
    saved = project.read_bytes()
    asked = []
    answers = [QtWidgets.QMessageBox.StandardButton.Cancel]
    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(lambda _w, title, *_a: asked.append(title) or answers.pop(0)))
    conflict_box["answers"] = ["Reopen the latest version…"]
    assert b.save_project(False) is False
    assert asked == ["Unsaved work"] and b.state["session"] is sb and sb.dirty  # cancelled: nothing changes
    # Save, from the unsaved-changes question: refused again, so only a copy is offered, then the latest opens
    answers[:] = [QtWidgets.QMessageBox.StandardButton.Save]
    copy = tmp_path / "b-copy.pymx"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", staticmethod(lambda *_a: (str(copy), "")))
    conflict_box["answers"] = ["Reopen the latest version…", "Save a copy…"]
    b.save_project(False)
    assert conflict_box["shown"][-1]["buttons"] == ["Cancel", "Save a copy…"]
    assert "author_b" in _names(copy) and project.read_bytes() == saved
    latest = b.state["session"]
    assert latest is not sb and latest.path == project and not latest.dirty
    assert "author_a" in latest.objects["data"].names
    _edit(latest, "b")
    assert b.save_project(False) is True  # current with the file now: both authors' work
    assert {"author_a", "author_b", "shared"} <= _names(project)


def test_the_desktop_saves_after_opening_the_latest_version(project, windows):
    a = windows()
    _open(a, project, "a")
    assert a.save_project(False)
    b = windows()
    _open(b, project, "b")  # opened after A saved
    assert b.save_project(False) is True
    assert {"author_a", "author_b"} <= _names(project)
    _edit(b.state["session"], "b")
    assert b.save_project(False) is True and b.save_project(False) is True  # and again


def test_a_save_refused_under_the_lock_puts_the_attachments_back(project):
    """The file changes while the archive is written, after the first check: the check under the save lock refuses
    the save, and what observers put in the attachments for it ("saving") is taken back with it."""
    a, b = load_project(project), load_project(project)
    _edit(a, "a")
    _edit(b, "b")
    a.attachments["plugin"] = {"notes.txt": b"before"}
    before = {k: dict(v) for k, v in a.attachments.items()}  # with any installed plugin's (a lab book's)
    emit = a._emit

    def meanwhile(kind, **kwargs):  # an observer updates its attachment, and B saves the file meanwhile
        emit(kind, **kwargs)
        if kind == "saving":
            a.attachments["plugin"] = {"notes.txt": b"for this save"}
            a.attachments["other"] = {"x.txt": b"new"}
            save_project(b, project)

    a._emit = meanwhile
    with pytest.raises(ProjectChangedOnDisk):
        save_project(a, project)
    del a._emit
    assert a.attachments == before and a.dirty
    assert "author_b" in _names(project) and "author_a" not in _names(project)
