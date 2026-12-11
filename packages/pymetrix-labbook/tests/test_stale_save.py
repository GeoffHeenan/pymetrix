"""Two authors on one project, each with a lab book note: the one who fell behind the file is refused an ordinary save
(pymetrix's ``ProjectChangedOnDisk``), so the first author's lab book stays in the file as it was, and no save the
refused author did not make is recorded in theirs. An author who opens the latest version first keeps both chains."""

import pytest
from pymetrix_labbook import note, register, verify
from pymetrix_labbook.audit import read_lab_book

from pymetrix import Dataset, errors
from pymetrix.commands import (
    FitEquation,
    GenerateSeries,
    Session,
    load_project,
    save_project,
)

# pymetrix refuses a stale save from the release after 0.1.0a26; against an older pymetrix (the plugin-floors job tests
# the plugin with the oldest one its floor allows) there is nothing to test
if not hasattr(errors, "ProjectChangedOnDisk"):
    pytest.skip("needs a pymetrix that refuses saving over a project changed on disk", allow_module_level=True)
ProjectChangedOnDisk = errors.ProjectChangedOnDisk

register()  # as the entry point does when pymetrix loads its observers


@pytest.fixture(autouse=True)
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))


@pytest.fixture
def project(tmp_path):
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="baseline"))
    return save_project(s, tmp_path / "study.pymx")


def _work(session, label):
    note(session, f"Author {label.upper()}'s note.")
    session.run(GenerateSeries(f"author_{label}", "y * 2" if label == "a" else "y * 3"))
    session.run(FitEquation(f"c ~ author_{label}", name=f"author_{label}_fit"))


def _notes(path):
    return [e["data"]["text"] for e in read_lab_book(path).entries if e["event"] == "note"]


def _saves(book):
    return [e for e in book.entries if e["event"] == "saved" and not e["data"].get("as_copy")]


@pytest.mark.parametrize("order", ["ab", "ba"])
def test_a_stale_author_cannot_drop_the_first_authors_lab_book(project, tmp_path, order):
    from pymetrix_labbook import lab_book

    sessions = {label: load_project(project) for label in "ab"}
    for label, s in sessions.items():
        _work(s, label)
    first, second = order
    save_project(sessions[first], project)
    saved, chain = project.read_bytes(), read_lab_book(project).entries
    before = len(_saves(lab_book(sessions[second])))
    with pytest.raises(ProjectChangedOnDisk):
        save_project(sessions[second], project)
    assert project.read_bytes() == saved and read_lab_book(project).entries == chain
    assert len(_saves(lab_book(sessions[second]))) == before  # the refused save is not in the refused author's book
    assert verify(project, trust=False).ok and _notes(project) == [f"Author {first.upper()}'s note."]
    copy = save_project(sessions[second], tmp_path / "copy.pymx")
    result = verify(copy, trust=False)
    assert result.ok and not result.warnings, result
    assert _notes(copy) == [f"Author {second.upper()}'s note."]


def test_opening_the_latest_version_keeps_both_chains(project):
    a = load_project(project)
    _work(a, "a")
    save_project(a, project)
    middle = read_lab_book(project).entries
    b = load_project(project)  # B opens after A saved
    _work(b, "b")
    save_project(b, project)
    final = read_lab_book(project).entries
    assert final[:len(middle)] == middle  # A's chain, then B's
    assert _notes(project) == ["Author A's note.", "Author B's note."]
    result = verify(project, trust=False)
    assert result.ok and not result.warnings, result
    s = load_project(project)
    assert {"author_a_fit", "author_b_fit", "baseline"} <= set(s.objects)


def test_a_save_refused_under_the_lock_leaves_no_saved_entry(project, tmp_path):
    """The narrow race: the file changes after the first check, while the archive is written, so the save is refused
    only by the check under the save lock, after the lab book wrote its "saved" entry. pymetrix puts the session's
    attachments back, and the lab book takes the entry back: neither the book in memory nor a later save has it."""
    from pymetrix_labbook import lab_book

    a, b = load_project(project), load_project(project)
    _work(a, "a")
    _work(b, "b")
    before = len(_saves(lab_book(a)))
    attachments = {k: dict(v) for k, v in a.attachments.items()}
    emit = a._emit

    def meanwhile(kind, **kwargs):  # B saves the file while A's save is under way
        emit(kind, **kwargs)
        if kind == "saving":
            save_project(b, project)

    a._emit = meanwhile
    with pytest.raises(ProjectChangedOnDisk):
        save_project(a, project)
    del a._emit
    assert a.attachments == attachments and a.dirty
    assert len(_saves(lab_book(a))) == before  # taken back
    copy = save_project(a, tmp_path / "copy.pymx")
    assert len(_saves(read_lab_book(copy))) == before + 1  # the copy's save, and no refused one
    result = verify(copy, trust=False)
    assert result.ok and not result.warnings, result
    assert verify(project, trust=False).ok and _notes(project) == ["Author B's note."]
