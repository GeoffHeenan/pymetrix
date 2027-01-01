"""Trusting a project that was opened confined to itself (File → Trust this project…): what trusting would read is
listed (``outside_reads``; ``project_code(path).confined``), the project is opened again trusted, and only what was
listed is trusted (``load_project(..., approved_reads=...)``): a file changed since is refused. Once trusted, it opens
reading what it needs, as the user's own projects do."""

import json
import zipfile

import pytest

from pymetrix.commands import Session, load_project, save_project
from pymetrix.commands.project import EXPENSIVE, outside_reads, project_code
from pymetrix.errors import SpecificationError
from test_project_external_reads import GDP, _connector_project, stranger  # noqa: F401 - the fixture


@pytest.fixture(params=[EXPENSIVE - 0.01, EXPENSIVE], ids=["fast", "slow"])
def confined(tmp_path, monkeypatch, stranger, request):  # noqa: F811 - the fixture imported above
    from pymetrix.ext import connectors

    project = _connector_project(tmp_path, monkeypatch, seconds=request.param)
    asked: list[str] = []
    monkeypatch.setattr(connectors, "_get", lambda url: asked.append(url) or GDP)
    stranger()
    return project, asked


def test_a_confined_project_says_what_trusting_would_read(confined):
    project, asked = confined
    info = project_code(project)
    assert info.confined and info.reads_fingerprint and not info.needs_trust  # no typed code: nothing asked on opening
    opened = load_project(project)
    assert outside_reads(opened) == [(1, "fred")] and asked == []


def test_trusting_reads_what_was_listed_and_is_remembered(confined):
    project, asked = confined
    info = project_code(project)
    opened = load_project(project, trust=True, approved=info.fingerprint, approved_reads=info.reads_fingerprint)
    assert len(asked) == 1 and opened["gdp"]["gdp"].tolist() == [121.5, 125.0, 127.5] and not outside_reads(opened)
    assert not project_code(project).confined  # remembered: opened again, it reads what it needs
    again = load_project(project)
    assert len(asked) == 2 and not again._untrusted_open


def test_a_project_changed_after_its_reads_were_listed_is_refused(confined, tmp_path):
    project, asked = confined
    info = project_code(project)
    changed = tmp_path / "changed.pymx"
    with zipfile.ZipFile(project) as z, zipfile.ZipFile(changed, "w") as w:
        for item in z.infolist():
            data = z.read(item.filename)
            if item.filename == "commands.json":
                commands = json.loads(data)
                commands[0]["fields"]["series"] = "GDPC1"  # it now reads another series
                data = json.dumps(commands).encode()
            w.writestr(item, data)
    with pytest.raises(SpecificationError, match="not what was listed"):
        load_project(changed, trust=True, approved=info.fingerprint, approved_reads=info.reads_fingerprint)
    assert asked == [] and project_code(changed).confined  # nothing read, nothing remembered


def test_a_project_saved_here_is_not_confined(tmp_path):
    from pymetrix import Dataset

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    project = save_project(s, tmp_path / "mine.pymx")
    assert not project_code(project).confined


def test_the_desktop_trusts_a_confined_project(confined, monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix import plugins
    from pymetrix.ui import qt
    from pymetrix.ui.qt import main_window, trust_project_dialog

    monkeypatch.setattr(plugins, "pending", lambda: [])  # no question about plugins installed in this environment
    project, asked = confined
    window = main_window(Session())
    try:
        opened = load_project(project)
        opened.path = project
        window.switch(opened)
        assert window.can_trust()
        dialog = trust_project_dialog(window, project.name, project_code(project), outside_reads(opened))
        assert "# step 1: reads fred" in dialog.listing.toPlainText()
        assert dialog.buttons["cancel"].isDefault()  # the safe answer is the default
        shown = []

        class Accept:  # the dialog as the person answers it: trust and reopen
            def __init__(self, *args):
                shown.append(args[3])
                self.choice = True

            def exec(self):
                return 1

        monkeypatch.setattr(qt, "trust_project_dialog", Accept)
        window.trust_project()
        assert shown == [[(1, "fred")]] and len(asked) == 1
        assert window.state["session"]["gdp"]["gdp"].tolist() == [121.5, 125.0, 127.5]
        assert not window.can_trust()
    finally:
        window.state["session"].dirty = False
        window.close()
