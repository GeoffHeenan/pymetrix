"""Without the pymetrix-macro plugin, every way of asking for the DSGE layer names the plugin and says how to install it,
in the same words (``pymetrix._macro.INSTALL``): until its first release on PyPI, from a clone or a matching wheel, not
``pip install "pymetrix[macro]"``, which cannot resolve yet.

The plugin's absence is simulated in-process (``no_macro``): ``pymetrix_macro`` blocked in ``sys.modules`` and the
names pymetrix, pymetrix.models and pymetrix.commands cached from it dropped, so the tests run with or without it.

On the plugin's release, set ``pymetrix._macro.PUBLISHED = True``: ``test_the_docs_give_the_hint_the_core_gives``
then lists the help topics and docs still giving the pre-release wording.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from pymetrix import _macro
from pymetrix.commands import Session, load_project, save_project
from pymetrix.errors import PluginUnavailable

pytestmark = pytest.mark.without_macro  # what is said without the plugin: a failure here is not "needs the plugin"

ROOT = Path(__file__).resolve().parents[1]
TYPED = "from pymetrix import templates\nnk = templates.new_keynesian().solve()"


@pytest.fixture
def no_macro(monkeypatch):
    """pymetrix-macro as if it were not installed. The plugins are loaded first, where it is installed, so the
    process's registry (kept for the later tests) is not left without it."""
    from pymetrix.plugins import load_all

    load_all()
    monkeypatch.setitem(sys.modules, _macro.PACKAGE, None)
    for owner, table in _macro.TABLES.items():
        __import__(owner)
        package = sys.modules[owner]
        for name in table:
            monkeypatch.delitem(package.__dict__, name, raising=False)
        if hasattr(package, "__all__"):  # with the plugin, pymetrix's __all__ has its names
            monkeypatch.setattr(package, "__all__", [n for n in package.__all__ if n not in table])
    assert not _macro.installed()


def test_the_hint_is_the_checkout_or_a_wheel_until_the_plugin_is_published():
    if _macro.PUBLISHED:
        assert _macro.INSTALL == _macro.PYPI
    else:
        assert _macro.CHECKOUT in _macro.INSTALL and "wheel" in _macro.INSTALL and "pymetrix[macro]" not in _macro.INSTALL
    assert _macro.install_hint("pymetrix-macro") == _macro.INSTALL
    assert _macro.install_hint("pymetrix-seasonal") == "pip install pymetrix-seasonal"


def test_the_docs_give_the_hint_the_core_gives():
    """The help topics, the install guide and the plugin's own README and metadata: the PyPI command only once the
    plugin is published, and until then the clone's."""
    how_tos = [p for p in (ROOT / "src" / "pymetrix" / "howto").glob("*.md") if "plugin: pymetrix-macro" in p.read_text("utf-8")]
    assert len(how_tos) >= 3
    plugin = ROOT / "packages" / "pymetrix-macro"
    docs = [*how_tos, ROOT / "docs" / "install.md", plugin / "README.md", plugin / "src" / "pymetrix_macro" / "_register.py",
            plugin / "src" / "pymetrix_macro" / "__init__.py"]  # the plugin's help topic and its PluginInfo.install
    stale = [str(p.relative_to(ROOT)) for p in docs
             if (_macro.PYPI in p.read_text("utf-8")) != _macro.PUBLISHED
             or (not _macro.PUBLISHED and _macro.CHECKOUT not in " ".join(p.read_text("utf-8").split()))]
    assert not stale, f"give the hint pymetrix._macro.INSTALL gives (PUBLISHED = {_macro.PUBLISHED}) in: {stale}"


def test_a_moved_name_says_how_to_install_the_plugin(no_macro):
    import pymetrix

    with pytest.raises(AttributeError, match="pymetrix-macro plugin") as found:
        pymetrix.read_mod  # noqa: B018
    assert _macro.INSTALL in str(found.value)
    with pytest.raises(PluginUnavailable) as found:
        _macro.plugin()
    assert str(found.value).startswith("pymetrix-macro:") and _macro.INSTALL in str(found.value)


@pytest.mark.parametrize("code", ["from pymetrix import templates", "from pymetrix import read_mod, Dataset",
                                  "from pymetrix.models import LinearSolution", "from pymetrix.commands import LoadTemplate"])
def test_typed_code_importing_a_moved_name_names_the_plugin(no_macro, code):
    """Python replaces the name's own message with "cannot import name 'templates' from 'pymetrix'"; typed code says
    which plugin it is in instead."""
    s = Session()
    with pytest.raises(PluginUnavailable) as found:
        s.run_code(code)
    assert str(found.value).startswith("pymetrix-macro:") and _macro.INSTALL in str(found.value)
    assert isinstance(found.value.__cause__, ImportError)


def test_typed_code_with_another_import_error_is_left_alone(no_macro):
    s = Session()
    with pytest.raises(ImportError, match="cannot import name 'no_such_name'"):
        s.run_code("from pymetrix import no_such_name")


def _typed_only_project(tmp_path: Path) -> Path:
    """A project whose only step is typed code using a template, as saved where the plugin was installed (the step
    saved as typed, with the plugin, is forged here so the test needs no plugin)."""
    s = Session()
    s.run_code("nk = 1")
    path = save_project(s, tmp_path / "made.pymx")
    forged = tmp_path / "typed-only.pymx"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(forged, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "commands.json":
                steps = json.loads(data)
                (step,) = steps
                step["fields"]["code"] = TYPED
                data = json.dumps(steps).encode()
            elif item.filename == "session.py":
                data = data.replace(b"nk = 1", TYPED.encode())
            dst.writestr(item, data)
    return forged


def test_a_project_of_typed_code_only_names_the_plugin_it_needs(no_macro, tmp_path):
    """A project that reaches the DSGE layer only through ``from pymetrix import templates`` lists pymetrix-macro as
    needed (the app's Plugins needed note), as a project with a recorded Dynare or template step does."""
    s = load_project(_typed_only_project(tmp_path), trust=True)
    assert "nk" not in s.objects
    assert list(s.missing_plugins) == ["pymetrix-macro"], s.missing_plugins
    why = s.missing_plugins["pymetrix-macro"]
    assert "pymetrix.templates" in why and _macro.INSTALL in why
    (step,) = s.history
    assert step.skipped and not step.ok and "pymetrix-macro" in step.error


def test_a_recorded_step_of_the_plugin_gives_the_same_hint():
    from pymetrix.commands.project import _hint

    assert _hint("pymetrix-macro", "not installed") == f": {_macro.INSTALL}"
    assert _hint("pymetrix-seasonal", "not installed") == ": pip install pymetrix-seasonal"
    assert _hint("pymetrix-macro", "disabled") == ": enable it in Help → Plugins"
