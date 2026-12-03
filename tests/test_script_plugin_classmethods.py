"""A plugin's recorded classmethod in the session script: ``Class.from_data(...)`` imports ``Class`` from the plugin
(``pymetrix.commands.session._plugin_imports``), so the script runs, and a project saved with the step reopens with
the same result and the same script. ``data.select(...)`` and the like import nothing."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from pymetrix.commands import LoadExample, Session
from pymetrix.commands.session import _plugin_imports

MODULE = "pmx_classmethod_plugin_for_tests"
CALL = "pmx_classmethod_test:scaler.scaled"
PLUGIN_SOURCE = f'''
from pymetrix import Dataset
from pymetrix.extension import PluginInfo, api, plugin_context

PLUGIN = PluginInfo(name="pymetrix-classmethod-test", version="0.1")

with plugin_context(PLUGIN):
    class Scaler:
        """A plugin class with a recorded classmethod, as pymetrix_fiscal.DebtProfile.from_data would be."""

        @classmethod
        @api("{CALL}")
        def scaled(cls, data: Dataset, factor: float = 1.0) -> Dataset:
            return Dataset.from_frame(data.frame * factor)
'''


@pytest.fixture()
def plugin(tmp_path, monkeypatch):
    """The plugin, importable from tmp_path as a plugin's package is; its recorded call and plugin record removed
    afterwards, so other tests do not see them."""
    import importlib

    from pymetrix import _api, plugins

    (tmp_path / f"{MODULE}.py").write_text(textwrap.dedent(PLUGIN_SOURCE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(MODULE)
    try:
        yield module
    finally:
        _api.API_CALLS.pop(CALL, None)
        plugins._PLUGINS.pop("pymetrix-classmethod-test", None)
        sys.modules.pop(MODULE, None)


def _session(module) -> Session:
    from pymetrix.extension import Ref, make_call

    s = Session()
    s.run(LoadExample(dataset="sample_macro", name="data"))
    s.run(make_call(CALL, output="scaled", data=Ref("data"), factor=2.0))  # as a plugin's dialog runs its call
    return s


def test_the_script_imports_the_class_of_a_recorded_classmethod_and_runs(plugin):
    s = _session(plugin)
    script = s.script()
    assert "scaled = Scaler.scaled(data, factor=2.0)" in script
    assert f"from {MODULE} import Scaler" in script
    ns: dict = {}
    exec(script, ns)  # noqa: S102 - the script the steps recorded replays (a NameError without the import)
    np.testing.assert_allclose(ns["scaled"].frame.to_numpy(), s.objects["scaled"].frame.to_numpy())
    np.testing.assert_allclose(ns["scaled"].frame.to_numpy(), 2 * s.objects["data"].frame.to_numpy())


def test_a_project_with_the_step_reopens_with_the_same_result_and_script(plugin, tmp_path):
    from pymetrix.commands.project import load_project, save_project

    s = _session(plugin)
    again = load_project(save_project(s, tmp_path / "classmethod.pmx"))
    np.testing.assert_allclose(again.objects["scaled"].frame.to_numpy(), s.objects["scaled"].frame.to_numpy())
    assert again.script() == s.script()


def test_the_matcher_imports_only_classes_called_or_called_through(plugin):
    line = f"from {MODULE} import Scaler\n"
    assert _plugin_imports("x = Scaler.scaled(data, factor=2.0)") == line
    assert _plugin_imports("x = Scaler.scaled(\n    data)") == line
    # not a call on the class: an object's method, an attribute of another name, the name only mentioned
    for code in ("x = data.select('y')", "x = data.Scaler.scaled(data)", "x = obj.scaled(data)", "Scaler = 1",
                 "x = Scaler.factor", "x = scaled(data)"):
        assert _plugin_imports(code) == "", code
