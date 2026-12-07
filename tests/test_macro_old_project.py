"""A project saved before the DSGE layer moved to the pymetrix-macro plugin opens after the move: with the plugin, its
steps run and give the results they gave then; without it, the project still opens, its steps kept, not run, naming
the plugin, and saving it writes them back unchanged (docs/design/plugin-split.md, stage 2).

The project (tests/fixtures/projects/macro_a25.pymx) and its results (macro_a25.json) were made at 725475d, before the
move, by tests/fixtures/projects/make_macro_a25.py: a template loaded, solved, estimated and swept (four dialogs) and
two recorded calls (an impulse response and ``read_mod``)."""

import importlib.util
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from pymetrix.commands import load_project, save_project

FIXTURES = Path(__file__).parent / "fixtures" / "projects"
PROJECT = FIXTURES / "macro_a25.pymx"
SAVED = json.loads((FIXTURES / "macro_a25.json").read_text(encoding="utf-8"))
STEPS = ["LoadTemplate", "SolveRationalExpectations", "EstimateModel", "ParameterSweep", "Call", "Call"]


def _installed() -> bool:
    if importlib.util.find_spec("pymetrix_macro") is None:
        return False
    from pymetrix.plugins import is_disabled

    return not is_disabled("pymetrix-macro")


def test_the_project_names_its_steps_as_the_core_did():
    with zipfile.ZipFile(PROJECT) as z:
        steps = json.loads(z.read("commands.json"))
    ids = [s.get("id") for s in steps]
    assert ids[:4] == ["pymetrix:load_template", "pymetrix:solve_rational_expectations", "pymetrix:estimate_model",
                       "pymetrix:parameter_sweep"]
    functions = [s["fields"]["function"] for s in steps if s.get("id") == "pymetrix:call"]
    assert functions == ["pymetrix:linear_solution.irf", "pymetrix:read_mod"]


@pytest.mark.skipif(not _installed(), reason="needs the pymetrix-macro plugin")
def test_with_the_plugin_it_runs_and_gives_the_same_results(tmp_path):
    s = load_project(PROJECT)
    assert [type(r.command).__name__ for r in s.history] == STEPS
    assert all(r.ok and not r.skipped for r in s.history), [r.error for r in s.history if not r.ok]
    est = s["est"]
    assert dict(zip(est.params.names, est.params.values)) == pytest.approx(SAVED["est"], rel=1e-6)
    assert est.stats["loglike"] == pytest.approx(SAVED["est_llf"], rel=1e-8)
    assert np.allclose(np.asarray(s["irf"].values)[:, 0, 0], SAVED["irf_y_ey"], rtol=1e-10, atol=1e-12)
    assert [list(np.asarray(r["y", "epi"])) for r in s["runs"].results] == [pytest.approx(r, rel=1e-10) for r in SAVED["runs"]]
    assert {k: float(v) for k, v in s["mod"].model.parameters.values().items()} == SAVED["mod_params"]
    assert type(s["est"]).__module__ == "pymetrix_macro.estimation"
    assert not s.missing_plugins
    again = load_project(save_project(s, tmp_path / "again.pymx"))  # saved again by the plugin: the same results
    assert dict(zip(again["est"].params.names, again["est"].params.values)) == pytest.approx(SAVED["est"], rel=1e-6)


@pytest.mark.skipif(_installed(), reason="the pymetrix-macro plugin is installed")
def test_without_the_plugin_it_opens_with_the_steps_kept_and_the_plugin_named(tmp_path):
    s = load_project(PROJECT)
    assert len(s.history) == len(STEPS)
    assert all(r.skipped and not r.ok for r in s.history)
    assert all("pymetrix-macro" in (r.error or "") for r in s.history), [r.error for r in s.history]
    assert "pymetrix-macro" in s.missing_plugins or any("pymetrix-macro" in v for v in s.missing_plugins.values())
    assert "data" in s.objects and "est" not in s.objects  # the data are there; what the plugin makes is not
    path = save_project(s, tmp_path / "kept.pymx")  # saving keeps the steps as written, for whoever has the plugin
    with zipfile.ZipFile(PROJECT) as old, zipfile.ZipFile(path) as new:
        before, after = json.loads(old.read("commands.json")), json.loads(new.read("commands.json"))
    assert [(a.get("id"), a.get("fields")) for a in after] == [(b.get("id"), b.get("fields")) for b in before]


@pytest.mark.skipif(not _installed(), reason="needs the pymetrix-macro plugin")
def test_the_core_names_every_call_and_dialog_of_the_plugin():
    """pymetrix._macro lists the plugin's recorded calls and dialogs (to name the plugin when a project needs one that
    is missing), and the names pymetrix, pymetrix.models and pymetrix.commands forward to it: exactly what it has."""
    import pymetrix
    import pymetrix.commands
    import pymetrix.models
    from pymetrix import _macro
    from pymetrix.calls import API_CALLS
    from pymetrix.commands.registry import COMMAND_IDS

    assert {c for c, spec in API_CALLS.items() if spec.plugin == "pymetrix-macro"} == _macro.CALLS
    assert {c for c, info in COMMAND_IDS.items() if info.plugin == "pymetrix-macro"} == _macro.DIALOGS
    for old in _macro.MODULES:  # each old path imported first, as other tests do: none hides a name of its package
        importlib.import_module(old)  # (pymetrix.models.occbin_filter is the function, not the module at that path)
    for owner, table in ((pymetrix, _macro.NAMES), (pymetrix.models, _macro.MODEL_NAMES), (pymetrix.commands, _macro.DIALOG_NAMES)):
        for name, where in table.items():
            found = getattr(owner, name)
            assert (found.__name__ if name in _macro.MODULE_NAMES else found.__module__) == f"pymetrix_macro.{where}", (owner, name)
