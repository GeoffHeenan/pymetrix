"""Two imports of one model file, edited in between, replay as each was read (independent QA of 0.1.0a24).

A project kept one copy of each model file by path, so importing the same file twice under different names, with
phi changed from 1.5 to 1.8 in between, saved only the second version: after the file was deleted, reopening gave
both models phi = 1.8 (unit-shock output-gap impacts -1.8883758 for both, where they were -1.9701622 and
-1.8883758). Each step now keeps the versions it read, by content (once each), and replays from them; projects
that keep one copy per path, or only paths, open as they did.
"""

import json
import shutil
import warnings
import zipfile

import pytest

from pymetrix.commands import Session, load_project, save_project
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.commands.builtin import ImportDynare, ImportIris, SolveRationalExpectations
except (ImportError, LookupError):  # the plugin is not installed
    ImportDynare = missing("ImportDynare")
    ImportIris = missing("ImportIris")
    SolveRationalExpectations = missing("SolveRationalExpectations")
from pymetrix.models.source_files import ModelFileChanged

from test_model_sources_in_projects import NK, UNIT_IMPACT

EDITED_IMPACT = -1.8883758  # phi = 1.8


def _open(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ModelFileChanged)
        return load_project(path, trust=True)


def test_two_dynare_imports_of_one_path(tmp_path):
    source = tmp_path / "nk.mod"
    source.write_text(NK, encoding="utf-8")
    s = Session()
    s.run(ImportDynare(str(source), name="first"))
    s.run(SolveRationalExpectations("first", name="sol1"))
    source.write_text(NK.replace("phi = 1.5", "phi = 1.8"), encoding="utf-8")
    s.run(ImportDynare(str(source), name="second"))
    s.run(SolveRationalExpectations("second", name="sol2"))
    assert s["sol1"].Q[0, 2] == pytest.approx(UNIT_IMPACT, abs=1e-7)
    assert s["sol2"].Q[0, 2] == pytest.approx(EDITED_IMPACT, abs=1e-7)
    path = save_project(s, tmp_path / "two.pymx")
    source.unlink()
    reopened = _open(path)
    assert all(r.ok for r in reopened.history), [r.error for r in reopened.history]
    assert reopened["first"].params["phi"] == 1.5 and reopened["second"].params["phi"] == 1.8
    assert reopened["sol1"].Q[0, 2] == pytest.approx(UNIT_IMPACT, abs=1e-7)
    assert reopened["sol2"].Q[0, 2] == pytest.approx(EDITED_IMPACT, abs=1e-7)
    again = _open(save_project(reopened, tmp_path / "again.pymx"))  # saved again from the copies: the same
    assert again["first"].params["phi"] == 1.5 and again["second"].params["phi"] == 1.8
    # recomputing the steps reads the versions they read too
    reopened.recompute(["first", "second"])
    assert reopened["first"].params["phi"] == 1.5 and reopened["second"].params["phi"] == 1.8


def test_two_iris_imports_and_a_shared_edited_include(tmp_path):
    from test_iris import IRIS_NK

    iris = tmp_path / "nk.model"
    iris.write_text(IRIS_NK, encoding="utf-8")
    folder = tmp_path / "model"
    (folder / "parts").mkdir(parents=True)
    head, _, rest = NK.partition("model;")
    include = folder / "parts" / "calibration.inc"
    include.write_text("phi = 1.5;\n", encoding="utf-8")
    (folder / "nk.mod").write_text(head.replace(" phi = 1.5;", '\n@#include "parts/calibration.inc"') + "model;" + rest, encoding="utf-8")
    s = Session()
    s.run(ImportIris(str(iris), params="phi=1.5", name="iris1"))
    s.run(ImportDynare(str(folder / "nk.mod"), name="dyn1"))
    iris.write_text(IRIS_NK.replace("phi", "phi_b"), encoding="utf-8")
    include.write_text("phi = 1.8;\n", encoding="utf-8")
    s.run(ImportIris(str(iris), params="phi_b=1.5", name="iris2"))
    s.run(ImportDynare(str(folder / "nk.mod"), name="dyn2"))
    path = save_project(s, tmp_path / "mixed.pymx")
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
    assert len(manifest["source_texts"]) == 5  # two IRIS files, the .mod once (unchanged), two includes
    iris.unlink()
    shutil.rmtree(folder)
    reopened = _open(path)
    assert all(r.ok for r in reopened.history), [r.error for r in reopened.history]
    assert "phi_b" not in repr(reopened["iris1"].model.equations) and "phi_b" in repr(reopened["iris2"].model.equations)
    assert reopened["dyn1"].params["phi"] == 1.5 and reopened["dyn2"].params["phi"] == 1.8


def test_a_project_with_one_copy_per_path_opens_as_before(tmp_path):
    """Saved by 0.1.0a24: no versions by step, each path's last copy; every step reads that copy."""
    source = tmp_path / "nk.mod"
    source.write_text(NK, encoding="utf-8")
    s = Session()
    s.run(ImportDynare(str(source), name="nk"))
    path = save_project(s, tmp_path / "old.pymx")
    old = tmp_path / "a24.pymx"
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(old, "w") as out:
        for item in z.infolist():
            data = z.read(item)
            if item.filename == "manifest.json":
                manifest = json.loads(data)
                manifest.pop("source_texts", None)
                data = json.dumps(manifest).encode()
            elif item.filename == "commands.json":
                data = json.dumps([{k: v for k, v in e.items() if k != "sources"} for e in json.loads(data)]).encode()
            out.writestr(item, data)
    source.unlink()
    assert _open(old)["nk"].params["phi"] == 1.5
