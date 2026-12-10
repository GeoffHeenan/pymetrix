"""Projects keep the model files their import steps read (a Dynare .mod and the files it @#includes, an IRIS
.model), with their original paths and SHA-256: a project opens where the files are missing or have moved, and an
edited file does not change it silently (it keeps the saved model, says so, and Refresh reads the file again).
Projects saved before, which kept only the path, open as they did."""

import hashlib
import json
import shutil
import warnings
import zipfile

import numpy as np
import pytest

from pymetrix.commands import Session, load_project, save_project
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.commands.builtin import ImportDynare, ImportIris, SolveRationalExpectations
except (ImportError, LookupError):  # the plugin is not installed
    ImportDynare = missing("ImportDynare")
    ImportIris = missing("ImportIris")
    SolveRationalExpectations = missing("SolveRationalExpectations")
from pymetrix.models.source_files import ModelFileChanged, source_key

NK = """var y pi i;
varexo ey epi ei;
parameters sig bet kap rho phi;
sig = 1; bet = 0.99; kap = 0.1; rho = 0.8; phi = 1.5;
model;
y = y(+1) - sig*(i - pi(+1)) + ey;
pi = bet*pi(+1) + kap*y + epi;
i = rho*i(-1) + (1-rho)*(phi*pi + 0.5*y) + ei;
end;
shocks;
var ey; stderr 0.5;
var epi; stderr 0.3;
var ei; stderr 0.2;
end;
steady;
check;
stoch_simul(order=1, irf=20) y pi i;
"""

UNIT_IMPACT = -1.9701622  # the policy shock's impact on the output gap at phi = 1.5 (QA: -1.8883758 at phi = 1.8)


@pytest.fixture
def nk_project(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    source = sources / "nk.mod"
    source.write_text(NK, encoding="utf-8")
    s = Session()
    s.run(ImportDynare(str(source), name="nk"))
    s.run(SolveRationalExpectations("nk", name="sol"))
    return s, save_project(s, tmp_path / "nk.pymx"), source


def _quietly(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ModelFileChanged)
        return load_project(path, **kw)


def test_the_project_keeps_the_model_file_with_its_path_and_hash(nk_project):
    s, path, source = nk_project
    assert s.sources == {source_key(source): NK}
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        kept = manifest["sources"][source_key(source)]
        assert z.read(kept["file"]).decode("utf-8") == NK
    assert kept["sha256"] == hashlib.sha256(NK.encode("utf-8")).hexdigest()
    assert s["sol"].Q[0, 2] == pytest.approx(UNIT_IMPACT, abs=1e-7)


def test_a_missing_model_file(nk_project):
    s, path, source = nk_project
    source.unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelFileChanged)  # missing is not changed: nothing to warn about
        reopened = load_project(path)
    assert all(r.ok for r in reopened.history)
    np.testing.assert_allclose(reopened["sol"].Q, s["sol"].Q, atol=1e-12, rtol=0)
    assert reopened.sources == {source_key(source): NK}  # and saved again with it
    again = save_project(reopened, path.with_name("again.pymx"))
    np.testing.assert_allclose(load_project(again)["sol"].Q, s["sol"].Q, atol=1e-12, rtol=0)


def test_a_relocated_project(nk_project, tmp_path):
    s, path, source = nk_project
    elsewhere = tmp_path / "recipient"
    elsewhere.mkdir()
    copied = shutil.copyfile(path, elsewhere / path.name)
    shutil.rmtree(source.parent)
    reopened = load_project(copied)
    np.testing.assert_allclose(reopened["sol"].Q, s["sol"].Q, atol=1e-12, rtol=0)
    assert reopened["nk"].params["phi"] == 1.5


def test_an_edited_model_file_does_not_change_the_project(nk_project):
    """The QA case: phi edited from 1.5 to 1.8 in the file after saving. Opening the project used the edited file
    without a word (the policy shock's impact on the output gap moved from -1.9701622 to -1.8883758)."""
    s, path, source = nk_project
    source.write_text(NK.replace("phi = 1.5", "phi = 1.8"), encoding="utf-8")
    with pytest.warns(ModelFileChanged, match="has changed since the project was saved"):
        reopened = load_project(path)
    assert reopened["nk"].params["phi"] == 1.5
    np.testing.assert_allclose(reopened["sol"].Q, s["sol"].Q, atol=1e-12, rtol=0)
    step = reopened.history[0]
    assert step.ok and any("Refresh" in c and str(source) in c for c in step.cautions)
    assert "nk" in reopened.refreshable()
    reopened.refresh("nk")  # the explicit way to take the file as it is now
    assert reopened["nk"].params["phi"] == 1.8
    reopened.recompute()  # Manual mode: the solution is out of date until recomputed
    assert reopened["sol"].Q[0, 2] == pytest.approx(-1.8883758, abs=1e-7)
    assert reopened.sources[source_key(source)].count("phi = 1.8") == 1
    resaved = save_project(reopened, path.with_name("refreshed.pymx"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelFileChanged)  # the file and the copy agree again
        assert load_project(resaved)["nk"].params["phi"] == 1.8


def test_included_files_are_kept_too(tmp_path):
    folder = tmp_path / "model"
    (folder / "parts").mkdir(parents=True)
    head, _, rest = NK.partition("model;")
    (folder / "parts" / "calibration.inc").write_text("phi = 1.5;\n", encoding="utf-8")
    (folder / "nk.mod").write_text(head.replace(" phi = 1.5;", '\n@#include "parts/calibration.inc"') + "model;" + rest, encoding="utf-8")
    s = Session()
    s.run(ImportDynare(str(folder / "nk.mod"), name="nk"))
    s.run(SolveRationalExpectations("nk", name="sol"))
    assert set(s.sources) == {source_key(folder / "nk.mod"), source_key(folder / "parts" / "calibration.inc")}
    path = save_project(s, tmp_path / "included.pymx")
    (folder / "parts" / "calibration.inc").write_text("phi = 1.8;\n", encoding="utf-8")
    with pytest.warns(ModelFileChanged, match="calibration.inc has changed"):
        assert load_project(path)["nk"].params["phi"] == 1.5
    shutil.rmtree(folder)
    reopened = load_project(path)
    assert reopened["nk"].params["phi"] == 1.5
    np.testing.assert_allclose(reopened["sol"].Q, s["sol"].Q, atol=1e-12, rtol=0)


def test_iris_files_and_typed_read_mod_are_kept(tmp_path):
    from test_iris import IRIS_NK

    iris = tmp_path / "nk.model"
    iris.write_text(IRIS_NK, encoding="utf-8")
    mod = tmp_path / "typed.mod"
    mod.write_text(NK, encoding="utf-8")
    s = Session()
    s.run(ImportIris(str(iris), params="phi=1.5", name="iris"))
    s.run_code(f"typed = read_mod({str(mod)!r})")
    assert s.history[-1].call is not None and s.history[-1].call.function == "pymetrix:read_mod"  # recorded as a call
    path = save_project(s, tmp_path / "both.pymx")
    iris.write_text(IRIS_NK.replace("phi", "phi_renamed"), encoding="utf-8")
    mod.unlink()
    reopened = _quietly(path, trust=True)
    assert all(r.ok for r in reopened.history), [r.error for r in reopened.history]
    assert reopened["typed"].params["phi"] == 1.5
    assert list(map(repr, reopened["iris"].model.equations)) == list(map(repr, s["iris"].model.equations))
    assert "phi_renamed" not in repr(reopened["iris"].model.equations)


def test_projects_saved_without_the_copy_read_the_file_as_before(nk_project, tmp_path):
    """Projects from earlier versions keep only the path: they open by reading the file, as they did."""
    s, path, source = nk_project
    old = tmp_path / "old.pymx"
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(old, "w") as out:
        for item in z.infolist():
            if item.filename.startswith("sources/"):
                continue
            data = z.read(item.filename)
            if item.filename == "manifest.json":
                manifest = json.loads(data)
                del manifest["sources"]
                manifest.pop("source_texts", None)  # and the versions by step (0.1.0a25)
                data = json.dumps(manifest).encode()
            elif item.filename == "commands.json":
                data = json.dumps([{k: v for k, v in e.items() if k != "sources"} for e in json.loads(data)]).encode()
            out.writestr(item, data)
    source.write_text(NK.replace("phi = 1.5", "phi = 1.8"), encoding="utf-8")
    pending = load_project(old)  # rewritten here, so not a project this user saved: nothing outside it is read
    assert "nk" not in pending.objects and pending.history[0].deferred
    assert "reads nk.mod outside the project" in pending.history[0].note
    assert load_project(old, trust=True)["nk"].params["phi"] == 1.8  # trusted: no copy, the file as it is
    source.unlink()
    with pytest.raises(FileNotFoundError):
        load_project(old)


def test_a_live_import_reads_the_file_as_it_is_now(tmp_path):
    """Pinning is for replaying a project's steps: importing the file again in a session reads it afresh."""
    source = tmp_path / "nk.mod"
    source.write_text(NK, encoding="utf-8")
    s = Session()
    s.run(ImportDynare(str(source), name="nk"))
    source.write_text(NK.replace("phi = 1.5", "phi = 1.8"), encoding="utf-8")
    s.run(ImportDynare(str(source), name="nk"))
    assert s["nk"].params["phi"] == 1.8 and "phi = 1.8" in s.sources[source_key(source)]
    s.undo()
    assert s["nk"].params["phi"] == 1.5 and "phi = 1.5" in s.sources[source_key(source)]
