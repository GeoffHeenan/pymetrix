"""Opening a project that is not trusted reads nothing outside it: its steps replay from the copies it keeps, the
original files are neither read nor looked at, a model file's @#include is found only among the copies, and a step
whose file or data service the project keeps no copy of is kept pending (not run) until it is run. A project this user
saved (or chose to trust) keeps reading its files as before: the "source file has changed" notices, files kept as
references. Model files read from disk do not include files outside the model's folder."""

import builtins
import dataclasses
import io
import json
import os
import warnings
import zipfile

import pytest

from pymetrix.commands import LoadData, Session, load_project, save_project
from _macro import missing  # noqa: E402 - stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.commands.builtin import ImportDynare, SolveRationalExpectations
except (ImportError, LookupError):  # the plugin is not installed
    ImportDynare, SolveRationalExpectations = missing("ImportDynare", "SolveRationalExpectations")
from pymetrix.commands.project import SourceFileChanged
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.models.dynare_macros import MacroError, expand_macros
except (ImportError, LookupError):  # the plugin is not installed
    MacroError, expand_macros = missing("MacroError", "expand_macros")
from pymetrix.models.source_files import ModelFileChanged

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
"""


@pytest.fixture
def stranger(monkeypatch, tmp_path_factory):
    """Open projects as another user would: one who trusts nothing yet."""

    def become() -> None:
        monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path_factory.mktemp("another_user")))

    return become


@pytest.fixture
def untouchable(monkeypatch):
    """Fail loudly if anything under the given folders is looked at or opened."""
    folders: list[str] = []
    touched: list[str] = []

    def check(path) -> None:
        text = os.fspath(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
        text = text.decode() if isinstance(text, bytes) else text
        if text and any(os.path.abspath(text).startswith(f) for f in folders):
            touched.append(text)
            raise AssertionError(f"read outside the project: {text}")

    def wrap(original):
        def spy(path, *args, **kw):
            check(path)
            return original(path, *args, **kw)
        return spy

    for module, name in ((os, "stat"), (os, "lstat"), (os, "open"), (builtins, "open"), (io, "open")):
        monkeypatch.setattr(module, name, wrap(getattr(module, name)))

    def guard(*paths) -> list[str]:
        folders.extend(os.path.abspath(p) + os.sep for p in paths)
        return touched

    return guard


def _csv_project(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    file = data / "input.csv"
    file.write_text("time,y\n2024Q1,5\n2024Q2,6\n", encoding="utf-8")
    s = Session()
    s.run(LoadData(str(file), time="time", freq="Q"))
    project = save_project(s, tmp_path / "copy.pymx")
    file.write_text("time,y\n2024Q1,97\n2024Q2,98\n", encoding="utf-8")
    stamp = file.stat().st_mtime + 60
    os.utime(file, (stamp, stamp))
    return project, data


def test_an_untrusted_open_does_not_look_at_the_original_data_file(tmp_path, stranger, untouchable):
    project, data = _csv_project(tmp_path)
    stranger()
    touched = untouchable(data)
    with warnings.catch_warnings():
        warnings.simplefilter("error", SourceFileChanged)  # the file is not compared: no notice
        opened = load_project(project)
    assert touched == []
    assert opened["data"]["y"].tolist() == [5, 6]  # the project's copy
    assert opened.history[0].ok and not opened.history[0].cautions


def test_a_trusted_open_keeps_the_changed_file_notice(tmp_path):
    project, _ = _csv_project(tmp_path)
    with pytest.warns(SourceFileChanged, match="the source file has changed since import"):
        opened = load_project(project)  # saved by this user
    assert opened["data"]["y"].tolist() == [5, 6]
    assert any("Using the saved copy" in c for c in opened.history[0].cautions)


def test_a_stranger_who_trusts_the_project_gets_the_notice(tmp_path, stranger):
    project, _ = _csv_project(tmp_path)
    stranger()
    with pytest.warns(SourceFileChanged):
        load_project(project, trust=True)
    with pytest.warns(SourceFileChanged):
        load_project(project)  # trusted from now on


def test_saving_a_project_opened_untrusted_does_not_make_it_trusted(tmp_path, stranger):
    project, _ = _csv_project(tmp_path)
    stranger()
    opened = load_project(project)
    again = save_project(opened, tmp_path / "again.pymx")
    with warnings.catch_warnings():
        warnings.simplefilter("error", SourceFileChanged)
        load_project(again)


def _model_folder(tmp_path):
    folder = tmp_path / "model"
    (folder / "parts").mkdir(parents=True)
    head, _, rest = NK.partition("model;")
    (folder / "parts" / "calibration.inc").write_text("phi = 1.5;\n", encoding="utf-8")
    (folder / "nk.mod").write_text(head.replace(" phi = 1.5;", '\n@#include "parts/calibration.inc"') + "model;" + rest,
                                   encoding="utf-8")
    return folder


def _without(project, out, keep):
    """The project rewritten without the copies of the model files ``keep`` refuses (as a project made elsewhere)."""
    with zipfile.ZipFile(project) as z, zipfile.ZipFile(out, "w") as w:
        manifest = json.loads(z.read("manifest.json"))
        dropped = {info["file"] for p, info in manifest["sources"].items() if not keep(p)}
        dropped_sha = {info["sha256"] for p, info in manifest["sources"].items() if not keep(p)}
        manifest["sources"] = {p: info for p, info in manifest["sources"].items() if keep(p)}
        manifest["source_texts"] = {sha: f for sha, f in manifest.get("source_texts", {}).items() if sha not in dropped_sha}
        for item in z.infolist():
            if item.filename in dropped:
                continue
            data = json.dumps(manifest).encode() if item.filename == "manifest.json" else z.read(item.filename)
            w.writestr(item, data)
    return out


def test_an_untrusted_open_reads_the_model_and_its_includes_from_the_copies(tmp_path, stranger, untouchable):
    folder = _model_folder(tmp_path)
    s = Session()
    s.run(ImportDynare(str(folder / "nk.mod"), name="nk"))
    s.run(SolveRationalExpectations("nk", name="sol"))
    project = save_project(s, tmp_path / "nk.pymx")
    (folder / "parts" / "calibration.inc").write_text("phi = 1.8;\n", encoding="utf-8")
    stranger()
    touched = untouchable(folder)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelFileChanged)  # the files are not compared with the copies
        opened = load_project(project)
    assert touched == []
    assert opened["nk"].params["phi"] == 1.5 and "sol" in opened.objects


def test_an_include_the_project_does_not_keep_is_refused_without_touching_the_disk(tmp_path, stranger, untouchable):
    folder = _model_folder(tmp_path)
    s = Session()
    s.run(ImportDynare(str(folder / "nk.mod"), name="nk"))
    s.run(SolveRationalExpectations("nk", name="sol"))
    project = _without(save_project(s, tmp_path / "nk.pymx"), tmp_path / "partial.pymx", lambda p: p.endswith("nk.mod"))
    stranger()
    touched = untouchable(folder)
    opened = load_project(project)
    assert touched == []
    step, solve = opened.history
    assert step.deferred and not step.ok and "nk" not in opened.objects
    assert "not run on opening: reads the included file parts/calibration.inc outside the project" in step.note
    assert solve.deferred  # it uses the model: it waits with it


def test_running_a_pending_step_reads_the_file(tmp_path, stranger):
    folder = _model_folder(tmp_path)
    s = Session()
    s.run(ImportDynare(str(folder / "nk.mod"), name="nk"))
    project = _without(save_project(s, tmp_path / "nk.pymx"), tmp_path / "partial.pymx", lambda p: p.endswith("nk.mod"))
    stranger()
    opened = load_project(project)
    assert opened.history[0].deferred
    opened.compute()  # the user runs it: it reads the include from disk
    assert opened["nk"].params["phi"] == 1.5 and opened.history[0].ok


def test_a_trusted_open_reads_an_include_not_kept_from_disk(tmp_path, stranger):
    folder = _model_folder(tmp_path)
    s = Session()
    s.run(ImportDynare(str(folder / "nk.mod"), name="nk"))
    project = _without(save_project(s, tmp_path / "nk.pymx"), tmp_path / "partial.pymx", lambda p: p.endswith("nk.mod"))
    stranger()
    assert load_project(project, trust=True)["nk"].params["phi"] == 1.5


GDP = b"observation_date,GDP\n2024-01-01,121.5\n2024-04-01,125\n2024-07-01,127.5\n"


def _connector_project(tmp_path, monkeypatch, *, seconds=None):
    """A project with a Load from connector step and no copy of the data it read (as a project made elsewhere)."""
    from pymetrix.commands.data_tools import LoadFromConnector
    from pymetrix.ext import connectors

    monkeypatch.setattr(connectors, "_get", lambda url: GDP)
    s = Session()
    s.run(LoadFromConnector("fred", "GDP", name="gdp"))
    if seconds is not None:
        s.history[0] = dataclasses.replace(s.history[0], seconds=seconds)
    project = save_project(s, tmp_path / "gdp.pymx")
    out = tmp_path / "nocopy.pymx"
    with zipfile.ZipFile(project) as z, zipfile.ZipFile(out, "w") as w:
        manifest = json.loads(z.read("manifest.json"))
        manifest["datasets"] = [n for n in manifest["datasets"] if n != "gdp"]
        manifest.pop("loads", None)
        commands = [{k: v for k, v in e.items() if k != "loaded"} for e in json.loads(z.read("commands.json"))]
        for item in z.infolist():
            if item.filename.startswith("data/"):
                continue
            data = {"manifest.json": json.dumps(manifest).encode(), "commands.json": json.dumps(commands).encode()}.get(
                item.filename) or z.read(item.filename)
            w.writestr(item, data)
    return out


def test_a_connector_load_without_a_copy_stays_pending_on_an_untrusted_open(tmp_path, monkeypatch, stranger):
    from pymetrix.ext import connectors

    project = _connector_project(tmp_path, monkeypatch)
    asked = []
    monkeypatch.setattr(connectors, "_get", lambda url: asked.append(url) or GDP)
    stranger()
    opened = load_project(project)
    assert asked == [] and "gdp" not in opened.objects
    step = opened.history[0]
    assert step.deferred and step.note == ("not run on opening: reads fred outside the project, which is not trusted; "
                                           "run it to read it")
    resaved = save_project(opened, tmp_path / "resaved.pymx")  # still pending, saved as such
    assert load_project(resaved).history[0].deferred and asked == []
    opened.compute()  # the user runs it
    assert len(asked) == 1 and opened["gdp"]["gdp"].tolist() == [121.5, 125.0, 127.5]


def test_a_connector_load_without_a_copy_is_read_on_a_trusted_open(tmp_path, monkeypatch, stranger):
    from pymetrix.ext import connectors

    project = _connector_project(tmp_path, monkeypatch)
    asked = []
    monkeypatch.setattr(connectors, "_get", lambda url: asked.append(url) or GDP)
    stranger()
    opened = load_project(project, trust=True)
    assert len(asked) == 1 and opened.history[0].ok


def test_a_reference_is_not_looked_at_on_an_untrusted_open(tmp_path, stranger, untouchable):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    data = tmp_path / "data"
    data.mkdir()
    file = data / "big.parquet"
    pq.write_table(pa.table({"year": [2001, 2002, 2001, 2002], "id": [1, 1, 2, 2], "x": [1.0, 2.0, 3.0, 4.0]}), file)
    s = Session()
    s.run(LoadData(str(file), time="year", entity="id", freq="Y", name="big", embed=False))
    project = save_project(s, tmp_path / "ref.pymx")
    assert load_project(project)["big"].frame.shape == s["big"].frame.shape  # own project: read from the file
    stranger()
    touched = untouchable(data)
    opened = load_project(project)
    assert touched == [] and "big" not in opened.objects
    assert opened.history[0].deferred and "reads big.parquet outside the project" in opened.history[0].note


# includes on disk stay in the model's folder


def test_includes_outside_the_models_folder_are_refused(tmp_path):
    (tmp_path / "shared.inc").write_text("x\n", encoding="utf-8")
    model = tmp_path / "model"
    (model / "sub").mkdir(parents=True)
    (model / "sub" / "part.inc").write_text("@#include \"sub/../inside.inc\"\n", encoding="utf-8")  # from the model's folder
    (model / "inside.inc").write_text("inside\n", encoding="utf-8")
    assert expand_macros('@#include "sub/part.inc"\n', base=model)[0].split() == ["inside"]  # ../ within the folder
    assert expand_macros('@#includepath "sub"\n@#include "../inside.inc"\n', base=model)[0].split() == ["inside"]
    for text in ('@#include "../shared.inc"\n', f'@#include "{tmp_path / "shared.inc"}"\n', '@#includepath "../"\n',
                 f'@#includepath "{tmp_path}"\n', '@#include "sub/../../shared.inc"\n'):
        with pytest.raises(MacroError, match="outside the model file's folder"):
            expand_macros(text, base=model)


def test_a_model_named_in_the_current_folder_includes_from_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "part.inc").write_text("p\n", encoding="utf-8")
    assert expand_macros('@#include "part.inc"\n', base=".")[0].split() == ["p"]
    with pytest.raises(MacroError, match="outside the model file's folder"):
        expand_macros('@#include "../part.inc"\n', base=".")
