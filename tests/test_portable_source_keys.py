"""A project keeps the model files its steps read under keys that are the same on every system (``source_key``), so a
project saved on Linux or macOS opens on Windows, and one saved on Windows opens on Linux or macOS, from the copies it
keeps once the original files are gone. Projects saved before (each system's own spelling of the path) open too. The
recorded path in the step and its code stays as written, and a project that is not trusted still reads nothing
outside itself."""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
import pytest

from pymetrix.commands import Session, load_project, save_project
from pymetrix.models import source_files
from pymetrix.models.source_files import source_key
from _macro import missing  # stand-ins for the pymetrix-macro plugin's names (tests/_macro.py)
try:  # the DSGE layer, the pymetrix-macro plugin's (without it, the tests that use it skip: tests/_macro.py)
    from pymetrix.commands.builtin import ImportDynare
except (ImportError, LookupError):  # the plugin is not installed
    ImportDynare = missing("ImportDynare")

MODEL = """var x;
varexo e;
parameters a;
a = .7;
model; x = a*x(-1) + e; end;
initval; x = 0; end;
"""
NAME = "Modèle – cafè.mod"
IRF = [1, .7, .49, .343]

needs_macro = pytest.mark.skipif(not ImportDynare, reason="reads Dynare files: the pymetrix-macro plugin's")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="a path with backslashes is a plain file name only on POSIX")


class _WindowsSpelling(type(Path())):
    """A path as Windows writes it (backslashes), standing in for ``pathlib.Path`` on Windows: a path saved on Linux
    is then spelt differently by the system that opens the project, and the file it names is not there."""

    def __str__(self) -> str:
        return super().__str__().replace("/", "\\")


def test_the_key_is_the_same_whichever_system_writes_the_path():
    posix = "/home/runner/work/fixtures/Émetteur – sources originales/" + NAME
    assert source_key(posix) == posix  # projects saved on Linux and macOS before: already this key
    assert source_key(str(PureWindowsPath(posix))) == posix  # the same path as Windows writes it
    assert source_key(PurePosixPath(posix)) == posix
    windows = "D:\\a\\fixtures\\Émetteur – sources originales\\" + NAME
    assert source_key(windows) == "D:/a/fixtures/Émetteur – sources originales/" + NAME  # projects saved on Windows before
    assert source_key(PureWindowsPath(windows)) == source_key(windows) == source_key(windows.replace("\\", "/"))
    assert source_key("./parts/calibration.inc") == source_key("parts\\calibration.inc") == "parts/calibration.inc"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rekeyed(project, out, key):
    """The project with the keys of the model files it keeps (manifest and steps) written as ``key`` writes them: as
    another system, or an earlier release, saved them."""
    with zipfile.ZipFile(project) as z, zipfile.ZipFile(out, "w") as w:
        for item in z.infolist():
            data = z.read(item.filename)
            if item.filename == "manifest.json":
                manifest = json.loads(data)
                manifest["sources"] = {key(p): info for p, info in manifest["sources"].items()}
                data = json.dumps(manifest).encode()
            elif item.filename == "commands.json":
                entries = json.loads(data)
                for e in entries:
                    if e.get("sources"):
                        e["sources"] = {key(p): sha for p, sha in e["sources"].items()}
                data = json.dumps(entries).encode()
            w.writestr(item, data)
    return out


def _check_replayed(path, recorded):
    """Opened (not trusted: nothing outside it is read) from the copy it keeps: the model is there, not deferred, its
    step and code still name the file as recorded, and the project's bytes are unchanged."""
    before = _sha(path)
    s = load_project(path)
    record = next(r for r in s.history if "policy" in r.outputs)
    assert record.ok and not record.deferred, record.note
    assert "outside the project" not in (record.note or "")
    np.testing.assert_allclose(s["policy"].solve().irf(3).values[:, 0, 0], IRF, atol=1e-10, rtol=0)
    assert record.code == f"policy = read_mod({recorded!r})"  # the logical path, as written
    assert repr(recorded) + ":" in s.script()  # and so the script's input files name it
    assert _sha(path) == before
    return s


@pytest.fixture
def made_on_posix(tmp_path):
    """A project made where the model file has a POSIX path, saved, and the original folder removed."""
    if sys.platform == "win32":
        pytest.skip("makes the project on POSIX")
    if not ImportDynare:
        pytest.skip("reads a Dynare file: the pymetrix-macro plugin's")
    folder = tmp_path / "Émetteur – sources originales"
    folder.mkdir()
    source = folder / NAME
    source.write_text(MODEL, encoding="utf-8")
    s = Session()
    s.run_code(f"policy = read_mod({str(source)!r})")
    path = save_project(s, tmp_path / "Prévision – modèle.pymx")
    source.unlink()
    folder.rmdir()
    return path, str(source)


def test_a_project_saved_on_posix_opens_where_paths_are_spelt_with_backslashes(made_on_posix, monkeypatch):
    path, recorded = made_on_posix
    with zipfile.ZipFile(path) as z:
        assert recorded in json.loads(z.read("manifest.json"))["sources"]  # kept under the path as the step wrote it
    monkeypatch.setattr(source_files, "Path", _WindowsSpelling)  # opened as Windows writes paths: \home\...
    _check_replayed(path, recorded)


@needs_macro
@posix_only
def test_a_project_saved_on_windows_opens_on_posix(tmp_path, monkeypatch):
    """A Windows path (D:\\a\\...) is a plain file name on POSIX: the project is made with it, as on Windows, then
    opened elsewhere once it is gone, with the keys of this release and those Windows wrote before."""
    maker = tmp_path / "maker"
    maker.mkdir()
    windows = "D:\\a\\fixtures\\Émetteur – sources originales\\" + NAME
    (maker / windows).write_text(MODEL, encoding="utf-8")
    monkeypatch.chdir(maker)
    s = Session()
    s.run_code(f"policy = read_mod({windows!r})")
    path = save_project(s, tmp_path / "Prévision – modèle.pymx")
    (maker / windows).unlink()
    with zipfile.ZipFile(path) as z:
        assert set(json.loads(z.read("manifest.json"))["sources"]) == {source_key(windows)}
    monkeypatch.chdir(tmp_path)
    _check_replayed(path, windows)
    legacy = _rekeyed(path, tmp_path / "Copie – a26.pymx", lambda p: str(PureWindowsPath(p)))  # as Windows saved it before
    with zipfile.ZipFile(legacy) as z:
        assert set(json.loads(z.read("manifest.json"))["sources"]) == {windows}
    reopened = _check_replayed(legacy, windows)
    again = save_project(reopened, tmp_path / "Renvoi.pymx")  # saved again: under this release's key, once
    with zipfile.ZipFile(again) as z:
        assert set(json.loads(z.read("manifest.json"))["sources"]) == {source_key(windows)}
    _check_replayed(again, windows)


def test_legacy_backslash_keys_of_a_posix_path_are_found(made_on_posix, tmp_path):
    path, recorded = made_on_posix
    legacy = _rekeyed(path, tmp_path / "legacy.pymx", lambda p: str(PureWindowsPath(p)))
    _check_replayed(legacy, recorded)


def test_untrusted_projects_still_read_nothing_outside_themselves(made_on_posix, tmp_path):
    """Only the lookup of the kept copy is portable: a file the project keeps no copy of is still not read."""
    path, recorded = made_on_posix
    Path(recorded).parent.mkdir()
    Path(recorded).write_text(MODEL, encoding="utf-8")  # the file is there again...
    stripped = _rekeyed(path, tmp_path / "other.pymx", lambda p: p + ".elsewhere")  # ...but the copy is another file's
    s = load_project(stripped)
    record = next(r for r in s.history if "policy" in r.outputs)
    assert record.deferred and "policy" not in s.objects
    assert f"reads {NAME} outside the project, which is not trusted" in record.note


def test_a_store_keeps_its_folder_as_written(monkeypatch):
    """A forecast store's folder is written in a step's code as given, not as this system spells the path."""
    from pymetrix import forecasting
    from pymetrix.commands.forecasting import CompareRounds

    monkeypatch.setattr(forecasting, "Path", _WindowsSpelling)
    step = CompareRounds("Mars – base", "Avril – révisé", folder="/home/runner/Historique – rondes")
    assert "ForecastStore('/home/runner/Historique – rondes')" in step.to_code()
    assert step.to_call().receiver["value"] == "/home/runner/Historique – rondes"
    assert os.fspath(forecasting.ForecastStore("rounds").given) == "rounds"


# A Dynare model whose calibration is nested: the entry file includes parts/calibration.inc, which includes two files
# both named valeurs.inc, the second found through @#includepath. An AR(1) with persistence a + b; the project imports
# it twice, with the first leaf edited in between, so each step keeps its own version of that leaf.
NESTED = {
    "Modèle – principal.mod": "var x;\nvarexo e;\nparameters a b;\n@#include \"parts/calibration.inc\"\n"
                              "model; x = (a+b)*x(-1) + e; end;\ninitval; x = 0; end;\n",
    "parts/calibration.inc": "@#include \"parts/étalonnage/valeurs.inc\"\n@#includepath \"parts/ajustement\"\n"
                             "@#include \"valeurs.inc\"\n",
    "parts/étalonnage/valeurs.inc": "a = 0.6;\n",
    "parts/ajustement/valeurs.inc": "b = 0.1;\n",
}
EDITED = "parts/étalonnage/valeurs.inc"
NESTED_IRFS = {"base": [1, .7, .49, .343], "revised": [1, .4, .16, .064]}


def _nested_project(folder, write, out):
    """Import the nested model from ``folder`` (a path as a step records it, in its own flavour), edit the first leaf
    and import it again; save to ``out``. ``write(relative, text)`` writes a file under the folder."""
    for rel, text in NESTED.items():
        write(rel, text)
    joined = PureWindowsPath(folder) if isinstance(folder, PureWindowsPath) else PurePosixPath(folder)
    entry = str(joined / "Modèle – principal.mod")
    s = Session()
    s.run(ImportDynare(entry, name="base"))
    write(EDITED, "a = 0.3;\n")
    s.run(ImportDynare(entry, name="revised"))
    return save_project(s, out), entry, {rel: source_key(joined / rel) for rel in NESTED}


def _check_nested(path, entry, keys):
    """The whole include graph is kept under distinct keys, each step pins its own version of the edited leaf, both
    models replay from the copies (not trusted, so nothing outside the project is read), with both responses, and the
    project's bytes are unchanged."""
    with zipfile.ZipFile(path) as z:
        manifest = json.loads(z.read("manifest.json"))
        steps = [e for e in json.loads(z.read("commands.json")) if e.get("sources")]
    assert {source_key(p) for p in manifest["sources"]} == set(keys.values())  # 4 paths, two of them valeurs.inc
    assert len(manifest["source_texts"]) == 5
    pins = [{source_key(p): sha for p, sha in e["sources"].items()} for e in steps]
    assert len(pins) == 2 and all(set(p) == set(keys.values()) for p in pins)
    leaf = keys[EDITED]
    assert pins[0][leaf] != pins[1][leaf] and all(pins[0][k] == pins[1][k] for k in keys.values() if k != leaf)
    before = _sha(path)
    s = load_project(path)
    for name, irf in NESTED_IRFS.items():
        record = next(r for r in s.history if name in r.outputs)
        assert record.ok and not record.deferred, record.note
        assert record.command.path == entry  # the logical path, as recorded
        np.testing.assert_allclose(s[name].solve().irf(3).values[:, 0, 0], irf, atol=1e-10, rtol=0)
    assert _sha(path) == before
    return s


def _resaved(s, path, entry, keys):
    """Saved again and reopened: both versions of the leaf, and both models, survive."""
    again = save_project(s, path)
    _check_nested(again, entry, keys)
    return again


@needs_macro
def test_nested_includes_saved_on_posix_open_where_paths_are_spelt_with_backslashes(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("makes the project on POSIX")
    from pymetrix_macro import dynare

    folder = tmp_path / "Émetteur – sources"

    def write(rel, text):
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text, encoding="utf-8")

    path, entry, keys = _nested_project(PurePosixPath(folder), write, tmp_path / "Prévision – modèle.pymx")
    for file in sorted(folder.rglob("*"), reverse=True):  # the whole source tree is gone
        file.unlink() if file.is_file() else file.rmdir()
    folder.rmdir()
    monkeypatch.setattr(source_files, "Path", _WindowsSpelling)  # opened as Windows writes paths
    monkeypatch.setattr(dynare, "Path", _WindowsSpelling)
    s = _check_nested(path, entry, keys)
    s = _check_nested(_resaved(s, tmp_path / "Copie – reçue.pymx", entry, keys), entry, keys)
    legacy = _rekeyed(path, tmp_path / "legacy.pymx", lambda p: str(PureWindowsPath(p)))  # keys as Windows spelt them
    _check_nested(legacy, entry, keys)


@needs_macro
@posix_only
def test_nested_includes_saved_on_windows_open_on_posix(tmp_path, monkeypatch):
    """A Windows path is a plain file name on POSIX: the files are made with their Windows paths as names (as on
    Windows), the project saved, the files removed, and the project opened from its copies: its includes are found
    under the model file's Windows folder, not under '.', which is what this system's Path makes its folder."""
    maker = tmp_path / "maker"
    maker.mkdir()
    folder = PureWindowsPath("D:\\a\\fixture\\Émetteur – sources")

    def write(rel, text):
        (maker / str(folder / rel)).write_text(text, encoding="utf-8")

    monkeypatch.chdir(maker)
    path, entry, keys = _nested_project(folder, write, tmp_path / "Prévision – modèle.pymx")
    assert all(k.startswith("D:/a/fixture/Émetteur – sources/") for k in keys.values())
    for file in maker.iterdir():
        file.unlink()
    monkeypatch.chdir(tmp_path)
    s = _check_nested(path, entry, keys)
    _check_nested(_resaved(s, tmp_path / "Copie – reçue.pymx", entry, keys), entry, keys)
    legacy = _rekeyed(path, tmp_path / "Copie – a26.pymx", lambda p: str(PureWindowsPath(p)))  # as Windows saved it before
    with zipfile.ZipFile(legacy) as z:
        assert all("\\" in p and "/" not in p for p in json.loads(z.read("manifest.json"))["sources"])
    s = _check_nested(legacy, entry, keys)
    _check_nested(_resaved(s, tmp_path / "Renvoi.pymx", entry, keys), entry, keys)


@needs_macro
def test_recorded_paths_keep_their_own_flavour():
    from pymetrix_macro.dynare_macros import recorded_path

    assert recorded_path("D:\\a\\Émetteur\\m.mod").parent == PureWindowsPath("D:\\a\\Émetteur")
    assert isinstance(recorded_path("D:/a/m.mod"), PureWindowsPath)
    assert isinstance(recorded_path("\\\\server\\share\\m.mod"), PureWindowsPath)
    assert recorded_path("/home/runner/m.mod").parent == PurePosixPath("/home/runner")
    assert isinstance(recorded_path("parts/m.mod"), PurePosixPath)


@needs_macro
@pytest.mark.parametrize("include", ["../dehors.inc", "/etc/dehors.inc", "C:\\dehors.inc", "\\dehors.inc",
                                     "parts\\..\\..\\dehors.inc"])
def test_includes_outside_the_model_folder_are_still_refused(tmp_path, include):
    from pymetrix_macro.dynare_macros import MacroError, expand_macros

    with pytest.raises(MacroError, match="outside the model file's folder"):
        expand_macros(f'@#include "{include}"\n', base=str(tmp_path))
    with pytest.raises(MacroError, match="outside the model file's folder"):
        expand_macros(f'@#include "{include}"\n', base="D:\\a\\model")
