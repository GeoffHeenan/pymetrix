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
    assert _sha(path) == before
    return s


@pytest.fixture
def made_on_posix(tmp_path):
    """A project made where the model file has a POSIX path, saved, and the original folder removed."""
    if sys.platform == "win32":
        pytest.skip("makes the project on POSIX")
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
