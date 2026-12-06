"""A damaged or hostile project file is refused before the lab book is read from it, as pymetrix refuses the projects
it opens: through ``pymetrix.extension.open_archive`` where pymetrix has it (extension API 1.15), and by the same
checks in the plugin on an older pymetrix (0.1.0a25). Both ways are tested on the same archives."""

import bz2
import io
import struct
import zipfile

import pytest
from pymetrix_labbook import _archive, register, verify
from pymetrix_labbook.audit import AuditTools, read_lab_book
from pymetrix_labbook.cli import main

from pymetrix import Dataset
from pymetrix.commands import FitEquation, Session, save_project
from pymetrix.errors import SpecificationError

register()

GiB = 1024**3


def _has_core() -> bool:
    import pymetrix.extension as ext

    return "open_archive" in getattr(ext, "__all__", ())


@pytest.fixture(params=["core", "local"])
def mode(request, monkeypatch):
    if request.param == "core":
        if not _has_core():
            pytest.skip("this pymetrix has no open_archive (extension API 1.15)")
    else:
        monkeypatch.setattr(_archive, "_core", lambda: None)  # as on pymetrix 0.1.0a25
    return request.param


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    s.run(FitEquation("c ~ y", name="fit"))
    return save_project(s, tmp_path_factory.mktemp("good") / "work.pymx")


def _copy(project, out, extra=(), sizes=None):
    """``project`` rewritten to ``out`` with ``extra`` members ((name, bytes, compression)) added, and the central
    directory's packed and unpacked sizes of each member in ``sizes`` (name -> bytes) set to that: what a hostile file claims."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(project) as src, zipfile.ZipFile(buffer, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        for name, blob, compression in extra:
            dst.writestr(zipfile.ZipInfo(name), blob, compress_type=compression)
    raw = bytearray(buffer.getvalue())
    with zipfile.ZipFile(io.BytesIO(bytes(raw))) as z:
        start = z.start_dir  # the central directory: a record per member, in order
    for name, size in (sizes or {}).items():
        at = start
        while raw[at:at + 4] == b"PK\x01\x02":
            name_len, extra_len, comment_len = struct.unpack_from("<HHH", raw, at + 28)
            if raw[at + 46:at + 46 + name_len].decode() == name:
                struct.pack_into("<II", raw, at + 20, size, size)  # its packed and unpacked sizes (stored)
                break
            at += 46 + name_len + extra_len + comment_len
        else:
            raise AssertionError(f"{name} not found")
    out.write_bytes(bytes(raw))
    return out


def _hostile(project, tmp_path, kind):
    out = tmp_path / f"{kind}.pymx"
    stored = zipfile.ZIP_STORED
    if kind == "too many files":
        return _copy(project, out, [(f"junk/{i}", b"", stored) for i in range(20_001)])
    if kind == "a file too large":
        return _copy(project, out, [("big.bin", b"x" * 10, stored)], {"big.bin": 3 * GiB})
    if kind == "too large in all":
        names = [f"part{i}.bin" for i in range(3)]
        return _copy(project, out, [(n, b"x" * 10, stored) for n in names], {n: 3 * GiB // 2 for n in names})
    if kind == "packed too tightly":
        blob = b"\0" * (17 * 1024**2)
        assert len(bz2.compress(blob)) * 1_100 < len(blob)
        return _copy(project, out, [("session.bin", blob, zipfile.ZIP_BZIP2)])
    if kind == "a path through ..":
        return _copy(project, out, [("../escape.txt", b"no", stored)])
    if kind == "an absolute path":
        return _copy(project, out, [("/etc/escape.txt", b"no", stored)])
    if kind == "a Windows path through ..":
        return _copy(project, out, [("attachments\\..\\..\\escape.txt", b"no", stored)])
    out.write_bytes(b"not a zip archive at all")
    return out


KINDS = {"too many files": "more than the 20000", "a file too large": "would unpack to",
         "too large in all": "bytes in all", "packed too tightly": "times smaller than it unpacks",
         "a path through ..": "outside the archive", "an absolute path": "outside the archive",
         "a Windows path through ..": "outside the archive", "not a zip file": "not a pymetrix file"}


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_hostile_project_is_refused_before_the_lab_book_is_read(project, tmp_path, mode, kind, capsys):
    bad = _hostile(project, tmp_path, kind)
    with pytest.raises(SpecificationError, match=KINDS[kind]):
        verify(bad, replay=False)
    with pytest.raises(SpecificationError, match=KINDS[kind]):
        read_lab_book(bad)
    with pytest.raises(SpecificationError, match=KINDS[kind]):
        AuditTools(bad)
    capsys.readouterr()
    assert main(["show", str(bad)]) == 1
    err = capsys.readouterr().err
    assert KINDS[kind] in err and "Traceback" not in err
    assert not (tmp_path.parent / "escape.txt").exists()


def test_a_sound_project_opens_either_way(project, mode):
    assert verify(project, replay=False).entries > 0
    assert read_lab_book(project).entries
    assert main(["show", str(project)]) == 0


def test_the_core_function_is_used_where_pymetrix_has_it(monkeypatch, project):
    if not _has_core():
        pytest.skip("this pymetrix has no open_archive (extension API 1.15)")
    from pymetrix.extension import open_archive

    assert _archive._core() is open_archive
    calls = []
    monkeypatch.setattr(_archive, "_core", lambda: lambda *a: calls.append(a) or zipfile.ZipFile(a[0]))
    with _archive.open_project(project) as z:
        assert "manifest.json" in z.namelist()
    assert calls


def test_the_local_checks_are_the_cores():
    """The copy for pymetrix 0.1.0a25 keeps to the core's limits (compared where the core has them)."""
    if not _has_core():
        pytest.skip("this pymetrix has no open_archive (extension API 1.15)")
    import pymetrix._archive as core

    for name in ("MAX_MEMBERS", "MAX_MEMBER_SIZE", "MAX_TOTAL_SIZE", "MAX_RATIO", "RATIO_FROM"):
        assert getattr(_archive, name) == getattr(core, name), name
    for name in ("a/b.txt", "../x", "a/../../x", "/x", "C:/x", "a\\..\\x", "a..b/c", "..a/b"):
        assert _archive._escapes(name) == core._escapes(name), name
