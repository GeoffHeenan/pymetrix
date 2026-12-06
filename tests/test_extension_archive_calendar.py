"""Extension API 1.15: ``open_archive``, so a plugin opens a project as pymetrix does (pymetrix-labbook), and the
trading calendar (``pymetrix._calendar``'s trading-day functions), so pymetrix-finance need not keep its own copy."""

from __future__ import annotations

import zipfile

import pytest

from pymetrix.errors import SpecificationError


def test_the_version_and_open_archive():
    from pymetrix import _archive
    from pymetrix import extension as ext
    from pymetrix.plugins import API

    assert tuple(map(int, API.split("."))) >= (1, 15)
    assert ext.open_archive is _archive.open_archive and "open_archive" in ext.__all__


@pytest.mark.parametrize("name", ["../escape.txt", "data/../../escape.txt", "/etc/escape.txt", "C:/escape.txt",
                                  "attachments\\..\\..\\escape.txt"])
def test_a_path_outside_the_archive_is_refused(tmp_path, name):
    from pymetrix.commands import Session, load_project, save_project
    from pymetrix.data import Dataset
    from pymetrix.extension import open_archive

    s = Session()
    s.objects["data"] = Dataset.example("sample_macro")
    good = save_project(s, tmp_path / "good.pymx")
    bad = tmp_path / "bad.pymx"
    with zipfile.ZipFile(good) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr(name, b"no")
    with open_archive(good) as z:
        assert "manifest.json" in z.namelist()
    with pytest.raises(SpecificationError, match="outside the archive"):
        open_archive(bad)
    with pytest.raises(SpecificationError, match="outside the archive"):
        load_project(bad)
    for ok in ("a..b/c.txt", "data/..x", "notes/v1.0..2.txt"):  # dots in a name are not a way out
        from pymetrix._archive import _escapes

        assert not _escapes(ok)
