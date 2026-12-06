"""Project files opened with pymetrix's own checks, so a damaged or hostile ``.pymx`` cannot fill the memory or name a
file outside itself before the lab book is read from it.

pymetrix releases after 0.1.0a25 (extension API 1.15) give ``pymetrix.extension.open_archive``, which this uses. The older
pymetrix this plugin still supports (0.1.0a25, API 1.13) has no public name for it, so the same checks are made here:
too many files, a file or the whole too large unpacked, a file packed far more tightly than real data, a path that is
absolute, on a drive or goes through ``..``, and a file that is not a zip archive, each refused with a
``SpecificationError``. Drop the local copy once the plugin's floor reaches the release with API 1.15.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import IO, Any, Callable

from pymetrix.errors import SpecificationError

__all__ = ["open_project"]

# as pymetrix._archive (extension API 1.15)
MAX_MEMBERS = 20_000  # files in one archive
MAX_MEMBER_SIZE = 2 * 1024**3  # bytes, one file unpacked
MAX_TOTAL_SIZE = 4 * 1024**3  # bytes, every file unpacked
MAX_RATIO = 1_100  # unpacked to packed size, for files over RATIO_FROM bytes
RATIO_FROM = 16 * 1024**2


def _core() -> Callable[..., zipfile.ZipFile] | None:
    """pymetrix's own ``open_archive`` (extension API 1.15), or None on an older pymetrix."""
    try:
        from pymetrix.extension import open_archive
    except ImportError:  # pymetrix 0.1.0a25: the module has no such name
        return None
    return open_archive


def _escapes(name: str) -> bool:
    path = name.replace("\\", "/")
    return path.startswith("/") or (len(path) > 1 and path[1] == ":") or ".." in path.split("/")


def _check(z: zipfile.ZipFile, label: str) -> None:
    members = z.infolist()
    if len(members) > MAX_MEMBERS:
        raise SpecificationError(f"{label} holds {len(members)} files, more than the {MAX_MEMBERS} pymetrix opens: it is "
                                 "damaged or not a pymetrix file")
    total = 0
    for info in members:
        if _escapes(info.filename):
            raise SpecificationError(f"{label}: {info.filename!r} names a path outside the archive: it is damaged or "
                                     "hostile")
        if info.file_size > MAX_MEMBER_SIZE:
            raise SpecificationError(f"{label}: {info.filename} would unpack to {info.file_size:,} bytes, more than the "
                                     f"{MAX_MEMBER_SIZE:,} pymetrix reads from one file in it")
        if info.file_size > RATIO_FROM and info.file_size > MAX_RATIO * max(info.compress_size, 1):
            raise SpecificationError(f"{label}: {info.filename} is packed {info.file_size // max(info.compress_size, 1):,} "
                                     "times smaller than it unpacks to, far more than real data: it is damaged or hostile")
        total += info.file_size
        if total > MAX_TOTAL_SIZE:
            raise SpecificationError(f"{label} would unpack to more than {MAX_TOTAL_SIZE:,} bytes in all, more than "
                                     "pymetrix opens")


def _local(file: str | Path | IO[bytes], label: str = "") -> zipfile.ZipFile:
    label = label or (Path(file).name if isinstance(file, (str, Path)) else "the archive")
    try:
        z = zipfile.ZipFile(file)
    except zipfile.BadZipFile as exc:
        raise SpecificationError(f"{label} is not a pymetrix file ({exc})") from exc
    try:
        _check(z, label)
    except BaseException:
        z.close()
        raise
    return z


def open_project(path: str | Path | IO[bytes], label: str = "") -> Any:
    """``zipfile.ZipFile(path)``, checked as pymetrix checks the projects it opens (``SpecificationError`` if refused)."""
    core = _core()
    return core(path, label) if core is not None else _local(path, label)
