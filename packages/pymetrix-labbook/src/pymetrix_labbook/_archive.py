"""Project files opened with pymetrix's own checks (``pymetrix.extension.open_archive``, extension API 1.15), so a
damaged or hostile ``.pymx`` cannot fill the memory or name a file outside itself before the lab book is read from it:
too many files, a file or the whole too large unpacked, a file packed far more tightly than real data, a path that is
absolute, on a drive or goes through ``..``, and a file that is not a zip archive are each refused with a
``SpecificationError``.
"""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any

from pymetrix.extension import open_archive

__all__ = ["open_project"]


def open_project(path: str | Path | IO[bytes], label: str = "") -> Any:
    """``zipfile.ZipFile(path)``, checked as pymetrix checks the projects it opens (``SpecificationError`` if refused)."""
    return open_archive(path, label)
