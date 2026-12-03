"""Model files as read by an import step, so a project can keep them (Dynare ``.mod`` files and the files they
``@#include``, IRIS ``.model`` files).

A session step that reads a model file (Model > Import Dynare file, Import IRIS file, or ``read_mod(path)`` /
``read_iris(path)`` in code) records the text of every file it read, by path. ``save_project`` keeps those texts in
the project with their SHA-256, and opening the project reads the model from the copies, not the files: the project
opens where the files are missing or have moved, and gives the same model when they have changed since. If a file is
there and differs from the copy, the copy is still used, and the step says so (a warning, and a caution on the step);
``Session.refresh(name)`` (File > Refresh data...) reads the files again.

Readers call ``read_model_file(path)`` and ``model_file_exists(path)`` instead of reading the disk themselves.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ModelFileChanged", "SourceReads", "digest", "model_file_exists", "read_model_file", "reading_model_files"]


class ModelFileChanged(UserWarning):
    """A project's model file has changed on disk since the project was saved; the project's copy was used."""


def digest(text: str) -> str:
    """The SHA-256 of a model file's text (as read: UTF-8, universal newlines)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class SourceReads:
    """What the model readers read during one step: ``files`` (path -> text, in the order read), and the paths whose
    file on disk differs from the copy used (``changed``) or is missing (``missing``)."""

    pinned: Mapping[str, str] | None = None
    files: dict[str, str] = field(default_factory=dict)
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


_READS: ContextVar[SourceReads | None] = ContextVar("pymetrix_model_file_reads", default=None)


@contextmanager
def reading_model_files(pinned: Mapping[str, str] | None = None) -> Iterator[SourceReads]:
    """Record the model files read inside the block; with ``pinned`` (path -> text), read those paths from it, not
    from the disk."""
    reads = SourceReads(pinned)
    token = _READS.set(reads)
    try:
        yield reads
    finally:
        _READS.reset(token)


def _key(path: str | Path) -> str:
    return str(Path(path))


def model_file_exists(path: str | Path) -> bool:
    """Whether a model file can be read: on disk, or kept by the project being opened."""
    reads = _READS.get()
    if reads is not None and reads.pinned is not None and _key(path) in reads.pinned:
        return True
    return Path(path).is_file()


def read_model_file(path: str | Path) -> str:
    """A model file's text: the project's copy while a project's step is replayed (comparing it with the file, if
    the file is there), else the file's."""
    key = _key(path)
    reads = _READS.get()
    if reads is not None and reads.pinned is not None and key in reads.pinned:
        text = reads.pinned[key]
        file = Path(path)
        if not file.is_file():
            reads.missing.append(key)
        else:
            try:
                now = file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                now = None
            if now is None or digest(now) != digest(text):
                reads.changed.append(key)
    else:
        text = Path(path).read_text(encoding="utf-8")
    if reads is not None:
        reads.files.setdefault(key, text)
    return text
