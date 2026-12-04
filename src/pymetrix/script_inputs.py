"""The files a generated script reads, checked before it computes anything.

A session's script (``Session.script()``, File > Export > Script, a project's ``session.py``) reads its inputs from
their files: the data files Load data read, the model files an import read (a Dynare ``.mod``, an IRIS ``.model``),
a release calendar's table, a saved result. A project keeps those inputs as they were read, so opening it gives the
same numbers whatever the files hold by then; a script cannot, so it lists them at its top with their SHA-256 as read
and calls ``check_inputs`` before its first step: if a file is missing or has changed, the script stops with a message
naming it, rather than compute other numbers without saying so.

``check_inputs(..., check=False)``, or the environment variable ``PYMETRIX_SKIP_INPUT_CHECK=1``, runs the script on
the files as they are now. File > Export > Script with its inputs... (``pymetrix.commands.export_script``) writes a
folder holding the script and the inputs as the project keeps them, which the script reads instead.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path

from .errors import DataError

__all__ = ["InputFileChanged", "check_inputs", "file_sha256"]

SKIP = "PYMETRIX_SKIP_INPUT_CHECK"


class InputFileChanged(DataError):
    """A file a script reads is missing, or has changed since the steps the script was made from read it."""


def file_sha256(path: str | Path) -> str:
    """The SHA-256 of a file's bytes."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _text_sha256(path: Path) -> str | None:
    """The SHA-256 of a text file as the model readers take it (UTF-8, universal newlines), or None."""
    try:
        return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    except (OSError, UnicodeDecodeError):
        return None


def check_inputs(files: Mapping[str, str], check: bool = True) -> None:
    """Stop (``InputFileChanged``) if a file in ``files`` (path -> SHA-256 as read) is missing or has changed.

    ``check=False``, or the environment variable ``PYMETRIX_SKIP_INPUT_CHECK=1``, skips the check: the script then
    reads the files as they are now. A text file read with other line endings (CRLF) than when recorded is the same
    file."""
    if not check or os.environ.get(SKIP, "").strip().lower() in ("1", "true", "yes"):
        return
    problems = []
    for name, expected in files.items():
        path = Path(name)
        if not path.is_file():
            problems.append(f"{name} is missing")
            continue
        if file_sha256(path) != expected and _text_sha256(path) != expected:
            problems.append(f"{name} has changed (SHA-256 recorded {expected[:12]}..., now {file_sha256(path)[:12]}...)")
    if problems:
        raise InputFileChanged(
            "this script's input files are not as its steps read them, so it would compute other numbers: "
            + "; ".join(problems) + ". Restore the files; or open the project, which keeps them as read, and use File > Export > "
            "Script with its inputs...; or run the script on the files as they are now: check_inputs(..., "
            f"check=False), or set the environment variable {SKIP}=1")
