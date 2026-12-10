"""Writing a file so that a failed write never leaves it half-written: the new content goes to a temporary file
beside it, which replaces the file only once it is complete. Until then the previous file, if there is one, is as
it was.

Files that several sessions or processes may replace (projects) are replaced under ``save_lock``: a lock file beside
the file (``.<name>.lock``), created exclusively, so that checking what is on disk and replacing it happen as one step
for every pymetrix that saves there. It works the same on Windows, macOS and Linux, and a lock left by a process that
stopped while holding it is taken over once it is ``STALE_LOCK`` seconds old."""

from __future__ import annotations

import hashlib
import os
import secrets
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from .errors import PyMetrixError

LOCK_WAIT = 10.0  # seconds a save waits for another pymetrix's save of the same file
STALE_LOCK = 60.0  # seconds: a lock older than this was left by a process that stopped while holding it


class LockTimeout(PyMetrixError, TimeoutError):
    """Another process held the file's save lock for longer than ``LOCK_WAIT`` seconds."""


@contextmanager
def replacing(path: str | Path, check: Callable[[Path], None] | None = None) -> Iterator[Path]:
    """A temporary path beside ``path`` to write to; when the block ends without an error it replaces ``path``,
    otherwise it is removed and ``path`` is untouched. With ``check``, the replacement happens under ``save_lock``,
    after ``check(path)`` returns: it raises to leave ``path`` as it is (the temporary file is removed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # its own name, even for two writers of the same file in one process (two sessions saving one project)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        yield tmp
        if check is None:
            replace(tmp, path)
        else:
            with save_lock(path):
                check(path)
                replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def file_digest(path: str | Path) -> str:
    """The SHA-256 of a file's bytes, read in blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lock_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(f".{path.name}.lock")


@contextmanager
def save_lock(path: str | Path, wait: float | None = None) -> Iterator[None]:
    """Hold ``path``'s save lock (``.<name>.lock`` beside it) for the block: created exclusively (``O_EXCL``, atomic on
    every platform and on network shares), removed afterwards. Waits up to ``wait`` seconds (``LOCK_WAIT``) for another
    holder, then raises ``LockTimeout``; a lock older than ``STALE_LOCK`` seconds is taken over."""
    lock = lock_path(path)
    deadline = time.monotonic() + (LOCK_WAIT if wait is None else wait)
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):  # held (on Windows also: being removed by its holder)
            try:
                if time.time() - lock.stat().st_mtime > STALE_LOCK:
                    with suppress(OSError):
                        lock.unlink()
                    continue
            except FileNotFoundError:
                continue  # released meanwhile
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise LockTimeout(f"{Path(path).name} is being saved by another session (its lock file {lock.name} is "
                                  "held); try again in a moment") from None
            time.sleep(0.02)
            continue
        try:
            os.write(fd, str(os.getpid()).encode())
        finally:
            os.close(fd)
        break
    try:
        yield
    finally:
        with suppress(OSError):
            lock.unlink()


def replace(tmp: Path, path: Path) -> None:
    """``tmp`` in place of ``path`` (an atomic rename), retried briefly while a sync tool (OneDrive) holds a lock."""
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.05 * (attempt + 1))
