"""Progress and cancelling for long steps.

A long computation (MCMC chains, bootstrap draws, backtest origins, sweeps, rolling windows) calls ``report`` as it
goes: how far it is (0 to 1) and what it is doing. When the desktop app runs a step in the background it opens a
``task``; ``report`` then updates that task's progress bar and, if Cancel was pressed, stops the step by raising
``Cancelled``. Outside a task (scripts, notebooks, tests) ``report`` does nothing and costs almost nothing.

Cancelling is cooperative: a step stops where it reports. A computation that never reports runs to its end, and is
recorded. A step that does report and is cancelled after its last report (while it finishes up) is stopped by the
session before its results are put in place: ``Session.run`` checks once more before publishing them, so a late
Cancel leaves the previous results, their versions and History as they were. Past that check the results are
committed: ``Task.cancel`` then returns False, and the step is recorded.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from .errors import PyMetrixError

__all__ = ["Cancelled", "Task", "check", "current", "report", "task"]


class Cancelled(PyMetrixError):
    """A step stopped because Cancel was pressed."""


@dataclass
class Task:
    """A running step: how far it is, what it is doing, and whether it should stop."""

    fraction: float | None = None  # 0 to 1; None: not known
    message: str = ""
    cancelled: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    reports: int = 0  # how many times the step has reported (or checked): one that has can be stopped (``cancellable``)
    # the step passed its last check and its results are being recorded (``Session._last_check``): Cancel is too late
    # now; reset when it reports again (the next of several steps run in one task)
    committed: bool = False

    def cancel(self) -> bool:
        """Ask the step to stop at its next check. False if that is too late: its results are already committed."""
        with self.lock:
            self.cancelled = True
            return not self.committed


_current: Task | None = None


def report(fraction: float | None = None, message: str = "") -> None:
    """How far the running step is (0 to 1) and, optionally, what it is doing; stops it if Cancel was pressed."""
    t = _current
    if t is None:
        return
    t.reports += 1
    t.committed = False
    if t.cancelled:
        raise Cancelled("cancelled")
    with t.lock:
        if fraction is not None:
            t.fraction = max(0.0, min(1.0, float(fraction)))
        if message:
            t.message = message


def check() -> None:
    """Stop the running step here if Cancel was pressed."""
    t = _current
    if t is None:
        return
    t.reports += 1
    t.committed = False
    if t.cancelled:
        raise Cancelled("cancelled")


def current() -> Task | None:
    """The task the running step reports to (None outside one: scripts, notebooks, tests)."""
    return _current


@contextmanager
def task() -> Iterator[Task]:
    """The step run inside reports to this task (one at a time)."""
    global _current
    previous, _current = _current, Task()
    try:
        yield _current
    finally:
        _current = previous
