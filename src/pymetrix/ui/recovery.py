"""A received workfile's way back to its results: what a comparison waits for, and what a held export waits for.

Opening a project never writes files (``Session.held``): its Save round steps are kept unrun, so a comparison of the
rounds they save waits for them, and a report export that uses the comparison is held too. The desktop says so where
the reader looks, with the action that recovers it, rather than in History's tooltips and the Problems pane:

- beside the pending comparison, "Comparison waiting for two saved rounds" with **Choose round-store folder…**, which
  restores every round the comparison waits for into the one folder chosen (``restore_rounds``), after the usual
  confirmation for a project someone else saved; then **Recalculate comparison**;
- in the status bar, "Report export waiting for comparison", then **Export report…** once it can run.

Each step's own action stays in History (right-click, Run export…). No Qt here: the window shows what this returns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["Waiting", "held_status", "restore_rounds", "round_names", "waiting_comparisons"]

_COUNTS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


@dataclass(frozen=True)
class Waiting:
    """A comparison not computed because the held steps that save its rounds have not run: its place in the history,
    its step, those held steps (in order) and what to say ("Comparison waiting for two saved rounds")."""

    index: int
    record: Any
    saves: tuple[Any, ...]

    @property
    def text(self) -> str:
        n = len(self.saves)
        return f"Comparison waiting for {_COUNTS.get(n, str(n))} saved round{'s' if n != 1 else ''}"


def waiting_comparisons(session: Any) -> list[Waiting]:
    """The comparisons (Compare rounds) not computed because they read a store that held Save round steps write."""
    from ..commands.session import WAIT_NOTE, _waits_for

    out = []
    for i, record in enumerate(session.history):
        if not record.deferred or record.held or type(record.command).__name__ != "CompareRounds":
            continue
        if not record.note.startswith(WAIT_NOTE):
            continue
        saves = tuple(session.history[j] for j in _waits_for(session.history, record, i)
                      if type(session.history[j].command).__name__ == "SaveRound")
        if saves:
            out.append(Waiting(i, record, saves))
    return out


def round_names(session: Any, waiting: Waiting) -> list[str]:
    """The names the rounds of ``waiting`` are saved under (each round object's own name)."""
    out = []
    for save in waiting.saves:
        obj = session.objects.get(getattr(save.command, "round", ""))
        out.append(str(getattr(obj, "name", "") or getattr(save.command, "round", "")))
    return out


def restore_rounds(session: Any, index: int, folder: str) -> list[Any]:
    """Run every held Save round step the comparison at ``index`` waits for, into ``folder`` (``Session.run_held``
    with that destination: the comparison then reads that folder). Returns the steps run. Only the steps that save
    its rounds run; nothing else is written."""
    done = []
    for _ in range(len(session.history)):
        found = next((w for w in waiting_comparisons(session) if w.index == index), None)
        if found is None:
            break
        done.append(session.run_held(found.saves[0], folder))
    return done


def held_status(session: Any) -> tuple[str, Any]:
    """What the status bar says about the steps held when the project opened, and the one it can run now: ("Report
    export waiting for comparison", None) while the export uses results not computed yet; ("Report export not written
    yet", the step) once it can run; ("", None) with nothing held."""
    from ..commands.session import _mentioned

    held = [r for r in session.held() if type(r.command).__name__ != "SaveRound"] or session.held()
    if not held:
        return "", None
    record = held[-1]
    kind = type(record.command).__name__
    what = {"ExportReport": "Report export", "SaveRound": "Saved round"}.get(kind, "Export")
    pending = session.pending()
    using = sorted(_mentioned(record, sorted(n for n in pending if n not in record.outputs)))
    if using:
        comparisons = all(type(pending[n].command).__name__ == "CompareRounds" for n in using)
        return f"{what} waiting for {'comparison' if comparisons else ', '.join(using)}", None
    return f"{what} not written yet", record
