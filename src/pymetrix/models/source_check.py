"""What a check of a model's text finds, shared by the model-text readers: problems at a line and column
(``Diagnostic``), the names declared (``Symbol``) and the result (``SourceCheck``), with ``line_and_column`` to place an
offset in the text.

``pymetrix.models.source`` (``ModelSource(text).check()``: pymetrix's syntax, Dynare's and IRIS's) and the EViews reader
(``pymetrix.models.eviews``) report through these, and ``pymetrix.extension`` serves ``Diagnostic`` and
``line_and_column`` to plugins. They are the core's, so the engine and the extension do not reach into the modelling
stack for them (docs/design/plugin-split.md, "`pymetrix-macro`: a staged plan", stage 1); ``pymetrix.models.source``
still exports them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..output import Table

__all__ = ["Diagnostic", "SourceCheck", "Symbol", "line_and_column"]


@dataclass(frozen=True)
class Diagnostic:
    """A problem in the text: where it is (line and column from 1), what it is, and how bad."""

    line: int
    column: int
    message: str
    severity: Literal["error", "warning", "note"] = "error"
    length: int = 1  # characters to underline

    def __str__(self) -> str:
        return f"line {self.line}, column {self.column}: {self.severity}: {self.message}"


@dataclass(frozen=True)
class Symbol:
    """A name the model declares or determines: its role, value, description and the lines that use it."""

    name: str
    role: Literal["endogenous", "exogenous", "shock", "parameter", "observable", "reported", "local", "correlation"]
    value: float | None = None
    description: str = ""
    line: int = 0  # where it is declared, or the equation that determines it
    used: tuple[int, ...] = ()  # lines of the equations that use it
    estimation: str = ""  # what estimation is told about it: prior, bounds, start, fixed, symbol


@dataclass(frozen=True, eq=False)
class SourceCheck:
    """What ``ModelSource.check`` found: problems, symbols, and the model's shape."""

    syntax: str
    diagnostics: tuple[Diagnostic, ...]
    symbols: tuple[Symbol, ...]
    equations: int
    max_lead: int = 0
    max_lag: int = 0
    constraints: tuple[str, ...] = ()  # equations with max or min

    @property
    def ok(self) -> bool:
        """No errors (warnings and notes allowed)."""
        return not any(d.severity == "error" for d in self.diagnostics)

    @property
    def errors(self) -> tuple[Diagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.severity == "error")

    def role(self, role: str) -> tuple[str, ...]:
        return tuple(s.name for s in self.symbols if s.role == role)

    def summary(self) -> Table:
        endo = self.role("endogenous")
        rows = [[s.name, s.role, s.value, s.description, ", ".join(map(str, s.used)), s.estimation] for s in self.symbols]
        notes = [f"{self.syntax} syntax; {self.equations} equations for {len(endo)} endogenous variables; "
                 f"{len(self.role('shock'))} shocks, {len(self.role('exogenous'))} exogenous, {len(self.role('parameter'))} parameters",
                 f"Leads up to {self.max_lead}, lags up to {self.max_lag}"
                 + (f"; occasionally binding constraints in {', '.join(self.constraints)}" if self.constraints else ""),
                 "No errors" if self.ok else f"{len(self.errors)} error(s): see Problems"]
        return Table(["symbol", "role", "value", "description", "used on lines", "estimation"], rows, title="Model source", notes=notes)

    def problems(self) -> Table:
        rows = [[d.line, d.column, d.severity, d.message] for d in self.diagnostics]
        return Table(["line", "column", "severity", "problem"], rows, title="Problems")

    def _repr_html_(self) -> str:
        return self.problems()._repr_html_() + self.summary()._repr_html_()

    def __repr__(self) -> str:
        counts = {s: sum(d.severity == s for d in self.diagnostics) for s in ("error", "warning")}
        return f"<SourceCheck {self.syntax}: {self.equations} equations, {counts['error']} errors, {counts['warning']} warnings>"


def line_and_column(text: str, offset: int) -> tuple[int, int]:
    """The line and column (both from 1) of an offset (from 0) in ``text``."""
    line = text.count("\n", 0, offset) + 1
    return line, offset - (text.rfind("\n", 0, offset) + 1) + 1


_place = line_and_column  # its name in pymetrix.models.source
