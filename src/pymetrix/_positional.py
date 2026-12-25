"""Leading positional arguments (docs/design/beta-plan.md, decision 6; GOVERNANCE.md, Decided 8).

A public function promises its leading arguments by position, the data and the specification (``at_risk(data,
outcome, regressors)``), and the rest by keyword only. Until 0.2, passing one of the rest by position still works and
warns (``DeprecationWarning``: "pass horizon by keyword"); 0.2 makes them keyword-only.

The leading arguments are those without a default, and those a recorded call's generated code gives by position
(``@api(positional=...)``), unless ``@positional(n)`` says how many: a specification argument that has a default
(``choice_logit(data, choice, regressors)``, ``demo(name)``). The check is made by ``@api`` for pymetrix's recorded
functions and methods, and by ``@positional`` for its other public functions.

A method (a recorded call's ``fit``, ``forecast``, ``irf``...) leads with more, as users are taught to call it: its data
when that has a default (``DATA``), with a ``span`` right after it (``fit(data, span)``), and a first argument that
names what it works on (``FIRST``: ``irf(20)``, ``Dataset.example("mroz")``, ``data.describe(["c", "y"])``,
``fig.set("lc", ylabel="logs")``).
"""

from __future__ import annotations

import functools
import inspect
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

REMOVAL = "0.2"
_LEADING: dict[str, int] = {}  # a recorded call's ID -> its leading count, given by @positional (a method's without self)
DATA = ("data", "low", "high")  # a method's data, by position even with a default (and a span right after it)
FIRST = ("periods", "horizon", "when", "y", "lags", "name", "names", "sample", "variable", "variables", "regime", "kind", "ax")  # a method's first argument, by position
_WRAPPERS = {str(Path(__file__).with_name(n)) for n in ("_api.py", "_positional.py")}  # frames the warning skips


def _positional_names(fn: Callable[..., Any]) -> list[str]:
    P = inspect.Parameter
    return [p.name for p in inspect.signature(fn).parameters.values() if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]


def leading(fn: Callable[..., Any], given: int | None = None, extra: frozenset[str] = frozenset(),
            method: bool = False) -> int:
    """How many of ``fn``'s arguments may be given by position, ``self`` or ``cls`` included for a ``method``:
    ``given`` (a method's without ``self``), else those without a default and those in ``extra`` (a recorded call's
    ``positional``), and for a method its data, span and first argument (``DATA``, ``FIRST``)."""
    if given is not None:
        return given + (1 if method else 0)
    P = inspect.Parameter
    params = [p for p in inspect.signature(fn).parameters.values() if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]
    lead = sum(1 for p in params if p.default is P.empty or p.name in extra)
    if method:
        names = [p.name for p in params]
        if lead == 1 and len(names) > 1 and names[1] in FIRST:
            lead += 1
        while lead < len(names) and names[lead] in DATA:
            lead += 1
        if lead < len(names) and names[lead] == "span" and lead > 1 and names[lead - 1] in DATA:
            lead += 1
    return lead


def leading_of(obj: Any) -> int | None:
    """The leading count of a public function (None: it does not check, a plugin's or a method's)."""
    spec = getattr(obj, "__api__", None)
    if spec is not None:
        if spec.plugin != "pymetrix":
            return None
        method = spec.kind != "function"
        lead = leading(spec.function, _LEADING.get(spec.id), extra=spec.positional, method=method)
        return lead - 1 if method else lead
    return getattr(obj, "__leading__", None)


def _stacklevel() -> int:
    """The caller of the outermost of pymetrix's wrappers (``@renamed_arguments`` outside ``@api``), as a stacklevel
    counted from ``warn``'s caller (``check``)."""
    frame, level = sys._getframe(1), 1
    while frame is not None and frame.f_code.co_filename in _WRAPPERS:
        frame, level = frame.f_back, level + 1
    return level


def check(name: str, names: list[str], lead: int, given: int, method: bool = False) -> None:
    """Warn when more than ``lead`` of ``names`` (a function's positional parameters) were given by position; a
    ``method``'s first (``self``) is not named or counted. Arguments past ``names`` go to ``*args``, which stays."""
    given = min(given, len(names))
    if given <= lead:
        return
    if method:
        names, lead, given = names[1:], lead - 1, given - 1
    late = names[lead:given]
    warnings.warn(f"pass {', '.join(late)} by keyword: {name}() takes {lead} argument{'s' if lead != 1 else ''} by "
                  f"position ({', '.join(names[:lead]) or 'none'}), and from pymetrix {REMOVAL} the rest are keyword-only",
                  DeprecationWarning, stacklevel=_stacklevel())


def positional(n: int | None = None) -> Callable[[F], F]:
    """``fn`` takes its first ``n`` arguments by position (default: those without a default), and warns when given
    more. On a recorded call (``@api``) it only sets the count, which ``@api`` checks; put it above ``@api``."""

    def decorate(fn: F) -> F:
        spec = getattr(fn, "__api__", None)
        if spec is not None:
            if n is not None:
                _LEADING[spec.id] = n
            return fn
        names = _positional_names(fn)
        lead = leading(fn, n)
        if lead >= len(names):
            fn.__leading__ = lead  # type: ignore[attr-defined]
            return fn

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if len(args) > lead:
                check(fn.__name__, names, lead, len(args))
            return fn(*args, **kwargs)

        wrapper.__leading__ = lead  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return decorate
