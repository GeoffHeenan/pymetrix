"""scipy.stats on first use, so that loading the plugin (the app's start-up, help, views, reports) does not pay the
0.3 s or so it takes to import.

Modules write ``from ._lazy import stats as sps`` and use ``sps`` as they would ``scipy.stats``, or ``from ._lazy
import norm`` for ``scipy.stats.norm``: the module is imported when an attribute is first read. pymetrix has the same
helper (``pymetrix._lazy``), which a plugin does not import, since plugins use pymetrix's public names only."""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["norm", "stats"]


class _Lazy:
    """Stands in for a module, or one of its attributes, until an attribute of it is read."""

    def __init__(self, module: str, attr: str | None = None) -> None:
        object.__setattr__(self, "_where", (module, attr))

    def _target(self) -> Any:
        module, attr = object.__getattribute__(self, "_where")
        found = importlib.import_module(module)
        return found if attr is None else getattr(found, attr)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_target")(), name)

    def __setattr__(self, name: str, value: Any) -> None:  # e.g. a test's monkeypatch: set it on the real object
        setattr(object.__getattribute__(self, "_target")(), name, value)

    def __dir__(self) -> list[str]:
        return dir(object.__getattribute__(self, "_target")())

    def __repr__(self) -> str:
        module, attr = object.__getattribute__(self, "_where")
        return f"<lazy {module}{'.' + attr if attr else ''}>"


stats: Any = _Lazy("scipy.stats")
norm: Any = _Lazy("scipy.stats", "norm")
