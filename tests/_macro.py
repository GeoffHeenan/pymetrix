"""What the core's tests use of the pymetrix-macro plugin (the DSGE layer, in the core until 0.1.0a25), where it is not
installed (the no-extras and installed-wheel jobs check the core without it).

A test file imports the plugin's names in a guarded block; without the plugin each is a ``Missing`` stand-in, false
and refusing any use with ``PluginUnavailable``, and tests/conftest.py reports a test that fails on it as skipped::

    try:  # the DSGE layer, the pymetrix-macro plugin's
        from pymetrix import templates
    except (ImportError, LookupError):  # the plugin is not installed
        templates = missing("templates")
"""

from __future__ import annotations

from typing import Any

from pymetrix.errors import PluginUnavailable

INSTALL = 'pip install "pymetrix[macro]"'


class Missing:
    """A name of the pymetrix-macro plugin, where it is not installed: false, and any use raises ``PluginUnavailable``."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __bool__(self) -> bool:
        return False

    def _refuse(self, *args: Any, **kwargs: Any) -> Any:
        raise PluginUnavailable(f"pymetrix-macro: {self._name} is in the pymetrix-macro plugin, not installed here: {INSTALL}")

    __call__ = _refuse

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return self._refuse()

    def __repr__(self) -> str:
        return f"<{self._name}: pymetrix-macro is not installed>"


def missing(*names: str) -> Any:
    """A ``Missing`` stand-in for each name (one name: the stand-in itself)."""
    found = tuple(Missing(n) for n in names)
    return found[0] if len(found) == 1 else found


def _moved_name(text: str) -> bool:
    """Whether an ImportError's message is Python's "cannot import name 'X' from 'pymetrix...'" for a name the
    plugin has (pymetrix._macro's tables)."""
    import re

    from pymetrix import _macro

    m = re.match(r"cannot import name '(\w+)' from '(pymetrix[\w.]*)'", text)
    if m is None:
        return False
    name, module = m.groups()
    return module in _macro.MODULES or name in {**_macro.NAMES, **_macro.MODEL_NAMES, **_macro.DIALOG_NAMES}


def _moved_dialog(text: str) -> bool:
    """Whether a message says a dialog of the plugin is missing (``no dialog 'DefineModel'``)."""
    import re

    from pymetrix import _macro

    m = re.search(r"no dialog '(\w+)'", text)
    return m is not None and m.group(1) in _macro.DIALOG_NAMES


def needs_macro(exc: BaseException | None) -> bool:
    """Whether a test failed for want of the plugin: a ``PluginUnavailable`` naming it, or an ``AttributeError`` or
    ``ImportError`` saying a name is in it, anywhere in the exception's chain."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc)
        if isinstance(exc, PluginUnavailable) and text.strip("'\"").startswith("pymetrix-macro:"):
            return True
        if isinstance(exc, (AttributeError, ImportError)) and "pymetrix-macro plugin" in text:
            return True
        if isinstance(exc, ModuleNotFoundError) and (exc.name or "").split(".")[0] == "pymetrix_macro":
            return True
        if isinstance(exc, ImportError) and _moved_name(text):  # from pymetrix import read_iris: Python's own message
            return True
        if INSTALL in text or _moved_dialog(text):  # a script's output saying so; a walkthrough's step of its dialogs
            return True
        exc = exc.__cause__ or exc.__context__
    return False
