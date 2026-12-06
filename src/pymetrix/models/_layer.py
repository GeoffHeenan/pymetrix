"""The hook between the equation-system engine and the DSGE layer.

The engine (``Model``, its solvers, stochastic simulation, perfect foresight, plans and decompositions) reaches the
DSGE side for a few methods: ``Model.steady_state``, ``linearize``, ``calibrate``, ``estimate``, ``dsge_var``,
``identification`` and ``in_logs``, models linked across entities (``Model(links=...)``), and the ``regimes=`` and
posterior paths of ``stochastic``, ``perfect_foresight``, ``plans`` and ``decompose``. It finds those modules here,
through the ``model_layer`` registry, instead of importing them: the core registers its own package below, and the
``pymetrix-macro`` plugin will register its own once the DSGE layer moves there (docs/design/plugin-split.md, stage 1,
item 4). With nothing registered (the plugin missing or disabled), asking for the layer raises ``PluginUnavailable``.

A registration is a ``ModelLayer``: the package holding the layer's modules (``linear``, ``regimes``, ``estimation``...),
imported only when first asked for.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from ..errors import PluginUnavailable
from ..plugins import CORE, register, registry

__all__ = ["GROUP", "MODULES", "ModelLayer", "layer"]

GROUP = "model_layer"
# the layer's modules the engine asks for, by name (each a module of the registered package)
MODULES = ("calibrate", "dsge_var", "dynare", "estimation", "linear", "links", "occbin_filter", "regimes")


@dataclass(frozen=True)
class ModelLayer:
    """Where the DSGE layer's modules are: ``package`` holds ``linear``, ``regimes``, ``estimation``... by those names."""

    package: str
    label = "DSGE models"

    def module(self, name: str) -> ModuleType:
        return importlib.import_module(f"{self.package}.{name}")


def layer(module: str, *names: str) -> Any:
    """The DSGE layer's ``module`` (one of ``MODULES``) from the registered layer; with ``names``, those of its
    attributes instead (one name: the attribute; several: a tuple), as ``from .module import a, b`` would give."""
    entries = registry(GROUP).entries()
    usable = [e for e in entries if e.available]
    if not usable:
        why = next((e.problem for e in entries if e.problem), None)
        raise PluginUnavailable(f"pymetrix-macro: rational-expectations (DSGE) models, their estimation, known-date regimes and "
                                f"linked entities need the pymetrix-macro plugin, {why or 'which is not installed: pip install pymetrix-macro'}")
    found = usable[-1].obj.module(module)  # the latest registration: a plugin's, over the core's own
    if not names:
        return found
    values = tuple(getattr(found, n) for n in names)
    return values[0] if len(values) == 1 else values


# until the DSGE layer moves to pymetrix-macro, it is the core's own: pymetrix.models.linear, .regimes...
register(GROUP, ModelLayer("pymetrix.models"), name="dsge", label=ModelLayer.label, plugin=CORE)
