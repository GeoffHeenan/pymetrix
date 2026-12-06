"""The fence around the macro-modelling stack (docs/design/plugin-split.md, "`pymetrix-macro`: a staged plan", stage 0).

The modules that are to move to ``pymetrix-macro`` (group B less the equation-system engine: ``MOVING``) may import
each other and the rest of the core freely. The other way is fenced: only the core modules in ``ALLOWED`` may import a
moving module, eagerly or lazily (inside a function), or name one as a string (``("pymetrix.models.source",
"Diagnostic")`` in the extension's table). A new importer fails ``test_no_new_core_module_imports_the_macro_stack``,
so the entanglement stops growing while the split waits; an allowed module that no longer imports the stack fails
``test_the_allowed_list_only_shrinks``, so the list is cut as each stage-1 refactor lands. Imports under
``TYPE_CHECKING`` are left out, as ``scripts/dependency_map.py`` (whose parse this uses) leaves them out.

The note counted 18 importers of all of group B (engine included); this fence counts importers of the moving part
only, so ``toolkit``, ``statespace``, ``var`` and the forecasts that build a one-equation ``Model`` are not on it
(they use the engine, which stays).

Another branch (stage 1 items 3 to 5: the DSGE dialogs into ``commands/model_dsge.py``, a ``models/_layer.py``
registry for the engine's DSGE methods, and ``register_model_views()``) is in progress alongside this one and will
shrink ``ALLOWED`` further (``commands.builtin``, ``views``, ``models.model``, ``models.stochastic``,
``models.perfect_foresight``, ``models.plans``, ``models.decompose``); its two new modules are classified already.
Edit ``ALLOWED`` by removing a line.
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- what moves: group B less the engine (the note's table "Stays in the core" / "Moves to pymetrix-macro") ----------

MOVING_MODELS = ("linear", "perturbation", "third_order", "occbin", "occbin_filter", "regimes", "estimation", "kalman_score",
                 "particle", "bayes", "bayes_nuts", "dsge_var", "measurement", "moments", "calibrate", "growth", "links",
                 "policy", "control", "sensitivity", "dynare", "dynare_macros", "iris", "source", "writers", "templates")
MOVING_OTHER = ("sweeps",  # sweep and SweepResult (ScenarioSet, scenarios and compare_solutions are in scenario_sets)
                "ui.model_editor_qt",
                # the DSGE dialog modules (commands.model_tools splits: what stays serves the engine)
                "commands.occbin", "commands.perturbation", "commands.policy", "commands.sweeps", "commands.model_irf",
                "commands.model_source", "commands.sensitivity", "commands.contributions",
                "commands.model_dsge")  # stage 1 item 3 (the other branch): the DSGE dialogs now in commands.builtin
MOVING = frozenset({f"pymetrix.models.{m}" for m in MOVING_MODELS} | {f"pymetrix.{m}" for m in MOVING_OTHER})

# the models modules that stay: the equation-system engine, and what the core shares with the stack
ENGINE_MODELS = ("model", "system", "solvers", "solution", "scenario", "ordering", "fast", "stochastic", "perfect_foresight",
                 "plans", "decompose", "safe_eval", "covariance", "eviews", "_kalman_compiled", "_kalman_kernels",
                 "source_files",  # the model files a project keeps (also read by tcodes, disaggregation, saved, ...)
                 "source_check",  # Diagnostic, Symbol, SourceCheck, line_and_column (stage 1 item 6)
                 "template_base",  # the Template class (stage 1 item 6)
                 "_layer")  # stage 1 item 4 (the other branch): the registry the engine's DSGE methods go through

# --- the core modules allowed to import the moving modules: remove a line when its imports go ------------------------

ALLOWED = {
    "pymetrix": "re-exports the stack's names (stage 2: a _MACRO table in __getattr__)",
    "pymetrix.commands": "imports the DSGE dialog modules to register them (stage 2: the plugin's entry point)",
    "pymetrix.commands.builtin": "the DSGE dialogs (stage 1 item 3)",
    "pymetrix.exercises": "exercise packs' Dynare, IRIS and model-text models (stage 2)",
    "pymetrix.models": "re-exports the stack's names (stage 2: a _MACRO table in __getattr__)",
    "pymetrix.models.decompose": "regimes= (stage 1 item 4)",
    "pymetrix.models.model": "the DSGE methods: linearize, calibrate, estimate, dsge_var, links, ... (stage 1 item 4)",
    "pymetrix.models.perfect_foresight": "regimes= (stage 1 item 4)",
    "pymetrix.models.plans": "regimes= (stage 1 item 4)",
    "pymetrix.models.template_base": ("the Template class's DSGE methods (second and third order, regimes; stage 1 item 4) "
                                      "and MeasurementMap, its methods' annotations (stage 2)"),
    "pymetrix.models.stochastic": "regimes= and the OccBin filter (stage 1 item 4)",
    "pymetrix.ui.qt": "opens the model editor (stage 2)",
    "pymetrix.views": "the model results' views (stage 1 item 5)",
}


def _dependency_map():
    spec = importlib.util.spec_from_file_location("dependency_map", ROOT / "scripts" / "dependency_map.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_NAMED = re.compile(r"pymetrix(?:\.[A-Za-z_][A-Za-z0-9_]*)+")


def _named(path: Path, known: dict[str, Path]) -> set[str]:
    """The modules a file names in a string of its own ("pymetrix.models.source", "pymetrix.models.source:Diagnostic"),
    except the old type names that ``codec.TYPE_ALIASES`` maps to where a class is now (kept so old saves read)."""
    from pymetrix.codec import TYPE_ALIASES

    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value not in TYPE_ALIASES:
            m = _NAMED.fullmatch(node.value.split(":", 1)[0])
            if m:
                target = m.group(0)
                while target not in known and "." in target:
                    target = target.rsplit(".", 1)[0]
                out.add(target)
    return out


def importers() -> dict[str, set[str]]:
    """Each core module that imports or names a moving module -> those modules."""
    dm = _dependency_map()
    known = dm.modules()
    out: dict[str, set[str]] = {}
    for name, path in sorted(known.items()):
        if name in MOVING:
            continue
        used = (set(dm.imports(name, path, known)["int"]) | _named(path, known)) & MOVING
        if used:
            out[name] = used
    return out


def test_every_models_module_is_classified():
    known = _dependency_map().modules()
    engine = {f"pymetrix.models.{m}" for m in ENGINE_MODELS}
    loose = sorted(m for m in known if m.startswith("pymetrix.models.") and m not in MOVING and m not in engine)
    assert not loose, (f"{', '.join(loose)}: say whether it moves to pymetrix-macro (MOVING_MODELS) or stays with the engine "
                       "(ENGINE_MODELS) in tests/test_macro_fence.py")


def test_no_new_core_module_imports_the_macro_stack():
    found = importers()
    new = {k: sorted(v) for k, v in found.items() if k not in ALLOWED}
    assert not new, ("these core modules import modules that are to move to pymetrix-macro (docs/design/plugin-split.md, "
                     f"stage 0): {new}. Import from the core instead (pymetrix.mcmc, pymetrix.scenario_sets, "
                     "pymetrix.models.source_check, pymetrix.models.template_base), or register a hook the stack fills")


def test_the_allowed_list_only_shrinks():
    found = importers()
    gone = sorted(set(ALLOWED) - set(found))
    assert not gone, f"{', '.join(gone)} no longer import the macro stack: remove them from ALLOWED in tests/test_macro_fence.py"
