"""Where the DSGE layer went: the ``pymetrix-macro`` plugin (docs/design/plugin-split.md, "`pymetrix-macro`: a staged
plan", stage 2).

Rational-expectations solution, OccBin, known-date regimes, model estimation (Kalman, particle, Metropolis-Hastings,
SMC, NUTS), DSGE-VAR, identification, optimal policy and control, sweeps, Dynare and IRIS files and the model-file
text format moved from the core into ``pymetrix_macro``; the equation-system engine (``Model`` and its solvers,
scenarios, stochastic simulation) stayed. This table keeps what was written for the core working:

- ``from pymetrix import read_mod`` and the other moved names (``NAMES``, through ``pymetrix.__getattr__``), and
  ``from pymetrix.models import LinearSolution`` (``MODEL_NAMES``, through ``pymetrix.models.__getattr__``);
- the moved modules' old paths (``MODULES``: ``pymetrix.models.dynare`` is a module that forwards to
  ``pymetrix_macro.dynare``), and the moved dialogs' names in ``pymetrix.commands`` (``DIALOG_NAMES``);
- saved projects: recorded calls and dialogs keep their ``pymetrix:`` IDs (``CALLS``, ``DIALOGS``), and a step whose
  plugin is missing is kept, not run, naming ``pymetrix-macro`` (``commands.project``); classes keep their
  ``pymetrix:Name`` type names, the others are found by ``codec.TYPE_ALIASES``.

Without the plugin each of these says how to install it (``INSTALL``), and so does typed code's
``from pymetrix import templates`` (``unavailable``), where Python replaces the name's own message with its generic
"cannot import name".
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

PLUGIN = "pymetrix-macro"
PACKAGE = "pymetrix_macro"
# How to install the plugin, in every message that asks for it. Before pymetrix-macro was on PyPI (its first release,
# 0.1.0a1, with pymetrix 0.1.0a26), from a wheel built with this pymetrix or a clone of the repository; PUBLISHED is the
# one switch, and tests/test_macro_install_hint.py lists the help topics and docs that give the other wording.
PUBLISHED = True
PYPI = 'pip install "pymetrix[macro]"'
CHECKOUT = "pip install ./packages/pymetrix-macro"
INSTALL = PYPI if PUBLISHED else (f"{CHECKOUT} in a clone of pymetrix, or install the pymetrix-macro wheel built with this "
                                  "pymetrix (it is not on PyPI yet)")

# the moved modules: old path -> where it is now
_MODELS = ("linear", "perturbation", "third_order", "occbin", "occbin_filter", "regimes", "estimation", "kalman_score",
           "particle", "bayes", "bayes_nuts", "dsge_var", "measurement", "moments", "calibrate", "growth", "links", "policy",
           "control", "sensitivity", "dynare", "dynare_macros", "iris", "source", "writers", "templates", "_views", "_real_time")
_DIALOGS = ("occbin", "perturbation", "policy", "sweeps", "model_irf", "model_source", "sensitivity", "contributions",
            "model_dsge")
MODULES: dict[str, str] = {
    **{f"pymetrix.models.{m}": f"{PACKAGE}.{m}" for m in _MODELS},
    "pymetrix.sweeps": f"{PACKAGE}.sweeps",
    **{f"pymetrix.commands.{m}": f"{PACKAGE}.commands.{m}" for m in _DIALOGS},
}

# pymetrix's names that are the plugin's: name -> its module in the plugin ("templates" is the module itself)
NAMES: dict[str, str] = {
    "DynareModel": "dynare", "read_mod": "dynare", "read_iris": "iris", "Identification": "bayes", "Posterior": "bayes",
    "StabilityMapping": "sensitivity", "stability_mapping": "sensitivity", "FittedDSGEVAR": "dsge_var",
    "SweepResult": "sweeps", "sweep": "sweeps", "OccBinPath": "occbin", "occbin": "occbin", "OccBinFilter": "occbin_filter",
    "occbin_filter": "occbin_filter", "Regime": "regimes", "RegimeFilter": "regimes", "parse_regimes": "regimes",
    "regime_filter": "regimes", "Link": "links", "ModelSource": "source", "export_model": "writers",
    "SecondOrderSolution": "perturbation", "second_order": "perturbation", "ThirdOrderSolution": "third_order",
    "third_order": "third_order", "ParticleFilter": "particle", "particle_filter": "particle", "OptimalPolicy": "policy",
    "OSRResult": "policy", "optimal_policy": "policy", "osr": "policy", "OptimalControl": "control",
    "optimal_control": "control", "FittedModel": "estimation", "LinearModel": "linear", "MeasurementMap": "measurement",
    "templates": "templates",
}
MODULE_NAMES = frozenset({"templates"})  # names that are a module of the plugin, not a name in one
# pymetrix.models's names that are the plugin's: the same, and a few pymetrix itself does not export
MODEL_NAMES: dict[str, str] = {
    **{n: m for n, m in NAMES.items() if n not in ("DynareModel", "read_mod", "read_iris", "SweepResult", "sweep")},
    "LinearSolution": "linear", "SteadyState": "linear", "SolutionCheck": "source", "check_solution": "source",
    "AlgebraicEquation": "writers", "Translation": "writers", "algebraic_equations": "writers", "write_latex": "writers",
    "Calibration": "calibrate",
}
# pymetrix.commands's names that are the plugin's dialogs: name -> its module in the plugin
DIALOG_NAMES: dict[str, str] = {
    "CompareScenarios": "commands.sweeps", "ParameterSweep": "commands.sweeps", "OccasionallyBinding": "commands.occbin",
    "OccBinFilterCommand": "commands.occbin", "DefineModel": "commands.model_source", "Calibrate": "commands.model_dsge",
    "EstimateModel": "commands.model_dsge", "ExportModel": "commands.model_dsge", "KalmanFilter": "commands.model_dsge",
    "LoadTemplate": "commands.model_dsge", "OptimalControlCommand": "commands.model_dsge",
    "StateSpaceForm": "commands.model_dsge", "SolveSecondOrder": "commands.perturbation",
    "MapStability": "commands.sensitivity", "ModelImpulseResponses": "commands.model_irf",
    "OptimalSimpleRule": "commands.policy", "PolicyRuleBenchmarks": "commands.policy",
    "SolveOptimalPolicy": "commands.policy", "DataContributions": "commands.contributions",
    # still found in commands.builtin and commands.model_tools, where they were before stage 1
    "ImportDynare": "commands.model_dsge", "ImportIris": "commands.model_dsge",
    "SolveRationalExpectations": "commands.model_dsge", "EstimateDSGEVAR": "commands.model_dsge",
    "RunMCMC": "commands.model_dsge", "RunSMC": "commands.model_dsge", "CheckIdentification": "commands.model_dsge",
}

# the plugin's recorded calls and dialogs, under the IDs projects saved them with
CALLS = frozenset({
    "pymetrix:dynare_model.dsge_var", "pymetrix:dynare_model.estimate", "pymetrix:dynare_model.perfect_foresight",
    "pymetrix:dynare_model.solve", "pymetrix:export_model", "pymetrix:fitted_dsgevar.dsge_irf", "pymetrix:fitted_dsgevar.fevd",
    "pymetrix:fitted_dsgevar.forecast", "pymetrix:fitted_dsgevar.irf", "pymetrix:fitted_dsgevar.mcmc",
    "pymetrix:fitted_model.contributions", "pymetrix:fitted_model.decompose", "pymetrix:fitted_model.fevd",
    "pymetrix:fitted_model.filter",
    "pymetrix:fitted_model.forecast", "pymetrix:fitted_model.gradient", "pymetrix:fitted_model.identification",
    "pymetrix:fitted_model.mcmc", "pymetrix:fitted_model.smc", "pymetrix:linear_model.solve", "pymetrix:linear_solution.irf",
    "pymetrix:linear_solution.system", "pymetrix:model_source.build", "pymetrix:occbin", "pymetrix:occbin_filter",
    "pymetrix:optimal_control", "pymetrix:optimal_policy", "pymetrix:osr", "pymetrix:parse_regimes",
    "pymetrix:posterior.forecast", "pymetrix:posterior.mcse", "pymetrix:posterior.smoothed", "pymetrix:read_iris",
    "pymetrix:read_mod", "pymetrix:regime_filter", "pymetrix:stability_mapping", "pymetrix:sweep", "pymetrix:templates.gap_model",
    "pymetrix:templates.mvf", "pymetrix:templates.new_keynesian", "pymetrix:templates.qpm", "pymetrix:templates.rbc",
})
DIALOGS = frozenset({
    "pymetrix:calibrate", "pymetrix:check_identification", "pymetrix:compare_scenarios", "pymetrix:data_contributions",
    "pymetrix:define_model", "pymetrix:estimate_dsge_var", "pymetrix:estimate_model", "pymetrix:export_model",
    "pymetrix:import_dynare", "pymetrix:import_iris", "pymetrix:kalman_filter", "pymetrix:load_template",
    "pymetrix:map_stability", "pymetrix:model_impulse_responses", "pymetrix:occasionally_binding", "pymetrix:occbin_filter",
    "pymetrix:optimal_control", "pymetrix:optimal_simple_rule", "pymetrix:parameter_sweep", "pymetrix:policy_rule_benchmarks",
    "pymetrix:run_mcmc", "pymetrix:run_smc", "pymetrix:solve_optimal_policy", "pymetrix:solve_rational_expectations",
    "pymetrix:solve_second_order", "pymetrix:state_space_form",
})


# each core package's names that are the plugin's
TABLES: dict[str, dict[str, str]] = {"pymetrix": NAMES, "pymetrix.models": MODEL_NAMES, "pymetrix.commands": DIALOG_NAMES}


def installed() -> bool:
    """Whether the plugin can be imported (without importing it)."""
    import importlib.util

    return importlib.util.find_spec(PACKAGE) is not None


def owns(identifier: str) -> bool:
    """Whether a saved step's recorded call or dialog ID is the plugin's."""
    return identifier in CALLS or identifier in DIALOGS


def plugin() -> ModuleType:
    """The plugin's package, or ``PluginUnavailable`` saying how to install it."""
    try:
        return importlib.import_module(PACKAGE)
    except ImportError as exc:
        if exc.name is not None and exc.name != PACKAGE and not exc.name.startswith(PACKAGE + "."):
            raise  # the plugin is there but something it needs is not: say that, not "install it"
        from .errors import PluginUnavailable

        raise PluginUnavailable(f"{PLUGIN}: rational-expectations (DSGE) models, their estimation, OccBin, regimes, "
                                f"sweeps and Dynare and IRIS files are in the pymetrix-macro plugin: {INSTALL}") from None


def unavailable(exc: ImportError) -> Exception | None:
    """Python's "cannot import name 'templates' from 'pymetrix'" for a name of the plugin (``from pymetrix import
    templates`` in typed code, where the name's own message, naming the plugin, is lost), as the ``PluginUnavailable``
    that says how to install it; None for any other ImportError, or where the plugin gives the name."""
    import re

    found = re.match(r"cannot import name '(\w+)' from '([\w.]+)'", str(exc))
    if found is None:
        return None
    name, owner = found.groups()
    if name not in TABLES.get(owner, {}):
        return None
    from .errors import PluginUnavailable

    try:
        name_in(TABLES[owner], owner, name)
    except AttributeError as why:
        return PluginUnavailable(f"{PLUGIN}: {why}")
    return None


def install_hint(plugin_name: str) -> str:
    """How to install a plugin a project needs: ``INSTALL`` for this one, ``pip install <name>`` for the others."""
    return INSTALL if plugin_name == PLUGIN else f"pip install {plugin_name}"


def module(name: str) -> ModuleType:
    """The plugin's module ``name`` (``"dynare"``, ``"commands.model_dsge"``)."""
    plugin()
    return importlib.import_module(f"{PACKAGE}.{name}")


def name_in(table: dict[str, str], owner: str, name: str) -> Any:
    """``name`` of ``owner`` (``pymetrix``, ``pymetrix.models``...) found in the plugin, or an AttributeError naming
    the install (so ``hasattr`` and ``from ... import`` behave as for a missing name)."""
    from .errors import PluginUnavailable

    where = table[name]
    try:
        found = module(where)
    except PluginUnavailable:
        raise AttributeError(f"{owner}.{name} is in the pymetrix-macro plugin: {INSTALL}") from None
    except ImportError as exc:  # the plugin is there, but something it needs is not
        raise AttributeError(f"{owner}.{name} is in the pymetrix-macro plugin, which could not be imported: {exc}") from None
    return found if name in MODULE_NAMES else getattr(found, name)


def forward(old: str) -> Any:
    """The ``__getattr__`` of the forwarding module at a moved module's old path (``pymetrix.models.dynare``)."""
    new = MODULES[old].removeprefix(PACKAGE + ".")

    def __getattr__(name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(module(new), name)

    return __getattr__


class _Package(ModuleType):
    """A core package some of whose names are the plugin's (``TABLES``) where an old path is a submodule of the same
    name: ``pymetrix.models.occbin_filter`` is the function (as before the move) and also the forwarding module at the
    function's old module path. Once a submodule is imported, the import system binds it to its package as an
    attribute, which would hide the package's ``__getattr__``: ``pymetrix.models.occbin_filter`` would then be a module
    or the function depending on what was imported first. Before the move the package's own ``from .occbin_filter
    import occbin_filter`` made it the function every time; this keeps that (the forwarding module stays in
    ``sys.modules``, so ``import pymetrix.models.occbin_filter`` still works)."""

    def __setattr__(self, name: str, value: Any) -> None:
        if (isinstance(value, ModuleType) and value.__name__ == f"{self.__name__}.{name}" and value.__name__ in MODULES
                and name in TABLES.get(self.__name__, ())):
            return
        super().__setattr__(name, value)


def keep_names(package: str) -> None:
    """Keep the plugin's names of ``package`` from being hidden by its forwarding submodules (``_Package``)."""
    import sys

    sys.modules[package].__class__ = _Package
